use clap::Parser;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    unet_2d::UNet2DConditionModel,
    vae::AutoEncoderKL,
    StableDiffusionConfig,
};
use hf_hub::api::sync::Api;
use std::path::{Path, PathBuf};
use candle_core::Module;
use serde::Deserialize;
use std::io::{BufRead, Read, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Parser, Debug)]
#[command(author, version, about = "Générateur d'images SD 1.5 en Rust avec Candle")]
struct Args {
    #[arg(short, long, default_value = "a cinematic cyberpunk street, neon rain reflections, ultra detailed, 8k")]
    prompt: String,

    #[arg(long, default_value = "deformed, bad anatomy, bad hands, extra limbs, extra fingers, missing fingers, disconnected limbs, mutation, duplicate, ugly, blurry, low quality, out of frame")]
    negative_prompt: String,

    #[arg(long, help = "Activer le modèle SDXL (Stable Diffusion XL) au lieu de SD 1.5")]
    sdxl: bool,

    #[arg(long, value_name = "REPO", help = "Dépôt Hugging Face personnalisé pour les poids")]
    model_id: Option<String>,

    #[arg(long)]
    cpu: bool,

    #[arg(short, long)]
    steps: Option<usize>,

    #[arg(short = 'g', long, default_value_t = 6.5, help = "Échelle de guidage CFG (6.0-7.0 recommandé)")]
    guidance_scale: f64,

    #[arg(long)]
    width: Option<usize>,

    #[arg(long)]
    height: Option<usize>,

    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true")]
    hd: bool,

    #[arg(long, value_name = "PIXELS", help = "Dimension maximale de diffusion native avant redimensionnement (par défaut : 512)")]
    max_dim: Option<usize>,

    #[arg(long)]
    threads: Option<usize>,

    #[arg(long)]
    daemon: bool,

    #[arg(long, num_args = 0..=1, default_missing_value = "0.0.0.0:8080", value_name = "ADDRESS")]
    host: Option<String>,

    #[arg(short, long, default_value = "output.png")]
    output: PathBuf,
}

fn max_native_diffusion_dim(_device: &Device, override_dim: Option<usize>, is_sdxl: bool) -> usize {
    if let Some(dim) = override_dim {
        return (dim.max(64) / 8) * 8;
    }
    if is_sdxl { 1024 } else { 512 }
}
#[derive(Deserialize, Debug)]
struct DaemonTask {
    prompt: String,
    #[serde(default = "default_negative_prompt", alias = "negativePrompt")]
    negative_prompt: String,
    #[serde(alias = "outputPath", alias = "output_path", default = "default_output_path")]
    output: PathBuf,
    width: Option<usize>,
    height: Option<usize>,
    #[serde(alias = "guidanceScale")]
    guidance_scale: Option<f64>,
    steps: Option<usize>,
}

fn default_negative_prompt() -> String {
    "motif,paysage,texture,photoréaliste".to_string()
}
fn default_output_path() -> PathBuf { PathBuf::from("output.png") }

fn configure_cpu_resources(requested_threads: Option<usize>) -> usize {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let threads = requested_threads.unwrap_or_else(|| {
        if available > 4 {
            available.saturating_sub(2).max(1)
        } else if available > 1 {
            available - 1
        } else {
            1
        }
    });

    std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
    threads
}

fn sanitize_hf_env() {
    if let Ok(endpoint) = std::env::var("HF_ENDPOINT") {
        let trimmed = endpoint.trim();
        if trimmed.is_empty() || (!trimmed.starts_with("http://") && !trimmed.starts_with("https://")) {
            std::env::set_var("HF_ENDPOINT", "https://huggingface.co");
        }
    }
    for var in ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                std::env::remove_var(var);
            } else if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") && !trimmed.starts_with("socks5://") {
                std::env::set_var(var, format!("http://{trimmed}"));
            }
        }
    }
}

struct StableDiffusionPipeline {
    clip: ClipTextTransformer,
    clip2: Option<ClipTextTransformer>,
    unet: UNet2DConditionModel,
    vae: AutoEncoderKL,
    tokenizer: tokenizers::Tokenizer,
    tokenizer2: Option<tokenizers::Tokenizer>,
    device: Device,
    dtype: DType,
    sd_config: StableDiffusionConfig,
    is_sdxl: bool,
}

impl StableDiffusionPipeline {
    pub fn new(device: Device, dtype: DType, width: usize, height: usize, is_sdxl: bool, custom_model_id: Option<String>) -> Result<Self> {
        sanitize_hf_env();
        let api = Api::new()?;
        let default_repo = if is_sdxl {
            "stabilityai/stable-diffusion-xl-base-1.0"
        } else {
            "runwayml/stable-diffusion-v1-5"
        };
        let model_repo = custom_model_id.unwrap_or_else(|| default_repo.to_string());
        let repo = api.model(model_repo);

        let (clip_file, unet_file, vae_file) = match dtype {
            DType::F16 => (
                "text_encoder/model.fp16.safetensors",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/diffusion_pytorch_model.fp16.safetensors",
            ),
            _ => (
                "text_encoder/model.safetensors",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        };

        let tokenizer_file = repo
            .get("tokenizer/tokenizer.json")
            .or_else(|_| {
                api.model("openai/clip-vit-base-patch32".to_string())
                    .get("tokenizer.json")
            })
            .context("Échec du téléchargement de tokenizer.json")?;

        let clip_weights = repo
            .get(clip_file)
            .with_context(|| format!("Échec du téléchargement de {clip_file}"))?;
        let unet_weights = repo
            .get(unet_file)
            .with_context(|| format!("Échec du téléchargement de {unet_file}"))?;
        let vae_weights = repo
            .get(vae_file)
            .with_context(|| format!("Échec du téléchargement de {vae_file}"))?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_file)
            .map_err(|e| anyhow::anyhow!(e))?;

        let sd_config = if is_sdxl {
            StableDiffusionConfig::sdxl(None, Some(height), Some(width))
        } else {
            StableDiffusionConfig::v1_5(None, Some(height), Some(width))
        };

        eprintln!("Initialisation de l'encodeur de texte (CLIP) sur CPU pour économiser la VRAM...");
        let clip = candle_transformers::models::stable_diffusion::build_clip_transformer(
            &sd_config.clip,
            &clip_weights,
            &Device::Cpu,
            DType::F32,
        )?;

        let (clip2, tokenizer2) = if is_sdxl {
            eprintln!("Initialisation du second encodeur de texte (OpenCLIP bigG) pour SDXL...");
            let clip2_file = match dtype {
                DType::F16 => "text_encoder_2/model.fp16.safetensors",
                _ => "text_encoder_2/model.safetensors",
            };
            let clip2_weights = repo
                .get(clip2_file)
                .with_context(|| format!("Échec du téléchargement de {clip2_file}"))?;
            let clip2_config = sd_config.clip2.as_ref().context("Configuration clip2 absente pour SDXL")?;
            let clip2_model = candle_transformers::models::stable_diffusion::build_clip_transformer(
                clip2_config,
                &clip2_weights,
                &Device::Cpu,
                DType::F32,
            )?;
            let tokenizer2_file = repo
                .get("tokenizer_2/tokenizer.json")
                .or_else(|_| {
                    api.model("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k".to_string())
                        .get("tokenizer.json")
                })
                .context("Échec du téléchargement de tokenizer_2")?;
            let tok2 = tokenizers::Tokenizer::from_file(&tokenizer2_file)
                .map_err(|e| anyhow::anyhow!(e))?;
            (Some(clip2_model), Some(tok2))
        } else {
            (None, None)
        };

        eprintln!("Initialisation du UNet sur le périphérique cible ({:?})...", device);
        let unet = sd_config.build_unet(&unet_weights, &device, 4, false, dtype)?;
        eprintln!("Initialisation du VAE sur le périphérique cible ({:?})...", device);
        let vae = sd_config.build_vae(&vae_weights, &device, dtype)?;
        eprintln!("Tous les modules sont chargés en mémoire.");

        Ok(Self {
            clip,
            clip2,
            unet,
            vae,
            tokenizer,
            tokenizer2,
            device,
            dtype,
            sd_config,
            is_sdxl,
        })
    }

    pub fn generate<F>(
        &mut self,
        prompt: &str,
        negative_prompt: &str,
        steps: usize,
        guidance_scale: f64,
        width: usize,
        height: usize,
        mut on_progress: F,
    ) -> Result<Tensor>
    where
        F: FnMut(&serde_json::Value),
    {
        eprintln!("Génération en cours : {} étapes de diffusion (latents: {}x{})...", steps, width / 8, height / 8);

        let initial_payload = serde_json::json!({
            "step": 0,
            "total_steps": steps,
            "percent": 0,
            "status": "loading"
        });
        println!("ONAIR_PROGRESS {}", initial_payload);
        let _ = std::io::stdout().flush();
        on_progress(&initial_payload);

        let do_cfg = (guidance_scale - 1.0).abs() > 1e-4;
        let (uncond_embeddings, text_embeddings) = if do_cfg {
            let (uncond, text) = self.encode_prompts(prompt, negative_prompt)?;
            (Some(uncond), text)
        } else {
            (None, self.encode_prompt(prompt)?)
        };
        let latent_height = height / 8;
        let latent_width = width / 8;
        let mut latents = Tensor::randn(
            0f32,
            1f32,
            (1, 4, latent_height, latent_width),
            &self.device,
        )?
            .to_dtype(self.dtype)?;

        let mut scheduler = self.sd_config.build_scheduler(steps)?;
        let timesteps = scheduler.timesteps().to_vec();

        for (idx, &timestep) in timesteps.iter().enumerate() {
            let step_start = std::time::Instant::now();
            let noise_pred = if do_cfg {
                let uncond = uncond_embeddings.as_ref().unwrap();
                let noise_pred_uncond = self.unet.forward(&latents, timestep as f64, uncond)?;
                let noise_pred_text = self.unet.forward(&latents, timestep as f64, &text_embeddings)?;
                (noise_pred_uncond.clone()
                    + ((noise_pred_text - noise_pred_uncond)? * guidance_scale)?)?
            } else {
                self.unet.forward(&latents, timestep as f64, &text_embeddings)?
            };

            latents = scheduler.step(&noise_pred, timestep, &latents)?;
            eprintln!("  -> Étape {}/{} achevée en {:.2?}", idx + 1, steps, step_start.elapsed());
            let progress_payload = serde_json::json!({
                "step": idx + 1,
                "total_steps": steps,
                "percent": ((idx + 1) * 100) / steps,
                "status": "generating"
            });
            println!("ONAIR_PROGRESS {}", progress_payload);
            let _ = std::io::stdout().flush();
            on_progress(&progress_payload);
        }

        eprintln!("Décodage de l'image via le VAE...");
        let decoding_payload = serde_json::json!({
            "step": steps,
            "total_steps": steps,
            "percent": 99,
            "status": "decoding"
        });
        println!("ONAIR_PROGRESS {}", decoding_payload);
        let _ = std::io::stdout().flush();
        on_progress(&decoding_payload);

        let scale_factor = if self.is_sdxl { 0.13025 } else { 0.18215 };
        let latents = (latents / scale_factor)?;
        let image = self.vae.decode(&latents)?;

        let image = ((image / 2.)? + 0.5)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .clamp(0f32, 1f32)?;

        Ok(image)
    }

    fn encode_text_single(
        tokenizer: &tokenizers::Tokenizer,
        clip: &ClipTextTransformer,
        text: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        let pad_token = tokenizer
            .token_to_id("<|endoftext|>")
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(49407);
        let max_length = 77;

        let tokens = tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!(e))?;
        let mut token_ids = tokens.get_ids().to_vec();
        token_ids.truncate(max_length);
        while token_ids.len() < max_length {
            token_ids.push(pad_token);
        }
        let input_ids = Tensor::new(&token_ids[..], &Device::Cpu)?.unsqueeze(0)?;
        let embeddings = clip
            .forward(&input_ids)?
            .to_device(device)?
            .to_dtype(dtype)?;
        Ok(embeddings)
    }

    fn encode_prompt(&self, text: &str) -> Result<Tensor> {
        let emb1 = Self::encode_text_single(&self.tokenizer, &self.clip, text, &self.device, self.dtype)?;

        if self.is_sdxl {
            if let (Some(tok2), Some(clip2_model)) = (&self.tokenizer2, &self.clip2) {
                let emb2 = Self::encode_text_single(tok2, clip2_model, text, &self.device, self.dtype)?;
                let combined = Tensor::cat(&[&emb1, &emb2], 2)?;
                return Ok(combined);
            }
        }
        Ok(emb1)
    }

    fn encode_prompts(&self, prompt: &str, negative_prompt: &str) -> Result<(Tensor, Tensor)> {
        let uncond_embeddings = self.encode_prompt(negative_prompt)?;
        let text_embeddings = self.encode_prompt(prompt)?;

        Ok((uncond_embeddings, text_embeddings))
    }
}

fn write_http_chunk<W: Write>(writer: &mut W, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let header = format!("{:X}\r\n", data.len());
    let mut chunk = Vec::with_capacity(header.len() + data.len() + 2);
    chunk.extend_from_slice(header.as_bytes());
    chunk.extend_from_slice(data);
    chunk.extend_from_slice(b"\r\n");
    writer.write_all(&chunk)?;
    writer.flush()
}

fn finish_http_chunks<W: Write>(writer: &mut W) -> std::io::Result<()> {
    writer.write_all(b"0\r\n\r\n")?;
    writer.flush()
}

fn send_ndjson_chunk<W: Write>(writer: &mut W, value: &serde_json::Value) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(value).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    line.push(b'\n');
    write_http_chunk(writer, &line)
}

fn save_image(tensor: &Tensor, output_path: &Path, target_width: usize, target_height: usize) -> Result<()> {
    let tensor = tensor.squeeze(0)?;
    let (_c, h, w) = tensor.dims3()?;

    // Conversion directe sans allocations de Vec intermédiaires
    let flat_pixels = (tensor.permute((1, 2, 0))? * 255.0)?
        .clamp(0.0f32, 255.0f32)?
        .to_dtype(DType::U8)?
        .flatten_all()?
        .to_vec1::<u8>()?;

    let mut imgbuf = image::RgbImage::from_raw(w as u32, h as u32, flat_pixels)
        .context("Échec de création du tampon d'image")?;

    if (w != target_width || h != target_height) && target_width > 0 && target_height > 0 {
        eprintln!("Mise à l'échelle de l'image ({w}x{h} -> {target_width}x{target_height}) via Lanczos3...");
        imgbuf = image::imageops::resize(
            &imgbuf,
            target_width as u32,
            target_height as u32,
            image::imageops::FilterType::Lanczos3,
        );
    }

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    imgbuf.save(output_path)?;
    register_file_for_cleanup(output_path);
    Ok(())
}

fn append_log(message: &str) {
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open("onair.log") {
        let _ = file.write_all(message.as_bytes());
        let _ = file.flush();
    }
}

fn log_event(level: &str, message: &str) {
    let timestamp = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(_) => 0,
    };
    append_log(&format!("[{timestamp}] [{level}] {message}\n"));
}

fn init_panic_logger() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        log_event("FATAL", &format!("Panique fatale interceptée : {panic_info}"));
        default_hook(panic_info);
    }));
}

static CLEANUP_FILES: Mutex<Vec<(PathBuf, Instant)>> = Mutex::new(Vec::new());

fn register_file_for_cleanup(path: &Path) {
    if let Ok(mut list) = CLEANUP_FILES.lock() {
        list.retain(|(existing, _)| existing != path);
        list.push((path.to_path_buf(), Instant::now()));
    }
}

fn start_cleanup_thread() {
    std::thread::spawn(|| {
        const RETENTION: Duration = Duration::from_secs(5 * 60);
        loop {
            std::thread::sleep(Duration::from_secs(15));
            let mut expired = Vec::new();

            if let Ok(mut list) = CLEANUP_FILES.lock() {
                list.retain(|(path, created_at)| {
                    if created_at.elapsed() >= RETENTION {
                        expired.push(path.clone());
                        false
                    } else {
                        true
                    }
                });
            }

            for path in expired {
                if path.exists() {
                    let _ = std::fs::remove_file(&path);
                    eprintln!("Image nettoyée après expiration (5 min) : {:?}", path);
                }
            }
        }
    });
}

fn encode_base64(data: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut result = String::with_capacity(data.len() * 4 / 3 + 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        result.push(TABLE[(triple >> 18) & 0x3F] as char);
        result.push(TABLE[(triple >> 12) & 0x3F] as char);
        if chunk.len() > 1 {
            result.push(TABLE[(triple >> 6) & 0x3F] as char);
        } else {
            result.push('=');
        }
        if chunk.len() > 2 {
            result.push(TABLE[triple & 0x3F] as char);
        } else {
            result.push('=');
        }
    }
    result
}

fn save_and_encode_image(tensor: &Tensor, output_path: &Path, target_width: usize, target_height: usize) -> Result<String> {
    let tensor = tensor.squeeze(0)?;
    let (_c, h, w) = tensor.dims3()?;

    let flat_pixels = (tensor.permute((1, 2, 0))? * 255.0)?
        .clamp(0.0f32, 255.0f32)?
        .to_dtype(DType::U8)?
        .flatten_all()?
        .to_vec1::<u8>()?;

    let mut imgbuf = image::RgbImage::from_raw(w as u32, h as u32, flat_pixels)
        .context("Échec de création du tampon d'image")?;

    if (w != target_width || h != target_height) && target_width > 0 && target_height > 0 {
        eprintln!("Mise à l'échelle de l'image ({w}x{h} -> {target_width}x{target_height}) via Lanczos3...");
        imgbuf = image::imageops::resize(
            &imgbuf,
            target_width as u32,
            target_height as u32,
            image::imageops::FilterType::Lanczos3,
        );
    }

    if let Some(parent) = output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = imgbuf.save(output_path);
    register_file_for_cleanup(output_path);

    let mut cursor = std::io::Cursor::new(Vec::new());
    imgbuf.write_to(&mut cursor, image::ImageFormat::Png)?;
    Ok(encode_base64(cursor.get_ref()))
}

pub fn save_image_permanent(tensor: &Tensor, output_path: &Path, target_width: usize, target_height: usize) -> Result<()> {
    let tensor = tensor.squeeze(0)?;
    let (_c, h, w) = tensor.dims3()?;

    let flat_pixels = (tensor.permute((1, 2, 0))? * 255.0)?
        .clamp(0.0f32, 255.0f32)?
        .to_dtype(DType::U8)?
        .flatten_all()?
        .to_vec1::<u8>()?;

    let mut imgbuf = image::RgbImage::from_raw(w as u32, h as u32, flat_pixels)
        .context("Échec de création du tampon d'image")?;

    if (w != target_width || h != target_height) && target_width > 0 && target_height > 0 {
        imgbuf = image::imageops::resize(
            &imgbuf,
            target_width as u32,
            target_height as u32,
            image::imageops::FilterType::Lanczos3,
        );
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    imgbuf.save(output_path)?;
    Ok(())
}

pub fn run_sd_generation(
    prompt: &str,
    negative_prompt: Option<&str>,
    output_path: &Path,
    steps: Option<usize>,
    guidance_scale: Option<f64>,
    width: Option<usize>,
    height: Option<usize>,
    cpu: bool,
) -> std::result::Result<String, String> {
    let device = if cpu { Device::Cpu } else { Device::new_cuda(0).unwrap_or(Device::Cpu) };
    let dtype = if device.is_cuda() { DType::F16 } else { DType::F32 };
    let is_sdxl = false;
    let default_dim = 256;
    let req_w = width.unwrap_or(default_dim);
    let req_h = height.unwrap_or(default_dim);
    let native_min = if is_sdxl { 1024 } else { 512 };
    let max_dim = max_native_diffusion_dim(&device, None, is_sdxl);
    let gen_w = (req_w.max(native_min).min(max_dim) / 8) * 8;
    let gen_h = (req_h.max(native_min).min(max_dim) / 8) * 8;
    let num_steps = steps.unwrap_or(if device.is_cuda() { 25 } else { 15 });
    let guidance = guidance_scale.unwrap_or(7.0);
    let default_neg = default_negative_prompt();
    let neg_prompt = negative_prompt.unwrap_or(&default_neg);

    let mut pipeline = StableDiffusionPipeline::new(device, dtype, gen_w, gen_h, is_sdxl, None)
        .map_err(|e| {
            let err = format!("Échec d'initialisation du pipeline Stable Diffusion : {e:#}");
            log_event("ERROR", &err);
            err
        })?;

    let tensor = pipeline
        .generate(prompt, neg_prompt, num_steps, guidance, gen_w, gen_h, |_| {})
        .map_err(|e| {
            let err = format!("Échec de génération Stable Diffusion : {e:#}");
            log_event("ERROR", &err);
            err
        })?;

    save_image_permanent(&tensor, output_path, req_w, req_h)
        .map_err(|e| {
            let err = format!("Échec de sauvegarde de l'image : {e:#}");
            log_event("ERROR", &err);
            err
        })?;

    Ok(format!("Image générée avec succès dans {}", output_path.display()))
}

fn handle_http_request(
    mut stream: std::net::TcpStream,
    pipeline: &mut StableDiffusionPipeline,
    default_steps: usize,
    default_guidance_scale: f64,
    max_diffusion_dim: usize,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(120)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(600)));
    let _ = stream.set_nodelay(true);

    let mut reader = std::io::BufReader::new(&mut stream);
    let mut line_buf = Vec::new();
    if reader.read_until(b'\n', &mut line_buf)? == 0 {
        return Ok(());
    }

    let request_line = String::from_utf8_lossy(&line_buf);
    let parts: Vec<&str> = request_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        let response = "HTTP/1.1 400 Bad Request\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 0\r\n\r\n";
        let _ = stream.write_all(response.as_bytes());
        return Ok(());
    }
    let method = parts[0].to_string();

    let mut content_length: usize = 0;
    let mut total_header_bytes = 0usize;
    const MAX_HEADER_SIZE: usize = 64 * 1024;

    loop {
        line_buf.clear();
        let bytes_read = reader.read_until(b'\n', &mut line_buf)?;
        if bytes_read == 0 {
            break;
        }
        total_header_bytes += bytes_read;
        if total_header_bytes > MAX_HEADER_SIZE {
            let response = "HTTP/1.1 431 Request Header Fields Too Large\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 0\r\n\r\n";
            let _ = stream.write_all(response.as_bytes());
            return Ok(());
        }

        let line = String::from_utf8_lossy(&line_buf);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                if let Ok(len) = v.trim().parse::<usize>() {
                    content_length = len;
                }
            }
        }
    }

    if method == "OPTIONS" {
        let response = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n\r\n";
        stream.write_all(response.as_bytes())?;
        return Ok(());
    }

    if method == "GET" {
        let body = serde_json::json!({ "status": "ready" }).to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(response.as_bytes())?;
        return Ok(());
    }

    if method == "POST" {
        const MAX_BODY_SIZE: usize = 10 * 1024 * 1024;
        if content_length > MAX_BODY_SIZE {
            let response = "HTTP/1.1 413 Payload Too Large\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 0\r\n\r\n";
            stream.write_all(response.as_bytes())?;
            return Ok(());
        }

        let mut body_bytes = vec![0u8; content_length];
        reader.read_exact(&mut body_bytes)?;

       drop(reader);

         let task: DaemonTask = match serde_json::from_slice(&body_bytes) {
             Ok(t) => t,
             Err(err) => {
                 let body = serde_json::json!({ "success": false, "error": format!("JSON invalide : {err}") }).to_string();
                 let response = format!(
                     "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                     body.len(),
                     body
                 );
                 stream.write_all(response.as_bytes())?;
                 return Ok(());
             }
         };

        let chunked_headers = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        stream.write_all(chunked_headers.as_bytes())?;
        stream.flush()?;

        let task_steps = task.steps.unwrap_or(default_steps);
        let task_guidance = task.guidance_scale.unwrap_or(default_guidance_scale);
        let target_w = task.width.unwrap_or(if pipeline.is_sdxl { 1024 } else { 256 });
        let target_h = task.height.unwrap_or(if pipeline.is_sdxl { 1024 } else { 256 });
        let native_min = if pipeline.is_sdxl { 1024 } else { 512 };
        let gen_width = (target_w.max(native_min).min(max_diffusion_dim) / 8) * 8;
        let gen_height = (target_h.max(native_min).min(max_diffusion_dim) / 8) * 8;

        let gen_res = pipeline.generate(
            &task.prompt,
            &task.negative_prompt,
            task_steps,
            task_guidance,
            gen_width,
            gen_height,
            |progress| {
                let chunk = serde_json::json!({ "progress": progress });
                let _ = send_ndjson_chunk(&mut stream, &chunk);
            },
        );

        match gen_res {
            Ok(tensor) => match save_and_encode_image(&tensor, &task.output, target_w, target_h) {
                Ok(image_base64) => {
                    let final_payload = serde_json::json!({
                        "success": true,
                        "file": task.output.to_string_lossy(),
                        "image_base64": image_base64
                    });
                    let _ = send_ndjson_chunk(&mut stream, &final_payload);
                }
                Err(e) => {
                    let err_payload = serde_json::json!({ "success": false, "error": format!("Échec sauvegarde : {e:#}") });
                    let _ = send_ndjson_chunk(&mut stream, &err_payload);
                }
            },
            Err(e) => {
                let err_payload = serde_json::json!({ "success": false, "error": format!("Échec génération : {e:#}") });
                let _ = send_ndjson_chunk(&mut stream, &err_payload);
            }
        }

        let _ = finish_http_chunks(&mut stream);
        let _ = stream.shutdown(std::net::Shutdown::Both);
        return Ok(());
    }

    let response = "HTTP/1.1 405 Method Not Allowed\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 0\r\n\r\n";
    stream.write_all(response.as_bytes())?;
    Ok(())
}

#[allow(dead_code)]
fn main() -> Result<()> {
    init_panic_logger();
    log_event("INFO", "Démarrage du processus OnAir");

    if let Err(err) = run_main() {
        let err_msg = format!("Arrêt sur erreur fatale : {err:#}");
        eprintln!("{err_msg}");
        log_event("FATAL", &err_msg);
        return Err(err);
    }

    log_event("INFO", "Fin d'exécution normale");
    Ok(())
}

fn run_main() -> Result<()> {
    start_cleanup_thread();
    let args = Args::parse();

    if cfg!(debug_assertions) {
        eprintln!("⚠️ ATTENTION : Le binaire est en mode DEBUG. Sur CPU, compilez impérativement avec --release pour éviter un ralentissement x50.");
    }

    let allocated_threads = configure_cpu_resources(args.threads);
    let device = if args.cpu {
        println!("Exécution forcée sur le CPU.");
        Device::Cpu
    } else {
        match Device::new_cuda(0) {
            Ok(cuda_dev) => {
                println!("GPU CUDA détecté et activé.");
                cuda_dev
            }
            Err(err) => {
                println!("CUDA non disponible ({err}), repli automatique sur le CPU.");
                Device::Cpu
            }
        }
    };

    let dtype = if device.is_cuda() {
        DType::F16
    } else {
        DType::F32
    };

    let is_sdxl = args.sdxl;
    let default_dim = if is_sdxl { 1024 } else { 256 };
    let requested_width = args.width.unwrap_or(default_dim);
    let requested_height = args.height.unwrap_or(default_dim);

    let (width, height) = if args.hd {
        if is_sdxl { (1024, 1024) } else { (256, 256) }
    } else {
        (requested_width, requested_height)
    };

    let steps = args.steps.unwrap_or_else(|| {
        if is_sdxl {
            if device.is_cuda() { 35 } else { 20 }
        } else if device.is_cuda() {
            30
        } else {
            15
        }
    });

    let max_diffusion_dim = max_native_diffusion_dim(&device, args.max_dim, is_sdxl);
    let gen_width = (width.min(max_diffusion_dim) / 8) * 8;
    let gen_height = (height.min(max_diffusion_dim) / 8) * 8;
    println!(
        "Configuration : {:?} | Modèle : {} | Précision : {:?} | Résolution cible : {}x{} (diffusion native : {}x{}) | Étapes : {} | Threads CPU : {}",
        device, if is_sdxl { "SDXL 1.0" } else { "SD 1.5" }, dtype, width, height, gen_width, gen_height, steps, allocated_threads
    );
    eprintln!("Chargement du pipeline Stable Diffusion...");
    let mut pipeline = StableDiffusionPipeline::new(device, dtype, gen_width, gen_height, is_sdxl, args.model_id)?;

    if let Some(host_addr) = args.host {
        let listener = std::net::TcpListener::bind(&host_addr)
            .with_context(|| format!("Impossible de démarrer le serveur web sur {host_addr}"))?;
        eprintln!("Mode serveur HTTP activé.");
        println!("ONAIR_READY");
        println!("Serveur à l'écoute sur http://{host_addr}");
        let _ = std::io::stdout().flush();

        for stream in listener.incoming() {
            match stream {
                Ok(s) => {
                    if let Err(e) = handle_http_request(s, &mut pipeline, steps, args.guidance_scale, max_diffusion_dim) {
                        eprintln!("Erreur lors du traitement d'une requête HTTP : {e:#}");
                    }
                }
                Err(e) => eprintln!("Erreur de connexion entrante : {e:#}"),
            }
        }
        return Ok(());
    }

    if args.daemon {
        eprintln!("Mode résident activé. Prêt pour les requêtes.");
        println!("ONAIR_READY");
        let _ = std::io::stdout().flush();

        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "QUIT" || trimmed == "EXIT" {
                eprintln!("Ordre d'arrêt reçu.");
                break;
            }

            let task: DaemonTask = match serde_json::from_str(trimmed) {
                Ok(t) => t,
                Err(err) => {
                    println!(
                        "ONAIR_RESULT {}",
                        serde_json::json!({ "success": false, "error": format!("JSON invalide : {err}") })
                    );
                    let _ = std::io::stdout().flush();
                    continue;
                }
            };

            let task_steps = task.steps.unwrap_or(steps);
            let task_guidance = task.guidance_scale.unwrap_or(args.guidance_scale);
            let target_w = task.width.unwrap_or(if pipeline.is_sdxl { 1024 } else { 256 });
            let target_h = task.height.unwrap_or(if pipeline.is_sdxl { 1024 } else { 256 });
            let native_min = if pipeline.is_sdxl { 1024 } else { 512 };
            let gen_width = (target_w.max(native_min).min(max_diffusion_dim) / 8) * 8;
            let gen_height = (target_h.max(native_min).min(max_diffusion_dim) / 8) * 8;
            match pipeline.generate(&task.prompt, &task.negative_prompt, task_steps, task_guidance, gen_width, gen_height, |_| {}) {
                Ok(output_tensor) => {
                    match save_and_encode_image(&output_tensor, &task.output, target_w, target_h) {
                        Ok(image_base64) => {
                            println!(
                                "ONAIR_RESULT {}",
                                serde_json::json!({ "success": true, "file": task.output.to_string_lossy(), "image_base64": image_base64 })
                            );
                        }
                        Err(e) => {
                            println!(
                                "ONAIR_RESULT {}",
                                serde_json::json!({ "success": false, "error": format!("Échec sauvegarde : {e:#}") })
                            );
                        }
                    }
                }
                Err(e) => {
                    println!(
                        "ONAIR_RESULT {}",
                        serde_json::json!({ "success": false, "error": format!("Échec génération : {e:#}") })
                    );
                }
            }
            let _ = std::io::stdout().flush();
        }
        eprintln!("Nettoyage du pipeline Stable Diffusion et libération de la mémoire.");
        return Ok(());
    }
    let output_tensor = pipeline.generate(&args.prompt, &args.negative_prompt, steps, args.guidance_scale, gen_width, gen_height, |_| {})?;

    save_image(&output_tensor, &args.output, width, height)?;

    println!("Image sauvegardée avec succès : {:?}", args.output);
    Ok(())
}