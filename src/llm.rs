use crate::llm_rules::{
    RULE_DEFAULT_INTENT,
};
use futures::StreamExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tracing::{error, info, warn};

pub const VAULT_SERVICE_NAME: &str = "muystery";
pub const VAULT_DEEPSEEK_KEY: &str = "deepseek_api_key";
const FALLBACK_KEY_FILE: &str = ".deepseek_key";

pub fn load_secret_from_vault(key_name: &str) -> Option<String> {
    if let Ok(entry) = keyring::Entry::new(VAULT_SERVICE_NAME, key_name) {
        if let Ok(secret) = entry.get_password() {
            if !secret.trim().is_empty() {
                return Some(secret.trim().to_string());
            }
        }
    }
    if key_name == VAULT_DEEPSEEK_KEY {
        if let Ok(content) = std::fs::read_to_string(FALLBACK_KEY_FILE) {
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

pub fn save_secret_to_vault(key_name: &str, secret: &str) -> Result<(), String> {
    let clean = secret.trim();
    if clean.is_empty() {
        return Ok(());
    }
    if key_name == VAULT_DEEPSEEK_KEY {
        let _ = std::fs::write(FALLBACK_KEY_FILE, clean);
    }
    if let Ok(entry) = keyring::Entry::new(VAULT_SERVICE_NAME, key_name) {
        let _ = entry.set_password(clean);
    }
    Ok(())
}

pub fn delete_secret_from_vault(key_name: &str) -> Result<(), String> {
    if key_name == VAULT_DEEPSEEK_KEY {
        let _ = std::fs::remove_file(FALLBACK_KEY_FILE);
    }
    let entry = keyring::Entry::new(VAULT_SERVICE_NAME, key_name)
        .map_err(|e| format!("Accès au coffre-fort système impossible : {e}"))?;
    entry
        .delete_credential()
        .map_err(|e| format!("Suppression du secret dans le coffre-fort système impossible : {e}"))
}

#[derive(Debug, Clone)]
pub enum LlmOutput {
    TextResponse(String),
    UiWindow(UiNode),
    JsonAction(serde_json::Value),
    CommandBatch(Vec<serde_json::Value>),
    StreamChunk(String),
}

#[derive(Debug, Clone)]
pub enum UiNode {
    Window {
        title: String,
        children: Vec<UiNode>,
    },
    Column {
        children: Vec<UiNode>,
    },
    Row {
        children: Vec<UiNode>,
    },
    Group {
        title: String,
        children: Vec<UiNode>,
    },
    Label {
        text: String,
        style: String,
    },
    Metric {
        label: String,
        value: String,
        unit: String,
    },
    Button {
        id: String,
        label: String,
        action: String,
    },
    Separator,
}

pub struct CandleInferenceContext {
    pub model: candle_transformers::models::quantized_qwen2::ModelWeights,
    pub tokenizer: tokenizers::Tokenizer,
    pub device: candle_core::Device,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelLoadingState {
    Unloaded,
    Downloading,
    Loading,
    Ready,
    Error,
}

#[derive(Clone)]
pub struct LlmEngine {
    pub context: Arc<Mutex<Option<CandleInferenceContext>>>,
    pub status_message: Arc<Mutex<String>>,
    pub loading_state: Arc<Mutex<ModelLoadingState>>,
    pub is_generating: Arc<AtomicBool>,
    pub abort_flag: Arc<AtomicBool>,
}

impl LlmEngine {
    pub fn new_plug_and_play() -> Self {
        let engine = Self {
            context: Arc::new(Mutex::new(None)),
            status_message: Arc::new(Mutex::new("Initialisation du moteur LLM...".to_string())),
            loading_state: Arc::new(Mutex::new(ModelLoadingState::Unloaded)),
            is_generating: Arc::new(AtomicBool::new(false)),
            abort_flag: Arc::new(AtomicBool::new(false)),
        };

        let ctx_slot = engine.context.clone();
        let status_slot = engine.status_message.clone();
        let state_slot = engine.loading_state.clone();

        // Détection et chargement asynchrone sans bloquer l'UI
        std::thread::spawn(move || {
            let possible_models = [
                "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
                "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
                "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
                "model.gguf",
            ];

            let found_model = possible_models.iter().find(|p| Path::new(p).exists());
            let tokenizer_file = "tokenizer.json";

            if let (Some(model_path), true) = (found_model, Path::new(tokenizer_file).exists()) {
                if let Ok(mut state) = state_slot.lock() {
                    *state = ModelLoadingState::Loading;
                }
                if let Ok(mut status) = status_slot.lock() {
                    *status = format!("Chargement de {model_path} en mémoire...");
                }
                match load_candle_model(*model_path, tokenizer_file) {
                    Ok(ctx) => {
                        let dev_name = device_name(&ctx.device);
                        if let Ok(mut guard) = ctx_slot.lock() {
                            *guard = Some(ctx);
                        }
                        if let Ok(mut state) = state_slot.lock() {
                            *state = ModelLoadingState::Ready;
                        }
                        if let Ok(mut status) = status_slot.lock() {
                            *status = format!("Modèle {model_path} opérationnel sur {dev_name}");
                        }
                        info!(model = %model_path, device = %dev_name, "Modèle LLM opérationnel");
                    }
                    Err(err) => {
                        if let Ok(mut state) = state_slot.lock() {
                            *state = ModelLoadingState::Error;
                        }
                        if let Ok(mut status) = status_slot.lock() {
                            *status = format!("Erreur lors du chargement de {model_path} : {err}");
                        }
                        error!(model = %model_path, %err, "Erreur lors du chargement du modèle LLM");
                    }
                }
            } else {
                let has_deepseek = load_secret_from_vault(VAULT_DEEPSEEK_KEY).is_some();
                if let Ok(mut state) = state_slot.lock() {
                    *state = if has_deepseek {
                        ModelLoadingState::Ready
                    } else {
                        ModelLoadingState::Unloaded
                    };
                }
                if let Ok(mut status) = status_slot.lock() {
                    *status = if has_deepseek {
                        "DeepSeek API prêt (repli GGUF CUDA possible)".to_string()
                    } else {
                        "Modèle non chargé (aucun fichier GGUF local ni clé DeepSeek)".to_string()
                    };
                }
            }
        });

        engine
    }

    pub fn trigger_download_and_load(&self) {
        let status_slot = self.status_message.clone();
        let ctx_slot = self.context.clone();
        let state_slot = self.loading_state.clone();

        if let Ok(mut state) = state_slot.lock() {
            if *state == ModelLoadingState::Downloading || *state == ModelLoadingState::Loading {
                return;
            }
            *state = ModelLoadingState::Downloading;
        }

        tokio::spawn(async move {
            let model_filename = "qwen2.5-coder-3b-instruct-q4_k_m.gguf";
            let tokenizer_filename = "tokenizer.json";

            let model_url = "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf";
            let tokenizer_url = "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/raw/main/tokenizer.json";

            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(600))
                .build()
                .unwrap_or_default();

            if !Path::new(tokenizer_filename).exists() {
                if let Ok(mut status) = status_slot.lock() {
                    *status = "Téléchargement de tokenizer.json en cours...".to_string();
                }
                if let Err(err) = download_file_with_progress(&client, tokenizer_url, tokenizer_filename, &status_slot, "tokenizer.json").await {
                    if let Ok(mut state) = state_slot.lock() {
                        *state = ModelLoadingState::Error;
                    }
                    if let Ok(mut status) = status_slot.lock() {
                        *status = format!("Erreur de téléchargement du tokenizer : {err}");
                    }
                    return;
                }
            }

            if !Path::new(model_filename).exists() {
                if let Err(err) = download_file_with_progress(&client, model_url, model_filename, &status_slot, "modèle GGUF").await {
                    if let Ok(mut state) = state_slot.lock() {
                        *state = ModelLoadingState::Error;
                    }
                    if let Ok(mut status) = status_slot.lock() {
                        *status = format!("Erreur de téléchargement du modèle : {err}");
                    }
                    return;
                }
            }

            if let Ok(mut state) = state_slot.lock() {
                *state = ModelLoadingState::Loading;
            }
            if let Ok(mut status) = status_slot.lock() {
                *status = format!("Chargement de {model_filename} en mémoire...");
            }

            match load_candle_model(model_filename, tokenizer_filename) {
                Ok(ctx) => {
                    let dev_name = device_name(&ctx.device);
                    if let Ok(mut guard) = ctx_slot.lock() {
                        *guard = Some(ctx);
                    }
                    if let Ok(mut state) = state_slot.lock() {
                        *state = ModelLoadingState::Ready;
                    }
                    if let Ok(mut status) = status_slot.lock() {
                        *status = format!("Modèle {model_filename} opérationnel sur {dev_name}");
                    }
                    info!(model = %model_filename, device = %dev_name, "Modèle LLM opérationnel");
                }
                Err(err) => {
                    if let Ok(mut state) = state_slot.lock() {
                        *state = ModelLoadingState::Error;
                    }
                    if let Ok(mut status) = status_slot.lock() {
                        *status = format!("Erreur de chargement Candle : {err}");
                    }
                    error!(model = %model_filename, %err, "Erreur de chargement Candle");
                }
            }
        });
    }

    pub fn process_intention(
        &self,
        user_prompt: &str,
        context_json: &str,
    ) -> Result<LlmOutput, Box<dyn std::error::Error + Send + Sync>> {
        self.process_intention_streaming(user_prompt, context_json, |_| {})
    }

    pub fn process_intention_streaming<F: FnMut(String) + Send + 'static>(
        &self,
        user_prompt: &str,
        context_json: &str,
        on_token: F,
    ) -> Result<LlmOutput, Box<dyn std::error::Error + Send + Sync>> {
        self.process_with_rule_streaming(RULE_DEFAULT_INTENT, user_prompt, context_json, on_token)
    }

    pub fn process_with_rule(
        &self,
        system_rule: &str,
        user_prompt: &str,
        context_json: &str,
    ) -> Result<LlmOutput, Box<dyn std::error::Error + Send + Sync>> {
        self.process_with_rule_streaming(system_rule, user_prompt, context_json, |_| {})
    }

    pub fn process_with_rule_streaming<F: FnMut(String) + Send + 'static>(
        &self,
        system_rule: &str,
        user_prompt: &str,
        context_json: &str,
        mut on_token: F,
    ) -> Result<LlmOutput, Box<dyn std::error::Error + Send + Sync>> {
        self.abort_flag.store(false, Ordering::SeqCst);
        self.is_generating.store(true, Ordering::SeqCst);

        struct GenerationScopeGuard(Arc<AtomicBool>);
        impl Drop for GenerationScopeGuard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let _guard = GenerationScopeGuard(self.is_generating.clone());

        // 1. Priorité à DeepSeek API si la clé est configurée dans le coffre-fort
        if let Some(api_key) = load_secret_from_vault(VAULT_DEEPSEEK_KEY) {
            if !api_key.trim().is_empty() {
                let mut deepseek_buffer = String::new();
                let ds_res = {
                    let status_slot = self.status_message.clone();
                    let abort_flag = self.abort_flag.clone();
                    match tokio::runtime::Handle::try_current() {
                        Ok(handle) => handle.block_on(generate_with_deepseek(
                            &api_key,
                            system_rule,
                            user_prompt,
                            context_json,
                            &status_slot,
                            &abort_flag,
                            |token| {
                                deepseek_buffer.push_str(token);
                                on_token(token.to_string());
                            },
                        )),
                        Err(_) => Err("Runtime asynchrone non disponible pour DeepSeek".into()),
                    }
                };
                match ds_res {
                    Ok(full_output) => return parse_generation_output(&full_output),
                    Err(err) => warn!(%err, "Échec de DeepSeek API, repli sur le modèle GGUF local avec CUDA"),
                }
            }
        }

        let raw_generation = {
            let mut guard = self.context.lock().map_err(|_| "Verrouillage du contexte LLM impossible")?;
            if let Some(ctx) = guard.as_mut() {
                generate_with_candle(ctx, system_rule, user_prompt, context_json, &self.status_message, &self.abort_flag, |piece| {
                    on_token(piece.to_string());
                })?
            } else {
                let status = self.status_message.lock().map(|s| s.clone()).unwrap_or_default();
                format!(
                    "Le modèle LLM n'est pas encore chargé ({status}).\nVotre intention « {user_prompt} » a été enregistrée. Vous pouvez cliquer sur « Télécharger le modèle » pour démarrer l'inférence neuronale locale."
                )
            }
        };

        parse_generation_output(&raw_generation)
    }

    pub fn abort(&self) {
        self.abort_flag.store(true, Ordering::SeqCst);
    }
}

async fn generate_with_deepseek<F: FnMut(&str)>(
    api_key: &str,
    system_rule: &str,
    user_prompt: &str,
    context_json: &str,
    status_slot: &Arc<Mutex<String>>,
    abort_flag: &Arc<AtomicBool>,
    mut on_token: F,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    if let Ok(mut status) = status_slot.lock() {
        *status = "Inférence DeepSeek (cloud)...".to_string();
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()?;

    let payload = serde_json::json!({
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": format!("{system_rule}\nContexte du système : {context_json}")
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": true,
        "temperature": 0.2
    });

    let response = client
        .post("https://api.deepseek.com/chat/completions")
        .bearer_auth(api_key.trim())
        .json(&payload)
        .send()
        .await?;

    if !response.status().is_success() {
        let status_code = response.status();
        let err_text = response.text().await.unwrap_or_default();
        return Err(format!("Erreur HTTP DeepSeek {status_code} : {err_text}").into());
    }

    let mut full_text = String::new();
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();

    while let Some(chunk_result) = stream.next().await {
        if abort_flag.load(Ordering::Relaxed) {
            return Err("Génération interrompue par l'utilisateur".into());
        }
        let chunk = chunk_result?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(newline_pos) = buffer.find('\n') {
            let line = buffer[..newline_pos].trim().to_string();
            buffer = buffer[newline_pos + 1..].to_string();

            if let Some(data) = line.strip_prefix("data:") {
                let trimmed_data = data.trim();
                if trimmed_data == "[DONE]" {
                    break;
                }
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed_data) {
                    if let Some(content) = val["choices"][0]["delta"]["content"].as_str() {
                        full_text.push_str(content);
                        on_token(content);
                    }
                }
            }
        }
    }

    if let Ok(mut status) = status_slot.lock() {
        *status = "Inférence DeepSeek terminée".to_string();
    }

    Ok(full_text)
}

fn parse_generation_output(raw: &str) -> Result<LlmOutput, Box<dyn std::error::Error + Send + Sync>> {
    let trimmed = raw.trim();
    if trimmed.starts_with("<window") || trimmed.contains("```xml") {
        let node = parse_xml_to_node(trimmed)?;
        Ok(LlmOutput::UiWindow(node))
    } else if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || trimmed.contains("```json")
    {
        let clean_json = trimmed
            .strip_prefix("```json")
            .unwrap_or(trimmed)
            .trim_end_matches("```")
            .trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(clean_json) {
            if let Some(commands) = val.get("commands").and_then(|c| c.as_array()) {
                Ok(LlmOutput::CommandBatch(commands.clone()))
            } else {
                Ok(LlmOutput::JsonAction(val))
            }
        } else {
            Ok(LlmOutput::TextResponse(raw.to_string()))
        }
    } else {
        Ok(LlmOutput::TextResponse(raw.to_string()))
    }
}

async fn download_file_with_progress(
    client: &reqwest::Client,
    url: &str,
    dest_path: &str,
    status_slot: &Arc<Mutex<String>>,
    label: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use tokio::io::AsyncWriteExt;

    let mut res = client.get(url).send().await?;
    if !res.status().is_success() {
        return Err(format!("Échec HTTP {} pour {}", res.status(), url).into());
    }

    let total_bytes = res.content_length().unwrap_or(0);
    let mut downloaded_bytes: u64 = 0;

    let temp_path = format!("{dest_path}.tmp");
    let mut file = tokio::fs::File::create(&temp_path).await?;
    let mut last_update = std::time::Instant::now();

    while let Some(chunk) = res.chunk().await? {
        file.write_all(&chunk).await?;
        downloaded_bytes += chunk.len() as u64;

        if last_update.elapsed().as_millis() > 300 {
            if let Ok(mut status) = status_slot.lock() {
                if total_bytes > 0 {
                    let percent = (downloaded_bytes as f64 / total_bytes as f64) * 100.0;
                    let dl_mb = downloaded_bytes as f64 / (1024.0 * 1024.0);
                    let tot_mb = total_bytes as f64 / (1024.0 * 1024.0);
                    *status = format!("Téléchargement de {label} : {percent:.1}% ({dl_mb:.1}/{tot_mb:.1} Mo)");
                } else {
                    let dl_mb = downloaded_bytes as f64 / (1024.0 * 1024.0);
                    *status = format!("Téléchargement de {label} : {dl_mb:.1} Mo");
                }
            }
            last_update = std::time::Instant::now();
        }
    }

    file.flush().await?;
    drop(file);
    tokio::fs::rename(&temp_path, dest_path).await?;

    if let Ok(mut status) = status_slot.lock() {
        *status = format!("Téléchargement de {label} terminé");
    }

    Ok(())
}

fn generate_with_candle<F: FnMut(&str)>(
    ctx: &mut CandleInferenceContext,
    system_rule: &str,
    user_prompt: &str,
    context_json: &str,
    status_slot: &Arc<Mutex<String>>,
    abort_flag: &Arc<AtomicBool>,
    mut on_token: F,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let prompt = format!(
        "<|im_start|>system\n{}\nContexte du système : {}\n<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        system_rule, context_json, user_prompt
    );

    let tokens = ctx
        .tokenizer
        .encode(prompt, true)
        .map_err(|e| format!("Erreur de tokenisation : {e}"))?;
    let prompt_tokens = tokens.get_ids();

    let mut all_tokens = prompt_tokens.to_vec();
    let mut generated_tokens = Vec::new();
    let mut logits_processor =
        candle_transformers::generation::LogitsProcessor::new(299792458, Some(0.7), Some(0.9));

    let stop_tokens: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|tok| ctx.tokenizer.token_to_id(tok))
        .collect();
    let stop_tokens = if stop_tokens.is_empty() {
        vec![151645, 151643]
    } else {
        stop_tokens
    };

    let max_tokens = 15000;
    for index in 0..max_tokens {
        if abort_flag.load(Ordering::Relaxed) {
            if let Ok(mut status) = status_slot.lock() {
                *status = "Génération interrompue".to_string();
            }
            return Err("Interruption demandée par l'utilisateur".into());
        }

        let context_index = if index == 0 { 0 } else { all_tokens.len() - 1 };
        let input_tokens = if index == 0 {
            all_tokens.as_slice()
        } else {
            &all_tokens[context_index..]
        };

        let input = candle_core::Tensor::new(input_tokens, &ctx.device)?.unsqueeze(0)?;
        let logits = ctx.model.forward(&input, context_index)?;
        let logits = logits.squeeze(0)?;
        let logits = if logits.dims().len() > 1 {
            logits.get(logits.dim(0)? - 1)?
        } else {
            logits
        };

        let logits = if generated_tokens.is_empty() {
            logits
        } else {
            let start = generated_tokens.len().saturating_sub(32);
            candle_transformers::utils::apply_repeat_penalty(&logits, 1.15, &generated_tokens[start..])?
        };

        let next_token = logits_processor.sample(&logits)?;

        all_tokens.push(next_token);
        if stop_tokens.contains(&next_token) {
            break;
        }
        generated_tokens.push(next_token);

        if let Ok(piece) = ctx.tokenizer.decode(&[next_token], false) {
            on_token(&piece);
        }

        if (index + 1) % 4 == 0 {
            if let Ok(mut status) = status_slot.lock() {
                *status = format!("Génération en cours... ({} tokens)", index + 1);
            }
        }
    }

    if let Ok(mut status) = status_slot.lock() {
        *status = "Modèle opérationnel".to_string();
    }

    let decoded = ctx
        .tokenizer
        .decode(&generated_tokens, true)
        .map_err(|e| format!("Erreur de décodage : {e}"))?;

    Ok(decoded.trim().to_string())
}

fn load_candle_model<P1: AsRef<Path>, P2: AsRef<Path>>(
    model_path: P1,
    tokenizer_path: P2,
) -> Result<CandleInferenceContext, Box<dyn std::error::Error + Send + Sync>> {
    let model_path = model_path.as_ref();
    let mut file = std::fs::File::open(model_path)?;
    let device = select_default_device();
    info!(device = device_name(&device), model = %model_path.display(), "Chargement du modèle GGUF");
    let gguf = candle_core::quantized::gguf_file::Content::read(&mut file)?;
    let (model, device) = match candle_transformers::models::quantized_qwen2::ModelWeights::from_gguf(gguf, &mut file, &device) {
        Ok(m) => {
            info!(device = device_name(&device), "Poids du modèle alloués avec succès");
            (m, device)
        }
        Err(err) if !matches!(device, candle_core::Device::Cpu) => {
            warn!(%err, device = device_name(&device), "Échec de l'allocation GPU, repli automatique sur CPU");
            let mut file = std::fs::File::open(model_path)?;
            let cpu = candle_core::Device::Cpu;
            let gguf = candle_core::quantized::gguf_file::Content::read(&mut file)?;
            let m = candle_transformers::models::quantized_qwen2::ModelWeights::from_gguf(gguf, &mut file, &cpu)?;
            info!("Poids du modèle alloués sur CPU après repli");
            (m, cpu)
        }
        Err(err) => return Err(Box::new(err)),
    };
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path).map_err(|e| e.to_string())?;

    Ok(CandleInferenceContext {
        model,
        tokenizer,
        device,
    })
}

fn select_default_device() -> candle_core::Device {
    match candle_core::Device::new_cuda(0) {
        Ok(cuda_dev) => {
            info!("Périphérique GPU CUDA détecté et sélectionné");
            return cuda_dev;
        }
        Err(err) => {
            warn!(%err, "CUDA non disponible, repli sur Metal ou CPU");
        }
    }
    match candle_core::Device::new_metal(0) {
        Ok(metal_dev) if metal_dev.is_metal() => {
            info!("Périphérique GPU Metal détecté et sélectionné");
            return metal_dev;
        }
        _ => {}
    }
    info!("Périphérique d'inférence retenu : CPU");
    candle_core::Device::Cpu
}

fn device_name(device: &candle_core::Device) -> &'static str {
    if device.is_cuda() {
        "GPU (CUDA)"
    } else if device.is_metal() {
        "GPU (Metal)"
    } else {
        "CPU"
    }
}

pub fn parse_xml_to_node(xml_content: &str) -> Result<UiNode, Box<dyn std::error::Error + Send + Sync>> {
    let clean_xml = xml_content
        .trim()
        .strip_prefix("```xml")
        .unwrap_or(xml_content)
        .trim_end_matches("```")
        .trim();

    let doc = roxmltree::Document::parse(clean_xml)?;
    Ok(convert_element(doc.root_element()))
}

fn convert_element(node: roxmltree::Node) -> UiNode {
    let tag = node.tag_name().name();
    let children: Vec<UiNode> = node
        .children()
        .filter(|c| c.is_element())
        .map(convert_element)
        .collect();

    match tag {
        "window" => UiNode::Window {
            title: node.attribute("title").unwrap_or("Fenêtre générée").to_string(),
            children,
        },
        "column" => UiNode::Column { children },
        "row" => UiNode::Row { children },
        "group" => UiNode::Group {
            title: node.attribute("title").unwrap_or_default().to_string(),
            children,
        },
        "label" => UiNode::Label {
            text: node.attribute("text").unwrap_or_default().to_string(),
            style: node.attribute("style").unwrap_or("body").to_string(),
        },
        "metric" => UiNode::Metric {
            label: node.attribute("label").unwrap_or_default().to_string(),
            value: node.attribute("value").unwrap_or_default().to_string(),
            unit: node.attribute("unit").unwrap_or_default().to_string(),
        },
        "button" => UiNode::Button {
            id: node.attribute("id").unwrap_or_default().to_string(),
            label: node.attribute("label").unwrap_or("Action").to_string(),
            action: node.attribute("action").unwrap_or_default().to_string(),
        },
        _ => UiNode::Separator,
    }
}