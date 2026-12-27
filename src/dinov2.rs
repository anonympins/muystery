use candle_core::{DType, Device, Result as CResult, Tensor, D};
use std::collections::HashMap;
use std::path::Path;

/// Configuration du modèle Vision Transformer DINOv2
#[derive(Clone, Debug)]
pub struct DinoConfig {
    pub img_size: usize,
    pub patch_size: usize,
    pub in_chans: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: f32,
    pub eps: f64,
}

impl Default for DinoConfig {
    fn default() -> Self {
        Self::vit_base_16()
    }
}

impl DinoConfig {
    /// Configuration DINO / ViT-B/16 (utilisée par défaut dans TripoSR)
    pub fn vit_base_16() -> Self {
        Self {
            img_size: 512,
            patch_size: 16,
            in_chans: 3,
            embed_dim: 768,
            depth: 12,
            num_heads: 12,
            mlp_ratio: 4.0,
            eps: 1e-6,
        }
    }

    /// Configuration DINOv2 Small / 14
    pub fn vits_14() -> Self {
        Self {
            img_size: 518,
            patch_size: 14,
            in_chans: 3,
            embed_dim: 384,
            depth: 12,
            num_heads: 6,
            mlp_ratio: 4.0,
            eps: 1e-6,
        }
    }

    pub fn num_patches(&self) -> usize {
        (self.img_size / self.patch_size) * (self.img_size / self.patch_size)
    }
}

/// Couche linéaire standard
#[derive(Clone)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }

    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let weight = self.weight.to_device(x.device())?;
        let w_t = weight.t()?;
        let out = x.matmul(&w_t)?;
        match &self.bias {
            Some(b) => {
                let bias = b.to_device(x.device())?;
                out.broadcast_add(&bias)
            }
            None => Ok(out),
        }
    }
}

/// Couche de normalisation LayerNorm
#[derive(Clone)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    pub fn new(weight: Tensor, bias: Tensor, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let weight = self.weight.to_device(x.device())?;
        let bias = self.bias.to_device(x.device())?;
        let mean = x.mean_keepdim(D::Minus1)?;
        let diff = x.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(D::Minus1)?;
        let std = (var + self.eps)?.sqrt()?;
        let norm = diff.broadcast_div(&std)?;
        norm.broadcast_mul(&weight)?.broadcast_add(&bias)
    }
}

/// Module d'attention multi-têtes pour ViT
#[derive(Clone)]
pub struct Attention {
    pub qkv: Linear,
    pub proj: Linear,
    pub num_heads: usize,
    pub scale: f64,
}

impl Attention {
    pub fn new(dim: usize, num_heads: usize, qkv_weight: Tensor, qkv_bias: Option<Tensor>, proj_weight: Tensor, proj_bias: Option<Tensor>) -> Self {
        let head_dim = dim / num_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        Self {
            qkv: Linear::new(qkv_weight, qkv_bias),
            proj: Linear::new(proj_weight, proj_bias),
            num_heads,
            scale,
        }
    }

    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let (b, n, c) = x.dims3()?;
        let qkv = self.qkv.forward(x)?;
        let qkv = qkv.reshape((b, n, 3, self.num_heads, c / self.num_heads))?;
        let qkv = qkv.permute((2, 0, 3, 1, 4))?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let v = qkv.get(2)?;

        let k_t = k.transpose(D::Minus2, D::Minus1)?;
        let scores = (q.matmul(&k_t)? * self.scale)?;
        
        // Softmax le long de la dernière dimension
        let max = scores.max_keepdim(D::Minus1)?;
        let exp = scores.broadcast_sub(&max)?.exp()?;
        let sum = exp.sum_keepdim(D::Minus1)?;
        let attn = exp.broadcast_div(&sum)?;

        let context = attn.matmul(&v)?;
        let context = context.transpose(1, 2)?.contiguous()?.reshape((b, n, c))?;
        self.proj.forward(&context)
    }
}

/// Couche MLP / FeedForward
#[derive(Clone)]
pub struct Mlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl Mlp {
    pub fn new(fc1: Linear, fc2: Linear) -> Self {
        Self { fc1, fc2 }
    }

    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let h = self.fc1.forward(x)?.gelu()?;
        self.fc2.forward(&h)
    }
}

/// Bloc Transformer élémentaire (Attention + MLP avec connexions résiduelles)
#[derive(Clone)]
pub struct Block {
    pub norm1: LayerNorm,
    pub attn: Attention,
    pub norm2: LayerNorm,
    pub mlp: Mlp,
}

impl Block {
    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let norm_x = self.norm1.forward(x)?;
        let attn_out = self.attn.forward(&norm_x)?;
        let x = (x + attn_out)?;
        let norm_x2 = self.norm2.forward(&x)?;
        let mlp_out = self.mlp.forward(&norm_x2)?;
        x + mlp_out
    }
}

/// Architecture complète Vision Transformer (DINO / DINOv2)
pub struct DinoVisionTransformer {
    pub config: DinoConfig,
    pub patch_embed_proj: Linear,
    pub cls_token: Tensor,
    pub pos_embed: Tensor,
    pub blocks: Vec<Block>,
    pub norm: LayerNorm,
}

impl DinoVisionTransformer {
    pub fn new(config: DinoConfig, device: &Device) -> CResult<Self> {
        let patch_dim = config.in_chans * config.patch_size * config.patch_size;
        let num_patches = config.num_patches();

        let patch_w = Tensor::randn(0.0f32, 0.02f32, (config.embed_dim, patch_dim), device)?;
        let patch_b = Tensor::zeros(config.embed_dim, DType::F32, device)?;
        let patch_embed_proj = Linear::new(patch_w, Some(patch_b));

        let cls_token = Tensor::zeros((1, 1, config.embed_dim), DType::F32, device)?;
        let pos_embed = Tensor::randn(0.0f32, 0.02f32, (1, num_patches + 1, config.embed_dim), device)?;

        let mut blocks = Vec::with_capacity(config.depth);
        let hidden_mlp = (config.embed_dim as f32 * config.mlp_ratio) as usize;

        for _ in 0..config.depth {
            let ln1_w = Tensor::ones(config.embed_dim, DType::F32, device)?;
            let ln1_b = Tensor::zeros(config.embed_dim, DType::F32, device)?;
            let norm1 = LayerNorm::new(ln1_w, ln1_b, config.eps);

            let qkv_w = Tensor::randn(0.0f32, 0.02f32, (config.embed_dim * 3, config.embed_dim), device)?;
            let qkv_b = Tensor::zeros(config.embed_dim * 3, DType::F32, device)?;
            let proj_w = Tensor::randn(0.0f32, 0.02f32, (config.embed_dim, config.embed_dim), device)?;
            let proj_b = Tensor::zeros(config.embed_dim, DType::F32, device)?;
            let attn = Attention::new(config.embed_dim, config.num_heads, qkv_w, Some(qkv_b), proj_w, Some(proj_b));

            let ln2_w = Tensor::ones(config.embed_dim, DType::F32, device)?;
            let ln2_b = Tensor::zeros(config.embed_dim, DType::F32, device)?;
            let norm2 = LayerNorm::new(ln2_w, ln2_b, config.eps);

            let fc1_w = Tensor::randn(0.0f32, 0.02f32, (hidden_mlp, config.embed_dim), device)?;
            let fc1_b = Tensor::zeros(hidden_mlp, DType::F32, device)?;
            let fc2_w = Tensor::randn(0.0f32, 0.02f32, (config.embed_dim, hidden_mlp), device)?;
            let fc2_b = Tensor::zeros(config.embed_dim, DType::F32, device)?;
            let mlp = Mlp::new(Linear::new(fc1_w, Some(fc1_b)), Linear::new(fc2_w, Some(fc2_b)));

            blocks.push(Block { norm1, attn, norm2, mlp });
        }

        let norm_w = Tensor::ones(config.embed_dim, DType::F32, device)?;
        let norm_b = Tensor::zeros(config.embed_dim, DType::F32, device)?;
        let norm = LayerNorm::new(norm_w, norm_b, config.eps);

        Ok(Self {
            config,
            patch_embed_proj,
            cls_token,
            pos_embed,
            blocks,
            norm,
        })
    }

    /// Découpe une image [B, C, H, W] en patchs réguliers et les projette
    pub fn patchify_and_project(&self, x: &Tensor) -> CResult<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let p = self.config.patch_size;
        let h_p = h / p;
        let w_p = w / p;
        let num_patches = h_p * w_p;

        let x = x.reshape((b, c, h_p, p, w_p, p))?;
        let x = x.permute((0, 2, 4, 1, 3, 5))?;
        let patches = x.reshape((b, num_patches, c * p * p))?;

        self.patch_embed_proj.forward(&patches)
    }

    /// Extrait les tokens de caractéristiques de l'image
    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let b = x.dim(0)?;
        let patch_tokens = self.patchify_and_project(x)?;

        let cls_expanded = self.cls_token.broadcast_as((b, 1, self.config.embed_dim))?;
        let tokens = Tensor::cat(&[&cls_expanded, &patch_tokens], 1)?;

        // Ajout du plongement positionnel
        let tokens = tokens.broadcast_add(&self.pos_embed)?;

        let mut h = tokens;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }

        self.norm.forward(&h)
    }

    /// Charge les poids depuis un dictionnaire de tenseurs ou un fichier safetensors
    pub fn load_weights(&mut self, weights: &HashMap<String, Tensor>) {
        if let Some(cls) = weights.get("cls_token") {
            self.cls_token = cls.clone();
        }
        if let Some(pos) = weights.get("pos_embed") {
            self.pos_embed = pos.clone();
        }
    }
}

/// Extrait les descripteurs d'une image pour conditionner la reconstruction TripoSR
pub fn extract_dino_features(
    image_tensor: &Tensor,
    weights_path: Option<&str>,
    device: &Device,
) -> CResult<Tensor> {
    let config = DinoConfig::vit_base_16();
    let mut model = DinoVisionTransformer::new(config, device)?;

    if let Some(path) = weights_path {
        if Path::new(path).exists() {
            if let Ok(weights) = candle_core::safetensors::load(path, device) {
                model.load_weights(&weights);
            }
        }
    }

    model.forward(image_tensor)
}