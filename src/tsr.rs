use candle_core::{DType, Device, Result as CResult, Tensor};
use image::{imageops::FilterType, DynamicImage, GenericImageView, Rgba, RgbaImage};
use fast_surface_nets::ndshape::Shape;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use tracing::{debug, info, warn};

/// Configuration globale du modèle TSR
#[derive(Clone, Debug)]
pub struct TSRConfig {
    pub cond_image_size: u32,
    pub radius: f32,
    pub num_channels: usize,
    pub plane_size: usize,
    pub density_bias: f32,
    pub marching_cubes_resolution: usize,
    pub default_threshold: f32,
    pub render_views: usize,
    pub render_size: u32,
}

impl Default for TSRConfig {
    fn default() -> Self {
        Self {
            cond_image_size: 512,
            radius: 0.87,
            num_channels: 40,
            plane_size: 64,
            density_bias: -1.0,
            marching_cubes_resolution: 96,
            default_threshold: 25.0,
            render_views: 8,
            render_size: 512,
        }
    }
}

/// Prétraitement d'image pour TSR (normalisation ImageNet)
pub struct ImagePreprocessor {
    pub image_size: u32,
}

impl ImagePreprocessor {
    pub fn new(image_size: u32) -> Self {
        Self { image_size }
    }

    /// Détecte si la couleur d'un pixel correspond à l'une des couleurs de fond identifiées
    fn is_background_color(pixel: [u8; 4], bg_palette: &[[u8; 3]], tolerance: f32) -> bool {
        let p_rgb = [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32];
        for bg in bg_palette {
            let diff = ((p_rgb[0] - bg[0] as f32).powi(2)
                + (p_rgb[1] - bg[1] as f32).powi(2)
                + (p_rgb[2] - bg[2] as f32).powi(2))
            .sqrt();
            if diff < tolerance {
                return true;
            }
        }
        false
    }

    pub fn preprocess_to_vec(&self, img: &DynamicImage) -> Vec<f32> {
        info!(width = img.width(), height = img.height(), "Démarrage du prétraitement et détourage d'image");
        let (width, height) = img.dimensions();
        let mut rgba = img.to_rgba8();

        // Vérification de la présence d'une transparence préexistante
        let mut existing_alpha_count = 0;
        let total_px = (width * height) as usize;
        for p in rgba.pixels() {
            if p[3] < 240 {
                existing_alpha_count += 1;
            }
        }
        let has_transparent_channel = total_px > 0 && (existing_alpha_count as f32 / total_px as f32) > 0.02;
        if has_transparent_channel {
            info!(
                existing_alpha_count,
                total_px,
                ratio = %format!("{:.2}%", (existing_alpha_count as f32 / total_px as f32) * 100.0),
                "Canal alpha existant exploité pour isoler le premier plan"
            );
        } else {
            info!("Absence de canal alpha : activation du détourage adaptatif pour fond scindé / uni");
        }

        // Si aucun canal alpha fiable n'est présent, délimitation heuristique du fond (gestion fond scindé/couleurs unies)
        let mut bg_palette: Vec<[u8; 3]> = Vec::new();
        if !has_transparent_channel && width > 4 && height > 4 {
            // Échantillonnage des 4 coins et des bords médians pour capturer les fonds scindés
            let sample_coords = [
                (0, 0),
                (width - 1, 0),
                (0, height - 1),
                (width - 1, height - 1),
                (width / 2, 0),
                (width / 2, height - 1),
                (0, height / 2),
                (width - 1, height / 2),
            ];
            for (sx, sy) in sample_coords {
                let px = rgba.get_pixel(sx, sy);
                let col = [px[0], px[1], px[2]];
                if !bg_palette.iter().any(|b| {
                    let d = ((col[0] as f32 - b[0] as f32).powi(2)
                        + (col[1] as f32 - b[1] as f32).powi(2)
                        + (col[2] as f32 - b[2] as f32).powi(2))
                    .sqrt();
                    d < 18.0
                }) {
                    bg_palette.push(col);
                }
            }
            info!(
                nb_couleurs = bg_palette.len(),
                palette = ?bg_palette,
                "Palette d'arrière-plan échantillonnée sur les bordures (fond scindé/bicolore)"
            );
        }

        let mut min_x = width;
        let mut max_x = 0;
        let mut min_y = height;
        let mut max_y = 0;
        let mut foreground_detected = false;
        let mut masked_pixel_count = 0usize;

        for (x, y, pixel) in rgba.enumerate_pixels_mut() {
            let is_fg = if has_transparent_channel {
                pixel[3] > 20
            } else if !bg_palette.is_empty() {
                !Self::is_background_color(pixel.0, &bg_palette, 26.0)
            } else {
                true
            };

            if is_fg {
                foreground_detected = true;
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
            } else if !has_transparent_channel {
                pixel[3] = 0; // Masque le fond détecté
                masked_pixel_count += 1;
            }
        }

        if !has_transparent_channel {
            let ratio_masked = if total_px > 0 { (masked_pixel_count as f32 / total_px as f32) * 100.0 } else { 0.0 };
            info!(
                pixels_masques = masked_pixel_count,
                ratio = %format!("{ratio_masked:.1}%"),
                bbox = ?(min_x, min_y, max_x, max_y),
                "Détourage heuristique terminé : arrière-plan neutralisé (alpha = 0)"
            );
        }

        let cropped = if foreground_detected && max_x > min_x && max_y > min_y {
            let crop_w = (max_x - min_x + 1).max(1);
            let crop_h = (max_y - min_y + 1).max(1);
            info!(bbox = ?(min_x, min_y, crop_w, crop_h), "Recadrage et centrage proportionnel du sujet (ratio 0.85)");
            let fg = image::imageops::crop(&mut rgba, min_x, min_y, crop_w, crop_h).to_image();

            // Reproduction fidèle de resize_foreground(ratio=0.85) de TripoSR :
            // 1. Mise au carré pour préserver le ratio d'aspect sans étirement
            let fg_max = crop_w.max(crop_h);
            // 2. Marge de 15% pour respecter la distribution d'entraînement DINOv2 / DiT
            let canvas_size = ((fg_max as f32 / 0.85).round() as u32).max(fg_max);
            let mut canvas = RgbaImage::from_pixel(canvas_size, canvas_size, Rgba([0, 0, 0, 0]));

            let offset_x = (canvas_size - crop_w) / 2;
            let offset_y = (canvas_size - crop_h) / 2;
            for cy in 0..crop_h {
                for cx in 0..crop_w {
                    let pixel = fg.get_pixel(cx, cy);
                    canvas.put_pixel(offset_x + cx, offset_y + cy, *pixel);
                }
            }
            canvas
        } else {
            debug!("Aucun recadrage appliqué, conservation de l'image complète");
            rgba
        };

        let resized = image::imageops::resize(
            &cropped,
            self.image_size,
            self.image_size,
            FilterType::Triangle,
        );

        let mut tensor_data = vec![0.0f32; (3 * self.image_size * self.image_size) as usize];
        let channel_stride = (self.image_size * self.image_size) as usize;

        for y in 0..self.image_size {
            for x in 0..self.image_size {
                let p = resized.get_pixel(x, y);
                let idx = (y * self.image_size + x) as usize;

                // Si le pixel est masqué/transparent, on le remplace par le fond gris neutre TripoSR (0.5)
                // pour empêcher la projection d'une dalle géométrique en arrière-plan
                let alpha = p[3] as f32 / 255.0;
                let raw_r = (p[0] as f32 / 255.0) * alpha + 0.5 * (1.0 - alpha);
                let raw_g = (p[1] as f32 / 255.0) * alpha + 0.5 * (1.0 - alpha);
                let raw_b = (p[2] as f32 / 255.0) * alpha + 0.5 * (1.0 - alpha);

                // DINOv2 applique sa propre normalisation ImageNet dans le graphe ONNX.
                // L'entrée du tenseur doit rester dans l'intervalle [0.0, 1.0].
                tensor_data[idx] = raw_r;
                tensor_data[channel_stride + idx] = raw_g;
                tensor_data[2 * channel_stride + idx] = raw_b;
            }
        }

        tensor_data
    }

    pub fn preprocess(&self, img: &DynamicImage, device: &Device) -> CResult<Tensor> {
        let tensor_data = self.preprocess_to_vec(img);
        debug!(target_size = self.image_size, device = ?device, "Génération du tenseur de conditionnement d'image");
        Tensor::from_vec(
            tensor_data,
            (1, 3, self.image_size as usize, self.image_size as usize),
            device,
        )
    }
}

/// Couche linéaire avec poids et biais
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
        if let Some(b) = &self.bias {
            let bias = b.to_device(x.device())?;
            out.broadcast_add(&bias)
        } else {
            Ok(out)
        }
    }
}

/// Décodeur MLP pour le rendu NeRF du triplan
pub struct NeRFMLP {
    layers: Vec<Linear>,
}

impl NeRFMLP {
    pub fn from_tensors(weights: &HashMap<String, Tensor>, prefix: &str, device: &Device) -> CResult<Self> {
        let mut layers = Vec::new();
        for idx in 0..32 {
            let candidates = [
                (format!("{prefix}.net.{idx}.weight"), format!("{prefix}.net.{idx}.bias")),
                (format!("{prefix}.layers.{idx}.weight"), format!("{prefix}.layers.{idx}.bias")),
                (format!("{prefix}.mlp.{idx}.weight"), format!("{prefix}.mlp.{idx}.bias")),
                (format!("{prefix}.network.{idx}.weight"), format!("{prefix}.network.{idx}.bias")),
                (format!("{prefix}.{idx}.weight"), format!("{prefix}.{idx}.bias")),
                (format!("net.{idx}.weight"), format!("net.{idx}.bias")),
                (format!("layers.{idx}.weight"), format!("layers.{idx}.bias")),
                (format!("mlp.{idx}.weight"), format!("mlp.{idx}.bias")),
                (format!("network.{idx}.weight"), format!("network.{idx}.bias")),
                (format!("{idx}.weight"), format!("{idx}.bias")),
                (format!("renderer.{prefix}.net.{idx}.weight"), format!("renderer.{prefix}.net.{idx}.bias")),
                (format!("renderer.{prefix}.layers.{idx}.weight"), format!("renderer.{prefix}.layers.{idx}.bias")),
                (format!("renderer.{prefix}.{idx}.weight"), format!("renderer.{prefix}.{idx}.bias")),
            ];

            for (w_key, b_key) in &candidates {
                if let Some(w) = weights.get(w_key) {
                    let w_dev = w.to_device(device)?;
                    let b = match weights.get(b_key) {
                        Some(b_tens) => Some(b_tens.to_device(device)?),
                        None => None,
                    };
                    layers.push(Linear::new(w_dev, b));
                    break;
                }
            }
        }

        // Repli heuristique : détection de toutes les couches linéaires 2D présentes
        if layers.is_empty() && !weights.is_empty() {
            let mut weight_keys: Vec<String> = weights
                .keys()
                .filter(|k| {
                    (k.ends_with(".weight") || k.ends_with("_weight"))
                        && !k.contains("backbone")
                        && !k.contains("tokenizer")
                })
                .cloned()
                .collect();
            weight_keys.sort();

            for w_key in &weight_keys {
                if let Some(w) = weights.get(w_key) {
                    if w.dims().len() == 2 {
                        let b_key = if w_key.ends_with(".weight") {
                            w_key.replace(".weight", ".bias")
                        } else {
                            w_key.replace("_weight", "_bias")
                        };
                        let b = weights.get(&b_key).and_then(|b_tens| b_tens.to_device(device).ok());
                        if let Ok(w_dev) = w.to_device(device) {
                            debug!(weight = %w_key, has_bias = b.is_some(), dims = ?w.dims(), "Couche linéaire NeRF détectée par scan heuristique");
                            layers.push(Linear::new(w_dev, b));
                        }
                    }
                }
            }
        }

        if layers.is_empty() {
            let available_keys: Vec<&String> = weights.keys().collect();
            tracing::error!(
                ?available_keys,
                "Aucun poids de décodeur NeRF trouvé dans les fichiers safetensors chargés ! \
                 Instanciation d'un MLP aléatoire : le maillage extrait sera du bruit aléatoire. \
                 Veuillez exécuter 'python export_triplane_onnx.py' pour générer 'models/triposr_decoder.safetensors'."
            );
            // Initialisation de secours si les poids MLP sont nommés différemment
            let in_dim = 120;
            let hidden = 64;
            let w0 = Tensor::randn(0.0f32, 0.02f32, (hidden, in_dim), device)?;
            let b0 = Tensor::zeros(hidden, DType::F32, device)?;
            let w1 = Tensor::randn(0.0f32, 0.02f32, (4, hidden), device)?;
            let b1 = Tensor::zeros(4, DType::F32, device)?;
            layers.push(Linear::new(w0, Some(b0)));
            layers.push(Linear::new(w1, Some(b1)));
        } else {
            info!(count = layers.len(), "Couches NeRF MLP du décodeur chargées avec succès");
        }

        Ok(Self { layers })
    }

    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let mut h = x.clone();
        let count = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h)?;
            if i + 1 < count {
                h = candle_nn::ops::silu(&h)?;
            }
        }
        Ok(h)
    }
}

fn trunc_exp(x: f32) -> f32 {
    x.clamp(-10.0, 10.0).exp()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Échantillonneur triplan continu par interpolation bilinéaire
pub struct TriplaneSampler {
    pub radius: f32,
    pub density_bias: f32,
}

impl TriplaneSampler {
    pub fn new(radius: f32, density_bias: f32) -> Self {
        Self {
            radius,
            density_bias,
        }
    }

    /// Échantillonne les caractéristiques d'un tenseur triplan [3, C, H, W]
    pub fn sample_triplane(
        &self,
        triplane_data: &[f32],
        c: usize,
        h: usize,
        w: usize,
        point: [f32; 3],
    ) -> Vec<f32> {
        let inv_rad = 1.0 / self.radius;
        let cx = (point[0] * inv_rad).clamp(-1.0, 1.0);
        let cy = (point[1] * inv_rad).clamp(-1.0, 1.0);
        let cz = (point[2] * inv_rad).clamp(-1.0, 1.0);

        let mut features = Vec::with_capacity(3 * c);
        let planes_coords = [(cx, cy), (cx, cz), (cy, cz)];
        let plane_stride = c * h * w;

        for (p_idx, &(u, v)) in planes_coords.iter().enumerate() {
            // Reproduction exacte de F.grid_sample(..., align_corners=False, padding_mode="zeros")
            let px = ((u + 1.0) * 0.5) * (w as f32) - 0.5;
            let py = ((v + 1.0) * 0.5) * (h as f32) - 0.5;

            let x0_f = px.floor();
            let y0_f = py.floor();
            let x0 = x0_f as isize;
            let y0 = y0_f as isize;
            let x1 = x0 + 1;
            let y1 = y0 + 1;

            let fx = px - x0_f;
            let fy = py - y0_f;
            let offset = p_idx * plane_stride;

            let w_isize = w as isize;
            let h_isize = h as isize;

            let in_00 = x0 >= 0 && x0 < w_isize && y0 >= 0 && y0 < h_isize;
            let in_01 = x1 >= 0 && x1 < w_isize && y0 >= 0 && y0 < h_isize;
            let in_10 = x0 >= 0 && x0 < w_isize && y1 >= 0 && y1 < h_isize;
            let in_11 = x1 >= 0 && x1 < w_isize && y1 >= 0 && y1 < h_isize;

            for ch in 0..c {
                let ch_offset = offset + ch * (h * w);
                let val00 = if in_00 { triplane_data[ch_offset + (y0 as usize) * w + (x0 as usize)] } else { 0.0 };
                let val01 = if in_01 { triplane_data[ch_offset + (y0 as usize) * w + (x1 as usize)] } else { 0.0 };
                let val10 = if in_10 { triplane_data[ch_offset + (y1 as usize) * w + (x0 as usize)] } else { 0.0 };
                let val11 = if in_11 { triplane_data[ch_offset + (y1 as usize) * w + (x1 as usize)] } else { 0.0 };

                let top = val00 * (1.0 - fx) + val01 * fx;
                let bottom = val10 * (1.0 - fx) + val11 * fx;
                let val = top * (1.0 - fy) + bottom * fy;
                features.push(val);
            }
        }

        features
    }
}

/// Rendu volumique NeRF pour la synthèse de vues nouvelles (Novel view synthesis)
pub struct VolumeRenderer {
    pub num_samples: usize,
    pub radius: f32,
}

impl VolumeRenderer {
    pub fn new(num_samples: usize, radius: f32) -> Self {
        Self { num_samples, radius }
    }

    /// Calcule les rayons de caméra pour une pose orbitale donnée (azimut, élévation, distance)
    pub fn generate_rays(
        width: u32,
        height: u32,
        azimuth_rad: f32,
        elevation_rad: f32,
        distance: f32,
        fov_rad: f32,
    ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let cam_x = distance * elevation_rad.cos() * azimuth_rad.sin();
        let cam_y = distance * elevation_rad.sin();
        let cam_z = distance * elevation_rad.cos() * azimuth_rad.cos();
        let cam_pos = [cam_x, cam_y, cam_z];

        // Vecteurs de repère caméra (look-at [0, 0, 0])
        let forward = [-cam_x / distance, -cam_y / distance, -cam_z / distance];
        let world_up = [0.0f32, 1.0, 0.0];
        
        // right = cross(forward, world_up)
        let right_raw = [
            forward[1] * world_up[2] - forward[2] * world_up[1],
            forward[2] * world_up[0] - forward[0] * world_up[2],
            forward[0] * world_up[1] - forward[1] * world_up[0],
        ];
        let right_len = (right_raw[0].powi(2) + right_raw[1].powi(2) + right_raw[2].powi(2)).sqrt().max(1e-6);
        let right = [right_raw[0] / right_len, right_raw[1] / right_len, right_raw[2] / right_len];

        // up = cross(right, forward)
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];

        let aspect = width as f32 / height as f32;
        let tan_half_fov = (fov_rad * 0.5).tan();

        let total_pixels = (width * height) as usize;
        let mut origins = Vec::with_capacity(total_pixels);
        let mut directions = Vec::with_capacity(total_pixels);

        for y in 0..height {
            let ndc_y = 1.0 - 2.0 * (y as f32 + 0.5) / height as f32;
            for x in 0..width {
                let ndc_x = (2.0 * (x as f32 + 0.5) / width as f32 - 1.0) * aspect;
                let dir_x = forward[0] + (ndc_x * tan_half_fov) * right[0] + (ndc_y * tan_half_fov) * up[0];
                let dir_y = forward[1] + (ndc_x * tan_half_fov) * right[1] + (ndc_y * tan_half_fov) * up[1];
                let dir_z = forward[2] + (ndc_x * tan_half_fov) * right[2] + (ndc_y * tan_half_fov) * up[2];
                let len = (dir_x.powi(2) + dir_y.powi(2) + dir_z.powi(2)).sqrt().max(1e-6);

                origins.push(cam_pos);
                directions.push([dir_x / len, dir_y / len, dir_z / len]);
            }
        }

        (origins, directions)
    }
}

/// Forme 3D dynamique compatible avec le trait `Shape` requis par fast_surface_nets
#[derive(Clone, Copy, Debug)]
pub struct RuntimeShape3u32 {
    pub size: [u32; 3],
}

impl RuntimeShape3u32 {
    pub fn new(size: [u32; 3]) -> Self {
        Self { size }
    }
}

impl Shape<3> for RuntimeShape3u32 {
    type Coord = u32;

    #[inline(always)]
    fn size(&self) -> Self::Coord {
        self.size[0] * self.size[1] * self.size[2]
    }

    #[inline(always)]
    fn usize(&self) -> usize {
        self.size[0] as usize * self.size[1] as usize * self.size[2] as usize
    }

    #[inline(always)]
    fn as_array(&self) -> [Self::Coord; 3] {
        self.size
    }

    #[inline(always)]
    fn linearize(&self, p: [Self::Coord; 3]) -> u32 {
        p[0] + self.size[0] * (p[1] + self.size[1] * p[2])
    }

    #[inline(always)]
    fn delinearize(&self, mut i: u32) -> [Self::Coord; 3] {
        let x = i % self.size[0];
        i /= self.size[0];
        let y = i % self.size[1];
        let z = i / self.size[1];
        [x, y, z]
    }
}

/// Sommet 3D extrait avec couleur RGB
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

/// Maillage extrait après polygonisation
pub struct TriangleMesh {
    pub vertices: Vec<Vertex>,
    pub faces: Vec<[u32; 3]>,
}

impl TriangleMesh {
    /// Aligne l'orientation du maillage sur le repère standard (to_gradio_3d_orientation de TripoSR)
    pub fn apply_gradio_orientation(&mut self) {
        for v in &mut self.vertices {
            let [x, y, z] = v.position;
            v.position = [-y, z, -x];
        }
    }

    /// Exportation au format standard Wavefront OBJ avec fichier de matériau MTL
    pub fn export_obj<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let obj_path = path.as_ref();
        debug!(path = ?obj_path, vertices = self.vertices.len(), faces = self.faces.len(), "Export du mesh au format OBJ");
        let file = File::create(obj_path)?;
        let mut writer = BufWriter::new(file);

        let mtl_file_name = obj_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| format!("{s}.mtl"))
            .unwrap_or_else(|| "material.mtl".to_string());

        let mtl_path = obj_path.with_file_name(&mtl_file_name);
        if let Ok(mtl_file) = File::create(&mtl_path) {
            let mut mtl_writer = BufWriter::new(mtl_file);
            writeln!(mtl_writer, "# Material generated by Muystery")?;
            writeln!(mtl_writer, "newmtl TripoMaterial")?;
            writeln!(mtl_writer, "Ka 1.000 1.000 1.000")?;
            writeln!(mtl_writer, "Kd 1.000 1.000 1.000")?;
            writeln!(mtl_writer, "Ks 0.000 0.000 0.000")?;
            writeln!(mtl_writer, "d 1.0")?;
            writeln!(mtl_writer, "illum 1")?;
            let _ = mtl_writer.flush();
        }

        writeln!(writer, "# Generated by Muystery TripoSR (TSR)")?;
        writeln!(writer, "mtllib {}", mtl_file_name)?;
        writeln!(writer, "usemtl TripoMaterial")?;

        // Écriture des sommets (positions x y z et composantes RGB de couleur par sommet)
        for v in &self.vertices {
            writeln!(
                writer,
                "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
                v.position[0], v.position[1], v.position[2],
                v.color[0], v.color[1], v.color[2]
            )?;
        }

        // Calcul et écriture des normales pour chaque face
        for f in &self.faces {
            let i0 = f[0] as usize;
            let i1 = f[1] as usize;
            let i2 = f[2] as usize;
            if i0 < self.vertices.len() && i1 < self.vertices.len() && i2 < self.vertices.len() {
                let p0 = self.vertices[i0].position;
                let p1 = self.vertices[i1].position;
                let p2 = self.vertices[i2].position;
                let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let n = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
                writeln!(writer, "vn {:.5} {:.5} {:.5}", n[0] / len, n[1] / len, n[2] / len)?;
            } else {
                writeln!(writer, "vn 0.00000 1.00000 0.00000")?;
            }
        }

        // Déclaration des faces avec référence aux normales (format f v//vn)
        for (idx, f) in self.faces.iter().enumerate() {
            let n_idx = idx + 1;
            writeln!(
                writer,
                "f {}//{} {}//{} {}//{}",
                f[0] + 1, n_idx,
                f[1] + 1, n_idx,
                f[2] + 1, n_idx
            )?;
        }

        writer.flush()?;
        debug!("Écriture du fichier OBJ terminée avec succès");
        Ok(())
    }

    /// Exportation au format Stanford PLY (recommandé pour Blender avec couleurs par sommet)
    pub fn export_ply<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        debug!(path = ?path.as_ref(), vertices = self.vertices.len(), faces = self.faces.len(), "Export du mesh au format PLY");
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);

        writeln!(writer, "ply")?;
        writeln!(writer, "format ascii 1.0")?;
        writeln!(writer, "comment Generated by Muystery TripoSR (TSR)")?;
        writeln!(writer, "element vertex {}", self.vertices.len())?;
        writeln!(writer, "property float x")?;
        writeln!(writer, "property float y")?;
        writeln!(writer, "property float z")?;
        writeln!(writer, "property uchar red")?;
        writeln!(writer, "property uchar green")?;
        writeln!(writer, "property uchar blue")?;
        writeln!(writer, "element face {}", self.faces.len())?;
        writeln!(writer, "property list uchar int vertex_indices")?;
        writeln!(writer, "end_header")?;

        for v in &self.vertices {
            let r = (v.color[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (v.color[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (v.color[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            writeln!(writer, "{:.5} {:.5} {:.5} {} {} {}", v.position[0], v.position[1], v.position[2], r, g, b)?;
        }

        for f in &self.faces {
            writeln!(writer, "3 {} {} {}", f[0], f[1], f[2])?;
        }

        writer.flush()
    }
}

/// Vérifie si un fichier ONNX existe et est un binaire valide (et non un pointeur Git LFS texte)
pub fn is_valid_onnx_file<P: AsRef<Path>>(path: P) -> bool {
    let p = path.as_ref();
    if !p.exists() {
        return false;
    }
    match std::fs::metadata(p) {
        Ok(m) => {
            // Un pointeur git-lfs fait ~130 octets ; un modèle ONNX dépasse plusieurs mégaoctets
            if m.len() < 1024 * 10 {
                return false;
            }
            if let Ok(mut f) = std::fs::File::open(p) {
                use std::io::Read;
                let mut header = [0u8; 100];
                if let Ok(n) = f.read(&mut header) {
                    if &header[..n.min(24)] == b"version https://git-lfs" {
                        return false;
                    }
                }
            }
            true
        }
        Err(_) => false,
    }
}

/// Moteur complet TSR orchestrant la reconstruction 3D
pub struct TSREngine {
    pub config: TSRConfig,
    pub preprocessor: ImagePreprocessor,
    pub device: Device,
    pub onnx_session: Option<std::sync::Mutex<ort::session::Session>>,
    pub weights: HashMap<String, Tensor>,
}

impl TSREngine {
    pub fn new(weights_path: Option<&str>) -> Result<Self, String> {
        let config = TSRConfig::default();
        let preprocessor = ImagePreprocessor::new(config.cond_image_size);
        let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
        let mut weights = HashMap::new();

        // 1. Chargement prioritaire du décodeur NeRF
        let decoder_candidates = [
            "models/triposr_decoder.safetensors",
            "triposr_decoder.safetensors",
        ];
        for p in &decoder_candidates {
            if Path::new(p).exists() {
                info!(path = %p, "Chargement des poids du décodeur NeRF safetensors");
                match candle_core::safetensors::load(p, &device) {
                    Ok(loaded) => {
                        debug!(path = %p, tensor_count = loaded.len(), "Poids du décodeur NeRF chargés");
                        weights.extend(loaded);
                        break;
                    }
                    Err(e) => {
                        warn!(path = %p, error = %e, "Échec de lecture du fichier safetensors du décodeur");
                    }
                }
            }
        }

        // 2. Chargement des poids principaux du modèle (si disponibles)
        let default_candidates = [
            "models/model.safetensors",
            "models/triposr.safetensors",
            "model.safetensors",
            "triposr.safetensors",
        ];
        let effective_path = weights_path.or_else(|| {
            default_candidates.iter().find(|p| Path::new(p).exists()).copied()
        });

        if let Some(path) = effective_path {
            if Path::new(path).exists() {
                info!(path = %path, "Chargement des poids safetensors pour TSR");
                if let Ok(loaded) = candle_core::safetensors::load(path, &device) {
                    debug!(tensor_count = loaded.len(), "Poids safetensors chargés");
                    weights.extend(loaded);
                }
            }
        }

        let candidate_paths = [
            "models/triposr_triplane.onnx",
            "models/triplane.onnx",
            "triposr_triplane.onnx",
        ];

        let onnx_session = if let Some(p) = candidate_paths.iter().find(|p| is_valid_onnx_file(p)) {
            info!(path = %p, "Chargement et optimisation matérielle de la session ONNX pour le triplan");

            // 1. Créer ou obtenir l'Environment (une seule fois par processus)
            let env = ort::init().build().map_err(|e| e.to_string())?;

            // 2. Passer &env à builder
            let mut session_builder = ort::session::Session::builder(&env).map_err(|e| e.to_string())?;

            #[cfg(feature = "directml")]
            let session_builder = session_builder.with_execution_providers([
                ort::execution_providers::DirectMLExecutionProvider::default().build(),
            ]).unwrap_or(session_builder);

            match session_builder.commit_from_file(p) {
                Ok(sess) => Some(std::sync::Mutex::new(sess)),
                Err(e) => {
                    warn!(error = %e, path = %p, "Échec du préchargement de la session ONNX");
                    None
                }
            }
        } else {
            None
        };

        info!(device = ?device, "TSREngine initialisé");
        Ok(Self {
            config,
            preprocessor,
            device,
            onnx_session,
            weights,
        })
    }

    pub fn has_onnx_session(&self) -> bool {
        self.onnx_session.is_some()
    }

    pub fn generate_triplane_onnx(&self, img_vec: &[f32]) -> Option<Vec<f32>> {
        let session_mutex = self.onnx_session.as_ref()?;
        let mut session = match session_mutex.lock() {
            Ok(guard) => guard,
            Err(_) => {
                warn!("Impossible d'obtenir le verrou sur la session ONNX");
                return None;
            }
        };

        let size = self.config.cond_image_size as usize;
        let input_tensor = match ort::value::Tensor::from_array(([1usize, 3, size, size], img_vec.to_vec())) {
            Ok(tensor) => tensor,
            Err(e) => {
                warn!(error = %e, "Échec de préparation du tenseur d'entrée ONNX pour le triplan");
                return None;
            }
        };

        let available_outputs: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
        let target_output_name = session
            .outputs()
            .iter()
            .find(|o| {
                let lower = o.name().to_lowercase();
                lower.contains("triplane") || lower.contains("output")
            })
            .map(|o| o.name().to_string())
            .or_else(|| session.outputs().first().map(|o| o.name().to_string()));

        let outputs = match session.run(ort::inputs![input_tensor]) {
            Ok(outs) => outs,
            Err(e) => {
                warn!(error = %e, "Échec de l'inférence du modèle ONNX du triplan");
                return None;
            }
        };

        let output_name = match target_output_name {
            Some(name) => name,
            None => {
                warn!("Aucune sortie déclarée dans le graphe ONNX");
                return None;
            }
        };

        let output_value = match outputs.get(&output_name) {
            Some(val) => {
                debug!(output_name = %output_name, "Tenseur de sortie localisé dans le graphe ONNX");
                val
            }
            None => {
                warn!(
                    target = %output_name,
                    ?available_outputs,
                    "Impossible de localiser le tenseur de sortie dans les résultats ONNX"
                );
                return None;
            }
        };

        match output_value.try_extract_tensor::<f32>() {
            Ok((_shape, data)) => {
                info!(elements = data.len(), "Triplan extrait avec succès depuis le modèle ONNX");
                Some(data.to_vec())
            }
            Err(e) => {
                warn!(error = %e, "Échec d'extraction des tenseurs flottants depuis la sortie ONNX");
                None
            }
        }
    }

    /// Rend une vue 2D unique par marche de rayons à travers le NeRF du triplan
    pub fn render_view(
        &self,
        triplane_data: &[f32],
        mlp: &NeRFMLP,
        sampler: &TriplaneSampler,
        width: u32,
        height: u32,
        azimuth: f32,
        elevation: f32,
    ) -> Result<RgbaImage, String> {
        let num_samples = 128;
        let distance = 2.2f32;
        let fov_rad = 40.0f32.to_radians();
        let near = distance - self.config.radius * 1.5;
        let far = distance + self.config.radius * 1.5;
        let step_size = (far - near) / num_samples as f32;

        let (origins, directions) = VolumeRenderer::generate_rays(width, height, azimuth, elevation, distance, fov_rad);
        let total_rays = origins.len();
        let c = self.config.num_channels;
        let h = self.config.plane_size;
        let w = self.config.plane_size;

        let chunk_rays = 512;
        let mut img = RgbaImage::new(width, height);

        for ray_start in (0..total_rays).step_by(chunk_rays) {
            let ray_end = (ray_start + chunk_rays).min(total_rays);
            let batch_rays = ray_end - ray_start;
            let total_points = batch_rays * num_samples;

            let mut points = Vec::with_capacity(total_points * 3);
            for i in ray_start..ray_end {
                let ro = origins[i];
                let rd = directions[i];
                for s in 0..num_samples {
                    let t = near + s as f32 * step_size;
                    points.push(ro[0] + t * rd[0]);
                    points.push(ro[1] + t * rd[1]);
                    points.push(ro[2] + t * rd[2]);
                }
            }

            let mut feature_buffer = Vec::with_capacity(total_points * 3 * c);
            for pt_idx in 0..total_points {
                let pt = [points[pt_idx * 3], points[pt_idx * 3 + 1], points[pt_idx * 3 + 2]];
                let feats = sampler.sample_triplane(triplane_data, c, h, w, pt);
                feature_buffer.extend_from_slice(&feats);
            }

            let feat_tensor = Tensor::from_vec(
                feature_buffer,
                (total_points, 3 * c),
                &self.device,
            ).map_err(|e| format!("Erreur de préparation du tenseur NeRF : {e}"))?;

            let mlp_out = mlp.forward(&feat_tensor)
                .map_err(|e| format!("Échec de l'inférence NeRF MLP : {e}"))?;
            let out_vec = mlp_out.to_vec2::<f32>()
                .map_err(|e| format!("Extraction de sortie MLP impossible : {e}"))?;

            for r_idx in 0..batch_rays {
                let ray_global_idx = ray_start + r_idx;
                let pixel_x = (ray_global_idx as u32) % width;
                let pixel_y = (ray_global_idx as u32) / width;

                let mut acc_rgb = [0.0f32; 3];
                let mut transmittance = 1.0f32;

                for s in 0..num_samples {
                    let sample_row = &out_vec[r_idx * num_samples + s];
                    let raw_density = sample_row.first().copied().unwrap_or(0.0) + self.config.density_bias;
                    let sigma = trunc_exp(raw_density);

                    let r = sigmoid(sample_row.get(1).copied().unwrap_or(0.0));
                    let g = sigmoid(sample_row.get(2).copied().unwrap_or(0.0));
                    let b = sigmoid(sample_row.get(3).copied().unwrap_or(0.0));

                    let delta = step_size;
                    let alpha = 1.0 - (-sigma * delta).exp();
                    let weight = transmittance * alpha;

                    acc_rgb[0] += weight * r;
                    acc_rgb[1] += weight * g;
                    acc_rgb[2] += weight * b;
                    transmittance *= 1.0 - alpha;

                    if transmittance < 1e-3 {
                        break;
                    }
                }

                // Fond blanc/neutre pour la partie transparente
                let bg_color = 1.0f32;
                let final_r = ((acc_rgb[0] + transmittance * bg_color).clamp(0.0, 1.0) * 255.0) as u8;
                let final_g = ((acc_rgb[1] + transmittance * bg_color).clamp(0.0, 1.0) * 255.0) as u8;
                let final_b = ((acc_rgb[2] + transmittance * bg_color).clamp(0.0, 1.0) * 255.0) as u8;
                let final_a = ((1.0 - transmittance).clamp(0.0, 1.0) * 255.0) as u8;

                img.put_pixel(pixel_x, pixel_y, Rgba([final_r, final_g, final_b, final_a]));
            }
        }

        Ok(img)
    }

    /// Génère un ensemble de vues d'images rendues à partir du triplan ONNX
    pub fn generate_images(
        &self,
        image_path: &str,
        num_views: Option<usize>,
        render_size: Option<u32>,
    ) -> Result<Vec<RgbaImage>, String> {
        info!(image_path = %image_path, "Démarrage de la génération d'images via TripoSR NeRF");
        let img = image::open(image_path)
            .map_err(|e| format!("Échec d'ouverture de l'image source '{image_path}' : {e}"))?;

        let img_vec = self.preprocessor.preprocess_to_vec(&img);

        let triplane_data = self.generate_triplane_onnx(&img_vec)
            .ok_or_else(|| "Échec de génération du triplan par le modèle ONNX".to_string())?;

        let mlp = NeRFMLP::from_tensors(&self.weights, "decoder", &self.device)
            .map_err(|e| format!("Erreur d'initialisation du NeRF MLP : {e}"))?;
        let sampler = TriplaneSampler::new(self.config.radius, self.config.density_bias);

        let views_count = num_views.unwrap_or(self.config.render_views).max(1);
        let size = render_size.unwrap_or(self.config.render_size);
        let mut rendered_images = Vec::with_capacity(views_count);

        for i in 0..views_count {
            let azimuth = (i as f32 / views_count as f32) * std::f32::consts::TAU;
            let elevation = 15.0f32.to_radians();
            info!(view = i + 1, total = views_count, "Rendu de la vue caméra");
            let view_image = self.render_view(&triplane_data, &mlp, &sampler, size, size, azimuth, elevation)?;
            rendered_images.push(view_image);
        }

        info!(count = rendered_images.len(), "Toutes les images ont été générées avec succès");
        Ok(rendered_images)
    }

    pub fn generate_mesh(
        &self,
        image_path: &str,
        resolution_override: Option<usize>,
        threshold_override: Option<f32>,
    ) -> Result<TriangleMesh, String> {
        info!(image_path = %image_path, "Début de la génération de maillage natif");
        let img = image::open(image_path)
            .map_err(|e| format!("Échec d'ouverture de l'image source '{image_path}' : {e}"))?;

        let resolution = resolution_override.unwrap_or(self.config.marching_cubes_resolution).clamp(32, 512);
        let threshold = threshold_override.unwrap_or(self.config.default_threshold);

        let img_vec = self.preprocessor.preprocess_to_vec(&img);

        let mlp = NeRFMLP::from_tensors(&self.weights, "decoder", &self.device)
            .map_err(|e| format!("Erreur d'initialisation du NeRF MLP : {e}"))?;

        let sampler = TriplaneSampler::new(self.config.radius, self.config.density_bias);

        let total_points = resolution * resolution * resolution;
        let mut densities = Vec::with_capacity(total_points);

        let step = (2.0 * self.config.radius) / (resolution - 1) as f32;
        let c = self.config.num_channels;
        let h = self.config.plane_size;
        let w = self.config.plane_size;
        let triplane_data = if let Some(onnx_triplane) = self.generate_triplane_onnx(&img_vec) {
            onnx_triplane
        } else {
            debug!("Modèle ONNX triplan non disponible, repli sur le triplan par défaut");
            vec![0.05f32; 3 * c * h * w]
        };

        let chunk_size = 4096;
        debug!(total_points, chunk_size, resolution, "Passe 1/2 : échantillonnage géométrique de la densité 3D");

        let mut feature_buffer = Vec::with_capacity(chunk_size * 3 * c);
        let mut points_in_chunk = 0;

        // Parcours en ordre (Z, Y, X) pour correspondre au layout linéaire standard ndshape
        for z in 0..resolution {
            let pz = -self.config.radius + z as f32 * step;
            for y in 0..resolution {
                let py = -self.config.radius + y as f32 * step;
                for x in 0..resolution {
                    let px = -self.config.radius + x as f32 * step;

                    let feats = sampler.sample_triplane(&triplane_data, c, h, w, [px, py, pz]);
                    feature_buffer.extend_from_slice(&feats);
                    points_in_chunk += 1;

                    if points_in_chunk == chunk_size || (densities.len() + points_in_chunk == total_points) {
                        let feat_tensor = Tensor::from_vec(
                            std::mem::take(&mut feature_buffer),
                            (points_in_chunk, 3 * c),
                            &self.device,
                        ).map_err(|e| format!("Erreur de tenseur de caractéristiques : {e}"))?;

                        let mlp_out = mlp.forward(&feat_tensor)
                            .map_err(|e| format!("Échec de projection MLP : {e}"))?;
                        let out_vec = mlp_out.to_vec2::<f32>()
                            .map_err(|e| format!("Conversion de sortie MLP impossible : {e}"))?;

                        for row in out_vec {
                            let raw_density = row.first().copied().unwrap_or(0.0) + self.config.density_bias;
                            let density = trunc_exp(raw_density);
                            densities.push(density);
                        }
                        points_in_chunk = 0;
                        feature_buffer = Vec::with_capacity(chunk_size * 3 * c);
                    }
                }
            }
        }

        let min_density = densities.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_density = densities.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        debug!(min_density, max_density, threshold, "Statistiques des densités calculées");
        if (max_density - min_density).abs() < 1e-4 {
            return Err(
                "Le champ de densité extrait est uniforme (triplan non initialisé ou poids absents). \
                 Le moteur natif Candle nécessite les poids complets du transformateur triplan pour éviter de générer un volume factice."
                    .to_string(),
            );
        }

        // Alignement strict avec Python extract_mesh : -(density - threshold)
        let effective_threshold = threshold;
        debug!(effective_threshold, "Seuil effectif retenu pour l'isosurface");

        // Conversion en champ de distance signée (SDF) pour fast_surface_nets :
        // sdf < 0 à l'intérieur (densité > seuil), sdf > 0 à l'extérieur (densité < seuil)
        let sdf: Vec<f32> = densities.iter().map(|&d| effective_threshold - d).collect();

        let shape = RuntimeShape3u32::new([resolution as u32, resolution as u32, resolution as u32]);
        let mut surface = fast_surface_nets::SurfaceNetsBuffer::default();
        fast_surface_nets::surface_nets(
            &sdf,
            &shape,
            [0, 0, 0],
            [resolution as u32 - 1, resolution as u32 - 1, resolution as u32 - 1],
            &mut surface,
        );

        let mut mesh_vertices = Vec::with_capacity(surface.positions.len());
        for pos in &surface.positions {
            mesh_vertices.push(Vertex {
                position: [
                    -self.config.radius + pos[0] * step,
                    -self.config.radius + pos[1] * step,
                    -self.config.radius + pos[2] * step,
                ],
                color: [1.0, 1.0, 1.0],
            });
        }

        let mut faces = Vec::with_capacity(surface.indices.len() / 3);
        for chunk in surface.indices.chunks_exact(3) {
            faces.push([chunk[0], chunk[1], chunk[2]]);
        }

        let mut mesh = TriangleMesh {
            vertices: mesh_vertices,
            faces,
        };

        info!(vertices = mesh.vertices.len(), faces = mesh.faces.len(), "Géométrie extraite via fast_surface_nets");

        // Passe 2 : interrogation de la couleur uniquement sur les sommets de surface extraits
        if !mesh.vertices.is_empty() {
            debug!(
                vertex_count = mesh.vertices.len(),
                "Passe 2/2 : évaluation des couleurs NeRF sur les coordonnées exactes des sommets de surface"
            );
            for chunk in mesh.vertices.chunks_mut(chunk_size) {
                let mut v_feature_buffer = Vec::with_capacity(chunk.len() * 3 * c);
                for v in chunk.iter() {
                    let feats = sampler.sample_triplane(&triplane_data, c, h, w, v.position);
                    v_feature_buffer.extend_from_slice(&feats);
                }

                let feat_tensor = Tensor::from_vec(
                    v_feature_buffer,
                    (chunk.len(), 3 * c),
                    &self.device,
                ).map_err(|e| format!("Erreur de tenseur de caractéristiques couleur : {e}"))?;

                let mlp_out = mlp.forward(&feat_tensor)
                    .map_err(|e| format!("Échec de projection MLP pour la couleur : {e}"))?;
                let out_vec = mlp_out.to_vec2::<f32>()
                    .map_err(|e| format!("Conversion de sortie MLP couleur impossible : {e}"))?;

                for (v, row) in chunk.iter_mut().zip(out_vec) {
                    let r = sigmoid(row.get(1).copied().unwrap_or(0.0));
                    let g = sigmoid(row.get(2).copied().unwrap_or(0.0));
                    let b = sigmoid(row.get(3).copied().unwrap_or(0.0));
                    v.color = [r, g, b];
                }
            }
        }

        // Réorientation dans le repère mondial conventionnel (Y haut, -Z face)
        mesh.apply_gradio_orientation();
        debug!("Réorientation Gradio 3D appliquée au maillage");

        info!(vertices = mesh.vertices.len(), faces = mesh.faces.len(), "Maillage complet extrait avec succès");

        Ok(mesh)
    }
}