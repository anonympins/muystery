use crate::model::{DynamicModelDef, ModelInstance, PeerInfo};
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use uuid::Uuid;

const EDITOR_STATE_FILE: &str = "data_editor_state.json";
pub const MAX_3D_ASSET_SIZE_BYTES: usize = 15 * 1024 * 1024; // 15 Mo

/// Valide le chemin relatif d'un asset 3D pour prévenir les traversées de répertoire
pub fn validate_3d_asset_path(raw_path: &str) -> Result<std::path::PathBuf, String> {
    let path = std::path::Path::new(raw_path);

    if path.is_absolute() {
        return Err("Les chemins absolus sont interdits".to_string());
    }

    // Vérification de chaque composant du chemin
    for component in path.components() {
        match component {
            std::path::Component::Prefix(_) | std::path::Component::RootDir => {
                return Err("Les préfixes racines ou disques sont interdits".to_string());
            }
            std::path::Component::ParentDir => {
                return Err("La traversée de répertoire (..) est strictement interdite".to_string());
            }
            std::path::Component::Normal(c) => {
                let s = c.to_string_lossy();
                if s.contains(':') || s.contains('\0') {
                    return Err("Caractères interdits dans le chemin".to_string());
                }
            }
            std::path::Component::CurDir => {}
        }
    }

    // Liste blanche stricte des extensions
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .ok_or_else(|| "Extension de fichier manquante".to_string())?;

    if ext != "obj" && ext != "mtl" {
        return Err(format!("Extension '.{ext}' non autorisée : seuls .obj et .mtl sont permis"));
    }

    // Confinement dans le bac à sable objects/
    let normalized = if path.starts_with("objects") {
        path.to_path_buf()
    } else {
        std::path::Path::new("objects").join(path)
    };

    Ok(normalized)
}

/// Valide le contenu textuel d'un fichier Wavefront OBJ ou MTL
pub fn validate_3d_file_content(path: &std::path::Path, content: &str) -> Result<(), String> {
    if content.len() > MAX_3D_ASSET_SIZE_BYTES {
        return Err(format!(
            "Taille du fichier excessive : {} octets (maximum autorisé : {} octets)",
            content.len(),
            MAX_3D_ASSET_SIZE_BYTES
        ));
    }

    if content.contains('\0') {
        return Err("Octet nul détecté : contenu binaire rejeté".to_string());
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "obj" {
        for (line_num, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            // Rejet immédiat des scripts avec shebang
            if trimmed.starts_with("#!") {
                return Err(format!("Script exécutable interdit à la ligne {}", line_num + 1));
            }

            let mut tokens = trimmed.split_whitespace();
            let directive = tokens.next().unwrap_or("");

            match directive {
                "v" | "vn" | "vt" | "vp" | "f" | "l" | "g" | "o" | "s" | "mg" | "usemtl" => {}
                "#" => {} // Commentaires Wavefront licites
                "mtllib" => {
                    // Validation de la référence au fichier MTL
                    if let Some(mtl_ref) = tokens.next() {
                        if mtl_ref.contains("..") || mtl_ref.contains('/') || mtl_ref.contains('\\') || mtl_ref.contains(':') {
                            return Err(format!("Référence mtllib suspecte à la ligne {} : {mtl_ref}", line_num + 1));
                        }
                        if !mtl_ref.to_ascii_lowercase().ends_with(".mtl") {
                            return Err(format!("Référence mtllib invalide (doit terminer par .mtl) : {mtl_ref}"));
                        }
                    }
                }
                _ => {
                    return Err(format!(
                        "Directive OBJ non autorisée ou suspecte à la ligne {} : '{directive}'",
                        line_num + 1
                    ));
                }
            }
        }
    } else if ext == "mtl" {
        for (line_num, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut tokens = trimmed.split_whitespace();
            let directive = tokens.next().unwrap_or("");

            match directive {
                "newmtl" | "Ka" | "Kd" | "Ks" | "Ke" | "Tf" | "illum" | "d" | "Ns" | "sharpness" | "Ni" | "Tr" => {}
                "map_Kd" | "map_Ka" | "map_Ks" | "map_d" | "map_bump" | "bump" => {
                    if let Some(tex_path) = tokens.next() {
                        if tex_path.contains("..") || tex_path.contains(':') {
                            return Err(format!("Traversée interdite dans la texture à la ligne {} : {tex_path}", line_num + 1));
                        }
                    }
                }
                _ => {
                    return Err(format!(
                        "Directive MTL non reconnue à la ligne {} : '{directive}'",
                        line_num + 1
                    ));
                }
            }
        }
    }

    Ok(())
}

/// Valide de bout en bout un asset 3D reçu
pub fn validate_3d_asset(raw_path: &str, content: &str) -> Result<std::path::PathBuf, String> {
    let safe_path = validate_3d_asset_path(raw_path)?;
    validate_3d_file_content(&safe_path, content)?;
    Ok(safe_path)
}

fn default_viewer_zoom() -> f32 {
    1.0
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MeshRenderMode {
    #[default]
    Faces,
    Wireframe,
    Vertices,
}

#[derive(Clone, Debug, Default)]
pub struct Mesh3DData {
    pub obj_path: String,
    pub mtl_path: String,
    pub vertices: Vec<[f32; 3]>,
    pub vertex_colors: Vec<[f32; 3]>,
    pub faces: Vec<[usize; 3]>,
    pub diffuse_color: [f32; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DataEditorState {
    #[serde(default)]
    pub port: u16,
    pub is_open: bool,
    pub selected_models: HashSet<String>,
    pub page_size: usize,
    pub current_pages: HashMap<String, usize>,
    pub search_filter: String,
    #[serde(skip)]
    pub active_3d_mesh: Option<Mesh3DData>,
    #[serde(default = "default_viewer_zoom")]
    pub viewer_zoom: f32,
    #[serde(default)]
    pub viewer_yaw: f32,
    #[serde(default)]
    pub viewer_pitch: f32,
    #[serde(default)]
    pub render_mode: MeshRenderMode,
}

impl Default for DataEditorState {
    fn default() -> Self {
        Self {
            port: 0,
            is_open: false,
            selected_models: HashSet::new(),
            page_size: 10,
            current_pages: HashMap::new(),
            search_filter: String::new(),
            active_3d_mesh: None,
            viewer_zoom: 1.0,
            viewer_yaw: 0.0,
            viewer_pitch: 0.0,
            render_mode: MeshRenderMode::Faces,
        }
    }
}

impl DataEditorState {
    pub fn file_name_for_port(port: u16) -> String {
        if port > 0 {
            format!("data_editor_state_{}.json", port)
        } else {
            EDITOR_STATE_FILE.to_string()
        }
    }

    pub fn file_name(&self) -> String {
        Self::file_name_for_port(self.port)
    }

    pub fn load_for_port(port: u16) -> Self {
        let path = Self::file_name_for_port(port);
        if let Ok(content) = std::fs::read_to_string(&path) {
            if let Ok(mut state) = serde_json::from_str::<Self>(&content) {
                state.port = port;
                return state;
            }
        }
        Self {
            port,
            ..Self::default()
        }
    }

    pub fn load() -> Self {
        Self::load_for_port(0)
    }

    pub fn set_port(&mut self, port: u16) {
        if self.port != port {
            *self = Self::load_for_port(port);
            self.save();
        }
    }

    pub fn save(&self) {
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(self.file_name(), json);
        }
    }

    pub fn get_page(&self, model_name: &str) -> usize {
        self.current_pages.get(model_name).copied().unwrap_or(0)
    }

    pub fn set_page(&mut self, model_name: &str, page: usize) {
        self.current_pages.insert(model_name.to_string(), page);
        self.save();
    }

    pub fn load_mesh(&mut self, obj_path: &str, mtl_path: &str) {
        if let Some(mesh) = load_mesh_from_files(obj_path, mtl_path) {
            self.active_3d_mesh = Some(mesh);
            self.viewer_yaw = 0.0;
            self.viewer_pitch = 0.0;
            self.viewer_zoom = 1.0;
        }
    }
}

pub struct DataEditorAction {
    pub send_instances: Vec<(ModelInstance, Uuid)>,
    pub broadcast_instances: Vec<ModelInstance>,
    pub delete_instances: Vec<(String, Uuid)>,
    pub delete_models: Vec<String>,
}

impl Default for DataEditorAction {
    fn default() -> Self {
        Self {
            send_instances: Vec::new(),
            broadcast_instances: Vec::new(),
            delete_instances: Vec::new(),
            delete_models: Vec::new(),
        }
    }
}

pub fn extract_obj_and_mtl_paths(
    val: Option<&serde_json::Value>,
    data: &serde_json::Map<String, serde_json::Value>,
) -> (String, String) {
    if let Some(v) = val {
        if let Some(obj) = v.as_object() {
            let obj_p = obj.get("obj_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
            let mtl_p = obj.get("mtl_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
            if !obj_p.is_empty() {
                return (obj_p, mtl_p);
            }
        } else if let Some(s) = v.as_str() {
            if s.ends_with(".obj") {
                let mtl = data.get("mtl_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
                return (s.to_string(), mtl);
            }
        }
    }
    if let Some(sm) = data.get("shared_mat").or_else(|| data.get("sharedMat")).and_then(|v| v.as_object()) {
        let obj_p = sm.get("obj_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
        let mtl_p = sm.get("mtl_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
        if !obj_p.is_empty() {
            return (obj_p, mtl_p);
        }
    }
    let obj_p = data.get("obj_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
    let mtl_p = data.get("mtl_path").and_then(|p| p.as_str()).unwrap_or("").to_string();
    (obj_p, mtl_p)
}

static MESH_CACHE: Mutex<Option<HashMap<String, Arc<Mesh3DData>>>> = Mutex::new(None);

pub fn get_cached_mesh(obj_path: &str, mtl_path: &str) -> Option<Arc<Mesh3DData>> {
    if obj_path.is_empty() {
        return None;
    }
    let mut guard = MESH_CACHE.lock().ok()?;
    let cache = guard.get_or_insert_with(HashMap::new);
    if let Some(mesh) = cache.get(obj_path) {
        return Some(mesh.clone());
    }
    let loaded = Arc::new(load_mesh_from_files(obj_path, mtl_path)?);
    cache.insert(obj_path.to_string(), loaded.clone());
    Some(loaded)
}

pub fn invalidate_cached_mesh(obj_path: &str) {
    if let Ok(mut guard) = MESH_CACHE.lock() {
        if let Some(cache) = guard.as_mut() {
            cache.remove(obj_path);
        }
    }
}

pub fn load_mesh_from_files(obj_path: &str, mtl_path: &str) -> Option<Mesh3DData> {
    let obj_content = std::fs::read_to_string(obj_path).ok()?;
    let mut vertices = Vec::new();
    let mut vertex_colors = Vec::new();
    let mut faces = Vec::new();
    let mut diffuse_color = [0.82, 0.82, 0.88];

    let actual_mtl_path = if !mtl_path.is_empty() && std::path::Path::new(mtl_path).exists() {
        mtl_path.to_string()
    } else {
        std::path::Path::new(obj_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| format!("{s}.mtl"))
            .unwrap_or_default()
    };

    if let Ok(mtl_content) = std::fs::read_to_string(&actual_mtl_path) {
        for line in mtl_content.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 4 && (parts[0] == "Kd" || parts[0] == "kd") {
                if let (Ok(r), Ok(g), Ok(b)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>(), parts[3].parse::<f32>()) {
                    diffuse_color = [r, g, b];
                    break;
                }
            }
        }
    }

    for line in obj_content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("v ") {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() >= 4 {
                if let (Ok(x), Ok(y), Ok(z)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>(), parts[3].parse::<f32>()) {
                    vertices.push([x, y, z]);
                    if parts.len() >= 7 {
                        if let (Ok(r), Ok(g), Ok(b)) = (parts[4].parse::<f32>(), parts[5].parse::<f32>(), parts[6].parse::<f32>()) {
                            vertex_colors.push([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]);
                        }
                    }
                }
            }
        } else if trimmed.starts_with("f ") {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            let mut face_indices = Vec::new();
            let v_count = vertices.len() as isize;
            for p in &parts[1..] {
                let idx_str = p.split('/').next().unwrap_or("");
                if let Ok(idx) = idx_str.parse::<isize>() {
                    let resolved = if idx > 0 {
                        (idx - 1) as usize
                    } else if idx < 0 && v_count + idx >= 0 {
                        (v_count + idx) as usize
                    } else {
                        continue;
                    };
                    if resolved < vertices.len() {
                        face_indices.push(resolved);
                    }
                }
            }
            if face_indices.len() >= 3 {
                for i in 1..face_indices.len() - 1 {
                    let (i0, i1, i2) = (face_indices[0], face_indices[i], face_indices[i + 1]);
                    // Élimination des triangles dégénérés ayant des sommets dupliqués
                    if i0 != i1 && i1 != i2 && i0 != i2 {
                        faces.push([i0, i1, i2]);
                    }
                }
            }
        }
    }

    // Remplissage ou synchronisation des couleurs de sommets avec la couleur diffuse MTL
    if vertex_colors.len() < vertices.len() {
        if vertex_colors.is_empty() {
            vertex_colors = vec![diffuse_color; vertices.len()];
        } else {
            vertex_colors.resize(
                vertices.len(),
                diffuse_color,
            );
        }
    }

    if vertices.is_empty() {
        return None;
    }

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in &vertices {
        for i in 0..3 {
            if v[i] < min[i] { min[i] = v[i]; }
            if v[i] > max[i] { max[i] = v[i]; }
        }
    }
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]).max(1e-5);
    let scale = 1.8 / extent;

    for v in &mut vertices {
        v[0] = (v[0] - center[0]) * scale;
        v[1] = (v[1] - center[1]) * scale;
        v[2] = (v[2] - center[2]) * scale;
    }

    Some(Mesh3DData {
        obj_path: obj_path.to_string(),
        mtl_path: actual_mtl_path,
        vertices,
        vertex_colors,
        faces,
        diffuse_color,
    })
}

pub fn render_mesh_3d_canvas(
    ui: &mut egui::Ui,
    mesh: &Mesh3DData,
    yaw: &mut f32,
    pitch: &mut f32,
    zoom: &mut f32,
    render_mode: MeshRenderMode,
) {
    let desired_size = egui::vec2(ui.available_width().min(280.0).max(180.0), 220.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::drag());

    if response.dragged() {
        *yaw += response.drag_delta().x * 0.015;
        *pitch = (*pitch + response.drag_delta().y * 0.015).clamp(-1.5, 1.5);
    }

    let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
    if response.hovered() && scroll_y.abs() > 0.0 {
        *zoom = (*zoom * (1.0 + scroll_y * 0.002)).clamp(0.3, 4.0);
    }
    draw_projected_mesh(ui, rect, mesh, *yaw, *pitch, *zoom, render_mode, false);
}

pub fn render_mesh_3d_preview(
    ui: &mut egui::Ui,
    mesh: &Mesh3DData,
    size: egui::Vec2,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    render_mode: MeshRenderMode,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    draw_projected_mesh(ui, rect, mesh, yaw, pitch, zoom, render_mode, response.hovered());
    response
}

fn draw_projected_mesh(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    mesh: &Mesh3DData,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    render_mode: MeshRenderMode,
    is_hovered: bool,
) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(22, 24, 30));
    let stroke_color = if is_hovered {
        egui::Color32::from_rgb(63, 229, 108)
    } else {
        egui::Color32::from_rgb(46, 50, 62)
    };
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(if is_hovered { 1.5 } else { 1.0_f32 }, stroke_color),
    );

    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    let half_w = rect.width() * 0.5;
    let half_h = rect.height() * 0.5;
    let center_x = rect.min.x + half_w;
    let center_y = rect.min.y + half_h;
    let view_scale = half_w.min(half_h) * 0.85 * zoom;

    let transformed: Vec<[f32; 3]> = mesh
        .vertices
        .iter()
        .map(|v| {
            let x1 = v[0] * cy + v[2] * sy;
            let y1 = v[1];
            let z1 = -v[0] * sy + v[2] * cy;
            let x2 = x1;
            let y2 = y1 * cp - z1 * sp;
            let z2 = y1 * sp + z1 * cp;
            [x2, y2, z2]
        })
        .collect();

    struct ProjectedFace {
        depth: f32,
        points: [egui::Pos2; 3],
        color: egui::Color32,
    }

    // Mode d'affichage en nuage de sommets purs (évite toute tessellation 2D)
    if render_mode == MeshRenderMode::Vertices {
        struct ProjectedVertex {
            depth: f32,
            pos: egui::Pos2,
            color: egui::Color32,
        }

        let mut points: Vec<ProjectedVertex> = transformed
            .iter()
            .enumerate()
            .map(|(idx, v)| {
                let p = egui::pos2(center_x + v[0] * view_scale, center_y - v[1] * view_scale);
                let base_col = mesh.vertex_colors.get(idx).copied().unwrap_or(mesh.diffuse_color);
                let shade = (0.5 + v[2] * 0.25).clamp(0.3, 1.0);
                let color = egui::Color32::from_rgb(
                    (base_col[0] * shade * 255.0) as u8,
                    (base_col[1] * shade * 255.0) as u8,
                    (base_col[2] * shade * 255.0) as u8,
                );
                ProjectedVertex { depth: v[2], pos: p, color }
            })
            .collect();

        points.sort_unstable_by(|a, b| a.depth.partial_cmp(&b.depth).unwrap_or(std::cmp::Ordering::Equal));
        for pt in points {
            painter.circle_filled(pt.pos, (1.8 * zoom).clamp(1.0, 4.0), pt.color);
        }
        return;
    }

    let has_colors = mesh.vertex_colors.len() == mesh.vertices.len();
    let mut visible_faces: Vec<ProjectedFace> = Vec::with_capacity(mesh.faces.len());

    let collect_faces = |invert_winding: bool, visible_faces: &mut Vec<ProjectedFace>| {
        for face in &mesh.faces {
            let (i0, i1, i2) = (face[0], face[1], face[2]);
            if i0 >= transformed.len() || i1 >= transformed.len() || i2 >= transformed.len() {
                continue;
            }
            let v0 = transformed[i0];
            let v1 = transformed[i1];
            let v2 = transformed[i2];

            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let raw_nz = e1[0] * e2[1] - e1[1] * e2[0];
            let nz = if invert_winding { -raw_nz } else { raw_nz };

            if nz > 0.0 {
                let norm_x = if invert_winding { -(e1[1] * e2[2] - e1[2] * e2[1]) } else { e1[1] * e2[2] - e1[2] * e2[1] };
                let norm_y = if invert_winding { -(e2[0] * e1[2] - e1[0] * e2[2]) } else { e2[0] * e1[2] - e1[0] * e2[2] };
                let norm_z = nz;
                let norm_len = (norm_x * norm_x + norm_y * norm_y + norm_z * norm_z).sqrt();
                if norm_len < 1e-9 {
                    continue;
                }

                let p0 = egui::pos2(center_x + v0[0] * view_scale, center_y - v0[1] * view_scale);
                let p1 = egui::pos2(center_x + v1[0] * view_scale, center_y - v1[1] * view_scale);
                let p2 = egui::pos2(center_x + v2[0] * view_scale, center_y - v2[1] * view_scale);

                let area_2d = 0.5 * ((p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)).abs();
                if area_2d < 0.01 {
                    continue;
                }

                let inv_len = 1.0 / norm_len;
                let nx = norm_x * inv_len;
                let ny = norm_y * inv_len;
                let n_z = norm_z * inv_len;
                let dot = (nx * 0.27 + ny * 0.53 + n_z * 0.80).max(0.0);
                let mean_z = (v0[2] + v1[2] + v2[2]) / 3.0;
                let depth_tint = (0.90 + (mean_z / 1.8) * 0.1).clamp(0.75, 1.05);
                let shade = ((0.35 + 0.65 * dot) * depth_tint).clamp(0.20, 1.0);

                let base_col = if has_colors {
                    let c0 = mesh.vertex_colors[i0];
                    let c1 = mesh.vertex_colors[i1];
                    let c2 = mesh.vertex_colors[i2];
                    [
                        (c0[0] + c1[0] + c2[0]) / 3.0,
                        (c0[1] + c1[1] + c2[1]) / 3.0,
                        (c0[2] + c1[2] + c2[2]) / 3.0,
                    ]
                } else {
                    mesh.diffuse_color
                };

                let fill = egui::Color32::from_rgb(
                    (base_col[0] * shade * 255.0).clamp(0.0, 255.0) as u8,
                    (base_col[1] * shade * 255.0).clamp(0.0, 255.0) as u8,
                    (base_col[2] * shade * 255.0).clamp(0.0, 255.0) as u8,
                );

                visible_faces.push(ProjectedFace {
                    depth: mean_z,
                    points: [p0, p1, p2],
                    color: fill,
                });
            }
        }
    };

    collect_faces(false, &mut visible_faces);
    if visible_faces.is_empty() && !mesh.faces.is_empty() {
        collect_faces(true, &mut visible_faces);
    }

    // Tri du fond vers l'avant pour éviter la superposition de faces erronées
    visible_faces.sort_unstable_by(|a, b| {
        a.depth
            .partial_cmp(&b.depth)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if render_mode == MeshRenderMode::Wireframe {
        for face in visible_faces {
            let stroke = egui::Stroke::new(1.0_f32, face.color);
            painter.line_segment([face.points[0], face.points[1]], stroke);
            painter.line_segment([face.points[1], face.points[2]], stroke);
            painter.line_segment([face.points[2], face.points[0]], stroke);
        }
    } else {
        let mut egui_mesh = egui::Mesh::default();
        for face in visible_faces {
            if egui_mesh.vertices.len() >= 60000 {
                painter.add(egui::Shape::Mesh(egui_mesh));
                egui_mesh = egui::Mesh::default();
            }
            let idx = egui_mesh.vertices.len() as u32;
            egui_mesh.vertices.push(egui::epaint::Vertex {
                pos: face.points[0],
                uv: egui::epaint::WHITE_UV,
                color: face.color,
            });
            egui_mesh.vertices.push(egui::epaint::Vertex {
                pos: face.points[1],
                uv: egui::epaint::WHITE_UV,
                color: face.color,
            });
            egui_mesh.vertices.push(egui::epaint::Vertex {
                pos: face.points[2],
                uv: egui::epaint::WHITE_UV,
                color: face.color,
            });
            egui_mesh.add_triangle(idx, idx + 1, idx + 2);
        }
        if !egui_mesh.vertices.is_empty() {
            painter.add(egui::Shape::Mesh(egui_mesh));
        }
    }
}

pub fn render_data_editor_window(
    ctx: &egui::Context,
    state: &mut DataEditorState,
    models: &HashMap<String, DynamicModelDef>,
    model_instances: &HashMap<String, Vec<ModelInstance>>,
    selected_instances: &mut HashSet<Uuid>,
    cached_peers: &[PeerInfo],
    target_peers: &mut HashMap<String, Option<Uuid>>,
    actions: &mut DataEditorAction,
) {
    if !state.is_open {
        return;
    }

    let mut open_flag = state.is_open;

    egui::Window::new("Éditeur de données et collections")
        .id(egui::Id::new("data_editor_window"))
        .open(&mut open_flag)
        .resizable(true)
        .constrain(false)
        .default_size([960.0, 560.0])
        .min_width(400.0)
        .min_height(150.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Gestionnaire avancé des données");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let old_size = state.page_size;
                    egui::ComboBox::from_id_source("page_size_selector")
                        .selected_text(format!("Lignes par page : {}", state.page_size))
                        .show_ui(ui, |ui| {
                            for &s in &[5, 10, 20, 50, 100] {
                                ui.selectable_value(&mut state.page_size, s, format!("{s} lignes"));
                            }
                        });
                    if state.page_size != old_size {
                        state.save();
                    }
                });
            });
            ui.separator();

            let viewer_height = if state.active_3d_mesh.is_some() { 280.0 } else { 0.0 };
            let total_available = ui.available_height();
            let content_height = (total_available - viewer_height).max(180.0);

            ui.horizontal(|ui| {
                ui.set_min_height(content_height);
                ui.vertical(|ui| {
                        ui.set_width(220.0);
                    ui.set_min_height(content_height);
                        ui.strong("Modèles disponibles");
                        ui.add_space(4.0);

                        let mut sorted_models: Vec<_> = models.values().collect();
                        sorted_models.sort_by(|a, b| a.title.cmp(&b.title));

                        ui.horizontal(|ui| {
                            if ui.small_button("Tout cocher").clicked() {
                                for m in &sorted_models {
                                    state.selected_models.insert(m.model_name.clone());
                                }
                                state.save();
                            }
                            if ui.small_button("Tout décocher").clicked() {
                                state.selected_models.clear();
                                state.save();
                            }
                        });
                        ui.separator();

                        let left_scroll_height = (content_height - 60.0).max(120.0);
                        egui::ScrollArea::vertical()
                            .id_source("models_checkbox_scroll")
                            .auto_shrink([false, false])
                            .min_scrolled_height(left_scroll_height)
                            .show(ui, |ui| {
                                if sorted_models.is_empty() {
                                    ui.label("Aucun modèle enregistré.");
                                }
                                for model in sorted_models {
                                    let mut is_checked = state.selected_models.contains(&model.model_name);
                                    let label = format!("{} ({})", model.title, model.model_name);
                                    ui.horizontal(|ui| {
                                        if ui.checkbox(&mut is_checked, label).changed() {
                                            if is_checked {
                                                state.selected_models.insert(model.model_name.clone());
                                            } else {
                                                state.selected_models.remove(&model.model_name);
                                            }
                                            state.save();
                                        }
                                        if ui.small_button("🗑").on_hover_text("Supprimer ce modèle et ses données").clicked() {
                                            actions.delete_models.push(model.model_name.clone());
                                        }
                                    });
                                }
                            });
                });

                ui.separator();

                ui.vertical(|ui| {
                    ui.set_min_height(content_height);
                    if state.selected_models.is_empty() {
                        ui.vertical_centered(|ui| {
                            ui.add_space(40.0);
                            ui.label("Cochez un ou plusieurs modèles dans la liste de gauche pour afficher leurs données.");
                        });
                        return;
                    }

                    let right_scroll_height = content_height.max(150.0);
                    let active_models: Vec<String> = state.selected_models.iter().cloned().collect();
                    let table_target_height = if active_models.len() == 1 {
                        (right_scroll_height - 110.0).max(180.0)
                    } else {
                        (right_scroll_height * 0.55).max(160.0)
                    };

                    egui::ScrollArea::vertical()
                        .id_source("editor_instances_vertical_scroll")
                        .auto_shrink([false, false])
                        .min_scrolled_height(right_scroll_height)
                        .show(ui, |ui| {
                            for model_name in &active_models {
                                let model_opt = models.get(model_name).cloned();
                                let instances = model_instances.get(model_name).cloned().unwrap_or_default();

                                if let Some(model) = model_opt {
                                    ui.group(|ui| {
                                        let total_instances = instances.len();
                                        let current_page = state.get_page(&model.model_name);
                                        let total_pages = if total_instances == 0 {
                                            1
                                        } else {
                                            (total_instances + state.page_size - 1) / state.page_size
                                        };
                                        let valid_page = current_page.min(total_pages.saturating_sub(1));

                                        ui.horizontal(|ui| {
                                            ui.strong(format!("{} [{}]", model.title, model.model_name));
                                            ui.label(format!("— {} enregistrement(s)", total_instances));

                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if ui.button("Suivante ▶").clicked() && valid_page + 1 < total_pages {
                                                    state.set_page(&model.model_name, valid_page + 1);
                                                }
                                                ui.label(format!("Page {} / {}", valid_page + 1, total_pages));
                                                if ui.button("◀ Précédente").clicked() && valid_page > 0 {
                                                    state.set_page(&model.model_name, valid_page - 1);
                                                }
                                            });
                                        });

                                        ui.horizontal(|ui| {
                                            if ui.small_button("Sélectionner la page").clicked() {
                                                let start = valid_page * state.page_size;
                                                for inst in instances.iter().skip(start).take(state.page_size) {
                                                    selected_instances.insert(inst.instance_id);
                                                }
                                            }
                                            if ui.small_button("Désélectionner").clicked() {
                                                for inst in &instances {
                                                    selected_instances.remove(&inst.instance_id);
                                                }
                                            }
                                            if ui.small_button("🗑 Supprimer la sélection").clicked() {
                                                for inst in &instances {
                                                    if selected_instances.contains(&inst.instance_id) {
                                                        actions.delete_instances.push((model.model_name.clone(), inst.instance_id));
                                                    }
                                                }
                                            }
                                            let count_selected = instances
                                                .iter()
                                                .filter(|i| selected_instances.contains(&i.instance_id))
                                                .count();
                                            ui.label(format!("Sélectionnés : {count_selected}"));

                                            if count_selected > 0 {
                                                ui.separator();
                                                let target_entry = target_peers.entry(model.model_name.clone()).or_insert(None);
                                                if let Some(id) = *target_entry {
                                                    if !cached_peers.iter().any(|p| p.id == id) {
                                                        *target_entry = None;
                                                    }
                                                }
                                                let selected_text = target_entry
                                                    .and_then(|id| cached_peers.iter().find(|p| p.id == id))
                                                    .map(|p| format!("{} ({})", p.endpoint, &p.id.to_string()[..6]))
                                                    .unwrap_or_else(|| {
                                                        if cached_peers.is_empty() {
                                                            "Aucun pair connecté".to_string()
                                                        } else {
                                                            "Sélectionner pair".to_string()
                                                        }
                                                    });

                                                egui::ComboBox::from_id_source(format!("editor_peer_combo_{}", model.model_name))
                                                    .selected_text(selected_text)
                                                    .show_ui(ui, |ui| {
                                                        if cached_peers.is_empty() {
                                                            ui.label("Aucun pair disponible");
                                                        } else {
                                                            for peer in cached_peers {
                                                                let label = format!("{} ({})", peer.endpoint, &peer.id.to_string()[..6]);
                                                                ui.selectable_value(target_entry, Some(peer.id), label);
                                                            }
                                                        }
                                                    });

                                                if let Some(target_id) = *target_entry {
                                                    if ui.small_button("Envoyer sélection").clicked() {
                                                        for inst in &instances {
                                                            if selected_instances.contains(&inst.instance_id) {
                                                                actions.send_instances.push((inst.clone(), target_id));
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        });

                                        ui.separator();

                                        let start_idx = valid_page * state.page_size;
                                        let page_instances: Vec<&ModelInstance> = instances
                                            .iter()
                                            .skip(start_idx)
                                            .take(state.page_size)
                                            .collect();

                                        egui::ScrollArea::both()
                                            .id_source(format!("scroll_table_{}", model.model_name))
                                            .auto_shrink([false, false])
                                            .min_scrolled_height(table_target_height)
                                            .show(ui, |ui| {
                                                egui::Grid::new(format!("grid_editor_{}", model.model_name))
                                                    .striped(true)
                                                    .spacing([12.0, 6.0])
                                                    .show(ui, |ui| {
                                                        ui.strong("Sélection");
                                                        ui.strong("ID");
                                                        ui.strong("Date création");
                                                        for field in &model.fields {
                                                            ui.strong(&field.label);
                                                        }
                                                        ui.strong("Action");
                                                        ui.end_row();

                                                        for inst in page_instances {
                                                            let mut is_checked = selected_instances.contains(&inst.instance_id);
                                                            if ui.checkbox(&mut is_checked, "").changed() {
                                                                if is_checked {
                                                                    selected_instances.insert(inst.instance_id);
                                                                } else {
                                                                    selected_instances.remove(&inst.instance_id);
                                                                }
                                                            }

                                                            ui.monospace(&inst.instance_id.to_string()[..8]);
                                                            ui.label(inst.created_at.format("%Y-%m-%d %H:%M").to_string());

                                                            for field in &model.fields {
                                                                let raw_val = inst.data.get(&field.id);
                                                                if field.field_type == "3d_object" || field.id == "3d_object" || field.field_type == "shared_mat" || field.id == "shared_mat" || field.field_type == "sharedMat" {
                                                                    let (obj_p, mtl_p) = extract_obj_and_mtl_paths(raw_val, &inst.data);
                                                                    ui.horizontal(|ui| {
                                                                        if !obj_p.is_empty() {
                                                                            if let Some(mesh) = get_cached_mesh(&obj_p, &mtl_p) {
                                                                                let time_yaw = ui.input(|i| i.time as f32 * 0.7);
                                                                                let preview_resp = render_mesh_3d_preview(
                                                                                    ui,
                                                                                    &mesh,
                                                                                    egui::vec2(54.0, 42.0),
                                                                                    time_yaw,
                                                                                    0.22,
                                                                                    1.0,
                                                                                    state.render_mode,
                                                                                );
                                                                                if preview_resp.on_hover_text("Cliquer pour charger dans la visionneuse 3D").clicked() {
                                                                                    state.load_mesh(&obj_p, &mtl_p);
                                                                                }
                                                                            }
                                                                        }
                                                                        if !obj_p.is_empty() {
                                                                            if ui.small_button("👁 Voir en 3D").clicked() {
                                                                                state.load_mesh(&obj_p, &mtl_p);
                                                                            }
                                                                            let fname = std::path::Path::new(&obj_p).file_name().and_then(|s| s.to_str()).unwrap_or(&obj_p);
                                                                            ui.label(fname);
                                                                        } else {
                                                                            ui.weak("Aucun maillage");
                                                                        }
                                                                    });
                                                                } else {
                                                                    let val = raw_val
                                                                        .and_then(|v| v.as_str())
                                                                        .unwrap_or("-");
                                                                    ui.label(val);
                                                                }
                                                            }
                                                            if ui.small_button("🗑").on_hover_text("Supprimer cet élément et ses fichiers 3D").clicked() {
                                                                actions.delete_instances.push((model.model_name.clone(), inst.instance_id));
                                                            }
                                                            ui.end_row();
                                                        }
                                                    });
                                            });
                                    });
                                    ui.add_space(8.0);
                                }
                            }
                        });
                });
            });

            if let Some(mesh) = state.active_3d_mesh.clone() {
                ui.separator();
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Visionneuse 3D");
                        let stem = std::path::Path::new(&mesh.obj_path)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&mesh.obj_path);
                        ui.label(format!("Objet : {stem}"));
                        ui.small(format!("({} sommets, {} faces)", mesh.vertices.len(), mesh.faces.len()));

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            egui::ComboBox::from_id_source("mesh_render_mode_selector")
                                .selected_text(match state.render_mode {
                                    MeshRenderMode::Faces => "Faces",
                                    MeshRenderMode::Wireframe => "Fil de fer",
                                    MeshRenderMode::Vertices => "Sommets",
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut state.render_mode, MeshRenderMode::Faces, "Faces");
                                    ui.selectable_value(&mut state.render_mode, MeshRenderMode::Wireframe, "Fil de fer");
                                    ui.selectable_value(&mut state.render_mode, MeshRenderMode::Vertices, "Sommets");
                                });
                            if ui.button("Fermer la vue").clicked() {
                                state.active_3d_mesh = None;
                            }
                            if ui.button("Réinitialiser caméra").clicked() {
                                state.viewer_yaw = 0.0;
                                state.viewer_pitch = 0.0;
                                state.viewer_zoom = 1.0;
                            }
                        });
                    });

                    ui.horizontal(|ui| {
                        render_mesh_3d_canvas(
                            ui,
                            &mesh,
                            &mut state.viewer_yaw,
                            &mut state.viewer_pitch,
                            &mut state.viewer_zoom,
                            state.render_mode,
                        );
                        ui.vertical(|ui| {
                            ui.label(format!("Fichier OBJ : {}", mesh.obj_path));
                            ui.label(format!("Fichier MTL : {}", mesh.mtl_path));
                        });
                    });
                });
            }
        });

    if state.is_open != open_flag {
        state.is_open = open_flag;
        state.save();
    }
}