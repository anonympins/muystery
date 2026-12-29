use crate::data_editor::{render_data_editor_window, DataEditorAction, DataEditorState};
use crate::llm::{
    load_secret_from_vault, save_secret_to_vault, LlmEngine, LlmOutput, ModelLoadingState, UiNode,
    VAULT_DEEPSEEK_KEY,
};
use crate::llm_rules::RULE_INSTANCE_INJECTION;
use crate::model::{
    compute_protocol_state_hash, compute_sha256, DirectMessage, DynamicModelDef, FormFieldDef,
    MessagePriority, ModelInstance, ModelSyncPayload, PeerInfo, ResourceBundle,
};

use crate::node::MAX_SUSPICION_THRESHOLD;
use eframe::egui;
use eframe::egui_wgpu::wgpu;
use eframe::egui_wgpu::wgpu::util::DeviceExt;
use fast_surface_nets::ndshape::{ConstShape, ConstShape3u32};
use fast_surface_nets::{surface_nets, SurfaceNetsBuffer};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

const USERNAME_FILE: &str = "local_username.txt";
const WORLD_SEED_FILE: &str = "world_seed.txt";

pub const TRIPOSR_MODEL_URL: &str = "https://github.com/anonympins/muystery/raw/refs/heads/main/models/triposr_triplane.onnx";
pub const TRIPOSR_MODEL_PATH: &str = "models/triposr_triplane.onnx";

pub static WORLD_SEED: AtomicI64 = AtomicI64::new(1337);

pub fn set_world_seed(seed_str: &str) -> i64 {
    let seed_num = if let Ok(n) = seed_str.trim().parse::<i64>() {
        n
    } else {
        let mut h = 0x123456789abcdef_i64;
        for b in seed_str.trim().bytes() {
            h = h.wrapping_mul(31).wrapping_add(b as i64);
        }
        h
    };
    WORLD_SEED.store(seed_num, Ordering::Relaxed);
    seed_num
}

pub fn get_world_seed_offset() -> [f32; 2] {
    let s = WORLD_SEED.load(Ordering::Relaxed);
    let ox = (((s.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) % 100000) as f32;
    let oz = (((s.wrapping_mul(214013).wrapping_add(2531011)) >> 16) % 100000) as f32;
    [ox, oz]
}

pub fn count_words_in_username(username: &str) -> usize {
    username
        .split(|c: char| c.is_whitespace() || c == '-' || c == '_')
        .filter(|w| !w.is_empty())
        .count()
}

#[derive(Clone, Debug)]
pub struct Dragged3DAsset {
    pub label: String,
    pub obj_path: String,
    pub mtl_path: String,
    pub source_id: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    User,
    Assistant,
    Log,
}

#[derive(Clone, Debug)]
pub struct ChatEntry {
    pub timestamp: String,
    pub role: ChatRole,
    pub message: String,
    pub json_payload: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ActiveFormField {
    pub id: String,
    pub label: String,
    pub field_type: String,
    pub options: Vec<String>,
    pub required: bool,
    pub value: String,
}

#[derive(Clone, Debug)]
pub struct ActiveForm {
    pub model_name: String,
    pub title: String,
    pub fields: Vec<ActiveFormField>,
}

#[derive(Clone, Debug)]
pub struct TripoSrResult {
    pub message: String,
    pub object_id: String,
    pub label: String,
    pub obj_path: String,
    pub mtl_path: String,
    pub model_name: Option<String>,
    pub data: Option<serde_json::Map<String, serde_json::Value>>,
    pub collider: Option<CoarseMeshCollider>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Isometric,
    FirstPerson,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GizmoMode {
    Translate,
    Rotate,
    Scale,
}

/// Preuve d'action vérifiable transmise sur le réseau P2P
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VerifiedActionProof {
    pub actor_id: Uuid,
    pub actor_pos: [f32; 3],
    pub sequence: u64,
    pub timestamp_millis: u64,
    pub state_hash: [u8; 32],
}

fn compute_next_action_hash(
    prev_hash: &[u8; 32],
    actor_id: &Uuid,
    sequence: u64,
    timestamp_millis: u64,
    actor_pos: [f32; 3],
    target_pos: [f32; 3],
    op_byte: u8,
) -> [u8; 32] {
    let mut data = Vec::with_capacity(32 + 16 + 8 + 8 + 12 + 12 + 1);
    data.extend_from_slice(prev_hash);
    data.extend_from_slice(actor_id.as_bytes());
    data.extend_from_slice(&sequence.to_le_bytes());
    data.extend_from_slice(&timestamp_millis.to_le_bytes());
    for c in &actor_pos {
        data.extend_from_slice(&c.to_le_bytes());
    }
    for c in &target_pos {
        data.extend_from_slice(&c.to_le_bytes());
    }
    data.push(op_byte);
    compute_sha256(&data)
}

/// Vérifie si deux coordonnées spatiales 3D appartiennent à des chunks contigus
#[inline]
pub fn are_chunks_neighbors(pos_a: [f32; 3], pos_b: [f32; 3]) -> bool {
    let chunk_a_x = (pos_a[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
    let chunk_a_z = (pos_a[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
    let chunk_b_x = (pos_b[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
    let chunk_b_z = (pos_b[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
    (chunk_a_x - chunk_b_x).abs() <= 1 && (chunk_a_z - chunk_b_z).abs() <= 1
}

/// Coffre-fort mathématique validant la contiguïté spatiale, la cinématique et la chaîne d'état
#[derive(Clone, Debug)]
pub struct SpatialActionVault {
    pub last_actor_pos: Option<[f32; 3]>,
    pub last_action_pos: [f32; 3],
    pub last_action_time: std::time::Instant,
    pub last_timestamp_millis: u64,
    pub sequence: u64,
    pub state_hash: [u8; 32],
    pub max_reach_distance: f32,
    pub min_action_interval_millis: u128,
    pub max_velocity: f32,
}

impl SpatialActionVault {
    pub fn new(max_reach_distance: f32, min_action_interval_millis: u128) -> Self {
        Self {
            last_actor_pos: None,
            last_action_pos: [0.0, 0.0, 0.0],
            last_action_time: std::time::Instant::now() - std::time::Duration::from_secs(10),
            last_timestamp_millis: 0,
            sequence: 0,
            state_hash: [0u8; 32],
            max_reach_distance,
            min_action_interval_millis,
            max_velocity: 35.0,
        }
    }

    pub fn new_for_peer(max_reach_distance: f32, min_action_interval_millis: u128, max_velocity: f32) -> Self {
        Self {
            last_actor_pos: None,
            last_action_pos: [0.0, 0.0, 0.0],
            last_action_time: std::time::Instant::now() - std::time::Duration::from_secs(10),
            last_timestamp_millis: 0,
            sequence: 0,
            state_hash: [0u8; 32],
            max_reach_distance,
            min_action_interval_millis,
            max_velocity,
        }
    }

    /// Valide une action locale et scelle une nouvelle preuve cryptographique
    pub fn validate_and_record(
        &mut self,
        actor_id: Uuid,
        player_pos: [f32; 3],
        target_pos: [f32; 3],
        op: TerrainOpKind,
    ) -> Result<VerifiedActionProof, &'static str> {
        let now = std::time::Instant::now();
        if now.duration_since(self.last_action_time).as_millis() < self.min_action_interval_millis {
            return Err("Cadence d'action trop rapide (protection anti-flood)");
        }

        let dx = target_pos[0] - player_pos[0];
        let dy = target_pos[1] - player_pos[1];
        let dz = target_pos[2] - player_pos[2];
        let distance_sq = dx * dx + dy * dy + dz * dz;

        if distance_sq > self.max_reach_distance * self.max_reach_distance {
            return Err("Action hors de portée spatiale de l'utilisateur");
        }

        if !are_chunks_neighbors(player_pos, target_pos) {
            return Err("Action géologique hors du voisinage immédiat du personnage");
        }

        let now_millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        self.sequence += 1;
        let op_byte = match op {
            TerrainOpKind::Dig => 0,
            TerrainOpKind::Fill => 1,
        };

        let next_hash = compute_next_action_hash(
            &self.state_hash,
            &actor_id,
            self.sequence,
            now_millis,
            player_pos,
            target_pos,
            op_byte,
        );

        self.last_actor_pos = Some(player_pos);
        self.last_action_pos = target_pos;
        self.last_action_time = now;
        self.last_timestamp_millis = now_millis;
        self.state_hash = next_hash;

        Ok(VerifiedActionProof {
            actor_id,
            actor_pos: player_pos,
            sequence: self.sequence,
            timestamp_millis: now_millis,
            state_hash: next_hash,
        })
    }

    /// Vérifie formellement une action reçue depuis un pair P2P
    pub fn verify_and_record(
        &mut self,
        sender_id: Uuid,
        proof: &VerifiedActionProof,
        target_pos: [f32; 3],
        op: TerrainOpKind,
    ) -> Result<(), &'static str> {
        if proof.actor_id != sender_id {
            return Err("Identité de l'auteur non conforme à l'émetteur du paquet");
        }

        let expected_sequence = self.sequence + 1;
        if proof.sequence != expected_sequence {
            return Err("Séquence d'action discontinue ou réémise (progression unitaire stricte requise)");
        }

        let dx = target_pos[0] - proof.actor_pos[0];
        let dy = target_pos[1] - proof.actor_pos[1];
        let dz = target_pos[2] - proof.actor_pos[2];
        let distance_sq = dx * dx + dy * dy + dz * dz;

        let max_dist = self.max_reach_distance * 1.15;
        if distance_sq > max_dist * max_dist {
            return Err("Action géologique hors de portée euclidienne");
        }

        if !are_chunks_neighbors(proof.actor_pos, target_pos) {
            return Err("Action géologique du pair hors du voisinage immédiat de sa position");
        }

        let now = std::time::Instant::now();
        let elapsed_millis = now.duration_since(self.last_action_time).as_millis();
        if self.sequence > 0 && elapsed_millis < self.min_action_interval_millis {
            return Err("Cadence d'actions du pair trop rapide (flood)");
        }

        if let Some(last_pos) = self.last_actor_pos {
            let dt_secs = (elapsed_millis as f32) / 1000.0;
            if dt_secs > 0.001 {
                let mx = proof.actor_pos[0] - last_pos[0];
                let my = proof.actor_pos[1] - last_pos[1];
                let mz = proof.actor_pos[2] - last_pos[2];
                let move_dist = (mx * mx + my * my + mz * mz).sqrt();
                if move_dist / dt_secs > self.max_velocity {
                    return Err("Vitesse de déplacement suspecte / téléportation anormale");
                }
            }
        }

        let op_byte = match op {
            TerrainOpKind::Dig => 0,
            TerrainOpKind::Fill => 1,
        };

        let expected_hash = compute_next_action_hash(
            &self.state_hash,
            &proof.actor_id,
            proof.sequence,
            proof.timestamp_millis,
            proof.actor_pos,
            target_pos,
            op_byte,
        );

        if proof.state_hash != expected_hash {
            return Err("Empreinte cryptographique de transition invalide ou corrompue");
        }

        self.last_actor_pos = Some(proof.actor_pos);
        self.last_action_pos = target_pos;
        self.last_action_time = now;
        self.last_timestamp_millis = proof.timestamp_millis;
        self.sequence = proof.sequence;
        self.state_hash = proof.state_hash;

        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ScenePlacedObject {
    pub id: String,
    pub label: String,
    pub position: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
    pub obj_path: Option<String>,
    pub mtl_path: Option<String>,
    pub collider: Option<CoarseMeshCollider>,
}

/// Collider topologique coarse extrait pour la simulation physique et la gravité
#[derive(Clone, Debug)]
pub struct CoarseMeshCollider {
    pub local_min: [f32; 3],
    pub local_max: [f32; 3],
    pub triangles: Vec<[[f32; 3]; 3]>,
}

impl CoarseMeshCollider {
    pub fn from_mesh(mesh: &crate::data_editor::Mesh3DData) -> Self {
        if mesh.vertices.is_empty() {
            return Self {
                local_min: [0.0; 3],
                local_max: [0.0; 3],
                triangles: Vec::new(),
            };
        }

        let mut local_min = [f32::MAX; 3];
        let mut local_max = [f32::MIN; 3];
        for v in &mesh.vertices {
            for k in 0..3 {
                local_min[k] = local_min[k].min(v[k]);
                local_max[k] = local_max[k].max(v[k]);
            }
        }

        let mut triangles = Vec::with_capacity(mesh.faces.len());
        for face in &mesh.faces {
            let (i0, i1, i2) = (face[0], face[1], face[2]);
            if i0 < mesh.vertices.len() && i1 < mesh.vertices.len() && i2 < mesh.vertices.len() {
                triangles.push([mesh.vertices[i0], mesh.vertices[i1], mesh.vertices[i2]]);
            }
        }

        Self { local_min, local_max, triangles }
    }

    pub fn from_triangle_mesh(mesh: &crate::tsr::TriangleMesh) -> Self {
        if mesh.vertices.is_empty() {
            return Self {
                local_min: [0.0; 3],
                local_max: [0.0; 3],
                triangles: Vec::new(),
            };
        }

        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in &mesh.vertices {
            for i in 0..3 {
                if v.position[i] < min[i] { min[i] = v.position[i]; }
                if v.position[i] > max[i] { max[i] = v.position[i]; }
            }
        }
        let center = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]).max(1e-5);
        let scale = 1.8 / extent;

        let normalized_vertices: Vec<[f32; 3]> = mesh
            .vertices
            .iter()
            .map(|v| {
                [
                    (v.position[0] - center[0]) * scale,
                    (v.position[1] - center[1]) * scale,
                    (v.position[2] - center[2]) * scale,
                ]
            })
            .collect();

        let mut local_min = [f32::MAX; 3];
        let mut local_max = [f32::MIN; 3];
        for v in &normalized_vertices {
            for k in 0..3 {
                local_min[k] = local_min[k].min(v[k]);
                local_max[k] = local_max[k].max(v[k]);
            }
        }

        let mut triangles = Vec::with_capacity(mesh.faces.len());
        for face in &mesh.faces {
            let (i0, i1, i2) = (face[0] as usize, face[1] as usize, face[2] as usize);
            if i0 < normalized_vertices.len() && i1 < normalized_vertices.len() && i2 < normalized_vertices.len() {
                triangles.push([
                    normalized_vertices[i0],
                    normalized_vertices[i1],
                    normalized_vertices[i2],
                ]);
            }
        }

        Self { local_min, local_max, triangles }
    }
}

impl ScenePlacedObject {
    pub fn ensure_collider(&mut self) {
        if self.collider.is_some() {
            return;
        }
        if let (Some(ref op), Some(ref mp)) = (&self.obj_path, &self.mtl_path) {
            if let Some(mesh) = crate::data_editor::get_cached_mesh(op, mp) {
                self.collider = Some(CoarseMeshCollider::from_mesh(&mesh));
            }
        }
    }

    pub fn sample_top_height(&self, world_x: f32, world_z: f32) -> Option<f32> {
        self.sample_floor_height(world_x, world_z, None)
    }

    pub fn sample_all_heights(&self, world_x: f32, world_z: f32) -> Vec<f32> {
        let Some(collider) = self.collider.as_ref() else {
            return Vec::new();
        };
        let dx = world_x - self.position[0];
        let dz = world_z - self.position[2];
        let (sy, cy) = (-self.rotation[1]).sin_cos();
        let rx = dx * cy - dz * sy;
        let rz = dx * sy + dz * cy;
        let sc = [self.scale[0].max(1e-4), self.scale[1].max(1e-4), self.scale[2].max(1e-4)];
        let lx = rx / sc[0];
        let lz = rz / sc[2];

        if lx < collider.local_min[0] || lx > collider.local_max[0] || lz < collider.local_min[2] || lz > collider.local_max[2] {
            return Vec::new();
        }

        let mut heights = Vec::new();
        for tri in &collider.triangles {
            let [a, b, c] = *tri;
            let min_x = a[0].min(b[0]).min(c[0]) - 0.02;
            let max_x = a[0].max(b[0]).max(c[0]) + 0.02;
            if lx < min_x || lx > max_x {
                continue;
            }
            let min_z = a[2].min(b[2]).min(c[2]) - 0.02;
            let max_z = a[2].max(b[2]).max(c[2]) + 0.02;
            if lz < min_z || lz > max_z {
                continue;
            }
            let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
            if det.abs() > 1e-6 {
                let w_a = ((b[2] - c[2]) * (lx - c[0]) + (c[0] - b[0]) * (lz - c[2])) / det;
                let w_b = ((c[2] - a[2]) * (lx - c[0]) + (a[0] - c[0]) * (lz - c[2])) / det;
                let w_c = 1.0 - w_a - w_b;
                if w_a >= -0.02 && w_b >= -0.02 && w_c >= -0.02 {
                    let local_y = w_a * a[1] + w_b * b[1] + w_c * c[1];
                    let world_y = self.position[1] + local_y * sc[1];
                    heights.push(world_y);
                }
            }
        }
        heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        heights.dedup_by(|a, b| (*a - *b).abs() < 0.03);
        heights
    }

    pub fn sample_floor_height(&self, world_x: f32, world_z: f32, ref_feet_y: Option<f32>) -> Option<f32> {
        let heights = self.sample_all_heights(world_x, world_z);
        if heights.is_empty() {
            return None;
        }

        if let Some(target_feet) = ref_feet_y {
            let candidate_floors: Vec<f32> = heights
                .iter()
                .copied()
                .filter(|&h| h <= target_feet + 0.85 && h >= target_feet - 3.8)
                .collect();

            if candidate_floors.is_empty() {
                let below: Vec<f32> = heights.iter().copied().filter(|&h| h <= target_feet + 0.35).collect();
                if let Some(&floor) = below.last() {
                    return Some(floor);
                }
                return heights.first().copied();
            }

            let floor_below = candidate_floors
                .iter()
                .copied()
                .filter(|&h| h <= target_feet + 0.25)
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

            if let Some(floor) = floor_below {
                return Some(floor);
            }

            candidate_floors
                .into_iter()
                .min_by(|a, b| (a - target_feet).abs().partial_cmp(&(b - target_feet).abs()).unwrap_or(std::cmp::Ordering::Equal))
        } else {
            heights.last().copied()
        }
    }

    pub fn sample_ceiling_height(&self, world_x: f32, world_z: f32, min_y: f32) -> Option<f32> {
        let heights = self.sample_all_heights(world_x, world_z);
        heights.into_iter().find(|&h| h >= min_y)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailDrawerTab {
    ObjectGallery,
    Models,
    Peers,
    Generation,
    Layers,
    QuicStreams,
    Essences,
    Settings,
}

const SPIRITUAL_INVENTORY_FILE: &str = "spiritual_inventory.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RareEssenceKind {
    // Éléments telluriques classiques
    Celestial,
    Amber,
    Amethyst,
    Emerald,
    Ignis,
    // Quartz & calcédoines
    Ametrine,
    Citrine,
    RoseQuartz,
    SmokyQuartz,
    Agate,
    Aventurine,
    Chalcedony,
    Chrysoprase,
    Carnelian,
    Jasper,
    TigerEye,
    Onyx,
    // Bleues & vertes
    Aquamarine,
    Amazonite,
    Apatite,
    Chrysocolla,
    Iolite,
    Larimar,
    Peridot,
    Prehnite,
    Sodalite,
    Tanzanite,
    Turquoise,
    // Roses, rouges & violettes
    Garnet,
    Kunzite,
    Morganite,
    Rhodochrosite,
    Rhodonite,
    Spinel,
    Tourmaline,
    // Éclat, reflets & contrastes
    Alexandrite,
    Labradorite,
    LapisLazuli,
    Malachite,
    Obsidian,
    Opal,
    Moonstone,
    Sunstone,
    Topaz,
    Zircon,
    // Matières organiques
    Coral,
    MotherOfPearl,
    Pearl,
}

impl RareEssenceKind {
    pub fn display_name(&self) -> &'static str {
        match self {
            RareEssenceKind::Celestial => "Essence céleste",
            RareEssenceKind::Amber => "Ambre",
            RareEssenceKind::Amethyst => "Améthyste",
            RareEssenceKind::Emerald => "Émeraude",
            RareEssenceKind::Ignis => "Essence ignée",
            RareEssenceKind::Ametrine => "Amétrine",
            RareEssenceKind::Citrine => "Citrine",
            RareEssenceKind::RoseQuartz => "Quartz rose",
            RareEssenceKind::SmokyQuartz => "Quartz fumé",
            RareEssenceKind::Agate => "Agate",
            RareEssenceKind::Aventurine => "Aventurine",
            RareEssenceKind::Chalcedony => "Calcédoine",
            RareEssenceKind::Chrysoprase => "Chrysoprase",
            RareEssenceKind::Carnelian => "Cornaline",
            RareEssenceKind::Jasper => "Jaspe",
            RareEssenceKind::TigerEye => "Œil-de-tigre",
            RareEssenceKind::Onyx => "Onyx",
            RareEssenceKind::Aquamarine => "Aigue-marine",
            RareEssenceKind::Amazonite => "Amazonite",
            RareEssenceKind::Apatite => "Apatite",
            RareEssenceKind::Chrysocolla => "Chrysocolle",
            RareEssenceKind::Iolite => "Iolite (cordiérite)",
            RareEssenceKind::Larimar => "Larimar",
            RareEssenceKind::Peridot => "Péridot",
            RareEssenceKind::Prehnite => "Prehnite",
            RareEssenceKind::Sodalite => "Sodalite",
            RareEssenceKind::Tanzanite => "Tanzanite",
            RareEssenceKind::Turquoise => "Turquoise",
            RareEssenceKind::Garnet => "Grenat",
            RareEssenceKind::Kunzite => "Kunzite",
            RareEssenceKind::Morganite => "Morganite",
            RareEssenceKind::Rhodochrosite => "Rhodochrosite",
            RareEssenceKind::Rhodonite => "Rhodonite",
            RareEssenceKind::Spinel => "Spinelle",
            RareEssenceKind::Tourmaline => "Tourmaline",
            RareEssenceKind::Alexandrite => "Alexandrite",
            RareEssenceKind::Labradorite => "Labradorite",
            RareEssenceKind::LapisLazuli => "Lapis-lazuli",
            RareEssenceKind::Malachite => "Malachite",
            RareEssenceKind::Obsidian => "Obsidienne",
            RareEssenceKind::Opal => "Opale",
            RareEssenceKind::Moonstone => "Pierre de lune",
            RareEssenceKind::Sunstone => "Pierre de soleil",
            RareEssenceKind::Topaz => "Topaze",
            RareEssenceKind::Zircon => "Zircon",
            RareEssenceKind::Coral => "Corail",
            RareEssenceKind::MotherOfPearl => "Nacre",
            RareEssenceKind::Pearl => "Perle",
        }
    }

    pub fn family_name(&self) -> &'static str {
        match self {
            RareEssenceKind::Celestial | RareEssenceKind::Ignis => "Forces telluriques & astrales",
            RareEssenceKind::Amethyst
            | RareEssenceKind::Ametrine
            | RareEssenceKind::Citrine
            | RareEssenceKind::RoseQuartz
            | RareEssenceKind::SmokyQuartz
            | RareEssenceKind::Agate
            | RareEssenceKind::Aventurine
            | RareEssenceKind::Chalcedony
            | RareEssenceKind::Chrysoprase
            | RareEssenceKind::Carnelian
            | RareEssenceKind::Jasper
            | RareEssenceKind::TigerEye
            | RareEssenceKind::Onyx => "Quartz & calcédoines",
            RareEssenceKind::Aquamarine
            | RareEssenceKind::Amazonite
            | RareEssenceKind::Apatite
            | RareEssenceKind::Chrysocolla
            | RareEssenceKind::Iolite
            | RareEssenceKind::Larimar
            | RareEssenceKind::Peridot
            | RareEssenceKind::Prehnite
            | RareEssenceKind::Sodalite
            | RareEssenceKind::Tanzanite
            | RareEssenceKind::Turquoise
            | RareEssenceKind::Emerald => "Pierres bleues & vertes",
            RareEssenceKind::Garnet
            | RareEssenceKind::Kunzite
            | RareEssenceKind::Morganite
            | RareEssenceKind::Rhodochrosite
            | RareEssenceKind::Rhodonite
            | RareEssenceKind::Spinel
            | RareEssenceKind::Tourmaline => "Pierres roses, rouges & violettes",
            RareEssenceKind::Alexandrite
            | RareEssenceKind::Labradorite
            | RareEssenceKind::LapisLazuli
            | RareEssenceKind::Malachite
            | RareEssenceKind::Obsidian
            | RareEssenceKind::Opal
            | RareEssenceKind::Moonstone
            | RareEssenceKind::Sunstone
            | RareEssenceKind::Topaz
            | RareEssenceKind::Zircon => "Éclat, reflets & contrastes",
            RareEssenceKind::Amber
            | RareEssenceKind::Coral
            | RareEssenceKind::MotherOfPearl
            | RareEssenceKind::Pearl => "Matières organiques gemmologiques",
        }
    }

    pub fn orb_yield(&self) -> usize {
        match self {
            RareEssenceKind::Celestial | RareEssenceKind::Ignis => 2,
            RareEssenceKind::Alexandrite
            | RareEssenceKind::Tanzanite
            | RareEssenceKind::Spinel
            | RareEssenceKind::Larimar
            | RareEssenceKind::Opal => 6,
            RareEssenceKind::Emerald
            | RareEssenceKind::Tourmaline
            | RareEssenceKind::LapisLazuli
            | RareEssenceKind::Topaz
            | RareEssenceKind::Aquamarine => 5,
            _ => 4,
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            RareEssenceKind::Celestial => "Vibration éthérée des hauteurs astrales imprégnée dans la roche",
            RareEssenceKind::Amber => "Résine d'arbres préhistoriques fossilisée et chargée d'histoire",
            RareEssenceKind::Amethyst => "Quartz violet cristallisé sous irradiation tellurique naturelle",
            RareEssenceKind::Emerald => "Énergie tellurique vitale issue des premières couches fertiles",
            RareEssenceKind::Ignis => "Fragment incandescent conservant la chaleur primordiale du noyau",
            RareEssenceKind::Ametrine => "Symbiose rare d'améthyste violette et de citrine solaire",
            RareEssenceKind::Citrine => "Variété dorée de quartz chauffée naturellement par le socle rocheux",
            RareEssenceKind::RoseQuartz => "Cristallisation translucide aux délicates teintes rosées",
            RareEssenceKind::SmokyQuartz => "Quartz teinté par la radioactivité naturelle des granites",
            RareEssenceKind::Agate => "Calcédoine rubanée aux strates concentriques microcristallines",
            RareEssenceKind::Aventurine => "Quartz scintillant constellé d'inclusions de mica vert",
            RareEssenceKind::Chalcedony => "Forme fibreuse de silice cryptocristalline aux teintes douces",
            RareEssenceKind::Chrysoprase => "Calcédoine vert pomme imprégnée de silicate de nickel",
            RareEssenceKind::Carnelian => "Variété d'agate rouge feu colorée par les oxydes de fer",
            RareEssenceKind::Jasper => "Silice sédimentaire opaque aux riches motifs telluriques",
            RareEssenceKind::TigerEye => "Quartz chatoyant fibro-radié aux reflets d'or et de bronze",
            RareEssenceKind::Onyx => "Calcédoine rubanée au noir profond et lustré",
            RareEssenceKind::Aquamarine => "Béryl bleu diaphane évoquant la pureté des eaux profondes",
            RareEssenceKind::Amazonite => "Feldspath potassique aux nuances turquoise d'oasis",
            RareEssenceKind::Apatite => "Phosphate fluoré étincelant aux bleus néon vibrants",
            RareEssenceKind::Chrysocolla => "Silicate hydraté de cuivre aux tourbillons bleus et verts",
            RareEssenceKind::Iolite => "Cordiérite pléochroïque oscillant du bleu saphir au violet fumé",
            RareEssenceKind::Larimar => "Pectolite bleu ciel volcanique endémique et vaporeuse",
            RareEssenceKind::Peridot => "Olivine gemme issue du manteau supérieur de la croûte",
            RareEssenceKind::Prehnite => "Silicate vert tilleul aux concrétions translucides",
            RareEssenceKind::Sodalite => "Feldspathoïde bleu royal marbré de calcite blanche",
            RareEssenceKind::Tanzanite => "Zoïsite trichroïque bleu-indigo découverte aux pieds du volcan",
            RareEssenceKind::Turquoise => "Phosphate alumineux de cuivre aux teintes célestes azurées",
            RareEssenceKind::Garnet => "Nésosilicate rouge grenat cristallisé en dodécaèdres parfaits",
            RareEssenceKind::Kunzite => "Spodumène rose violacé pléochroïque d'une grande limpidité",
            RareEssenceKind::Morganite => "Béryl rose pêche nommé en hommage aux mécènes de gemmes",
            RareEssenceKind::Rhodochrosite => "Carbonate de manganèse rose framboise à zonage rubané",
            RareEssenceKind::Rhodonite => "Inosilicate rose carmin rehaussé de dendrites d'oxyde noir",
            RareEssenceKind::Spinel => "Oxyde cristallin éclatant à la réfraction ardente",
            RareEssenceKind::Tourmaline => "Borosilicate complexe aux prismes polychromes étincelants",
            RareEssenceKind::Alexandrite => "Chrysobéryl caméléon vert au jour et pourpre sous la lampe",
            RareEssenceKind::Labradorite => "Feldspath à labradorescence bleutée irisée comme une aurore",
            RareEssenceKind::LapisLazuli => "Roche métamorphique outremer semée d'étoiles de pyrite dorée",
            RareEssenceKind::Malachite => "Carbonate basique de cuivre aux cernes de croissance émeraudes",
            RareEssenceKind::Obsidian => "Verre volcanique vitreux né du refroidissement soudain du magma",
            RareEssenceKind::Opal => "Silice hydratée diffractant la lumière en feux multicolores",
            RareEssenceKind::Moonstone => "Feldspath adulaire baigné d'un chatoiement bleuâtre lunaire",
            RareEssenceKind::Sunstone => "Oligoclase miroitant d'éclats scintillants d'hématite",
            RareEssenceKind::Topaz => "Nésosilicate fluoré à la dureté remarquable et à l'éclat solaire",
            RareEssenceKind::Zircon => "Plus ancien minéral de la Terre à la brillance adamantine",
            RareEssenceKind::Coral => "Squelette calcaire rouge façonné par les colonies récifales",
            RareEssenceKind::MotherOfPearl => "Revêtement biominéral irisé tapissant l'intérieur des coquilles",
            RareEssenceKind::Pearl => "Concrétion sphérique soyeuse secrétée par les mollusques nacriers",
        }
    }

    pub fn color(&self) -> egui::Color32 {
        match self {
            RareEssenceKind::Celestial => egui::Color32::from_rgb(73, 215, 244),
            RareEssenceKind::Amber => egui::Color32::from_rgb(255, 170, 30),
            RareEssenceKind::Amethyst => egui::Color32::from_rgb(165, 80, 225),
            RareEssenceKind::Emerald => egui::Color32::from_rgb(63, 229, 108),
            RareEssenceKind::Ignis => egui::Color32::from_rgb(255, 85, 85),
            RareEssenceKind::Ametrine => egui::Color32::from_rgb(210, 135, 195),
            RareEssenceKind::Citrine => egui::Color32::from_rgb(240, 190, 40),
            RareEssenceKind::RoseQuartz => egui::Color32::from_rgb(248, 180, 200),
            RareEssenceKind::SmokyQuartz => egui::Color32::from_rgb(145, 118, 98),
            RareEssenceKind::Agate => egui::Color32::from_rgb(215, 165, 125),
            RareEssenceKind::Aventurine => egui::Color32::from_rgb(78, 185, 120),
            RareEssenceKind::Chalcedony => egui::Color32::from_rgb(168, 198, 228),
            RareEssenceKind::Chrysoprase => egui::Color32::from_rgb(112, 222, 124),
            RareEssenceKind::Carnelian => egui::Color32::from_rgb(238, 98, 42),
            RareEssenceKind::Jasper => egui::Color32::from_rgb(188, 78, 58),
            RareEssenceKind::TigerEye => egui::Color32::from_rgb(198, 142, 38),
            RareEssenceKind::Onyx => egui::Color32::from_rgb(52, 54, 62),
            RareEssenceKind::Aquamarine => egui::Color32::from_rgb(118, 224, 248),
            RareEssenceKind::Amazonite => egui::Color32::from_rgb(82, 208, 184),
            RareEssenceKind::Apatite => egui::Color32::from_rgb(42, 178, 238),
            RareEssenceKind::Chrysocolla => egui::Color32::from_rgb(58, 194, 174),
            RareEssenceKind::Iolite => egui::Color32::from_rgb(102, 114, 210),
            RareEssenceKind::Larimar => egui::Color32::from_rgb(105, 212, 242),
            RareEssenceKind::Peridot => egui::Color32::from_rgb(164, 218, 52),
            RareEssenceKind::Prehnite => egui::Color32::from_rgb(184, 228, 124),
            RareEssenceKind::Sodalite => egui::Color32::from_rgb(52, 88, 188),
            RareEssenceKind::Tanzanite => egui::Color32::from_rgb(88, 78, 220),
            RareEssenceKind::Turquoise => egui::Color32::from_rgb(68, 214, 214),
            RareEssenceKind::Garnet => egui::Color32::from_rgb(178, 32, 48),
            RareEssenceKind::Kunzite => egui::Color32::from_rgb(228, 164, 224),
            RareEssenceKind::Morganite => egui::Color32::from_rgb(248, 184, 164),
            RareEssenceKind::Rhodochrosite => egui::Color32::from_rgb(238, 84, 124),
            RareEssenceKind::Rhodonite => egui::Color32::from_rgb(208, 108, 128),
            RareEssenceKind::Spinel => egui::Color32::from_rgb(228, 48, 74),
            RareEssenceKind::Tourmaline => egui::Color32::from_rgb(198, 74, 144),
            RareEssenceKind::Alexandrite => egui::Color32::from_rgb(124, 174, 144),
            RareEssenceKind::Labradorite => egui::Color32::from_rgb(84, 148, 178),
            RareEssenceKind::LapisLazuli => egui::Color32::from_rgb(38, 78, 188),
            RareEssenceKind::Malachite => egui::Color32::from_rgb(48, 164, 94),
            RareEssenceKind::Obsidian => egui::Color32::from_rgb(42, 44, 52),
            RareEssenceKind::Opal => egui::Color32::from_rgb(224, 234, 248),
            RareEssenceKind::Moonstone => egui::Color32::from_rgb(214, 228, 248),
            RareEssenceKind::Sunstone => egui::Color32::from_rgb(244, 144, 64),
            RareEssenceKind::Topaz => egui::Color32::from_rgb(252, 198, 64),
            RareEssenceKind::Zircon => egui::Color32::from_rgb(218, 124, 74),
            RareEssenceKind::Coral => egui::Color32::from_rgb(244, 94, 78),
            RareEssenceKind::MotherOfPearl => egui::Color32::from_rgb(238, 234, 228),
            RareEssenceKind::Pearl => egui::Color32::from_rgb(248, 244, 238),
        }
    }

    pub fn all_variants() -> &'static [RareEssenceKind] {
        &[
            // 6 orbes
            RareEssenceKind::Alexandrite,
            RareEssenceKind::Tanzanite,
            RareEssenceKind::Spinel,
            RareEssenceKind::Larimar,
            RareEssenceKind::Opal,
            // 5 orbes
            RareEssenceKind::Emerald,
            RareEssenceKind::Tourmaline,
            RareEssenceKind::LapisLazuli,
            RareEssenceKind::Topaz,
            RareEssenceKind::Aquamarine,
            // 4 orbes
            RareEssenceKind::Amethyst,
            RareEssenceKind::Ametrine,
            RareEssenceKind::Citrine,
            RareEssenceKind::RoseQuartz,
            RareEssenceKind::SmokyQuartz,
            RareEssenceKind::Agate,
            RareEssenceKind::Aventurine,
            RareEssenceKind::Chalcedony,
            RareEssenceKind::Chrysoprase,
            RareEssenceKind::Carnelian,
            RareEssenceKind::Jasper,
            RareEssenceKind::TigerEye,
            RareEssenceKind::Onyx,
            RareEssenceKind::Amazonite,
            RareEssenceKind::Apatite,
            RareEssenceKind::Chrysocolla,
            RareEssenceKind::Iolite,
            RareEssenceKind::Larimar,
            RareEssenceKind::Peridot,
            RareEssenceKind::Prehnite,
            RareEssenceKind::Sodalite,
            RareEssenceKind::Turquoise,
            RareEssenceKind::Garnet,
            RareEssenceKind::Kunzite,
            RareEssenceKind::Morganite,
            RareEssenceKind::Rhodochrosite,
            RareEssenceKind::Rhodonite,
            RareEssenceKind::Labradorite,
            RareEssenceKind::Malachite,
            RareEssenceKind::Obsidian,
            RareEssenceKind::Moonstone,
            RareEssenceKind::Sunstone,
            RareEssenceKind::Zircon,
            RareEssenceKind::Amber,
            RareEssenceKind::Coral,
            RareEssenceKind::MotherOfPearl,
            RareEssenceKind::Pearl,
            // 2 orbes
            RareEssenceKind::Celestial,
            RareEssenceKind::Ignis,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct SpiritualOrb {
    pub id: Uuid,
    pub essence: RareEssenceKind,
    pub base_position: [f32; 3],
    pub current_position: [f32; 3],
    pub created_at: std::time::Instant,
}

pub fn sample_rare_material(pos: [f32; 3]) -> Option<RareEssenceKind> {
    let ix = (pos[0].floor()) as i32;
    let iy = (pos[1].floor()) as i32;
    let iz = (pos[2].floor()) as i32;

    let mut h = (ix as u32).wrapping_mul(374761393)
        ^ (iy as u32).wrapping_mul(668265263)
        ^ (iz as u32).wrapping_mul(951214013);
    h = h.wrapping_mul(1274126177);
    h ^= h >> 16;

    let ground_y = procedural_base_height(pos[0], pos[2]);
    let depth = ground_y - pos[1];

    if depth > 0.35 && (h % 100) < 42 {
        let biome = sample_biome(pos[0], pos[2]);
        let tier = (h >> 4) % 12;
        let essence = match biome {
            BiomeKind::Snow => match tier {
                0 => RareEssenceKind::Aquamarine,
                1 => RareEssenceKind::Larimar,
                2 => RareEssenceKind::Iolite,
                3 => RareEssenceKind::Moonstone,
                4 => RareEssenceKind::Tanzanite,
                5 => RareEssenceKind::Opal,
                6 => RareEssenceKind::Chalcedony,
                7 => RareEssenceKind::Apatite,
                8 => RareEssenceKind::Pearl,
                _ => RareEssenceKind::Celestial,
            },
            BiomeKind::Desert => match tier {
                0 => RareEssenceKind::TigerEye,
                1 => RareEssenceKind::Carnelian,
                2 => RareEssenceKind::Jasper,
                3 => RareEssenceKind::Sunstone,
                4 => RareEssenceKind::Citrine,
                5 => RareEssenceKind::Turquoise,
                6 => RareEssenceKind::Topaz,
                7 => RareEssenceKind::Agate,
                8 => RareEssenceKind::Amber,
                _ => RareEssenceKind::Onyx,
            },
            BiomeKind::Plateau => match tier {
                0 => RareEssenceKind::Malachite,
                1 => RareEssenceKind::Chrysocolla,
                2 => RareEssenceKind::Ametrine,
                3 => RareEssenceKind::Rhodochrosite,
                4 => RareEssenceKind::Morganite,
                5 => RareEssenceKind::RoseQuartz,
                6 => RareEssenceKind::Rhodonite,
                7 => RareEssenceKind::Tourmaline,
                8 => RareEssenceKind::Coral,
                _ => RareEssenceKind::Amethyst,
            },
            BiomeKind::Plains => match tier {
                0 => RareEssenceKind::Aventurine,
                1 => RareEssenceKind::Chrysoprase,
                2 => RareEssenceKind::Amazonite,
                3 => RareEssenceKind::Peridot,
                4 => RareEssenceKind::Prehnite,
                5 => RareEssenceKind::Sodalite,
                6 => RareEssenceKind::MotherOfPearl,
                7 => RareEssenceKind::Emerald,
                _ => RareEssenceKind::Aventurine,
            },
            BiomeKind::Mountains => {
                if depth > 3.8 {
                    match tier % 5 {
                        0 => RareEssenceKind::Ignis,
                        1 => RareEssenceKind::Obsidian,
                        2 => RareEssenceKind::Garnet,
                        3 => RareEssenceKind::Spinel,
                        _ => RareEssenceKind::SmokyQuartz,
                    }
                } else {
                    match tier % 6 {
                        0 => RareEssenceKind::Alexandrite,
                        1 => RareEssenceKind::Labradorite,
                        2 => RareEssenceKind::LapisLazuli,
                        3 => RareEssenceKind::Zircon,
                        4 => RareEssenceKind::Kunzite,
                        _ => RareEssenceKind::Celestial,
                    }
                }
            }
        };
        Some(essence)
    } else {
        None
    }
}

pub const TERRAIN_GRID_X: usize = 128;
pub const TERRAIN_GRID_Y: usize = 80;
pub const TERRAIN_GRID_Z: usize = 128;
pub type TerrainGridShape = ConstShape3u32<128, 80, 128>;
pub const TERRAIN_VOXEL_SCALE: f32 = 0.50;
pub const TERRAIN_VOXEL_SCALE_PERSPECTIVE: f32 = 0.85;
pub const TERRAIN_Y_MIN: f32 = -16.0;
pub const PERSPECTIVE_FOV_Y_DEG: f32 = 75.0;

/// Classification scientifique des étages de nuages selon l'altitude troposphérique
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloudAltitudeTier {
    LowCumulus,
    MidAltocumulus,
    HighCirrus,
}

impl CloudAltitudeTier {
    pub fn display_name(&self) -> &'static str {
        match self {
            CloudAltitudeTier::LowCumulus => "Cumulus (étage bas, LCL plane)",
            CloudAltitudeTier::MidAltocumulus => "Altocumulus (étage moyen, ondes Kelvin-Helmholtz)",
            CloudAltitudeTier::HighCirrus => "Cirrus (étage haut, cristaux de glace cisaillés)",
        }
    }
}

pub fn classify_cloud_tier(altitude: f32) -> Option<CloudAltitudeTier> {
    if altitude >= 18.0 && altitude <= 34.0 {
        Some(CloudAltitudeTier::LowCumulus)
    } else if altitude >= 38.0 && altitude <= 56.0 {
        Some(CloudAltitudeTier::MidAltocumulus)
    } else if altitude >= 62.0 {
        Some(CloudAltitudeTier::HighCirrus)
    } else {
        None
    }
}

/// Échantillonne la densité de lumière solaire passante (transmittance optique) selon les nuages et le relief
pub fn sample_cloud_overhead_transmittance(wx: f32, wy: f32, wz: f32) -> f32 {
    let ground_y = procedural_base_height(wx, wz);
    // Si le joueur est sous terre (en caverne ou crevasse profonde sous le niveau moyen du sol)
    if wy < ground_y - 1.2 {
        let cave_d = sample_cave_sdf(wx, wy, wz, ground_y);
        let crev_d = sample_crevasse_sdf(wx, wy, wz, ground_y);
        if cave_d < 0.0 {
            return 0.0; // Dans une galerie / caverne : obscurité totale
        }
        if crev_d < 0.0 {
            // Dans une crevasse ouverte vers le ciel : lumière rasante atténuée selon la profondeur
            let depth = (ground_y - wy).max(0.0);
            return (1.0 - depth * 0.06).clamp(0.12, 0.65);
        }
    }

    let [ox, oz] = get_world_seed_offset();
    let sx = wx + ox;
    let sz = wz + oz;

    let mut direct_sun = 1.0f32;

    // 1. Étage inférieur : Cumulus (base à 22.0 m, sommets jusqu'à ~34 m)
    if wy < 34.0 {
        let c1 = (sx * 0.028).sin() * (sz * 0.028).cos();
        let c2 = (sx * 0.055 + 1.2).cos() * (sz * 0.055 - 0.7).sin();
        let core = c1 + 0.5 * c2;
        if core > 0.28 {
            let cumulus_factor = ((core - 0.28) * 3.0).clamp(0.0, 1.0);
            // Les cumulus convectifs denses bloquent jusqu'à 82% de la lumière solaire directe
            direct_sun *= 1.0 - cumulus_factor * 0.82;
        }
    }

    // 2. Étage moyen : Altocumulus (44.0 m)
    if wy < 54.0 {
        let wave1 = (sx * 0.065 + sz * 0.038).cos();
        let wave2 = (sx * 0.042 - sz * 0.060).cos();
        let khw = 0.55 * wave1 + 0.45 * wave2;
        if khw > 0.08 {
            let alto_factor = ((khw - 0.08) * 2.5).clamp(0.0, 1.0);
            // Les altocumulus bloquent environ 45% de la lumière directe
            direct_sun *= 1.0 - alto_factor * 0.45;
        }
    }

    // 3. Étage supérieur : Cirrus (72.0 m)
    if wy < 80.0 {
        let wind_angle = 0.65f32;
        let cos_w = wind_angle.cos();
        let sin_w = wind_angle.sin();
        let u_wind = sx * cos_w + sz * sin_w;
        let v_trans = -sx * sin_w + sz * cos_w;
        let f1 = (u_wind * 0.012).sin() * (v_trans * 0.14).cos();
        let f2 = (u_wind * 0.024 + 1.1).cos() * (v_trans * 0.26).sin() * 0.5;
        let cirrus_density = f1 + f2;
        if cirrus_density > 0.12 {
            let cirrus_factor = ((cirrus_density - 0.12) * 2.0).clamp(0.0, 1.0);
            // Les cirrus de glace bloquent seulement 18% de la lumière
            direct_sun *= 1.0 - cirrus_factor * 0.18;
        }
    }

    direct_sun.clamp(0.0, 1.0)
}

/// Échantillonne la hauteur de sommet des plateformes de cumulus de basse altitude
pub fn sample_cumulus_platform_height(wx: f32, wz: f32) -> Option<f32> {
    let [ox, oz] = get_world_seed_offset();
    let sx = wx + ox;
    let sz = wz + oz;
    let c1 = (sx * 0.028).sin() * (sz * 0.028).cos();
    let c2 = (sx * 0.055 + 1.2).cos() * (sz * 0.055 - 0.7).sin();
    let core = c1 + 0.5 * c2;
    if core > 0.28 {
        let base_y = 22.0f32;
        let turb = (sx * 0.18).sin() * (sz * 0.18).cos() * 0.8;
        let height_boost = (core - 0.28) * 11.5 + turb;
        Some(base_y + height_boost)
    } else {
        None
    }
}

/// Génère le maillage GPU des nuages strictement confiné à l'emprise physique du terrain actif
pub fn generate_scientific_cloud_mesh(device: &wgpu::Device, bounds_min: [f32; 2], bounds_max: [f32; 2]) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let mut vertices: Vec<GpuVertex> = Vec::with_capacity(4096);
    let mut indices: Vec<u32> = Vec::with_capacity(8192);

    let mut add_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3], c: [f32; 3]| {
        let start = vertices.len() as u32;
        vertices.push(GpuVertex { position: p0, normal: n, color: c });
        vertices.push(GpuVertex { position: p1, normal: n, color: c });
        vertices.push(GpuVertex { position: p2, normal: n, color: c });
        vertices.push(GpuVertex { position: p3, normal: n, color: c });
        indices.extend_from_slice(&[start, start + 1, start + 2, start, start + 2, start + 3]);
    };

    let [ox, oz] = get_world_seed_offset();

    // 1. Étage inférieur (0-2 km équivalent) : Cumulus à base plane LCL et dômes convectifs en chou-fleur
    let cumulus_step = 7.0f32;
    let base_lcl_y = 22.0f32;
    let mut z = bounds_min[1];
    while z + cumulus_step <= bounds_max[1] {
        let mut x = bounds_min[0];
        while x + cumulus_step <= bounds_max[0] {
            let sx = x + ox;
            let sz = z + oz;
            let c1 = (sx * 0.028).sin() * (sz * 0.028).cos();
            let c2 = (sx * 0.055 + 1.2).cos() * (sz * 0.055 - 0.7).sin();
            let core = c1 + 0.5 * c2;

            if core > 0.28 {
                let p00_y = sample_cumulus_platform_height(x, z).unwrap_or(base_lcl_y);
                let p10_y = sample_cumulus_platform_height(x + cumulus_step, z).unwrap_or(base_lcl_y);
                let p11_y = sample_cumulus_platform_height(x + cumulus_step, z + cumulus_step).unwrap_or(base_lcl_y);
                let p01_y = sample_cumulus_platform_height(x, z + cumulus_step).unwrap_or(base_lcl_y);

                let sunlit_top_color = [0.98, 0.98, 1.0];
                let shaded_bottom_color = [0.65, 0.68, 0.74];

                // Base plane LCL strictement horizontale (fond sombre plat)
                add_quad(
                    [x, base_lcl_y, z],
                    [x + cumulus_step, base_lcl_y, z],
                    [x + cumulus_step, base_lcl_y, z + cumulus_step],
                    [x, base_lcl_y, z + cumulus_step],
                    [0.0, -1.0, 0.0],
                    shaded_bottom_color,
                );

                // Sommet bourgeonnant convectif en chou-fleur
                add_quad(
                    [x, p00_y, z],
                    [x, p01_y, z + cumulus_step],
                    [x + cumulus_step, p11_y, z + cumulus_step],
                    [x + cumulus_step, p10_y, z],
                    [0.0, 1.0, 0.0],
                    sunlit_top_color,
                );

                // Flancs latéraux convexes du cumulus
                add_quad([x, base_lcl_y, z], [x, p00_y, z], [x + cumulus_step, p10_y, z], [x + cumulus_step, base_lcl_y, z], [0.0, 0.2, -1.0], [0.88, 0.90, 0.95]);
                add_quad([x + cumulus_step, base_lcl_y, z + cumulus_step], [x + cumulus_step, p11_y, z + cumulus_step], [x, p01_y, z + cumulus_step], [x, base_lcl_y, z + cumulus_step], [0.0, 0.2, 1.0], [0.88, 0.90, 0.95]);
                add_quad([x, base_lcl_y, z + cumulus_step], [x, p01_y, z + cumulus_step], [x, p00_y, z], [x, base_lcl_y, z], [-1.0, 0.2, 0.0], [0.82, 0.85, 0.90]);
                add_quad([x + cumulus_step, base_lcl_y, z], [x + cumulus_step, p10_y, z], [x + cumulus_step, p11_y, z + cumulus_step], [x + cumulus_step, base_lcl_y, z + cumulus_step], [1.0, 0.2, 0.0], [0.92, 0.93, 0.98]);
            }
            x += cumulus_step;
        }
        z += cumulus_step;
    }

    // 2. Étage moyen (2-6 km équivalent) : Altocumulus sous ondes de gravité Kelvin-Helmholtz (rouleaux moutonnés)
    let alto_step = 10.0f32;
    let alto_mid_y = 44.0f32;
    let mut az = bounds_min[1];
    while az + alto_step <= bounds_max[1] {
        let mut ax = bounds_min[0];
        while ax + alto_step <= bounds_max[0] {
            let sax = ax + ox;
            let saz = az + oz;
            let wave1 = (sax * 0.065 + saz * 0.038).cos();
            let wave2 = (sax * 0.042 - saz * 0.060).cos();
            let khw = 0.55 * wave1 + 0.45 * wave2;

            if khw > 0.08 {
                let sample_alto_y = |px: f32, pz: f32| -> f32 {
                    let spx = px + ox;
                    let spz = pz + oz;
                    let w1 = (spx * 0.065 + spz * 0.038).cos();
                    let w2 = (spx * 0.042 - spz * 0.060).cos();
                    let k = 0.55 * w1 + 0.45 * w2;
                    let ripple = (px * 0.16).sin() * (pz * 0.16).cos() * 0.4;
                    alto_mid_y + (k - 0.08) * 2.2 + ripple
                };

                let y00 = sample_alto_y(ax, az);
                let y10 = sample_alto_y(ax + alto_step, az);
                let y11 = sample_alto_y(ax + alto_step, az + alto_step);
                let y01 = sample_alto_y(ax, az + alto_step);

                let pearl_color = [0.91, 0.93, 0.97];
                add_quad(
                    [ax, y00, az],
                    [ax, y01, az + alto_step],
                    [ax + alto_step, y11, az + alto_step],
                    [ax + alto_step, y10, az],
                    [0.0, 1.0, 0.0],
                    pearl_color,
                );
            }
            ax += alto_step;
        }
        az += alto_step;
    }

    // 3. Étage supérieur (6-12 km équivalent) : Cirrus fibratus et uncinus (cristaux de glace cisaillés par le jet-stream)
    let cirrus_step = 14.0f32;
    let cirrus_high_y = 72.0f32;
    let wind_angle = 0.65f32;
    let cos_w = wind_angle.cos();
    let sin_w = wind_angle.sin();

    let mut cz = bounds_min[1];
    while cz + cirrus_step <= bounds_max[1] {
        let mut cx = bounds_min[0];
        while cx + cirrus_step <= bounds_max[0] {
            let scx = cx + ox;
            let scz = cz + oz;
            let u_wind = scx * cos_w + scz * sin_w;
            let v_trans = -scx * sin_w + scz * cos_w;
            let f1 = (u_wind * 0.012).sin() * (v_trans * 0.14).cos();
            let f2 = (u_wind * 0.024 + 1.1).cos() * (v_trans * 0.26).sin() * 0.5;
            let cirrus_density = f1 + f2;

            if cirrus_density > 0.12 {
                let sample_cirrus_pos = |px: f32, pz: f32| -> [f32; 3] {
                    let uw = (px + ox) * cos_w + (pz + oz) * sin_w;
                    let hook = -((uw * 0.02).sin() * 1.8);
                    [px + hook * sin_w, cirrus_high_y + hook * 0.4, pz + hook * cos_w]
                };

                let p00 = sample_cirrus_pos(cx, cz);
                let p10 = sample_cirrus_pos(cx + cirrus_step, cz);
                let p11 = sample_cirrus_pos(cx + cirrus_step, cz + cirrus_step);
                let p01 = sample_cirrus_pos(cx, cz + cirrus_step);

                let ice_crystal_color = [0.94, 0.96, 1.0];
                add_quad(p00, p01, p11, p10, [0.0, 1.0, 0.0], ice_crystal_color);
            }
            cx += cirrus_step;
        }
        cz += cirrus_step;
    }

    let v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("clouds_vbuf"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let i_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("clouds_ibuf"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (v_buf, i_buf, indices.len() as u32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BiomeKind {
    Plains,
    Desert,
    Snow,
    Plateau,
    Mountains,
}

impl BiomeKind {
    pub fn display_name(&self) -> &'static str {
        match self {
            BiomeKind::Plains => "Plaine",
            BiomeKind::Desert => "Désert de sable",
            BiomeKind::Snow => "Neige et toundra",
            BiomeKind::Plateau => "Plateau",
            BiomeKind::Mountains => "Montagnes",
        }
    }
}

/// Échantillonne le biome naturel selon les coordonnées mondiales du chunk
pub fn sample_biome(world_x: f32, world_z: f32) -> BiomeKind {
    let [ox, oz] = get_world_seed_offset();
    let sx = world_x + ox;
    let sz = world_z + oz;
    let temp = (sx * 0.007).sin() * 0.5 + (sz * 0.009).cos() * 0.5;
    let humidity = ((sx + 120.0) * 0.008).cos() * 0.5 + ((sz - 80.0) * 0.006).sin() * 0.5;
    let r1 = (sx * 0.018).sin() * (sz * 0.018).cos();
    let r2 = ((sx + 40.0) * 0.032).cos() * ((sz - 25.0) * 0.032).sin() * 0.5;
    let relief = (r1 + r2).abs();

    if relief > 0.32 && temp < 0.32 {
        BiomeKind::Mountains
    } else if temp < -0.18 {
        BiomeKind::Snow
    } else if temp > 0.18 && humidity < -0.05 {
        BiomeKind::Desert
    } else if relief > 0.22 {
        BiomeKind::Plateau
    } else {
        BiomeKind::Plains
    }
}

/// Échantillonne une heightmap multi-octaves déterministe servant de socle commun à l'ensemble du monde
pub fn sample_global_heightmap(world_x: f32, world_z: f32) -> f32 {
    let [ox, oz] = get_world_seed_offset();
    let sx = world_x + ox;
    let sz = world_z + oz;

    // Ondulations régionales créant de vrais vallons et dépressions (creux)
    let macro_wave = (sx * 0.016).sin() * (sz * 0.014).cos() * 6.5;
    // Collines et vallées secondaires perceptibles à l'échelle d'un ou deux chunks
    let meso_wave = ((sx + 42.0) * 0.045).cos() * ((sz - 38.0) * 0.042).sin() * 3.2;
    // Micro-topographie de terrain accidenté
    let micro_wave = ((sx * 0.11 + 14.0).sin() * (sz * 0.11 - 9.0).cos()) * 1.1;
    macro_wave + meso_wave + micro_wave
}

/// Relief géologique procédural continu adapté aux biomes naturels
pub fn procedural_base_height(world_x: f32, world_z: f32) -> f32 {
    let [ox, oz] = get_world_seed_offset();
    let sx = world_x + ox;
    let sz = world_z + oz;
    let biome = sample_biome(world_x, world_z);
    let base = sample_global_heightmap(world_x, world_z);
    let r1 = (sx * 0.018).sin() * (sz * 0.018).cos();
    let r2 = ((sx + 40.0) * 0.032).cos() * ((sz - 25.0) * 0.032).sin() * 0.5;
    let relief = (r1 + r2).abs();
    let temp = (sx * 0.007).sin() * 0.5 + (sz * 0.009).cos() * 0.5;

    match biome {
        BiomeKind::Plains => {
            let rolling = (sx * 0.038).sin() * (sz * 0.038).cos() * 2.8;
            base * 0.85 + rolling
        }
        BiomeKind::Desert => {
            let dune = (sx * 0.038 + (sz * 0.022).sin() * 2.4).sin() * 4.2;
            base * 0.45 + dune
        }
        BiomeKind::Snow => {
            let peak = (sx * 0.048).cos() * (sz * 0.048).sin() * 5.2;
            base * 0.9 + peak + 3.0
        }
        BiomeKind::Plateau => {
            let raw_h = (sx * 0.032).sin() * 4.2 + (sz * 0.032).cos() * 4.2 + 6.0;
            let terrace_level = raw_h * 0.45;
            let frac = terrace_level - terrace_level.floor();
            let smooth_step = frac * frac * (3.0 - 2.0 * frac);
            let terraced = (terrace_level.floor() + smooth_step * 0.4) * 2.4;
            let plateau_h = base * 0.35 + terraced - 1.5;
            if temp < 0.32 && relief > 0.28 {
                let blend = ((relief - 0.28) / 0.04).clamp(0.0, 1.0);
                let ridge1 = 1.0 - ((sx * 0.042).sin() * (sz * 0.042).cos()).abs();
                let ridge2 = 1.0 - (((sx + 30.0) * 0.085).cos() * ((sz - 20.0) * 0.085).sin()).abs();
                let mtn_h = base * 0.6 + (ridge1 * 7.5 + ridge2 * 4.2).powf(1.22) - 1.0;
                plateau_h * (1.0 - blend) + mtn_h * blend
            } else {
                plateau_h
            }
        }
        BiomeKind::Mountains => {
            let ridge1 = 1.0 - ((sx * 0.042).sin() * (sz * 0.042).cos()).abs();
            let ridge2 = 1.0 - (((sx + 30.0) * 0.085).cos() * ((sz - 20.0) * 0.085).sin()).abs();
            let ridge = (ridge1 * 7.5 + ridge2 * 4.2).powf(1.22);
            let mtn_h = base * 0.6 + ridge - 1.0;
            if relief < 0.36 {
                let plateau_h = base * 0.35 + 4.2;
                let blend = ((relief - 0.32) / 0.04).clamp(0.0, 1.0);
                plateau_h * (1.0 - blend) + mtn_h * blend
            } else {
                mtn_h
            }
        }
    }
}

/// Échantillonne le champ de distance signée des galeries, grottes et cavernes 3D
#[inline]
pub fn sample_cave_sdf(wx: f32, wy: f32, wz: f32, ground_y: f32) -> f32 {
    let surface_cover = 1.35f32;
    if wy > ground_y - surface_cover || wy < TERRAIN_Y_MIN + 0.8 {
        return 10.0;
    }
    // Prévention des intersections fragiles avec les crevasses ouvertes
    let crev_d = sample_crevasse_sdf(wx, wy, wz, ground_y);
    if crev_d < 1.8 {
        return 10.0;
    }
    let [ox, oz] = get_world_seed_offset();
    let wx = wx + ox;
    let wz = wz + oz;

    // Réseau de galeries 3D supérieures
    let g1 = (wx * 0.11).sin() * (wy * 0.15).cos() + (wz * 0.11).sin();
    let g2 = (wx * 0.11 + 1.2).cos() * (wz * 0.11 - 0.7).cos() + (wy * 0.13).sin();
    let upper_gallery = (g1 * g1 + g2 * g2).sqrt();

    // Réseau de galeries 3D profondes et tortueuses
    let g3 = ((wx + 45.0) * 0.08).cos() * ((wz - 35.0) * 0.08).sin() + ((wy + 4.0) * 0.12).cos();
    let g4 = ((wx + 45.0) * 0.08).sin() + ((wz - 35.0) * 0.08).cos() * ((wy + 4.0) * 0.14).sin();
    let deep_gallery = (g3 * g3 + g4 * g4).sqrt();

    // Puits obliques et boyaux de raccordement vertical entre niveaux
    let shaft_phase = (wx * 0.07).sin() * 3.5 + (wz * 0.07).cos() * 3.5;
    let shaft_dist = ((wx * 0.12).cos().powi(2) + (wz * 0.12).sin().powi(2)).sqrt() * 0.65
        + ((wy - shaft_phase) * 0.08).sin().abs() * 0.25;

    // Grandes salles et cavernes souterraines karstiques
    let chamber = ((wx * 0.042).sin() * (wy * 0.06).cos() * (wz * 0.042).sin()).abs();

    // Concrétions, stalactites/stalagmites et rugosité des parois
    let wall_karst = (wx * 0.32).sin() * (wy * 0.48).cos() * (wz * 0.32).sin() * 0.14
        + (wx * 0.65).cos() * (wz * 0.65).sin() * 0.07;

    let gallery_radius = 0.40 + (wy * 0.1).sin() * 0.08;

    let d_upper = (upper_gallery + wall_karst) - gallery_radius;
    let d_deep = (deep_gallery + wall_karst) - (gallery_radius + 0.05);
    let d_shaft = (shaft_dist + wall_karst) - 0.34;

    let min_tunnel = d_upper.min(d_deep).min(d_shaft);

    let ceiling_margin = ground_y - surface_cover - wy;
    if min_tunnel < 0.0 {
        min_tunnel.max(-ceiling_margin)
    } else if chamber > 0.38 {
        let chamber_dist = -(chamber - 0.38) * 2.8 + wall_karst;
        chamber_dist.max(-ceiling_margin).min(min_tunnel)
    } else {
        10.0
    }
}

/// Échantillonne le champ de distance signée des failles tectoniques et crevasses verticales escarpées
#[inline]
pub fn sample_crevasse_sdf(wx: f32, wy: f32, wz: f32, ground_y: f32) -> f32 {
    let fault_scale = 0.018f32;
    let [ox, oz] = get_world_seed_offset();
    let wx = wx + ox;
    let wz = wz + oz;
    // Ligne de faille tortueuse et fracturée
    let fault_line = (wx * fault_scale).sin() * 12.0
        + (wz * 0.006).cos() * 6.0
        + (wx * 0.07).sin() * 2.2
        + (wz * 0.09).cos() * 1.2;
    let raw_dist = wz * fault_scale * 15.0 - fault_line;
    let dist_to_fault = raw_dist.abs();
    let side_sign = if raw_dist >= 0.0 { 1.0f32 } else { -1.0f32 };

    let crevasse_depth = 15.5f32;
    let floor_relief = (wx * 0.3).cos() * (wz * 0.3).sin() * 1.4;
    let floor_y = (ground_y - crevasse_depth + floor_relief).max(TERRAIN_Y_MIN + 0.5);

    if wy <= ground_y + 0.6 && wy >= floor_y {
        let depth_factor = ((ground_y - wy) / crevasse_depth).clamp(0.0, 1.0);
        let base_half_width = 1.85 - depth_factor * 0.35;

        // Étagères, corniches et marches rocheuses étagées pour escalade / descente
        let step_height = 1.30f32;
        let tier = ((wy + 100.0) / step_height).floor();
        let tier_frac = (wy + 100.0) / step_height - tier;

        // Alternance des prises et corniches selon le côté de la faille
        let is_shelf_side = if (tier as i32) % 2 == 0 { side_sign > 0.0 } else { side_sign < 0.0 };
        let mut shelf_protrusion = 0.0f32;
        if is_shelf_side {
            // Profil de marche aplatie au sommet pour servir de marchepied stable
            let ledge_profile = (tier_frac * std::f32::consts::PI).sin().powf(0.55);
            let local_variation = ((wx * 0.22 + tier * 1.4).sin() * 0.25 + 0.75).clamp(0.4, 1.0);
            shelf_protrusion = ledge_profile * 0.72 * local_variation;
        }

        // Irrégularités et rugosité rocheuse naturelle des parois
        let wall_roughness = (wx * 0.35).sin() * (wy * 0.45).cos() * 0.28
            + (wz * 0.40).cos() * (wy * 0.25).sin() * 0.22;

        let effective_half_width = (base_half_width - shelf_protrusion + wall_roughness).max(0.45);

        let edge_dist = dist_to_fault - effective_half_width;
        let floor_dist = floor_y - wy;
        edge_dist.max(floor_dist)
    } else {
        10.0
    }
}

pub fn sample_biome_surface_color(biome: BiomeKind) -> [f32; 3] {
    match biome {
        BiomeKind::Plains => [0.18, 0.68, 0.28],
        BiomeKind::Desert => [0.89, 0.76, 0.42],
        BiomeKind::Snow => [0.93, 0.95, 0.98],
        BiomeKind::Plateau => [0.76, 0.46, 0.31],
        BiomeKind::Mountains => [0.55, 0.57, 0.60],
    }
}

pub fn sample_biome_color(pos: [f32; 3], ground_y: f32, biome: BiomeKind) -> [f32; 3] {
    let depth = ground_y - pos[1];
    let wy = pos[1];

    match biome {
        BiomeKind::Plains => {
            if depth <= 0.35 { [0.18, 0.68, 0.28] }
            else if depth <= 1.8 { [0.44, 0.30, 0.16] }
            else if depth <= 4.5 { [0.34, 0.31, 0.29] }
            else { [0.21, 0.22, 0.25] }
        }
        BiomeKind::Desert => {
            if depth <= 0.50 { [0.89, 0.76, 0.42] }
            else if depth <= 2.2 { [0.78, 0.58, 0.34] }
            else if depth <= 5.0 { [0.55, 0.40, 0.28] }
            else { [0.38, 0.25, 0.20] }
        }
        BiomeKind::Snow => {
            if depth <= 0.45 { [0.93, 0.95, 0.98] }
            else if depth <= 1.6 { [0.68, 0.80, 0.89] }
            else if depth <= 4.8 { [0.38, 0.40, 0.44] }
            else { [0.20, 0.22, 0.26] }
        }
        BiomeKind::Plateau => {
            if depth <= 0.35 {
                [0.76, 0.46, 0.31]
            } else {
                let band = ((wy * 1.6).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                if band > 0.5 { [0.72, 0.38, 0.24] }
                else if depth <= 4.5 { [0.82, 0.68, 0.50] }
                else { [0.35, 0.26, 0.23] }
            }
        }
        BiomeKind::Mountains => {
            if wy > 12.0 && depth <= 0.45 { [0.94, 0.96, 0.98] }
            else if depth <= 0.40 { [0.48, 0.50, 0.53] }
            else if depth <= 3.5 { [0.36, 0.37, 0.40] }
            else { [0.22, 0.23, 0.26] }
        }
    }
}

pub const TERRAIN_CHUNK_WORLD_SIZE: f32 = 24.0;
pub const TERRAIN_CHUNKS_DIR: &str = "terrain_chunks";

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TerrainOpKind {
    Dig,
    Fill,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum TerrainSyncMessage {
    Delta(TerrainSlab),
    VerifiedDelta {
        slab: TerrainSlab,
        proof: VerifiedActionProof,
    },
    RequestChunk { chunk_coord: [i32; 2] },
    ChunkResponse { chunk_coord: [i32; 2], slabs: Vec<TerrainSlab> },
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TerrainSlab {
    pub center: [f32; 3],
    pub half_size: f32,
    pub half_height: f32,
    pub op: TerrainOpKind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabNeighbors {
    pub pos_x: bool,
    pub neg_x: bool,
    pub pos_y: bool,
    pub neg_y: bool,
    pub pos_z: bool,
    pub neg_z: bool,
}

pub fn compute_slab_neighbors(slabs: &[TerrainSlab]) -> Vec<SlabNeighbors> {
    let mut neighbors = vec![SlabNeighbors::default(); slabs.len()];
    for i in 0..slabs.len() {
        let s1 = &slabs[i];
        for j in (i + 1)..slabs.len() {
            let s2 = &slabs[j];
            if s1.op != s2.op {
                continue;
            }

            let dx = s2.center[0] - s1.center[0];
            let dy = s2.center[1] - s1.center[1];
            let dz = s2.center[2] - s1.center[2];

            let sum_hx = s1.half_size + s2.half_size;
            let sum_hy = s1.half_height + s2.half_height;
            let sum_hz = s1.half_size + s2.half_size;

            // Adjacence sur l'axe X
            if (dx.abs() - sum_hx).abs() < 0.05 && dy.abs() < 0.05 && dz.abs() < 0.05 {
                if dx > 0.0 {
                    neighbors[i].pos_x = true;
                    neighbors[j].neg_x = true;
                } else {
                    neighbors[i].neg_x = true;
                    neighbors[j].pos_x = true;
                }
            }

            // Adjacence sur l'axe Y
            if (dy.abs() - sum_hy).abs() < 0.05 && dx.abs() < 0.05 && dz.abs() < 0.05 {
                if dy > 0.0 {
                    neighbors[i].pos_y = true;
                    neighbors[j].neg_y = true;
                } else {
                    neighbors[i].neg_y = true;
                    neighbors[j].pos_y = true;
                }
            }

            // Adjacence sur l'axe Z
            if (dz.abs() - sum_hz).abs() < 0.05 && dx.abs() < 0.05 && dy.abs() < 0.05 {
                if dz > 0.0 {
                    neighbors[i].pos_z = true;
                    neighbors[j].neg_z = true;
                } else {
                    neighbors[i].neg_z = true;
                    neighbors[j].pos_z = true;
                }
            }
        }
    }
    neighbors
}

impl TerrainSlab {
    #[inline]
    pub fn signed_distance(&self, p: [f32; 3]) -> f32 {
        self.signed_distance_with_neighbors(p, SlabNeighbors::default())
    }

    #[inline]
    pub fn signed_distance_with_neighbors(&self, p: [f32; 3], neighbors: SlabNeighbors) -> f32 {
        let delta = 0.08f32;

        let ext_pos_x = if neighbors.pos_x { delta } else { 0.0 };
        let ext_neg_x = if neighbors.neg_x { delta } else { 0.0 };
        let ext_pos_y = if neighbors.pos_y { delta } else { 0.0 };
        let ext_neg_y = if neighbors.neg_y { delta } else { 0.0 };
        let ext_pos_z = if neighbors.pos_z { delta } else { 0.0 };
        let ext_neg_z = if neighbors.neg_z { delta } else { 0.0 };

        let dx = p[0] - self.center[0];
        let dy = p[1] - self.center[1];
        let dz = p[2] - self.center[2];

        let qx = if dx >= 0.0 {
            dx - (self.half_size + ext_pos_x)
        } else {
            -dx - (self.half_size + ext_neg_x)
        };

        let qy = if dy >= 0.0 {
            dy - (self.half_height + ext_pos_y)
        } else {
            -dy - (self.half_height + ext_neg_y)
        };

        let qz = if dz >= 0.0 {
            dz - (self.half_size + ext_pos_z)
        } else {
            -dz - (self.half_size + ext_neg_z)
        };

        qx.max(qy).max(qz)
    }

    pub fn to_bytes(&self) -> [u8; 21] {
        let mut bytes = [0u8; 21];
        bytes[0..4].copy_from_slice(&self.center[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&self.center[1].to_le_bytes());
        bytes[8..12].copy_from_slice(&self.center[2].to_le_bytes());
        bytes[12..16].copy_from_slice(&self.half_size.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.half_height.to_le_bytes());
        bytes[20] = match self.op {
            TerrainOpKind::Dig => 0,
            TerrainOpKind::Fill => 1,
        };
        bytes
    }

    pub fn from_bytes(bytes: &[u8; 21]) -> Self {
        let cx = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let cy = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let cz = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let half_size = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let half_height = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let op = if bytes[20] == 1 {
            TerrainOpKind::Fill
        } else {
            TerrainOpKind::Dig
        };
        Self {
            center: [cx, cy, cz],
            half_size,
            half_height,
            op,
        }
    }
}

pub struct VoxelMeshResult {
    pub vertices: Vec<GpuVertex>,
    pub indices: Vec<u32>,
    pub origin: [f32; 3],
    pub version: u64,
}

pub struct VoxelTerrain {
    pub current_seed: String,
    pub slabs: Vec<TerrainSlab>,
    pub slab_neighbors: Vec<SlabNeighbors>,
    pub gpu_mesh: Option<(wgpu::Buffer, wgpu::Buffer, u32)>,
    pub origin: [f32; 3],
    pub current_vertices: Vec<GpuVertex>,
    pub current_indices: Vec<u32>,
    pub needs_gpu_reupload: bool,
    pub target_version: u64,
    pub mesh_version: u64,
    last_cam_pos: [f32; 3],
    last_is_iso: bool,
    is_dirty: bool,
    mesh_sender: std::sync::mpsc::Sender<VoxelMeshResult>,
    mesh_receiver: std::sync::mpsc::Receiver<VoxelMeshResult>,
    is_generating: Arc<std::sync::atomic::AtomicBool>,
}

impl VoxelTerrain {
    pub fn new(seed: &str) -> Self {
        let (mesh_sender, mesh_receiver) = std::sync::mpsc::channel();
        let slabs = Self::load_persisted_chunks(seed);
        let slab_neighbors = compute_slab_neighbors(&slabs);
        Self {
            current_seed: seed.to_string(),
            slabs,
            slab_neighbors,
            gpu_mesh: None,
            origin: [0.0; 3],
            last_cam_pos: [f32::MAX, f32::MAX, f32::MAX],
            last_is_iso: false,
            is_dirty: true,
            mesh_sender,
            mesh_receiver,
            is_generating: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            current_vertices: Vec::new(),
            current_indices: Vec::new(),
            needs_gpu_reupload: false,
            target_version: 0,
            mesh_version: 0,
        }
    }

    pub fn chunk_file_path(chunk_coord: [i32; 2], seed: &str) -> std::path::PathBuf {
        let safe_seed: String = seed.chars().filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-').collect();
        let effective_seed = if safe_seed.is_empty() { "1337" } else { &safe_seed };
        std::path::Path::new(TERRAIN_CHUNKS_DIR)
            .join(effective_seed)
            .join(format!("chunk_{}_{}.bin", chunk_coord[0], chunk_coord[1]))
    }

    pub fn save_chunk(&self, chunk_coord: [i32; 2]) {
        let slabs = self.get_slabs_in_chunk(chunk_coord);
        let path = Self::chunk_file_path(chunk_coord, &self.current_seed);
        if slabs.is_empty() {
            if path.exists() {
                let _ = std::fs::remove_file(&path);
            }
            return;
        }

        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut data = Vec::with_capacity(8 + slabs.len() * 21);
        data.extend_from_slice(b"MTC1");
        data.extend_from_slice(&(slabs.len() as u32).to_le_bytes());
        for slab in slabs {
            data.extend_from_slice(&slab.to_bytes());
        }

        let temp_path = path.with_extension("tmp");
        if std::fs::write(&temp_path, &data).is_ok() {
            let _ = std::fs::rename(&temp_path, &path);
        }
    }

    pub fn load_persisted_chunks(seed: &str) -> Vec<TerrainSlab> {
        let safe_seed: String = seed.chars().filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-').collect();
        let effective_seed = if safe_seed.is_empty() { "1337" } else { &safe_seed };
        let mut slabs = Vec::new();
        let dir = std::path::Path::new(TERRAIN_CHUNKS_DIR).join(effective_seed);
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) == Some("bin") {
                    if let Ok(bytes) = std::fs::read(&path) {
                        if bytes.len() >= 8 && &bytes[0..4] == b"MTC1" {
                            let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
                            let mut offset = 8;
                            for _ in 0..count {
                                if offset + 21 <= bytes.len() {
                                    let slab_bytes: &[u8; 21] = bytes[offset..offset + 21].try_into().unwrap();
                                    slabs.push(TerrainSlab::from_bytes(slab_bytes));
                                    offset += 21;
                                }
                            }
                        }
                    }
                }
            }
        }
        slabs
    }

    pub fn switch_seed(&mut self, new_seed: &str) {
        self.current_seed = new_seed.to_string();
        self.slabs = Self::load_persisted_chunks(new_seed);
        self.slab_neighbors = compute_slab_neighbors(&self.slabs);
        self.current_vertices.clear();
        self.current_indices.clear();
        self.gpu_mesh = None;
        self.needs_gpu_reupload = false;
        self.is_dirty = true;
        self.target_version = self.target_version.wrapping_add(1);
    }

    pub fn recompute_neighbors(&mut self) {
        self.slab_neighbors = compute_slab_neighbors(&self.slabs);
    }

    pub fn sample_sdf(&self, world_pos: [f32; 3]) -> f32 {
        let ground_y = procedural_base_height(world_pos[0], world_pos[2]);
        let mut val = world_pos[1] - ground_y;

        let cave_d = sample_cave_sdf(world_pos[0], world_pos[1], world_pos[2], ground_y);
        if cave_d < 0.0 {
            val = val.max(-cave_d);
        }
        let crev_d = sample_crevasse_sdf(world_pos[0], world_pos[1], world_pos[2], ground_y);
        if crev_d < 0.0 {
            val = val.max(-crev_d);
        }

        for (slab, &neighbors) in self.slabs.iter().zip(&self.slab_neighbors) {
            let h_bound = slab.half_size.max(slab.half_height) + 0.15;
            if (world_pos[0] - slab.center[0]).abs() > h_bound || (world_pos[1] - slab.center[1]).abs() > h_bound || (world_pos[2] - slab.center[2]).abs() > h_bound {
                continue;
            }
            let d_box = slab.signed_distance_with_neighbors(world_pos, neighbors);
            match slab.op {
                // Creusement : CSG différence max(terrain, -d_box)
                TerrainOpKind::Dig => val = val.max(-d_box),
                // Remise de terre : CSG union min(terrain, d_box)
                TerrainOpKind::Fill => val = val.min(d_box),
            }
        }

        val
    }

    pub fn sample_height(&self, world_x: f32, world_z: f32) -> f32 {
        self.sample_height_at(world_x, world_z, None)
    }

    pub fn sample_height_at(&self, world_x: f32, world_z: f32, ref_feet_y: Option<f32>) -> f32 {
        let base_y = procedural_base_height(world_x, world_z);
        let mut max_y = base_y + 8.0;
        for s in &self.slabs {
            if s.op == TerrainOpKind::Fill {
                let top = s.center[1] + s.half_height;
                if top > max_y { max_y = top; }
            }
        }
        let min_y = TERRAIN_Y_MIN + 0.2;
        let step = 0.12f32;

        if let Some(target_feet) = ref_feet_y {
            let mut candidate_floors = Vec::new();
            let mut y = max_y + 1.2;
            let mut was_air = self.sample_sdf([world_x, y, world_z]) > 0.0;

            while y >= min_y {
                let val = self.sample_sdf([world_x, y, world_z]);
                let is_solid = val <= 0.0;

                if was_air && is_solid {
                    let clearance_low = self.sample_sdf([world_x, y + 0.45, world_z]);
                    let clearance_mid = self.sample_sdf([world_x, y + 1.10, world_z]);
                    let clearance_high = self.sample_sdf([world_x, y + 1.65, world_z]);

                    if clearance_low > 0.0 && clearance_mid > 0.0 && clearance_high > 0.0 {
                        candidate_floors.push(y);
                    }
                }
                was_air = !is_solid;
                y -= step;
            }

            if !candidate_floors.is_empty() {
                let immediate = candidate_floors
                    .iter()
                    .filter(|&&f| f >= target_feet - 3.8 && f <= target_feet + 1.25)
                    .min_by(|&&a, &&b| {
                        (a - target_feet).abs().partial_cmp(&(b - target_feet).abs()).unwrap_or(std::cmp::Ordering::Equal)
                    });
                if let Some(&floor) = immediate {
                    return floor;
                }

                let floor_below = candidate_floors
                    .iter()
                    .filter(|&&f| f <= target_feet + 0.35)
                    .max_by(|&&a, &&b| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal));
                if let Some(&floor) = floor_below {
                    return floor;
                }

                let closest = candidate_floors
                    .iter()
                    .min_by(|&&a, &&b| (a - target_feet).abs().partial_cmp(&(b - target_feet).abs()).unwrap_or(std::cmp::Ordering::Equal));
                if let Some(&floor) = closest {
                    return floor;
                }
            }
        }
        let mut y = max_y + 1.0;
        while y >= min_y {
            let val = self.sample_sdf([world_x, y, world_z]);
            if val <= 0.0 {
                return y;
            }
            y -= step;
        }
        min_y
    }

    pub fn apply_slab(&mut self, slab: TerrainSlab) -> bool {
        // Dédoublonnage : ignorer si une dalle identique est déjà présente
        if self.slabs.iter().any(|s| {
            s.op == slab.op
                && (s.center[0] - slab.center[0]).abs() < 1e-3
                && (s.center[1] - slab.center[1]).abs() < 1e-3
                && (s.center[2] - slab.center[2]).abs() < 1e-3
        }) {
            return false;
        }

        let chunk_coord = [
            (slab.center[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32,
            (slab.center[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32,
        ];

        // Neutralisation : si une opération opposée existe exactement aux mêmes coordonnées, elle s'annule
        if let Some(idx) = self.slabs.iter().position(|s| {
            s.op != slab.op
                && (s.center[0] - slab.center[0]).abs() < 1e-3
                && (s.center[1] - slab.center[1]).abs() < 1e-3
                && (s.center[2] - slab.center[2]).abs() < 1e-3
                && (s.half_size - slab.half_size).abs() < 1e-3
                && (s.half_height - slab.half_height).abs() < 1e-3
        }) {
            self.slabs.swap_remove(idx);
            self.target_version = self.target_version.wrapping_add(1);
            self.recompute_neighbors();
            self.is_dirty = true;
            self.save_chunk(chunk_coord);
            return true;
        }

        self.slabs.push(slab);
        self.target_version = self.target_version.wrapping_add(1);
        self.recompute_neighbors();
        self.is_dirty = true;
        self.save_chunk(chunk_coord);
        true
    }

    pub fn dig_slab(&mut self, center: [f32; 3], half_size: f32, half_height: f32) -> bool {
        self.apply_slab(TerrainSlab {
            center,
            half_size,
            half_height,
            op: TerrainOpKind::Dig,
        })
    }

    pub fn fill_slab(&mut self, center: [f32; 3], half_size: f32, half_height: f32) -> bool {
        self.apply_slab(TerrainSlab {
            center,
            half_size,
            half_height,
            op: TerrainOpKind::Fill,
        })
    }

    pub fn get_slabs_in_chunk(&self, chunk_coord: [i32; 2]) -> Vec<TerrainSlab> {
        let min_x = chunk_coord[0] as f32 * TERRAIN_CHUNK_WORLD_SIZE;
        let max_x = min_x + TERRAIN_CHUNK_WORLD_SIZE;
        let min_z = chunk_coord[1] as f32 * TERRAIN_CHUNK_WORLD_SIZE;
        let max_z = min_z + TERRAIN_CHUNK_WORLD_SIZE;

        self.slabs.iter().copied().filter(|s| {
            s.center[0] >= min_x && s.center[0] < max_x && s.center[2] >= min_z && s.center[2] < max_z
        }).collect()
    }

    pub fn raycast(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<([f32; 3], [f32; 3])> {
        let mut t = 0.15f32;
        while t < max_dist {
            let p = [
                origin[0] + dir[0] * t,
                origin[1] + dir[1] * t,
                origin[2] + dir[2] * t,
            ];
            let d = self.sample_sdf(p);
            if d <= 0.025 {
                let refined_t = (t - (0.02 - d)).max(0.0);
                let hit = [
                    origin[0] + dir[0] * refined_t,
                    origin[1] + dir[1] * refined_t,
                    origin[2] + dir[2] * refined_t,
                ];
                let eps = 0.02f32;
                let nx = self.sample_sdf([hit[0] + eps, hit[1], hit[2]]) - self.sample_sdf([hit[0] - eps, hit[1], hit[2]]);
                let ny = self.sample_sdf([hit[0], hit[1] + eps, hit[2]]) - self.sample_sdf([hit[0], hit[1] - eps, hit[2]]);
                let nz = self.sample_sdf([hit[0], hit[1], hit[2] + eps]) - self.sample_sdf([hit[0], hit[1], hit[2] - eps]);
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                return Some((hit, [nx / len, ny / len, nz / len]));
            }
            t += d.clamp(0.03, 0.35);
        }
        None
    }

    pub fn update_mesh(&mut self, cam_pos: [f32; 3], is_iso: bool, device: &wgpu::Device) {
        while let Ok(result) = self.mesh_receiver.try_recv() {
            if result.version >= self.mesh_version {
                self.mesh_version = result.version;
                self.current_vertices = result.vertices;
                self.current_indices = result.indices;
                self.origin = result.origin;
                self.needs_gpu_reupload = true;
            }
        }

        if self.needs_gpu_reupload && !self.current_indices.is_empty() {
            let v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain_vbuf"),
                contents: bytemuck::cast_slice(&self.current_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let i_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain_ibuf"),
                contents: bytemuck::cast_slice(&self.current_indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.gpu_mesh = Some((v_buf, i_buf, self.current_indices.len() as u32));
            self.needs_gpu_reupload = false;
        }

        if self.last_is_iso != is_iso {
            self.last_is_iso = is_iso;
            self.is_dirty = true;
        }

        let voxel_scale = if is_iso { 0.50f32 } else { TERRAIN_VOXEL_SCALE_PERSPECTIVE };
        let snap_step = if is_iso { 8.0f32 } else { 6.0f32 };
        let snap_x = (cam_pos[0] / snap_step).floor() * snap_step;
        let snap_z = (cam_pos[2] / snap_step).floor() * snap_step;
        let half_extent_x = ((TERRAIN_GRID_X as f32 - 1.0) * 0.5) * voxel_scale;
        let half_extent_z = ((TERRAIN_GRID_Z as f32 - 1.0) * 0.5) * voxel_scale;
        let target_origin = [snap_x - half_extent_x, TERRAIN_Y_MIN, snap_z - half_extent_z];

        let moved = (target_origin[0] - self.origin[0]).abs() > (if is_iso { 6.0 } else { 3.0 })
            || (target_origin[2] - self.origin[2]).abs() > (if is_iso { 6.0 } else { 3.0 });

        if (!moved && !self.is_dirty && self.gpu_mesh.is_some()) || self.is_generating.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }

        self.origin = target_origin;
        self.last_cam_pos = cam_pos;
        self.is_dirty = false;
        self.is_generating.store(true, std::sync::atomic::Ordering::Relaxed);

        let origin = target_origin;
        let chunk_min = target_origin;
        let chunk_max = [
            origin[0] + (TERRAIN_GRID_X as f32 - 1.0) * voxel_scale,
            origin[1] + (TERRAIN_GRID_Y as f32 - 1.0) * voxel_scale,
            origin[2] + (TERRAIN_GRID_Z as f32 - 1.0) * voxel_scale,
        ];

        let relevant_slabs: Vec<TerrainSlab> = self
            .slabs
            .iter()
            .copied()
            .filter(|slab| {
                let bound = slab.half_size.max(slab.half_height) + 0.1;
                slab.center[0] + bound >= chunk_min[0] && slab.center[0] - bound <= chunk_max[0]
                    && slab.center[1] + bound >= chunk_min[1] && slab.center[1] - bound <= chunk_max[1]
                    && slab.center[2] + bound >= chunk_min[2] && slab.center[2] - bound <= chunk_max[2]
            })
            .collect();

        let relevant_neighbors = compute_slab_neighbors(&relevant_slabs);
        let mesh_sender = self.mesh_sender.clone();
        let is_generating_flag = self.is_generating.clone();
        let v_scale = voxel_scale;
        let job_version = self.target_version;

        std::thread::spawn(move || {
            let mut sdf_buffer = vec![0.0f32; TerrainGridShape::USIZE];
            let mut sn_buffer = SurfaceNetsBuffer::default();
            let mut vertices_cache = Vec::with_capacity(8192);
            let slabs_ref = &relevant_slabs;
            let neighbors_ref = &relevant_neighbors;

        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);

        let z_chunks: Vec<(usize, usize)> = (0..num_threads)
            .map(|i| {
                let z_start = (i * TERRAIN_GRID_Z) / num_threads;
                let z_end = ((i + 1) * TERRAIN_GRID_Z) / num_threads;
                (z_start, z_end)
            })
            .filter(|(start, end)| start < end)
            .collect();

        // Découpage disjoint du buffer SDF sans réallocation
        let slice_stride = TERRAIN_GRID_Y * TERRAIN_GRID_X;
        let mut remaining = &mut sdf_buffer[..];
        let mut slices = Vec::with_capacity(z_chunks.len());
        for &(z_start, z_end) in &z_chunks {
            let len = (z_end - z_start) * slice_stride;
            let (head, tail) = remaining.split_at_mut(len);
            slices.push(head);
            remaining = tail;
        }

        std::thread::scope(|s| {
            for (&(z_start, z_end), slice) in z_chunks.iter().zip(slices) {
                s.spawn(move || {
                    for z in z_start..z_end {
                        let z_local = z - z_start;
                        let wz = origin[2] + (z as f32) * v_scale;

                        // Pré-calcul du relief par colonne (x, z) : 80 fois moins d'appels trigonométriques
                        let mut ground_y_col = [0.0f32; TERRAIN_GRID_X];
                        for x in 0..TERRAIN_GRID_X {
                            let wx = origin[0] + (x as f32) * v_scale;
                            ground_y_col[x] = procedural_base_height(wx, wz);
                        }

                        for y in 0..TERRAIN_GRID_Y {
                            let wy = origin[1] + (y as f32) * v_scale;
                            let y_offset = z_local * slice_stride + y * TERRAIN_GRID_X;
                            for x in 0..TERRAIN_GRID_X {
                                let mut d = wy - ground_y_col[x];
                                let cave_d = sample_cave_sdf(origin[0] + (x as f32) * v_scale, wy, wz, ground_y_col[x]);
                                if cave_d < 0.0 {
                                    d = d.max(-cave_d);
                                }
                                let crev_d = sample_crevasse_sdf(origin[0] + (x as f32) * v_scale, wy, wz, ground_y_col[x]);
                                if crev_d < 0.0 {
                                    d = d.max(-crev_d);
                                }
                                if !slabs_ref.is_empty() {
                                    let wx = origin[0] + (x as f32) * v_scale;
                                    for (slab, &neighbors) in slabs_ref.iter().zip(neighbors_ref.iter()) {
                                        let h_bound = slab.half_size.max(slab.half_height) + 0.15;
                                        if (wx - slab.center[0]).abs() > h_bound || (wy - slab.center[1]).abs() > h_bound || (wz - slab.center[2]).abs() > h_bound {
                                            continue;
                                        }
                                        let d_box = slab.signed_distance_with_neighbors([wx, wy, wz], neighbors);
                                        match slab.op {
                                            TerrainOpKind::Dig => d = d.max(-d_box),
                                            TerrainOpKind::Fill => d = d.min(d_box),
                                        }
                                    }
                                }
                                slice[y_offset + x] = d;
                            }
                        }
                    }
                });
            }
        });

        surface_nets(
            &sdf_buffer,
            &TerrainGridShape {},
            [0, 0, 0],
            [
                TERRAIN_GRID_X as u32 - 1,
                TERRAIN_GRID_Y as u32 - 1,
                TERRAIN_GRID_Z as u32 - 1,
            ],
            &mut sn_buffer,
        );

        if sn_buffer.indices.is_empty() {
            is_generating_flag.store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        }

        let v_len = sn_buffer.positions.len();
        vertices_cache.resize(v_len, bytemuck::Zeroable::zeroed());

        let v_chunk_size = (v_len + num_threads - 1) / num_threads;
        if v_chunk_size > 0 {
            let positions = &sn_buffer.positions;
            std::thread::scope(|s| {
                for (v_slice, p_slice) in vertices_cache.chunks_mut(v_chunk_size).zip(positions.chunks(v_chunk_size)) {
                    s.spawn(move || {
                        let eps = 0.02f32;
                        for i in 0..v_slice.len() {
                            let local = p_slice[i];
                            let mut wx = origin[0] + local[0] * v_scale;
                            let mut wy = origin[1] + local[1] * v_scale;
                            let mut wz = origin[2] + local[2] * v_scale;

                            // Alignement géométrique strict des sommets sur les faces et coins des cubes/dalles
                            let snap_tol = (v_scale * 0.70).max(0.35);
                            for (slab, &neighbors) in slabs_ref.iter().zip(neighbors_ref.iter()) {
                                let hx = slab.half_size;
                                let hy = slab.half_height;
                                let hz = slab.half_size;
                                let cx = slab.center[0];
                                let cy = slab.center[1];
                                let cz = slab.center[2];

                                let in_box_x = wx >= cx - hx - snap_tol && wx <= cx + hx + snap_tol;
                                let in_box_y = wy >= cy - hy - snap_tol && wy <= cy + hy + snap_tol;
                                let in_box_z = wz >= cz - hz - snap_tol && wz <= cz + hz + snap_tol;

                                if in_box_x && in_box_y && in_box_z {
                                    let on_neg_x = !neighbors.neg_x && (wx - (cx - hx)).abs() < snap_tol;
                                    let on_pos_x = !neighbors.pos_x && (wx - (cx + hx)).abs() < snap_tol;
                                    let on_neg_z = !neighbors.neg_z && (wz - (cz - hz)).abs() < snap_tol;
                                    let on_pos_z = !neighbors.pos_z && (wz - (cz + hz)).abs() < snap_tol;
                                    let on_floor = !neighbors.neg_y && (wy - (cy - hy)).abs() < snap_tol;

                                    if on_neg_x { wx = cx - hx; }
                                    else if on_pos_x { wx = cx + hx; }

                                    if on_neg_z { wz = cz - hz; }
                                    else if on_pos_z { wz = cz + hz; }

                                    if slab.op == TerrainOpKind::Fill {
                                        let on_ceiling = !neighbors.pos_y && (wy - (cy + hy)).abs() < snap_tol;
                                        if on_floor { wy = cy - hy; }
                                        else if on_ceiling { wy = cy + hy; }
                                    } else if on_floor {
                                        wy = cy - hy;
                                    }
                                }
                            }

                            let sample_local_sdf = |p: [f32; 3]| -> f32 {
                                let gy = procedural_base_height(p[0], p[2]);
                                let mut val = p[1] - gy;
                                let cave_d = sample_cave_sdf(p[0], p[1], p[2], gy);
                                if cave_d < 0.0 {
                                    val = val.max(-cave_d);
                                }
                                let crev_d = sample_crevasse_sdf(p[0], p[1], p[2], gy);
                                if crev_d < 0.0 {
                                    val = val.max(-crev_d);
                                }
                                for (slab, &neighbors) in slabs_ref.iter().zip(neighbors_ref.iter()) {
                                    let h_bound = slab.half_size.max(slab.half_height) + 0.15;
                                    if (p[0] - slab.center[0]).abs() > h_bound || (p[1] - slab.center[1]).abs() > h_bound || (p[2] - slab.center[2]).abs() > h_bound {
                                        continue;
                                    }
                                    let d_box = slab.signed_distance_with_neighbors(p, neighbors);
                                    match slab.op {
                                        TerrainOpKind::Dig => val = val.max(-d_box),
                                        TerrainOpKind::Fill => val = val.min(d_box),
                                    }
                                }
                                val
                            };

                            let nx = sample_local_sdf([wx + eps, wy, wz]) - sample_local_sdf([wx - eps, wy, wz]);
                            let ny = sample_local_sdf([wx, wy + eps, wz]) - sample_local_sdf([wx, wy - eps, wz]);
                            let nz = sample_local_sdf([wx, wy, wz + eps]) - sample_local_sdf([wx, wy, wz - eps]);
                            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                            let mut normal = [nx / len, ny / len, nz / len];

                            // Alignement composite des normales sur les faces et coins orthogonaux
                            let mut slab_norm = [0.0f32; 3];
                            let mut on_slab = false;
                            for (slab, &neighbors) in slabs_ref.iter().zip(neighbors_ref.iter()) {
                                let hx = slab.half_size;
                                let hy = slab.half_height;
                                let hz = slab.half_size;
                                let cx = slab.center[0];
                                let cy = slab.center[1];
                                let cz = slab.center[2];
                                let sign = if slab.op == TerrainOpKind::Dig { -1.0 } else { 1.0 };
                                let tol = 0.02f32;

                                if (wx - (cx - hx)).abs() < tol && !neighbors.neg_x {
                                    slab_norm[0] -= sign;
                                    on_slab = true;
                                }
                                if (wx - (cx + hx)).abs() < tol && !neighbors.pos_x {
                                    slab_norm[0] += sign;
                                    on_slab = true;
                                }
                                if (wy - (cy - hy)).abs() < tol && !neighbors.neg_y {
                                    slab_norm[1] -= sign;
                                    on_slab = true;
                                }
                                if (wy - (cy + hy)).abs() < tol && !neighbors.pos_y && slab.op == TerrainOpKind::Fill {
                                    slab_norm[1] += 1.0;
                                    on_slab = true;
                                }
                                if (wz - (cz - hz)).abs() < tol && !neighbors.neg_z {
                                    slab_norm[2] -= sign;
                                    on_slab = true;
                                }
                                if (wz - (cz + hz)).abs() < tol && !neighbors.pos_z {
                                    slab_norm[2] += sign;
                                    on_slab = true;
                                }
                            }
                            if on_slab {
                                let sl_len = (slab_norm[0] * slab_norm[0] + slab_norm[1] * slab_norm[1] + slab_norm[2] * slab_norm[2]).sqrt();
                                if sl_len > 1e-4 {
                                    normal = [slab_norm[0] / sl_len, slab_norm[1] / sl_len, slab_norm[2] / sl_len];
                                }
                            }

                            let base_y = procedural_base_height(wx, wz);
                            let biome = sample_biome(wx, wz);
                            let color = sample_biome_color([wx, wy, wz], base_y, biome);

                            v_slice[i] = GpuVertex {
                                position: [wx, wy, wz],
                                normal,
                                color,
                            };
                        }
                    });
                }
            });
        }

            let _ = mesh_sender.send(VoxelMeshResult {
                vertices: vertices_cache,
                indices: sn_buffer.indices,
                origin,
                version: job_version,
            });
            is_generating_flag.store(false, std::sync::atomic::Ordering::Relaxed);
        });
    }
}

impl Default for VoxelTerrain {
    fn default() -> Self {
        Self::new("1337")
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSceneUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    light_dir: [f32; 4],
    camera_pos: [f32; 4],
}

const SCENE_SHADER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    light_dir: vec4<f32>,
    camera_pos: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) world_position: vec3<f32>,
};

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = uniforms.model * vec4<f32>(model.position, 1.0);
    out.clip_position = uniforms.view_proj * world_pos;
    out.world_normal = (uniforms.model * vec4<f32>(model.normal, 0.0)).xyz;
    out.color = model.color;
    out.world_position = world_pos.xyz;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dpx = dpdx(in.world_position);
    let dpy = dpdy(in.world_position);
    let cross_p = cross(dpx, dpy);
    let cross_len_sq = dot(cross_p, cross_p);

    let n_len_sq = dot(in.world_normal, in.world_normal);
    let interp_norm = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal * inverseSqrt(n_len_sq), n_len_sq > 1e-6);

    var norm = interp_norm;
    if (cross_len_sq > 1e-8) {
        var face_norm = cross_p * inverseSqrt(cross_len_sq);
        if (dot(face_norm, interp_norm) < 0.0) {
            face_norm = -face_norm;
        }
        norm = face_norm;
    }

    let light = normalize(uniforms.light_dir.xyz);
    let ndotl = max(dot(norm, light), 0.0);
    let ambient = 0.32 + 0.14 * max(norm.y, 0.0);
    let diff = clamp(ndotl * 0.72 + ambient, 0.22, 1.0);
    let lit_color = in.color * diff;

    return vec4<f32>(lit_color, 1.0);
}
"#;

pub struct GpuSceneRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    color_texture: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    depth_texture: Option<(wgpu::Texture, wgpu::TextureView)>,
    egui_texture_id: Option<egui::TextureId>,
    mesh_cache: HashMap<String, (wgpu::Buffer, wgpu::Buffer, u32)>,
    fallback_box: Option<(wgpu::Buffer, wgpu::Buffer, u32)>,
    object_uniforms: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    terrain_uniform: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    cloud_mesh: Option<(wgpu::Buffer, wgpu::Buffer, u32)>,
    last_cloud_cam_pos: [f32; 3],
}

impl GpuSceneRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene_3d_shader"),
            source: wgpu::ShaderSource::Wgsl(SCENE_SHADER_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 12,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 24,
                            shader_location: 2,
                        },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
            color_texture: None,
            depth_texture: None,
            egui_texture_id: None,
            mesh_cache: HashMap::new(),
            fallback_box: None,
            object_uniforms: Vec::new(),
            terrain_uniform: None,
            cloud_mesh: None,
            last_cloud_cam_pos: [f32::MAX, f32::MAX, f32::MAX],
        }
    }

    pub fn render(
        &mut self,
        render_state: &eframe::egui_wgpu::RenderState,
        width: u32,
        height: u32,
        logical_size: egui::Vec2,
        camera_coords: [f32; 3],
        camera_yaw: f32,
        camera_pitch: f32,
        view_mode: ViewMode,
        zoom_scale: f32,
        objects: &[ScenePlacedObject],
        voxel_terrain: &mut VoxelTerrain,
    ) -> Option<egui::TextureId> {
        let device = &render_state.device;
        let queue = &render_state.queue;

        let need_realloc = match &self.color_texture {
            Some((_, _, w, h)) => *w != width || *h != height,
            None => true,
        };

        if need_realloc {
            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene_color_texture"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene_depth_texture"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            if let Some(tex_id) = self.egui_texture_id {
                render_state.renderer.write().update_egui_texture_from_wgpu_texture(
                    device,
                    &color_view,
                    wgpu::FilterMode::Linear,
                    tex_id,
                );
            } else {
                let tex_id = render_state.renderer.write().register_native_texture(
                    device,
                    &color_view,
                    wgpu::FilterMode::Linear,
                );
                self.egui_texture_id = Some(tex_id);
            }

            self.color_texture = Some((color_tex, color_view, width, height));
            self.depth_texture = Some((depth_tex, depth_view));
        }

        let (_, color_view, _, _) = self.color_texture.as_ref()?;
        let (_, depth_view) = self.depth_texture.as_ref()?;

        let (sy, cy) = camera_yaw.sin_cos();
        let (sp, cp) = if view_mode == ViewMode::Isometric {
            (-camera_pitch).sin_cos()
        } else {
            camera_pitch.sin_cos()
        };
        let cam = camera_coords;

        let view = [
            [cy, -sp * sy, cp * sy, 0.0],
            [0.0, cp, sp, 0.0],
            [-sy, -sp * cy, cp * cy, 0.0],
            [
                -(cy * cam[0] - sy * cam[2]),
                -(-sp * sy * cam[0] + cp * cam[1] - sp * cy * cam[2]),
                -(cp * sy * cam[0] + sp * cam[1] + cp * cy * cam[2]),
                1.0,
            ],
        ];

        let log_w = logical_size.x.max(1.0);
        let log_h = logical_size.y.max(1.0);
        let proj = if view_mode == ViewMode::Isometric {
            let inv_w = 2.0 * zoom_scale / log_w;
            let inv_h = 2.0 * zoom_scale / log_h;
            [
                [inv_w, 0.0, 0.0, 0.0],
                [0.0, inv_h, 0.0, 0.0],
                [0.0, 0.0, 1.0 / 500.0, 0.0],
                [0.0, 0.0, 0.5, 1.0],
            ]
        } else {
            let aspect = log_w / log_h;
            let fov_y = PERSPECTIVE_FOV_Y_DEG.to_radians();
            let f = 1.0 / (fov_y * 0.5).tan();
            let near = 0.2f32;
            let far = 800.0f32;
            [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, far / (far - near), 1.0],
                [0.0, 0.0, -(far * near) / (far - near), 0.0],
            ]
        };

        let view_proj = mat4_mul(&proj, &view);
        let light_dir = [0.42, 0.84, 0.34, 0.0];

        if self.fallback_box.is_none() {
            self.fallback_box = Some(create_fallback_gpu_box_mesh(device));
        }

        while self.object_uniforms.len() < objects.len() {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("object_uniform_buffer"),
                size: std::mem::size_of::<GpuSceneUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("object_bind_group"),
                layout: &self.bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            self.object_uniforms.push((buf, bg));
        }

        if self.terrain_uniform.is_none() {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain_uniform_buffer"),
                size: std::mem::size_of::<GpuSceneUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain_bind_group"),
                layout: &self.bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            self.terrain_uniform = Some((buf, bg));
        }

        let is_iso = view_mode == ViewMode::Isometric;
        let voxel_scale = if is_iso { 0.50f32 } else { TERRAIN_VOXEL_SCALE_PERSPECTIVE };
        voxel_terrain.update_mesh(camera_coords, is_iso, device);

        if !is_iso {
            let origin_delta = (voxel_terrain.origin[0] - self.last_cloud_cam_pos[0]).abs().max((voxel_terrain.origin[2] - self.last_cloud_cam_pos[2]).abs());
            if self.cloud_mesh.is_none() || origin_delta > 4.0 {
                self.last_cloud_cam_pos = voxel_terrain.origin;
                let t_min = [voxel_terrain.origin[0], voxel_terrain.origin[2]];
                let t_max = [
                    voxel_terrain.origin[0] + (TERRAIN_GRID_X as f32 - 1.0) * voxel_scale,
                    voxel_terrain.origin[2] + (TERRAIN_GRID_Z as f32 - 1.0) * voxel_scale,
                ];
                self.cloud_mesh = Some(generate_scientific_cloud_mesh(device, t_min, t_max));
            }
        }

        let is_outdoors = if is_iso {
            true
        } else {
            let ground_y = procedural_base_height(camera_coords[0], camera_coords[2]);
            if camera_coords[1] < ground_y - 1.2 {
                let cave_d = sample_cave_sdf(camera_coords[0], camera_coords[1], camera_coords[2], ground_y);
                let crev_d = sample_crevasse_sdf(camera_coords[0], camera_coords[1], camera_coords[2], ground_y);
                if cave_d < 0.0 {
                    false
                } else if crev_d < 0.0 {
                    true
                } else {
                    let mut has_rock_above = false;
                    let mut y_test = camera_coords[1] + 0.5;
                    while y_test <= ground_y + 1.0 {
                        if voxel_terrain.sample_sdf([camera_coords[0], y_test, camera_coords[2]]) <= 0.0 {
                            has_rock_above = true;
                            break;
                        }
                        y_test += 0.5;
                    }
                    !has_rock_above
                }
            } else {
                let mut rock_overhead = false;
                let mut y_test = camera_coords[1] + 0.6;
                let max_test = camera_coords[1] + 10.0;
                while y_test <= max_test {
                    if voxel_terrain.sample_sdf([camera_coords[0], y_test, camera_coords[2]]) <= 0.0 {
                        rock_overhead = true;
                        break;
                    }
                    y_test += 0.6;
                }
                !rock_overhead
            }
        };

        let clear_color = if is_outdoors {
            wgpu::Color { r: 0.43, g: 0.65, b: 0.89, a: 1.0 }
        } else {
            wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scene_3d_command_encoder"),
        });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene_3d_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            pass.set_pipeline(&self.pipeline);

            let identity_model = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let cam_pos_w = if view_mode == ViewMode::FirstPerson { 1.0 } else { 0.0 };
            let terrain_uniforms = GpuSceneUniforms {
                view_proj,
                model: identity_model,
                light_dir,
                camera_pos: [camera_coords[0], camera_coords[1], camera_coords[2], cam_pos_w],
            };
            if let Some((t_ubuf, _)) = self.terrain_uniform.as_ref() {
                queue.write_buffer(t_ubuf, 0, bytemuck::bytes_of(&terrain_uniforms));
            }

            if let (Some((_t_ubuf, t_bg)), Some((t_vbuf, t_ibuf, t_count))) = (
                self.terrain_uniform.as_ref(),
                voxel_terrain.gpu_mesh.as_ref(),
            ) {
                pass.set_bind_group(0, t_bg, &[]);
                pass.set_vertex_buffer(0, t_vbuf.slice(..));
                pass.set_index_buffer(t_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..*t_count, 0, 0..1);
            }

            if !is_iso {
                if let (Some((_t_ubuf, t_bg)), Some((c_vbuf, c_ibuf, c_count))) = (
                    self.terrain_uniform.as_ref(),
                    self.cloud_mesh.as_ref(),
                ) {
                    pass.set_bind_group(0, t_bg, &[]);
                    pass.set_vertex_buffer(0, c_vbuf.slice(..));
                    pass.set_index_buffer(c_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..*c_count, 0, 0..1);
                }
            }

            for (idx, obj) in objects.iter().enumerate() {
                let model = compute_model_matrix(obj.position, obj.rotation, obj.scale);
                let cam_pos_w = if view_mode == ViewMode::FirstPerson { 1.0 } else { 0.0 };
                let uniforms = GpuSceneUniforms {
                    view_proj,
                    model,
                    light_dir,
                    camera_pos: [camera_coords[0], camera_coords[1], camera_coords[2], cam_pos_w],
                };
                queue.write_buffer(&self.object_uniforms[idx].0, 0, bytemuck::bytes_of(&uniforms));
                pass.set_bind_group(0, &self.object_uniforms[idx].1, &[]);

                let mesh_opt = obj.obj_path.as_deref().and_then(|op| {
                    if !self.mesh_cache.contains_key(op) {
                        let mp = obj.mtl_path.as_deref().unwrap_or("");
                        if let Some(loaded_mesh) = crate::data_editor::get_cached_mesh(op, mp) {
                            let gpu_mesh = upload_mesh_to_gpu(device, &loaded_mesh);
                            self.mesh_cache.insert(op.to_string(), gpu_mesh);
                        }
                    }
                    self.mesh_cache.get(op)
                });

                let (v_buf, i_buf, count) = mesh_opt.or(self.fallback_box.as_ref())?;
                pass.set_vertex_buffer(0, v_buf.slice(..));
                pass.set_index_buffer(i_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..*count, 0, 0..1);
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
        self.egui_texture_id
    }
}

fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

fn compute_model_matrix(position: [f32; 3], rotation: [f32; 3], scale: [f32; 3]) -> [[f32; 4]; 4] {
    let r0 = transform_vertex_to_world([1.0, 0.0, 0.0], [0.0; 3], rotation, [1.0; 3]);
    let r1 = transform_vertex_to_world([0.0, 1.0, 0.0], [0.0; 3], rotation, [1.0; 3]);
    let r2 = transform_vertex_to_world([0.0, 0.0, 1.0], [0.0; 3], rotation, [1.0; 3]);

    [
        [r0[0] * scale[0], r0[1] * scale[0], r0[2] * scale[0], 0.0],
        [r1[0] * scale[1], r1[1] * scale[1], r1[2] * scale[1], 0.0],
        [r2[0] * scale[2], r2[1] * scale[2], r2[2] * scale[2], 0.0],
        [position[0], position[1], position[2], 1.0],
    ]
}

fn create_fallback_gpu_box_mesh(device: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
        ([0.0, 0.0, -1.0], [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]]),
        ([0.0, 1.0, 0.0], [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]]),
        ([0.0, -1.0, 0.0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
        ([1.0, 0.0, 0.0], [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]]),
        ([-1.0, 0.0, 0.0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]),
    ];

    for (norm, quad) in faces {
        let start = vertices.len() as u32;
        for pos in quad {
            vertices.push(GpuVertex {
                position: pos,
                normal: norm,
                color: [0.25, 0.85, 0.45],
            });
        }
        indices.extend_from_slice(&[start, start + 1, start + 2, start, start + 2, start + 3]);
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fallback_box_vbuf"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fallback_box_ibuf"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (vertex_buffer, index_buffer, indices.len() as u32)
}

fn upload_mesh_to_gpu(device: &wgpu::Device, mesh: &crate::data_editor::Mesh3DData) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let v_count = mesh.vertices.len();
    let mut normals = vec![[0.0f32; 3]; v_count];
    let mut valid_indices = Vec::with_capacity(mesh.faces.len() * 3);

    for face in &mesh.faces {
        let (i0, i1, i2) = (face[0], face[1], face[2]);
        if i0 < v_count && i1 < v_count && i2 < v_count {
            let v0 = mesh.vertices[i0];
            let v1 = mesh.vertices[i1];
            let v2 = mesh.vertices[i2];
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            normals[i0][0] += n[0]; normals[i0][1] += n[1]; normals[i0][2] += n[2];
            normals[i1][0] += n[0]; normals[i1][1] += n[1]; normals[i1][2] += n[2];
            normals[i2][0] += n[0]; normals[i2][1] += n[1]; normals[i2][2] += n[2];

            valid_indices.push(i0 as u32);
            valid_indices.push(i1 as u32);
            valid_indices.push(i2 as u32);
        }
    }

    for n in &mut normals {
        let len = (n[0]*n[0] + n[1]*n[1] + n[2]*n[2]).sqrt().max(1e-6);
        n[0] /= len;
        n[1] /= len;
        n[2] /= len;
    }

    let has_colors = mesh.vertex_colors.len() == v_count;
    let mut gpu_vertices = Vec::with_capacity(v_count);
    for (i, &pos) in mesh.vertices.iter().enumerate() {
        let col = if has_colors {
            mesh.vertex_colors[i]
        } else {
            mesh.diffuse_color
        };
        gpu_vertices.push(GpuVertex {
            position: pos,
            normal: normals[i],
            color: col,
        });
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_vertex_buffer"),
        contents: bytemuck::cast_slice(&gpu_vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_index_buffer"),
        contents: bytemuck::cast_slice(&valid_indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    (vertex_buffer, index_buffer, valid_indices.len() as u32)
}

pub struct MultiverseApp {
    pub peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
    pub local_id: Uuid,
    pub local_endpoint: String,
    pub world_seed: String,
    pub username: String,
    pub open_profiles: HashSet<Uuid>,
    pub prompt_input: String,
    pub responses_history: Vec<(String, String)>,
    pub chat_entries: Vec<ChatEntry>,
    pub live_json_stream: String,
    pub show_chat_logs: bool,
    pub llm_status: String,
    pub generated_windows: Vec<(String, UiNode)>,
    pub active_forms: Vec<ActiveForm>,
    pub models: HashMap<String, DynamicModelDef>,
    pub model_instances: HashMap<String, Vec<ModelInstance>>,
    pub open_data_tables: HashSet<String>,
    pub selected_peer_targets: HashMap<Uuid, Option<Uuid>>,
    pub incoming_messages: Arc<RwLock<Vec<DirectMessage>>>,
    pub selected_instances: HashSet<Uuid>,
    pub pending_bundles: Vec<ResourceBundle>,
    pub model_search_query: String,
    pub datatable_target_peers: HashMap<String, Option<Uuid>>,
    pub pack_target_peer: Option<Uuid>,
    pub pack_label_input: String,
    pub data_editor_state: DataEditorState,
    pub image_gen_prompt: String,
    pub image_gen_output_path: String,
    pub image_gen_status: String,
    pub image_gen_is_running: bool,
    pub image_gen_steps: usize,
    pub image_gen_negative_prompt: String,
    pub image_gen_guidance_scale: f64,
    pub image_gen_width: usize,
    pub image_gen_height: usize,
    image_gen_receiver: std::sync::mpsc::Receiver<Result<String, String>>,
    image_gen_sender: std::sync::mpsc::Sender<Result<String, String>>,
    pub deepseek_api_key: String,
    pub svg_prompt: String,
    pub svg_output_path: String,
    pub svg_status: String,
    pub svg_is_running: bool,
    svg_receiver: std::sync::mpsc::Receiver<Result<String, String>>,
    svg_sender: std::sync::mpsc::Sender<Result<String, String>>,
    pub triposr_image_path: String,
    pub triposr_output_path: String,
    pub triposr_status: String,
    pub triposr_server_url: String,
    pub triposr_is_running: bool,
    pub triposr_resolution: usize,
    pub triposr_iso_value: f32,
    pub pending_triposr_command: Option<serde_json::Value>,
    triposr_receiver: std::sync::mpsc::Receiver<Result<TripoSrResult, String>>,
    triposr_sender: std::sync::mpsc::Sender<Result<TripoSrResult, String>>,
    pub triposr_model_download_status: Arc<std::sync::Mutex<String>>,
    pub triposr_model_download_percent: Arc<std::sync::Mutex<Option<f32>>>,
    pub triposr_model_is_downloading: Arc<std::sync::atomic::AtomicBool>,
    triposr_model_download_receiver: std::sync::mpsc::Receiver<Result<String, String>>,
    triposr_model_download_sender: std::sync::mpsc::Sender<Result<String, String>>,
    cached_peers: Vec<PeerInfo>,
    tsr_engine: Option<Arc<crate::tsr::TSREngine>>,
    last_refresh: std::time::Instant,
    llm_engine: LlmEngine,
    action_receiver: std::sync::mpsc::Receiver<Result<LlmOutput, String>>,
    action_sender: std::sync::mpsc::Sender<Result<LlmOutput, String>>,
    http_client: reqwest::Client,
    active_rail_tab: Option<RailDrawerTab>,
    show_ai_modal: bool,
    placed_scene_objects: Vec<ScenePlacedObject>,
    show_cad_grid: bool,
    camera_orbit_active: bool,
    camera_coords: [f32; 3],
    pub dragged_asset: Option<Dragged3DAsset>,
    pub view_mode: ViewMode,
    pub active_gizmo: GizmoMode,
    pub selected_scene_object: Option<String>,
    pub grid_snap: bool,
    pub grid_step: f32,
    pub camera_yaw: f32,
    pub camera_pitch: f32,
    pub target_camera_yaw: f32,
    pub target_camera_pitch: f32,
    pub camera_velocity: [f32; 3],
    pub gpu_scene_renderer: Option<GpuSceneRenderer>,
    pub voxel_terrain: VoxelTerrain,
    pub last_synced_chunk: Option<[i32; 2]>,
    pub has_user_moved: bool,
    pub terrain_slab_level: u8,
    pub spiritual_orbs: Vec<SpiritualOrb>,
    pub spiritual_inventory: HashMap<RareEssenceKind, u32>,
    pub action_vault: SpatialActionVault,
    pub peer_vaults: HashMap<Uuid, SpatialActionVault>,
    pub solar_charge: f32,
    pub last_jump_time: std::time::Instant,
}

impl MultiverseApp {
    pub fn new(
        peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
        local_id: Uuid,
        local_endpoint: String,
        incoming_messages: Arc<RwLock<Vec<DirectMessage>>>,
    ) -> Self {
        let (action_sender, action_receiver) = std::sync::mpsc::channel();
        let (triposr_sender, triposr_receiver) = std::sync::mpsc::channel();
        let (triposr_model_download_sender, triposr_model_download_receiver) = std::sync::mpsc::channel();
        let (image_gen_sender, image_gen_receiver) = std::sync::mpsc::channel();
        let (svg_sender, svg_receiver) = std::sync::mpsc::channel();
        let tsr_engine = crate::tsr::TSREngine::new(Some("model.safetensors"))
            .map(Arc::new)
            .map_err(|e| tracing::warn!(error = %e, "Initialisation anticipée du moteur TSR non disponible"))
            .ok();
        let models = Self::load_models_registry();
        let model_instances = Self::load_instances_registry();

        let mut placed_scene_objects = vec![
            
        ];
        for instances in model_instances.values() {
            for inst in instances {
                let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(None, &inst.data);
                if !obj_p.is_empty() {
                    let label = inst.data.get("label").and_then(|v| v.as_str()).unwrap_or("Objet 3D").to_string();
                    let offset_x = (placed_scene_objects.len() as f32) * 2.0;
                    let mut placed_obj = ScenePlacedObject {
                        id: inst.instance_id.to_string(),
                        label,
                        position: [offset_x, 0.0, 0.0],
                        rotation: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        obj_path: Some(obj_p),
                        mtl_path: Some(mtl_p),
                        collider: None,
                    };
                    placed_obj.ensure_collider();
                    placed_scene_objects.push(placed_obj);
                }
            }
        }
        let deepseek_api_key = load_secret_from_vault(VAULT_DEEPSEEK_KEY)
            .or_else(|| {
                let env_key = std::env::var("DEEPSEEK_API_KEY").ok().filter(|k| !k.trim().is_empty());
                if let Some(ref k) = env_key {
                    let _ = save_secret_to_vault(VAULT_DEEPSEEK_KEY, k);
                }
                env_key
            })
            .unwrap_or_default();
        let show_ai_modal = deepseek_api_key.trim().is_empty();
        let username = match std::fs::read_to_string(USERNAME_FILE) {
            Ok(content) if !content.trim().is_empty() => content.trim().to_string(),
            _ => String::new(),
        };
        let world_seed = match std::fs::read_to_string(WORLD_SEED_FILE) {
            Ok(content) if !content.trim().is_empty() => content.trim().to_string(),
            _ => "1337".to_string(),
        };
        set_world_seed(&world_seed);

        let mut app = Self {
            peers,
            local_id,
            local_endpoint,
            world_seed: world_seed.clone(),
            username,
            open_profiles: HashSet::new(),
            prompt_input: String::new(),
            responses_history: Vec::new(),
            chat_entries: vec![ChatEntry {
                timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
                role: ChatRole::Log,
                message: "Nœud P2P initialisé avec succès".to_string(),
                json_payload: None,
            }],
            live_json_stream: String::new(),
            show_chat_logs: true,
            llm_status: "Prêt pour les requêtes".to_string(),
            generated_windows: Vec::new(),
            active_forms: Vec::new(),
            models,
            model_instances,
            open_data_tables: HashSet::new(),
            selected_peer_targets: HashMap::new(),
            incoming_messages,
            selected_instances: HashSet::new(),
            pending_bundles: Vec::new(),
            model_search_query: String::new(),
            datatable_target_peers: HashMap::new(),
            pack_target_peer: None,
            pack_label_input: "Pack de ressources".to_string(),
            data_editor_state: DataEditorState::load(),
            image_gen_prompt: String::new(),
            image_gen_output_path: "output_image.png".to_string(),
            image_gen_status: "En attente d'une instruction".to_string(),
            image_gen_is_running: false,
            image_gen_steps: 20,
            image_gen_negative_prompt: String::new(),
            image_gen_guidance_scale: 7.5,
            image_gen_width: 512,
            image_gen_height: 512,
            image_gen_receiver,
            image_gen_sender,
            deepseek_api_key,
            svg_prompt: String::new(),
            svg_output_path: "objects/vector_graphic.svg".to_string(),
            svg_status: "En attente d'une instruction SVG".to_string(),
            svg_is_running: false,
            svg_receiver,
            svg_sender,
            triposr_image_path: String::new(),
            triposr_output_path: "output_mesh.obj".to_string(),
            triposr_status: "En attente d'une image".to_string(),
            triposr_server_url: "http://127.0.0.1:8080".to_string(),
            triposr_is_running: false,
            triposr_resolution: 128,
            triposr_iso_value: 25.0,
            pending_triposr_command: None,
            triposr_receiver,
            triposr_sender,
            triposr_model_download_status: Arc::new(std::sync::Mutex::new(String::new())),
            triposr_model_download_percent: Arc::new(std::sync::Mutex::new(None)),
            triposr_model_is_downloading: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            triposr_model_download_receiver,
            triposr_model_download_sender,
            cached_peers: Vec::new(),
            tsr_engine,
            last_refresh: std::time::Instant::now() - std::time::Duration::from_secs(10),
            llm_engine: LlmEngine::new_plug_and_play(),
            action_receiver,
            action_sender,
            http_client: reqwest::Client::builder()
                .danger_accept_invalid_certs(true)
                .build()
                .unwrap_or_default(),
            active_rail_tab: None,
            show_ai_modal,
            placed_scene_objects,
            show_cad_grid: false,
            camera_orbit_active: false,
            camera_coords: [0.0, 1.75, -2.8],
            dragged_asset: None,
            view_mode: ViewMode::Isometric,
            active_gizmo: GizmoMode::Translate,
            selected_scene_object: None,
            grid_snap: true,
            grid_step: 1.0,
            camera_yaw: std::f32::consts::FRAC_PI_4,
            camera_pitch: 0.6154,
            target_camera_yaw: std::f32::consts::FRAC_PI_4,
            target_camera_pitch: 0.6154,
            camera_velocity: [0.0; 3],
            gpu_scene_renderer: None,
            voxel_terrain: VoxelTerrain::new(&world_seed),
            last_synced_chunk: None,
            has_user_moved: false,
            terrain_slab_level: 3,
            spiritual_orbs: Vec::new(),
            spiritual_inventory: Self::load_spiritual_inventory(),
            action_vault: SpatialActionVault::new(8.0, 70),
            peer_vaults: HashMap::new(),
            solar_charge: 1.0,
            last_jump_time: std::time::Instant::now() - std::time::Duration::from_secs(5),
        };
        app.relocate_to_activity_hotspot();
        if !app.username.trim().is_empty() {
            app.broadcast_username();
        }
        app
    }

    pub fn reload_tsr_engine(&mut self) {
        match crate::tsr::TSREngine::new(Some("model.safetensors")) {
            Ok(eng) => {
                self.tsr_engine = Some(Arc::new(eng));
                tracing::info!("Moteur TSR réinitialisé avec la session ONNX locale");
            }
            Err(e) => {
                tracing::warn!(error = %e, "Échec du rechargement du moteur TSR");
            }
        }
    }

    pub fn trigger_triposr_model_download(&mut self) {
        if self.triposr_model_is_downloading.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        self.triposr_model_is_downloading.store(true, std::sync::atomic::Ordering::Relaxed);
        let client = self.http_client.clone();
        let status_arc = self.triposr_model_download_status.clone();
        let percent_arc = self.triposr_model_download_percent.clone();
        let is_downloading = self.triposr_model_is_downloading.clone();
        let sender = self.triposr_model_download_sender.clone();

        if let Ok(mut status) = status_arc.lock() {
            *status = "Démarrage du téléchargement du modèle ONNX...".to_string();
        }
        if let Ok(mut pct) = percent_arc.lock() {
            *pct = Some(0.0);
        }

        tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;

            let dest_path = TRIPOSR_MODEL_PATH;
            let temp_path = format!("{dest_path}.tmp");

            if let Some(parent) = std::path::Path::new(dest_path).parent() {
                if let Err(e) = tokio::fs::create_dir_all(parent).await {
                    let err = format!("Impossible de créer le dossier 'models' : {e}");
                    is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                    let _ = sender.send(Err(err));
                    return;
                }
            }

            let request = client
                .get(TRIPOSR_MODEL_URL)
                .header(reqwest::header::USER_AGENT, "muystery-p2p/1.0");

            let mut res = match request.send().await {
                Ok(r) => r,
                Err(e) => {
                    let err = format!("Échec de connexion vers GitHub : {e}");
                    if let Ok(mut status) = status_arc.lock() {
                        *status = err.clone();
                    }
                    is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                    let _ = sender.send(Err(err));
                    return;
                }
            };

            if !res.status().is_success() {
                let err = format!("Erreur HTTP {} reçue de GitHub", res.status());
                if let Ok(mut status) = status_arc.lock() {
                    *status = err.clone();
                }
                is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                let _ = sender.send(Err(err));
                return;
            }

            let total_bytes = res.content_length().unwrap_or(0);
            let mut downloaded_bytes: u64 = 0;

            let mut file = match tokio::fs::File::create(&temp_path).await {
                Ok(f) => f,
                Err(e) => {
                    let err = format!("Impossible de créer le fichier temporaire '{temp_path}' : {e}");
                    is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                    let _ = sender.send(Err(err));
                    return;
                }
            };

            let mut last_update = std::time::Instant::now();
            loop {
                match res.chunk().await {
                    Ok(Some(chunk)) => {
                        if let Err(e) = file.write_all(&chunk).await {
                            let err = format!("Erreur d'écriture sur le disque : {e}");
                            is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                            let _ = tokio::fs::remove_file(&temp_path).await;
                            let _ = sender.send(Err(err));
                            return;
                        }
                        downloaded_bytes += chunk.len() as u64;

                        if last_update.elapsed().as_millis() > 150 {
                            let progress = if total_bytes > 0 {
                                (downloaded_bytes as f32 / total_bytes as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            if let Ok(mut pct) = percent_arc.lock() {
                                *pct = Some(progress);
                            }
                            if let Ok(mut status) = status_arc.lock() {
                                let dl_mb = downloaded_bytes as f64 / (1024.0 * 1024.0);
                                if total_bytes > 0 {
                                    let tot_mb = total_bytes as f64 / (1024.0 * 1024.0);
                                    let pct_val = progress * 100.0;
                                    *status = format!("{pct_val:.1}% ({dl_mb:.1}/{tot_mb:.1} Mo)");
                                } else {
                                    *status = format!("{dl_mb:.1} Mo téléchargés");
                                }
                            }
                            last_update = std::time::Instant::now();
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let err = format!("Interruption du téléchargement du flux : {e}");
                        is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                        let _ = tokio::fs::remove_file(&temp_path).await;
                        let _ = sender.send(Err(err));
                        return;
                    }
                }
            }

            if let Err(e) = file.flush().await {
                let err = format!("Échec de synchronisation du fichier : {e}");
                is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                let _ = tokio::fs::remove_file(&temp_path).await;
                let _ = sender.send(Err(err));
                return;
            }
            drop(file);

            if let Err(e) = tokio::fs::rename(&temp_path, dest_path).await {
                let err = format!("Échec du renommage vers '{dest_path}' : {e}");
                is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
                let _ = sender.send(Err(err));
                return;
            }

            is_downloading.store(false, std::sync::atomic::Ordering::Relaxed);
            if let Ok(mut pct) = percent_arc.lock() {
                *pct = Some(1.0);
            }
            if let Ok(mut status) = status_arc.lock() {
                *status = "Modèle ONNX TripoSR téléchargé et prêt".to_string();
            }

            let _ = sender.send(Ok("Modèle ONNX TripoSR téléchargé avec succès".to_string()));
        });
    }

    pub fn switch_world_seed(&mut self, new_seed: &str) {
        let clean_seed = new_seed.trim();
        if clean_seed.is_empty() {
            return;
        }
        let _ = std::fs::write(WORLD_SEED_FILE, clean_seed);
        self.world_seed = clean_seed.to_string();
        set_world_seed(clean_seed);

        self.voxel_terrain.switch_seed(clean_seed);
        if let Some(ref mut renderer) = self.gpu_scene_renderer {
            renderer.cloud_mesh = None;
            renderer.last_cloud_cam_pos = [f32::MAX, f32::MAX, f32::MAX];
        }
        self.last_synced_chunk = None;
        self.spiritual_orbs.clear();
        self.relocate_to_activity_hotspot();
        self.add_log_message(format!("Monde initialisé avec la graine (seed) « {clean_seed} »"));
        self.llm_status = format!("Monde {clean_seed} chargé avec succès");

        let center_chunk_x = (self.camera_coords[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
        let center_chunk_z = (self.camera_coords[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
        for dx in -2..=2 {
            for dz in -2..=2 {
                self.broadcast_chunk_request([center_chunk_x + dx, center_chunk_z + dz]);
            }
        }
    }

    pub fn stop_ai_action(&mut self) {
        self.llm_engine.abort();
        self.pending_triposr_command = None;
        self.live_json_stream.clear();
        self.llm_status = "Action interrompue".to_string();
        self.add_log_message("Action de l'IA interrompue par l'utilisateur".to_string());
    }

    pub fn load_spiritual_inventory() -> HashMap<RareEssenceKind, u32> {
        if let Ok(content) = std::fs::read_to_string(SPIRITUAL_INVENTORY_FILE) {
            if let Ok(inv) = serde_json::from_str::<HashMap<RareEssenceKind, u32>>(&content) {
                return inv;
            }
        }
        HashMap::new()
    }

    pub fn save_spiritual_inventory(&self) {
        if let Ok(json) = serde_json::to_string_pretty(&self.spiritual_inventory) {
            let _ = std::fs::write(SPIRITUAL_INVENTORY_FILE, json);
        }
    }

    pub fn check_and_spawn_essence_orb(&mut self, center: [f32; 3]) {
        if let Some(essence) = sample_rare_material(center) {
            let count = essence.orb_yield();
            for i in 0..count {
                let angle = i as f32 * 2.399_963_2; // Angle d'or pour distribution spatiale naturelle
                let radius = if i == 0 { 0.0 } else { 0.22 + (i as f32 * 0.08).min(0.55) };
                let ox = angle.cos() * radius;
                let oz = angle.sin() * radius;
                let oy = 0.22 + (i as f32 * 0.10);
                self.spiritual_orbs.push(SpiritualOrb {
                    id: Uuid::new_v4(),
                    essence,
                    base_position: [center[0] + ox, center[1] + oy, center[2] + oz],
                    current_position: [center[0] + ox, center[1] + oy, center[2] + oz],
                    created_at: std::time::Instant::now() + std::time::Duration::from_millis((i as u64) * 45),
                });
            }
            self.add_log_message(format!("Filon précieux déterré : {} (famille : {}) — {} orbes libérés", essence.display_name(), essence.family_name(), count));
        }
    }

    pub fn broadcast_username(&self) {
        let clean_name = self.username.trim();
        if clean_name.is_empty() {
            return;
        }
        let payload = serde_json::json!({
            "username": clean_name,
            "is_reply": false,
        });
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let broadcast_body = serde_json::json!({
            "channel": "identity_sync",
            "content": payload,
            "priority": "high",
        });
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&broadcast_body).send().await;
        });
    }

    pub fn send_username_reply(&self, target_peer_id: Uuid) {
        let clean_name = self.username.trim();
        if clean_name.is_empty() {
            return;
        }
        let payload = serde_json::json!({
            "username": clean_name,
            "is_reply": true,
        });
        send_peer_direct_message(
            self.peers.clone(),
            self.local_id,
            target_peer_id,
            "identity_sync".to_string(),
            payload,
            MessagePriority::High,
            self.http_client.clone(),
        );
    }

    fn load_models_registry() -> HashMap<String, DynamicModelDef> {
        if let Ok(content) = std::fs::read_to_string("models_registry.json") {
            if let Ok(loaded) = serde_json::from_str::<HashMap<String, DynamicModelDef>>(&content) {
                return loaded;
            }
        }
        HashMap::new()
    }

    pub fn navigate_to_instance_datatable(&mut self, instance_id_str: &str) {
        if let Ok(inst_uuid) = Uuid::parse_str(instance_id_str) {
            let mut found_model = None;
            let mut target_page = 0;
            for (m_name, list) in &self.model_instances {
                if let Some(pos) = list.iter().position(|i| i.instance_id == inst_uuid) {
                    found_model = Some(m_name.clone());
                    target_page = pos / self.data_editor_state.page_size.max(1);
                    break;
                }
            }
            if let Some(m_name) = found_model {
                self.data_editor_state.is_open = true;
                self.data_editor_state.selected_models.insert(m_name.clone());
                self.data_editor_state.set_page(&m_name, target_page);
                self.data_editor_state.save();
                self.open_data_tables.insert(m_name);
                self.selected_instances.clear();
                self.selected_instances.insert(inst_uuid);
            } else {
                self.data_editor_state.is_open = true;
            }
        } else {
            self.data_editor_state.is_open = true;
        }
    }

    pub fn add_user_message(&mut self, text: String) {
        let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
        self.chat_entries.push(ChatEntry {
            timestamp: timestamp.clone(),
            role: ChatRole::User,
            message: text.clone(),
            json_payload: None,
        });
        self.responses_history.insert(0, (timestamp, format!("Vous : {text}")));
    }

    pub fn add_assistant_message(&mut self, text: String, json: Option<String>) {
        let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
        self.chat_entries.push(ChatEntry {
            timestamp: timestamp.clone(),
            role: ChatRole::Assistant,
            message: text.clone(),
            json_payload: json,
        });
        self.responses_history.insert(0, (timestamp, text));
    }

    pub fn add_log_message(&mut self, text: String) {
        let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
        self.chat_entries.push(ChatEntry {
            timestamp: timestamp.clone(),
            role: ChatRole::Log,
            message: text.clone(),
            json_payload: None,
        });
        self.responses_history.insert(0, (timestamp, text));
    }

    fn save_models_registry(&self) {
        if let Ok(json) = serde_json::to_string_pretty(&self.models) {
            let _ = std::fs::write("models_registry.json", json);
        }
    }

    fn load_instances_registry() -> HashMap<String, Vec<ModelInstance>> {
        if let Ok(content) = std::fs::read_to_string("model_instances.json") {
            if let Ok(loaded) = serde_json::from_str::<HashMap<String, Vec<ModelInstance>>>(&content) {
                return loaded;
            }
        }
        HashMap::new()
    }

    fn save_instances_registry(&self) {
        if let Ok(json) = serde_json::to_string_pretty(&self.model_instances) {
            let _ = std::fs::write("model_instances.json", json);
        }
    }

    pub fn delete_model_local(&mut self, model_name: &str) {
        if let Some(instances) = self.model_instances.remove(model_name) {
            for inst in instances {
                let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(None, &inst.data);
                if !obj_p.is_empty() || !mtl_p.is_empty() {
                    delete_instance_disk_files(&obj_p, &mtl_p);
                    if let Some(ref mesh) = self.data_editor_state.active_3d_mesh {
                        if mesh.obj_path == obj_p {
                            self.data_editor_state.active_3d_mesh = None;
                        }
                    }
                }
                self.placed_scene_objects.retain(|o| o.id != inst.instance_id.to_string());
                self.selected_instances.remove(&inst.instance_id);
            }
        }

        self.models.remove(model_name);
        self.open_data_tables.remove(model_name);
        self.data_editor_state.selected_models.remove(model_name);
        self.datatable_target_peers.remove(model_name);
        self.save_models_registry();
        self.save_instances_registry();
        self.data_editor_state.save();

        self.add_log_message(format!("Modèle « {model_name} » et ses données supprimés"));
        self.llm_status = format!("Suppression du modèle {model_name} effectuée");
    }

    pub fn delete_model(&mut self, model_name: &str) {
        let is_creator = self.models.get(model_name).map(|m| m.creator_id == self.local_id).unwrap_or(false);
        self.delete_model_local(model_name);
        if is_creator {
            self.broadcast_model_deletion(model_name);
        }
    }

    fn broadcast_model_deletion(&mut self, model_name: &str) {
        let sync_payload = ModelSyncPayload {
            sync_type: "delete_model".to_string(),
            instance: None,
            bundle: None,
            deleted_model_name: Some(model_name.to_string()),
            deleted_instance_id: None,
        };
        let priority = "critical";
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let broadcast_body = serde_json::json!({
            "channel": "model_sync",
            "content": serde_json::to_value(sync_payload).unwrap_or(serde_json::Value::Null),
            "priority": priority,
        });
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&broadcast_body).send().await;
        });
        self.llm_status = format!("Suppression du modèle {model_name} diffusée au réseau");
    }

    pub fn delete_model_instance_local(&mut self, model_name: &str, instance_id: Uuid) {
        let mut found_obj_mtl = None;

        let models_to_check: Vec<String> = if model_name.is_empty() {
            self.model_instances.keys().cloned().collect()
        } else {
            vec![model_name.to_string()]
        };

        for m_name in models_to_check {
            if let Some(instances) = self.model_instances.get_mut(&m_name) {
                if let Some(pos) = instances.iter().position(|i| i.instance_id == instance_id) {
                    let removed = instances.remove(pos);
                    let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(None, &removed.data);
                    if !obj_p.is_empty() || !mtl_p.is_empty() {
                        found_obj_mtl = Some((obj_p, mtl_p));
                    }
                    break;
                }
            }
        }

        if let Some((obj_p, mtl_p)) = found_obj_mtl {
            delete_instance_disk_files(&obj_p, &mtl_p);
            if let Some(ref mesh) = self.data_editor_state.active_3d_mesh {
                if mesh.obj_path == obj_p {
                    self.data_editor_state.active_3d_mesh = None;
                }
            }
        }

        self.placed_scene_objects.retain(|o| o.id != instance_id.to_string());
        self.selected_instances.remove(&instance_id);
        self.save_instances_registry();

        self.add_log_message(format!("Instance {instance_id} et fichiers associés supprimés"));
        self.llm_status = "Suppression de l'instance effectuée".to_string();
    }

    pub fn delete_model_instance(&mut self, model_name: &str, instance_id: Uuid) {
        let resolved_model_and_creator = self
            .model_instances
            .iter()
            .find_map(|(m_name, list)| {
                list.iter()
                    .find(|i| i.instance_id == instance_id)
                    .map(|i| (m_name.clone(), i.creator_id == self.local_id))
            });

        let (effective_model_name, is_creator) = match resolved_model_and_creator {
            Some((m, creator)) => (m, creator),
            None => (model_name.to_string(), true),
        };

        self.delete_model_instance_local(&effective_model_name, instance_id);
        if is_creator {
            self.broadcast_instance_deletion(&effective_model_name, instance_id);
        }
    }

    fn broadcast_instance_deletion(&mut self, model_name: &str, instance_id: Uuid) {
        let sync_payload = ModelSyncPayload {
            sync_type: "delete_instance".to_string(),
            instance: None,
            bundle: None,
            deleted_model_name: if model_name.is_empty() { None } else { Some(model_name.to_string()) },
            deleted_instance_id: Some(instance_id),
        };
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let broadcast_body = serde_json::json!({
            "channel": "model_sync",
            "content": serde_json::to_value(sync_payload).unwrap_or(serde_json::Value::Null),
        });
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&broadcast_body).send().await;
        });
        self.llm_status = format!("Suppression de l'instance {instance_id} diffusée au réseau");
    }

    fn execute_prompt(&mut self, prompt: String) {
        if prompt.is_empty() {
            return;
        }

        self.llm_status = "Compréhension de l'intention en cours...".to_string();
        let available_positions = self.compute_available_placement_positions(6);
        let engine = self.llm_engine.clone();
        let sender = self.action_sender.clone();
        let models_summary: Vec<serde_json::Value> = self
            .models
            .values()
            .map(|m| {
                serde_json::json!({
                    "model_name": m.model_name,
                    "title": m.title,
                    "fields": m.fields.iter().map(|f| {
                        serde_json::json!({
                            "id": f.id,
                            "label": f.label,
                            "field_type": f.field_type,
                        })
                    }).collect::<Vec<_>>(),
                })
            })
            .collect();
        let last_image = if !self.triposr_image_path.is_empty() && std::path::Path::new(&self.triposr_image_path).exists() {
            Some(self.triposr_image_path.clone())
        } else if std::path::Path::new(&self.image_gen_output_path).exists() {
            Some(self.image_gen_output_path.clone())
        } else if std::path::Path::new(&self.svg_output_path).exists() {
            let png_candidate = std::path::Path::new(&self.svg_output_path).with_extension("png");
            if png_candidate.exists() {
                Some(png_candidate.to_string_lossy().to_string())
            } else {
                Some(self.svg_output_path.clone())
            }
        } else {
            None
        };

        let context_payload = serde_json::json!({
            "local_username": self.username,
            "peers": self.cached_peers,
            "available_models": models_summary,
            "last_generated_image": last_image,
            "has_deepseek_api_key": !self.deepseek_api_key.trim().is_empty(),
            "available_placement_positions": available_positions,
        });
        let peers_context = serde_json::to_string(&context_payload).unwrap_or_else(|_| "{}".to_string());

        let sender_stream = sender.clone();
        tokio::task::spawn_blocking(move || {
            match engine.process_intention_streaming(&prompt, &peers_context, move |chunk| {
                let _ = sender_stream.send(Ok(LlmOutput::StreamChunk(chunk)));
            }) {
                Ok(output) => {
                    let _ = sender.send(Ok(output));
                }
                Err(err) => {
                    let _ = sender.send(Err(format!("Échec de l'analyse cognitive : {err}")));
                }
            }
        });
    }

    fn route_and_inject_model_instance(&mut self, model_def: DynamicModelDef, user_prompt: String) {
        let engine = self.llm_engine.clone();
        let sender = self.action_sender.clone();
        let schema_json = serde_json::to_string(&model_def).unwrap_or_default();
        let sender_stream = sender.clone();

        tokio::task::spawn_blocking(move || {
            match engine.process_with_rule_streaming(RULE_INSTANCE_INJECTION, &user_prompt, &schema_json, move |chunk| {
                let _ = sender_stream.send(Ok(LlmOutput::StreamChunk(chunk)));
            }) {
                Ok(output) => {
                    let _ = sender.send(Ok(output));
                }
                Err(err) => {
                    let _ = sender.send(Err(format!("Échec de l'injection d'instance : {err}")));
                }
            }
        });
    }

    fn trigger_llm_pipeline(&mut self) {
        let prompt = self.prompt_input.trim().to_string();
        if prompt.is_empty() {
            return;
        }

        self.add_user_message(prompt.clone());
        self.live_json_stream.clear();

        if prompt.starts_with("sk-") && prompt.len() > 10 {
            self.deepseek_api_key = prompt.clone();
            let _ = save_secret_to_vault(VAULT_DEEPSEEK_KEY, &prompt);
            self.add_assistant_message("Clé API DeepSeek enregistrée avec succès dans le coffre-fort système".to_string(), None);
            self.llm_status = "Clé API DeepSeek enregistrée dans le coffre-fort".to_string();
            self.prompt_input.clear();
            return;
        }

        // Interception directe si la commande JSON est injectée directement dans le prompt
        if (prompt.starts_with('{') && prompt.ends_with('}')) || (prompt.starts_with('[') && prompt.ends_with(']')) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&prompt) {
                let pretty = serde_json::to_string_pretty(&val).unwrap_or_default();
                self.live_json_stream = pretty;
                if let Some(commands) = val.get("commands").and_then(|c| c.as_array()) {
                    let _ = self.action_sender.send(Ok(LlmOutput::CommandBatch(commands.clone())));
                    self.prompt_input.clear();
                    return;
                } else if val.get("type").is_some() || val.get("action").is_some() {
                    let _ = self.action_sender.send(Ok(LlmOutput::JsonAction(val)));
                    self.prompt_input.clear();
                    return;
                }
            }
        }

        self.prompt_input.clear();
        self.execute_prompt(prompt);
    }

    fn execute_network_action(&mut self, action_json: &serde_json::Value) {
        self.llm_status = format!("Commande réseau exécutée : {}", action_json);
        let client = self.http_client.clone();
        let self_ep = self.local_endpoint.clone();
        let peers_arc = self.peers.clone();
        let local_id = self.local_id;
        let priority = action_json.get("priority").and_then(|v| v.as_str()).unwrap_or("normal").to_string();
        let action_clone = action_json.clone();
        tokio::spawn(async move {
            if let Some(endpoint) = action_clone.get("target_endpoint").and_then(|v| v.as_str()) {
                let target_peer_id = {
                    let guard = peers_arc.read().await;
                    guard.values().find(|p| p.endpoint == endpoint).map(|p| p.id)
                };
                if let Some(target_id) = target_peer_id {
                    let channel = action_clone.get("channel").and_then(|v| v.as_str()).unwrap_or("general").to_string();
                    let content = action_clone.get("content").cloned().unwrap_or(serde_json::Value::Null);
                    let prio = match priority.as_str() {
                        "low" => MessagePriority::Low,
                        "high" => MessagePriority::High,
                        "critical" => MessagePriority::Critical,
                        _ => MessagePriority::Normal,
                    };
                    send_peer_direct_message(peers_arc, local_id, target_id, channel, content, prio, client);
                } else {
                    let url = format!("{}/message", endpoint.trim_end_matches('/'));
                    let payload = serde_json::json!({
                        "id": Uuid::new_v4(),
                        "sender_id": local_id,
                        "channel": action_clone.get("channel").and_then(|v| v.as_str()).unwrap_or("general"),
                        "content": action_clone.get("content").unwrap_or(&serde_json::Value::Null),
                        "timestamp": chrono::Utc::now(),
                        "priority": priority,
                    });
                    let _ = client.post(&url).json(&payload).send().await;
                }
            } else if action_clone.get("action").and_then(|v| v.as_str()) == Some("broadcast") {
                let url = format!("{}/broadcast", self_ep.trim_end_matches('/'));
                let payload = serde_json::json!({
                    "channel": action_clone.get("channel").and_then(|v| v.as_str()).unwrap_or("general"),
                    "content": action_clone.get("content").unwrap_or(&serde_json::Value::Null),
                    "priority": priority,
                });
                let _ = client.post(&url).json(&payload).send().await;
            }
        });
    }

    pub fn launch_triposr_transformation(
        &mut self,
        image_path: String,
        output_path: String,
        label: Option<String>,
        model_name: Option<String>,
        data: Option<serde_json::Map<String, serde_json::Value>>,
        resolution: Option<usize>,
        iso_value: Option<f32>,
    ) {
        if image_path.is_empty() {
            self.triposr_status = "Veuillez sélectionner une image valide".to_string();
            return;
        }

        let effective_image_path = if image_path.to_lowercase().ends_with(".svg") {
            let png_path = std::path::Path::new(&image_path)
                .with_extension("png")
                .to_string_lossy()
                .to_string();
            if let Err(err) = rasterize_svg_to_png(
                std::path::Path::new(&image_path),
                std::path::Path::new(&png_path),
                512,
            ) {
                self.triposr_status = format!("Erreur de pixellisation SVG : {err}");
                return;
            }
            png_path
        } else {
            image_path
        };

        let engine = match &self.tsr_engine {
            Some(eng) => eng.clone(),
            None => match crate::tsr::TSREngine::new(Some("model.safetensors")) {
                Ok(eng) => {
                    let arc_eng = Arc::new(eng);
                    self.tsr_engine = Some(arc_eng.clone());
                    arc_eng
                }
                Err(err) => {
                    self.triposr_status = format!("Erreur d'initialisation TSR : {err}");
                    return;
                }
            },
        };

        let generated_id = Uuid::new_v4().to_string();
        let extracted_id = std::path::Path::new(&output_path)
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .filter(|s| *s != "objects" && !s.is_empty())
            .map(|s| s.to_string());
        let object_id = extracted_id.unwrap_or(generated_id);

        let effective_output_path = if output_path.is_empty() || output_path == "output_mesh.obj" {
            format!("objects/{object_id}/mesh.obj")
        } else if !output_path.contains('/') && !output_path.contains('\\') {
            format!("objects/{object_id}/{output_path}")
        } else {
            output_path
        };

        let mtl_path = std::path::Path::new(&effective_output_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| {
                let parent = std::path::Path::new(&effective_output_path)
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."));
                parent.join(format!("{s}.mtl")).to_string_lossy().to_string()
            })
            .unwrap_or_else(|| format!("objects/{object_id}/mesh.mtl"));

        let final_label = label.unwrap_or_else(|| format!("Objet #{}", &object_id[..6]));

        self.triposr_is_running = true;
        self.triposr_status = "Reconstruction 3D en cours...".to_string();
        let sender = self.triposr_sender.clone();
        let server_url = self.triposr_server_url.clone();
        let target_obj_path = effective_output_path.clone();
        let run_image_path = effective_image_path;
        let object_id_clone = object_id;
        let label_clone = final_label;

        tokio::task::spawn_blocking(move || {
            match crate::triposr::run_triposr_transformation(
                &engine,
                &run_image_path,
                &target_obj_path,
                resolution,
                iso_value,
                Some(&server_url),
            ) {
                Ok(out) => {
                    let _ = sender.send(Ok(TripoSrResult {
                        message: out.message,
                        object_id: object_id_clone,
                        label: label_clone,
                        obj_path: target_obj_path,
                        mtl_path,
                        model_name,
                        data,
                        collider: out.collider,
                    }));
                }
                Err(err) => {
                    let _ = sender.send(Err(format!("Erreur TripoSR : {err}")));
                }
            }
        });
    }

    pub fn launch_image_generation(
        &mut self,
        prompt: String,
        output_path: String,
        negative_prompt: Option<String>,
        width: Option<usize>,
        height: Option<usize>,
        steps: Option<usize>,
        guidance_scale: Option<f64>,
    ) {
        if prompt.trim().is_empty() {
            self.image_gen_status = "Le prompt de génération d'image ne peut être vide".to_string();
            return;
        }

        self.image_gen_is_running = true;
        self.image_gen_status = "Génération de l'image en cours (Stable Diffusion)...".to_string();
        let sender = self.image_gen_sender.clone();

        tokio::task::spawn_blocking(move || {
            match crate::onair::run_sd_generation(
                &prompt,
                negative_prompt.as_deref(),
                std::path::Path::new(&output_path),
                steps,
                guidance_scale,
                width,
                height,
                false,
            ) {
                Ok(msg) => {
                    let _ = sender.send(Ok(msg));
                }
                Err(err) => {
                    let _ = sender.send(Err(err));
                }
            }
        });
    }

    pub fn launch_svg_generation(&mut self, prompt: String, output_path: String, api_key: String) {
        let clean_prompt = prompt.trim().to_string();
        if clean_prompt.is_empty() {
            self.svg_status = "Le prompt SVG ne peut pas être vide".to_string();
            return;
        }
        let key = api_key.trim().to_string();
        if key.is_empty() {
            self.svg_status = "Clé API DeepSeek manquante : veuillez la renseigner en haut de la fenêtre".to_string();
            self.show_ai_modal = true;
            return;
        }

        self.svg_is_running = true;
        self.svg_status = "Génération SVG en cours via DeepSeek...".to_string();
        let sender = self.svg_sender.clone();
        let client = self.http_client.clone();

        tokio::spawn(async move {
            let payload = serde_json::json!({
                "model": "deepseek-chat",
                "messages": [
                    {
                        "role": "system",
                        "content": "Tu es un générateur de code vectoriel SVG expert. Réponds exclusivement avec le balisage XML SVG valide, sans fioritures, sans explications, et sans blocs Markdown. Le document doit démarrer par <svg et s'achever par </svg>. Le fond doit rester transparent sans aucun rectangle d'arrière-plan opaque."
                    },
                    {
                        "role": "user",
                        "content": format!("Génère un SVG autonome, stylisé et complet pour : {clean_prompt}")
                    }
                ],
                "temperature": 0.2
            });

            let response = client
                .post("https://api.deepseek.com/chat/completions")
                .bearer_auth(key)
                .json(&payload)
                .send()
                .await;

            match response {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(data) = resp.json::<serde_json::Value>().await {
                        let raw_content = data["choices"][0]["message"]["content"]
                            .as_str()
                            .unwrap_or_default();
                        let trimmed = raw_content
                            .trim()
                            .trim_start_matches("```xml")
                            .trim_start_matches("```svg")
                            .trim_start_matches("```")
                            .trim_end_matches("```")
                            .trim();

                        if let Some(parent) = std::path::Path::new(&output_path).parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        if let Err(e) = std::fs::write(&output_path, trimmed) {
                            let _ = sender.send(Err(format!("Erreur d'écriture du fichier : {e}")));
                        } else {
                            let png_path = std::path::Path::new(&output_path)
                                .with_extension("png")
                                .to_string_lossy()
                                .to_string();
                            if let Err(err) = rasterize_svg_to_png(
                                std::path::Path::new(&output_path),
                                std::path::Path::new(&png_path),
                                512,
                            ) {
                                tracing::warn!(error = %err, "Échec de pixellisation SVG vers PNG");
                                let _ = sender.send(Ok(output_path));
                            } else {
                                let _ = sender.send(Ok(png_path));
                            }
                        }
                    } else {
                        let _ = sender.send(Err("Réponse DeepSeek non conforme".to_string()));
                    }
                }
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    let _ = sender.send(Err(format!("Erreur API DeepSeek ({status}) : {body}")));
                }
                Err(err) => {
                    let _ = sender.send(Err(format!("Échec de communication HTTP : {err}")));
                }
            }
        });
    }

    fn handle_single_command(&mut self, cmd: serde_json::Value) {
        let cmd_type = cmd.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match cmd_type {
            "narrate" => {
                if let Some(msg) = cmd.get("message").and_then(|v| v.as_str()) {
                    self.add_assistant_message(msg.to_string(), None);
                    self.llm_status = "Message narratif reçu".to_string();
                }
            }
            "dig_terrain" => {
                if self.view_mode == ViewMode::Isometric {
                    self.llm_status = "Modification du terrain désactivée en vue orthographique".to_string();
                    return;
                }
                let pos = cmd.get("position").and_then(|v| v.as_array());
                let requested_size = cmd.get("size").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let half_size = (requested_size.clamp(0.2, 3.0) * 0.5).max(0.1);
                let step = half_size * 2.0;
                let unit_h = step / 3.0;
                let slab_level = cmd.get("slab_level")
                    .and_then(|v| v.as_u64())
                    .map(|l| (l as u8).clamp(1, 3))
                    .unwrap_or(self.terrain_slab_level.clamp(1, 3));
                let half_height = if slab_level == 3 { half_size } else { (unit_h * slab_level as f32) * 0.5 };
                let h_step = if slab_level == 3 { step } else { unit_h };
                let raw_center = if let Some(p) = pos {
                    [
                        p.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        p.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        p.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let center = [
                    (raw_center[0] / step).floor() * step + half_size,
                    (raw_center[1] / h_step).floor() * h_step + half_height,
                    (raw_center[2] / step).floor() * step + half_size,
                ];
                match self.action_vault.validate_and_record(self.local_id, self.camera_coords, center, TerrainOpKind::Dig) {
                    Ok(proof) => {
                        if self.voxel_terrain.dig_slab(center, half_size, half_height) {
                            self.broadcast_terrain_slab(TerrainSlab { center, half_size, half_height, op: TerrainOpKind::Dig }, proof);
                            self.check_and_spawn_essence_orb(center);
                        }
                        self.llm_status = format!("Terrain creusé ({}/3) en ({:.1}, {:.1}, {:.1})", slab_level, center[0], center[1], center[2]);
                    }
                    Err(reason) => self.llm_status = format!("Refus d'action géologique : {reason}"),
                }
            }
            "fill_terrain" => {
                if self.view_mode == ViewMode::Isometric {
                    self.llm_status = "Modification du terrain désactivée en vue orthographique".to_string();
                    return;
                }
                let pos = cmd.get("position").and_then(|v| v.as_array());
                let requested_size = cmd.get("size").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let half_size = (requested_size.clamp(0.2, 3.0) * 0.5).max(0.1);
                let step = half_size * 2.0;
                let unit_h = step / 3.0;
                let slab_level = cmd.get("slab_level")
                    .and_then(|v| v.as_u64())
                    .map(|l| (l as u8).clamp(1, 3))
                    .unwrap_or(self.terrain_slab_level.clamp(1, 3));
                let half_height = if slab_level == 3 { half_size } else { (unit_h * slab_level as f32) * 0.5 };
                let h_step = if slab_level == 3 { step } else { unit_h };
                let raw_center = if let Some(p) = pos {
                    [
                        p.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        p.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        p.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let center = [
                    (raw_center[0] / step).floor() * step + half_size,
                    (raw_center[1] / h_step).floor() * h_step + half_height,
                    (raw_center[2] / step).floor() * step + half_size,
                ];
                match self.action_vault.validate_and_record(self.local_id, self.camera_coords, center, TerrainOpKind::Fill) {
                    Ok(proof) => {
                        if self.voxel_terrain.fill_slab(center, half_size, half_height) {
                            self.broadcast_terrain_slab(TerrainSlab { center, half_size, half_height, op: TerrainOpKind::Fill }, proof);
                        }
                        self.llm_status = format!("Terrain posé ({}/3) en ({:.1}, {:.1}, {:.1})", slab_level, center[0], center[1], center[2]);
                    }
                    Err(reason) => self.llm_status = format!("Refus d'action géologique : {reason}"),
                }
            }
            "place_object" => {
                let obj_id = cmd.get("object_id").and_then(|v| v.as_str()).unwrap_or("");
                let m_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("");
                let mut found_asset = None;

                for (model_key, instances) in &self.model_instances {
                    if m_name.is_empty() || model_key == m_name {
                        for inst in instances {
                            if obj_id.is_empty() || inst.instance_id.to_string().starts_with(obj_id) {
                                let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(None, &inst.data);
                                if !obj_p.is_empty() {
                                    let label = inst.data.get("label").and_then(|v| v.as_str()).unwrap_or("Objet 3D").to_string();
                                    found_asset = Some((inst.instance_id.to_string(), label, obj_p, mtl_p));
                                    break;
                                }
                            }
                        }
                    }
                    if found_asset.is_some() { break; }
                }

                if let Some((inst_id, label, obj_p, mtl_p)) = found_asset {
                    let pos = cmd.get("position").and_then(|v| v.as_array());
                    let position = if let Some(p) = pos {
                        [
                            p.get(0).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                            p.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                            p.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        ]
                    } else {
                        self.compute_available_placement_positions(1)
                            .first()
                            .copied()
                            .unwrap_or([(self.placed_scene_objects.len() as f32) * 2.0, 0.0, 0.0])
                    };
                    let new_id = Uuid::new_v4().to_string();
                    let mut placed_obj = ScenePlacedObject {
                        id: new_id.clone(),
                        label: label.clone(),
                        position,
                        rotation: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        obj_path: Some(obj_p),
                        mtl_path: Some(mtl_p),
                        collider: None,
                    };
                    placed_obj.ensure_collider();
                    self.placed_scene_objects.push(placed_obj);
                    self.selected_scene_object = Some(new_id);
                    self.llm_status = format!("Objet « {} » déposé sur la scène", label);
                }
            }
            "set_view_mode" => {
                if let Some(mode_str) = cmd.get("mode").and_then(|v| v.as_str()) {
                    if mode_str == "first_person" {
                        self.view_mode = ViewMode::FirstPerson;
                        let ground_height = self.sample_environment_height(self.camera_coords[0], self.camera_coords[2], self.camera_coords[1]);
                        self.camera_coords[1] = ground_height + 1.75;
                        self.camera_pitch = 0.0;
                        self.target_camera_pitch = 0.0;
                        self.target_camera_yaw = self.camera_yaw;
                        self.camera_velocity = [0.0; 3];
                        self.llm_status = "Mode première personne activé".to_string();
                    } else {
                        self.view_mode = ViewMode::Isometric;
                        self.camera_yaw = std::f32::consts::FRAC_PI_4;
                        self.camera_pitch = 0.6154;
                        self.target_camera_yaw = std::f32::consts::FRAC_PI_4;
                        self.target_camera_pitch = 0.6154;
                        self.camera_velocity = [0.0; 3];
                        self.llm_status = "Vue isométrique activée".to_string();
                    }
                }
            }
            "transform_object" => {
                let obj_id = cmd.get("object_id").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(obj) = self.placed_scene_objects.iter_mut().find(|o| o.id == obj_id || o.id.starts_with(obj_id)) {
                    if let Some(pos) = cmd.get("position").and_then(|v| v.as_array()) {
                        if pos.len() >= 3 {
                            obj.position = [
                                pos[0].as_f64().unwrap_or(obj.position[0] as f64) as f32,
                                pos[1].as_f64().unwrap_or(obj.position[1] as f64) as f32,
                                pos[2].as_f64().unwrap_or(obj.position[2] as f64) as f32,
                            ];
                        }
                    }
                    if let Some(rot) = cmd.get("rotation").and_then(|v| v.as_array()) {
                        if rot.len() >= 3 {
                            obj.rotation = [
                                rot[0].as_f64().unwrap_or(obj.rotation[0] as f64) as f32,
                                rot[1].as_f64().unwrap_or(obj.rotation[1] as f64) as f32,
                                rot[2].as_f64().unwrap_or(obj.rotation[2] as f64) as f32,
                            ];
                        }
                    }
                    if let Some(sc) = cmd.get("scale").and_then(|v| v.as_array()) {
                        if sc.len() >= 3 {
                            obj.scale = [
                                sc[0].as_f64().unwrap_or(obj.scale[0] as f64) as f32,
                                sc[1].as_f64().unwrap_or(obj.scale[1] as f64) as f32,
                                sc[2].as_f64().unwrap_or(obj.scale[2] as f64) as f32,
                            ];
                        }
                    }
                    self.llm_status = format!("Transformation appliquée à {}", obj.label);
                }
            }
            "align_objects" => {
                let step = cmd.get("grid_step").and_then(|v| v.as_f64()).map(|s| s as f32).unwrap_or(self.grid_step);
                for obj in &mut self.placed_scene_objects {
                    obj.position[0] = (obj.position[0] / step).round() * step;
                    obj.position[2] = (obj.position[2] / step).round() * step;
                }
                self.llm_status = "Objets alignés sur la grille 3D".to_string();
            }
            "set_world_seed" => {
                if let Some(seed_str) = cmd.get("seed").and_then(|v| v.as_str()) {
                    self.switch_world_seed(seed_str);
                }
            }
            "datamodel_form" => {
                let title = cmd.get("title").and_then(|v| v.as_str()).unwrap_or("Formulaire").to_string();
                let model_name = cmd
                    .get("model_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| title.to_lowercase().replace(' ', "_"));
                let mut fields = Vec::new();
                if let Some(fields_arr) = cmd.get("fields").and_then(|v| v.as_array()) {
                    for f in fields_arr {
                        let id = f.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let label = f.get("label").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let field_type = f.get("field_type").and_then(|v| v.as_str()).unwrap_or("text").to_string();
                        let required = f.get("required").and_then(|v| v.as_bool()).unwrap_or(false);
                        let options: Vec<String> = f
                            .get("options")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|item| item.as_str().map(|s| s.to_string()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let initial_value = if id == "deepseek_api_key" && !self.deepseek_api_key.is_empty() {
                            self.deepseek_api_key.clone()
                        } else if field_type == "select" {
                            options.first().cloned().unwrap_or_default()
                        } else {
                            String::new()
                        };
                        fields.push(ActiveFormField {
                            id,
                            label,
                            field_type,
                            options,
                            required,
                            value: initial_value,
                        });
                    }
                }
                self.llm_status = format!("Formulaire ouvert : {title}");
                self.active_forms.push(ActiveForm {
                    model_name,
                    title,
                    fields,
                });
            }
            "download_triposr_model" => {
                self.trigger_triposr_model_download();
                self.active_rail_tab = Some(RailDrawerTab::Generation);
                self.llm_status = "Téléchargement du modèle ONNX TripoSR initié".to_string();
            }
            "rig_object" => {
                let target_obj = cmd.get("object_id").and_then(|v| v.as_str()).unwrap_or("");
                let m_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("");
                let skeleton_type = cmd.get("skeleton_type").and_then(|v| v.as_str()).unwrap_or("humanoid");
                let animation = cmd.get("animation").and_then(|v| v.as_str()).unwrap_or("none");

                let mut found_obj_path = None;
                let mut found_label = String::from("Objet");

                for obj in &self.placed_scene_objects {
                    if (target_obj.is_empty() || obj.id.starts_with(target_obj)) && obj.obj_path.is_some() {
                        found_obj_path = obj.obj_path.clone();
                        found_label = obj.label.clone();
                        break;
                    }
                }

                if found_obj_path.is_none() {
                    for instances in self.model_instances.values() {
                        for inst in instances {
                            let (op, _) = crate::data_editor::extract_obj_and_mtl_paths(None, &inst.data);
                            if !op.is_empty() && (target_obj.is_empty() || inst.instance_id.to_string().starts_with(target_obj)) {
                                found_obj_path = Some(op);
                                found_label = inst.data.get("label").and_then(|l| l.as_str()).unwrap_or("Objet").to_string();
                                break;
                            }
                        }
                        if found_obj_path.is_some() { break; }
                    }
                }

                if let Some(ref path) = found_obj_path {
                    let pipeline = crate::rigging::RiggingPipeline::new();
                    match pipeline.rig_mesh(path, skeleton_type) {
                        Ok(res) => {
                            let msg = format!("Armature RigNet générée : {} os liés pour « {} » (anim : {})", res.joints_count, found_label, animation);
                            self.add_log_message(msg.clone());
                            self.llm_status = msg;
                        }
                        Err(err) => {
                            self.add_log_message(format!("Échec du rigging de « {} » : {err}", found_label));
                        }
                    }
                } else {
                    self.add_log_message(format!("Aucun maillage 3D localisé pour le rigging demandé ({target_obj})"));
                }
            }
            "route_model" => {
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let user_prompt = cmd
                    .get("user_prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();

                if let Some(model_def) = self.models.get(&model_name).cloned() {
                    self.llm_status = format!("Routage vers le modèle {}...", model_def.title);
                    self.route_and_inject_model_instance(model_def, user_prompt);
                } else {
                    self.add_log_message(format!("Le modèle « {model_name} » est introuvable dans le registre."));
                    self.llm_status = format!("Modèle introuvable : {model_name}");
                }
            }
            "insert_instance" => {
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if let Some(data_obj) = cmd.get("data").and_then(|v| v.as_object()) {
                    self.insert_instance_data(&model_name, data_obj.clone());
                }
            }
            "set_deepseek_api_key" => {
                if let Some(key) = cmd.get("api_key").and_then(|v| v.as_str()) {
                    let clean_key = key.trim().to_string();
                    if !clean_key.is_empty() {
                        self.deepseek_api_key = clean_key.clone();
                        if let Err(err) = save_secret_to_vault(VAULT_DEEPSEEK_KEY, &clean_key) {
                            tracing::warn!(%err, "Impossible d'enregistrer la clé DeepSeek dans le coffre-fort système");
                        }
                        self.active_forms.retain(|f| f.model_name != "api_config");
                        self.add_log_message("Clé API DeepSeek enregistrée dans le coffre-fort système".to_string());
                        self.llm_status = "Clé API DeepSeek enregistrée dans le coffre-fort".to_string();
                    }
                }
            }
            "delete_model" => {
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("");
                if !model_name.is_empty() {
                    self.delete_model(model_name);
                }
            }
            "delete_instance" => {
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("");
                let inst_id_str = cmd.get("instance_id").and_then(|v| v.as_str()).unwrap_or("");
                if let Ok(inst_uuid) = Uuid::parse_str(inst_id_str) {
                    self.delete_model_instance(model_name, inst_uuid);
                } else {
                    let mut found_target = None;
                    for (m_name, list) in &self.model_instances {
                        if model_name.is_empty() || m_name == model_name {
                            for inst in list {
                                let matches_id = inst.instance_id.to_string().starts_with(inst_id_str);
                                let matches_label = inst.data.get("label").and_then(|l| l.as_str()) == Some(inst_id_str);
                                if matches_id || matches_label {
                                    found_target = Some((m_name.clone(), inst.instance_id));
                                    break;
                                }
                            }
                        }
                        if found_target.is_some() { break; }
                    }
                    if let Some((m, id)) = found_target {
                        self.delete_model_instance(&m, id);
                    }
                }
            }
            "data_editor" => {
                self.data_editor_state.is_open = true;
                if let Some(m_name) = cmd.get("model_name").and_then(|v| v.as_str()) {
                    if !m_name.is_empty() {
                        self.data_editor_state.selected_models.insert(m_name.to_string());
                    }
                }
                self.data_editor_state.save();
                self.llm_status = "Éditeur de données ouvert".to_string();
            }
            "generate_image" => {
                let prompt = cmd.get("prompt").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let out_path = cmd.get("output_path").and_then(|v| v.as_str()).unwrap_or("output_image.png").to_string();
                let neg_prompt = cmd.get("negative_prompt").and_then(|v| v.as_str()).map(|s| s.to_string());
                let width = cmd.get("width").and_then(|v| v.as_u64()).map(|w| w as usize).or(Some(self.image_gen_width));
                let height = cmd.get("height").and_then(|v| v.as_u64()).map(|h| h as usize).or(Some(self.image_gen_height));
                let steps = cmd.get("steps").and_then(|v| v.as_u64()).map(|s| s as usize).or(Some(self.image_gen_steps));
                let guidance = cmd.get("guidance_scale").and_then(|v| v.as_f64()).or(Some(self.image_gen_guidance_scale));

                self.image_gen_prompt = prompt.clone();
                self.image_gen_output_path = out_path.clone();
                self.triposr_image_path = out_path.clone();
                if let Some(ref neg) = neg_prompt {
                    self.image_gen_negative_prompt = neg.clone();
                }
                if let Some(w) = width {
                    self.image_gen_width = w;
                }
                if let Some(h) = height {
                    self.image_gen_height = h;
                }
                if let Some(s) = steps {
                    self.image_gen_steps = s;
                }
                if let Some(g) = guidance {
                    self.image_gen_guidance_scale = g;
                }
                self.llm_status = format!("Génération d'image demandée : « {prompt} »");
                self.launch_image_generation(prompt, out_path, neg_prompt, width, height, steps, guidance);
            }
            "generate_svg" => {
                let prompt = cmd.get("prompt").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let out_path = cmd
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("objects/vector_graphic.svg")
                    .to_string();
                self.svg_prompt = prompt.clone();
                self.svg_output_path = out_path.clone();
                let png_path = std::path::Path::new(&out_path)
                    .with_extension("png")
                    .to_string_lossy()
                    .to_string();
                self.triposr_image_path = png_path;
                self.launch_svg_generation(prompt, out_path, self.deepseek_api_key.clone());
            }
            "triposr_generate" => {
                if self.image_gen_is_running || self.svg_is_running {
                    self.triposr_status = "Génération 3D en attente de l'image...".to_string();
                    self.pending_triposr_command = Some(cmd);
                    return;
                }
                let mut img_path = cmd.get("image_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let is_mesh_file = img_path.ends_with(".obj") || img_path.ends_with(".ply") || img_path.ends_with(".mtl");
                if !std::path::Path::new(&img_path).exists() || img_path.is_empty() || is_mesh_file {
                    if !self.triposr_image_path.is_empty() && std::path::Path::new(&self.triposr_image_path).exists() {
                        img_path = self.triposr_image_path.clone();
                    } else if std::path::Path::new(&self.image_gen_output_path).exists() {
                        img_path = self.image_gen_output_path.clone();
                    } else if std::path::Path::new(&self.svg_output_path).exists() {
                        let png_candidate = std::path::Path::new(&self.svg_output_path).with_extension("png");
                        if png_candidate.exists() {
                            img_path = png_candidate.to_string_lossy().to_string();
                        } else {
                            img_path = self.svg_output_path.clone();
                        }
                    }
                }
                let out_dir = cmd.get("output_dir").and_then(|v| v.as_str());
                let out_path = cmd.get("output_path").and_then(|v| v.as_str()).unwrap_or("output_mesh.obj").to_string();
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).map(|s| s.to_string());
                let label = cmd.get("object_label").and_then(|v| v.as_str()).map(|s| s.to_string());
                let data_map = cmd.get("data").and_then(|v| v.as_object()).cloned();
                let resolution = cmd.get("resolution").and_then(|v| v.as_u64()).map(|r| (r as usize).clamp(64, 256)).or(Some(self.triposr_resolution));
                if let Some(res) = resolution {
                    self.triposr_resolution = res;
                }
                let iso_value = cmd.get("iso_value").and_then(|v| v.as_f64()).map(|v| v as f32).or(Some(self.triposr_iso_value));
                if let Some(iso) = iso_value {
                    self.triposr_iso_value = iso;
                }
                self.triposr_image_path = img_path.clone();
                let effective_path = out_dir.map(|d| format!("{d}/mesh.obj")).unwrap_or(out_path);
                self.launch_triposr_transformation(img_path, effective_path, label, model_name, data_map, resolution, iso_value);
                self.active_rail_tab = Some(RailDrawerTab::ObjectGallery);
            }
            "create_object" => {
                if self.image_gen_is_running || self.svg_is_running {
                    self.triposr_status = "Génération 3D en attente de l'image...".to_string();
                    self.pending_triposr_command = Some(cmd);
                    return;
                }
                let mut img_path = cmd.get("image_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let is_mesh_file = img_path.ends_with(".obj") || img_path.ends_with(".ply") || img_path.ends_with(".mtl");
                if !std::path::Path::new(&img_path).exists() || img_path.is_empty() || is_mesh_file {
                    if !self.triposr_image_path.is_empty() && std::path::Path::new(&self.triposr_image_path).exists() {
                        img_path = self.triposr_image_path.clone();
                    } else if std::path::Path::new(&self.image_gen_output_path).exists() {
                        img_path = self.image_gen_output_path.clone();
                    } else if std::path::Path::new(&self.svg_output_path).exists() {
                        let png_candidate = std::path::Path::new(&self.svg_output_path).with_extension("png");
                        if png_candidate.exists() {
                            img_path = png_candidate.to_string_lossy().to_string();
                        } else {
                            img_path = self.svg_output_path.clone();
                        }
                    }
                }
                let out_dir = cmd.get("output_dir").and_then(|v| v.as_str());
                let out_path = cmd.get("output_path").and_then(|v| v.as_str()).unwrap_or("output_mesh.obj").to_string();
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("mesh_asset").to_string();
                let label = cmd.get("object_label").and_then(|v| v.as_str()).map(|s| s.to_string());
                let resolution = cmd.get("resolution").and_then(|v| v.as_u64()).map(|r| (r as usize).clamp(64, 256)).or(Some(self.triposr_resolution));
                if let Some(res) = resolution {
                    self.triposr_resolution = res;
                }
                let iso_value = cmd.get("iso_value").and_then(|v| v.as_f64()).map(|v| v as f32).or(Some(self.triposr_iso_value));
                if let Some(iso) = iso_value {
                    self.triposr_iso_value = iso;
                }

                let data_map = cmd.get("data").and_then(|v| v.as_object()).cloned().unwrap_or_default();
                self.triposr_image_path = img_path.clone();
                let effective_path = out_dir.map(|d| format!("{d}/mesh.obj")).unwrap_or(out_path);
                self.launch_triposr_transformation(img_path, effective_path, label, Some(model_name), Some(data_map), resolution, iso_value);
                self.llm_status = "Génération de maillage 3D lancée".to_string();
            }
            "network_action" => {
                self.execute_network_action(&cmd);
            }
            "stop_action" => {
                self.stop_ai_action();
                if let Some(msg) = cmd.get("message").and_then(|v| v.as_str()) {
                    self.add_assistant_message(msg.to_string(), None);
                }
            }
            _ => {
                if cmd.get("action").is_some() || cmd.get("target_endpoint").is_some() {
                    self.execute_network_action(&cmd);
                } else if let Some(msg) = cmd.get("message").and_then(|v| v.as_str()) {
                    let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
                    self.responses_history.insert(0, (timestamp, msg.to_string()));
                }
            }
        }
    }

    fn insert_instance_data(&mut self, model_name: &str, data: serde_json::Map<String, serde_json::Value>) {
        if let Some(model_def) = self.models.get(model_name).cloned() {
            let instance = ModelInstance {
                instance_id: Uuid::new_v4(),
                model: model_def.clone(),
                creator_id: self.local_id,
                created_at: chrono::Utc::now(),
                data,
            };

            let instances = self.model_instances.entry(model_name.to_string()).or_default();
            instances.push(instance.clone());
            let total_count = instances.len();
            self.open_data_tables.insert(model_name.to_string());
            self.save_models_registry();
            self.save_instances_registry();

            let target_page = if total_count == 0 {
                0
            } else {
                (total_count - 1) / self.data_editor_state.page_size.max(1)
            };
            self.data_editor_state.is_open = true;
            self.data_editor_state.set_page(model_name, target_page);
            self.data_editor_state.selected_models.insert(model_name.to_string());
            self.data_editor_state.save();
            self.selected_instances.insert(instance.instance_id);

            self.broadcast_model_instance(instance.clone());
            self.llm_status = format!("Instance enregistrée pour {}", model_def.title);
        }
    }

    pub fn broadcast_terrain_slab(&self, slab: TerrainSlab, proof: VerifiedActionProof) {
        let payload = serde_json::json!({
            "channel": "terrain_sync",
            "content": serde_json::to_value(TerrainSyncMessage::VerifiedDelta { slab, proof }).unwrap_or(serde_json::Value::Null),
            "priority": "low",
        });
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&payload).send().await;
        });
    }

    pub fn broadcast_chunk_request(&self, chunk_coord: [i32; 2]) {
        let payload = serde_json::json!({
            "channel": "terrain_sync",
            "content": serde_json::to_value(TerrainSyncMessage::RequestChunk { chunk_coord }).unwrap_or(serde_json::Value::Null),
            "priority": "low",
        });
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&payload).send().await;
        });
    }

    pub fn send_terrain_chunk(&self, target_peer_id: Uuid, chunk_coord: [i32; 2], slabs: Vec<TerrainSlab>) {
        let content = serde_json::to_value(TerrainSyncMessage::ChunkResponse { chunk_coord, slabs }).unwrap_or(serde_json::Value::Null);
        send_peer_direct_message(
            self.peers.clone(),
            self.local_id,
            target_peer_id,
            "terrain_sync".to_string(),
            content,
            MessagePriority::Normal,
            self.http_client.clone(),
        );
    }

    fn send_instance_to_peer(&mut self, instance: ModelInstance, target_peer_id: Uuid) {
        let assets = Self::gather_assets_for_instances(&[instance.clone()]);
        let payload = serde_json::to_value(ModelSyncPayload {
            sync_type: "bundle".to_string(),
            instance: Some(instance.clone()),
            bundle: Some(ResourceBundle {
                bundle_id: Uuid::new_v4(),
                sender_id: self.local_id,
                label: format!("Instance {}", instance.model.model_name),
                models: vec![instance.model.clone()],
                instances: vec![instance],
                created_at: chrono::Utc::now(),
                assets,
            }),
            deleted_model_name: None,
            deleted_instance_id: None,
        }).unwrap_or(serde_json::Value::Null);

        send_peer_direct_message(
            self.peers.clone(),
            self.local_id,
            target_peer_id,
            "model_sync".to_string(),
            payload,
            MessagePriority::Normal,
            self.http_client.clone(),
        );
        self.llm_status = "Instance transmise sous sceau cryptographique".to_string();
    }

    fn send_bundle_to_peer(&mut self, bundle: ResourceBundle, target_peer_id: Uuid) {
        let payload = serde_json::to_value(ModelSyncPayload {
            sync_type: "bundle".to_string(),
            instance: None,
            bundle: Some(bundle),
            deleted_model_name: None,
            deleted_instance_id: None,
        }).unwrap_or(serde_json::Value::Null);

        send_peer_direct_message(
            self.peers.clone(),
            self.local_id,
            target_peer_id,
            "model_sync".to_string(),
            payload,
            MessagePriority::Normal,
            self.http_client.clone(),
        );
        self.llm_status = "Pack de ressources transmis sous sceau cryptographique".to_string();
    }

    fn broadcast_bundle(&mut self, bundle: ResourceBundle) {
        let sync_payload = ModelSyncPayload {
            sync_type: "bundle".to_string(),
            instance: None,
            bundle: Some(bundle),
            deleted_model_name: None,
            deleted_instance_id: None,
        };
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let broadcast_body = serde_json::json!({
            "channel": "model_sync",
            "content": serde_json::to_value(sync_payload).unwrap_or(serde_json::Value::Null),
            "priority": "high",
        });
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&broadcast_body).send().await;
        });
        self.llm_status = "Pack de ressources diffusé sur le réseau P2P".to_string();
    }

    fn broadcast_model_instance(&mut self, instance: ModelInstance) {
        let assets = Self::gather_assets_for_instances(&[instance.clone()]);
        let sync_payload = ModelSyncPayload {
            sync_type: "model_instance".to_string(),
            instance: Some(instance.clone()),
            bundle: Some(ResourceBundle {
                bundle_id: Uuid::new_v4(),
                sender_id: self.local_id,
                label: format!("Instance {}", instance.model.model_name),
                models: vec![instance.model.clone()],
                instances: vec![instance],
                created_at: chrono::Utc::now(),
                assets,
            }),
            deleted_model_name: None,
            deleted_instance_id: None,
        };
        let url = format!("{}/broadcast", self.local_endpoint.trim_end_matches('/'));
        let broadcast_body = serde_json::json!({
            "channel": "model_sync",
            "content": serde_json::to_value(sync_payload).unwrap_or(serde_json::Value::Null),
        });
        let client = self.http_client.clone();
        tokio::spawn(async move {
            let _ = client.post(&url).json(&broadcast_body).send().await;
        });
    }

    fn save_bundle_locally(&self, bundle: &ResourceBundle) {
        let filename = format!("bundle_{}.json", bundle.bundle_id);
        if let Ok(json_str) = serde_json::to_string_pretty(bundle) {
            let _ = std::fs::write(&filename, json_str);
        }
    }

    pub fn compute_activity_hotspot(&self) -> [f32; 3] {
        let mut activity_points: Vec<([f32; 3], f32)> = Vec::new();

        // 1. Objets placés dans la scène avec surpondération pour les créations des pairs
        for obj in &self.placed_scene_objects {
            let is_peer_object = self.model_instances.values().any(|instances| {
                instances.iter().any(|inst| {
                    inst.instance_id.to_string() == obj.id && inst.creator_id != self.local_id
                })
            });
            let weight = if is_peer_object { 4.0 } else { 2.0 };
            activity_points.push((obj.position, weight));
        }

        // 2. Dalles de terrain façonnées sur le réseau
        for slab in &self.voxel_terrain.slabs {
            activity_points.push((slab.center, 1.0));
        }

        if activity_points.is_empty() {
            return [0.0, 0.0, 0.0];
        }

        // Recherche du point culminant de densité d'activité (noyau quadratique)
        let mut best_pos = activity_points[0].0;
        let mut max_density = -1.0f32;

        for (candidate_pos, _) in &activity_points {
            let mut density = 0.0f32;
            for (other_pos, weight) in &activity_points {
                let dx = candidate_pos[0] - other_pos[0];
                let dz = candidate_pos[2] - other_pos[2];
                let dist_sq = dx * dx + dz * dz;
                density += weight / (1.0 + dist_sq * 0.015);
            }
            if density > max_density {
                max_density = density;
                best_pos = *candidate_pos;
            }
        }

        best_pos
    }

    pub fn relocate_to_activity_hotspot(&mut self) {
        let hotspot = self.compute_activity_hotspot();
        let target_x = hotspot[0];
        let target_z = hotspot[2] - 2.8;
        let ground_y = self.sample_environment_height(target_x, target_z, 1.75);

        if self.view_mode == ViewMode::Isometric {
            self.camera_coords = [target_x, (ground_y + 1.4).max(1.4), target_z];
        } else {
            self.camera_coords = [target_x, ground_y + 1.75, target_z];
            self.camera_pitch = 0.0;
            self.target_camera_pitch = 0.0;
        }
        self.camera_velocity = [0.0; 3];
    }

    pub fn compute_available_placement_positions(&mut self, count: usize) -> Vec<[f32; 3]> {
        let mut available = Vec::with_capacity(count);
        let forward_yaw = self.camera_yaw;
        let origin_x = self.camera_coords[0];
        let origin_z = self.camera_coords[2];
        let cam_y = self.camera_coords[1];

        let distance_rings = [2.5f32, 4.0, 6.0, 8.5, 11.0];
        let angle_offsets = [0.0f32, 0.45, -0.45, 0.9, -0.9, 1.4, -1.4, std::f32::consts::PI];

        for &dist in &distance_rings {
            for &angle_offset in &angle_offsets {
                let angle = forward_yaw + angle_offset;
                let cand_x = (origin_x + angle.sin() * dist * 10.0).round() / 10.0;
                let cand_z = (origin_z + angle.cos() * dist * 10.0).round() / 10.0;

                let min_clearance = 1.8f32;
                let collides = self.placed_scene_objects.iter().any(|obj| {
                    let dx = obj.position[0] - cand_x;
                    let dz = obj.position[2] - cand_z;
                    let obj_radius = (obj.scale[0].max(obj.scale[2]) * 1.2).max(1.0);
                    (dx * dx + dz * dz).sqrt() < (min_clearance + obj_radius)
                });

                if !collides {
                    let ground_y = self.sample_environment_height(cand_x, cand_z, cam_y);
                    let rounded_y = (ground_y * 10.0).round() / 10.0;
                    available.push([cand_x, rounded_y, cand_z]);
                    if available.len() >= count {
                        return available;
                    }
                }
            }
        }

        if available.is_empty() {
            let ground_y = self.sample_environment_height(origin_x + 2.0, origin_z + 2.0, cam_y);
            available.push([origin_x + 2.0, (ground_y * 10.0).round() / 10.0, origin_z + 2.0]);
        }

        available
    }
}

/// Transforme un sommet local en espace monde (Scale, Rotation Euler Y-X, Translation)
fn transform_vertex_to_world(local_v: [f32; 3], position: [f32; 3], rotation: [f32; 3], scale: [f32; 3]) -> [f32; 3] {
    let sx = local_v[0] * scale[0];
    let sy = local_v[1] * scale[1];
    let sz = local_v[2] * scale[2];

    // Rotation Yaw autour de l'axe Y
    let (sin_y, cos_y) = rotation[1].sin_cos();
    let x1 = sx * cos_y + sz * sin_y;
    let z1 = -sx * sin_y + sz * cos_y;
    let y1 = sy;

    // Rotation Pitch autour de l'axe X
    let (sin_x, cos_x) = rotation[0].sin_cos();
    let y2 = y1 * cos_x - z1 * sin_x;
    let z2 = y1 * sin_x + z1 * cos_x;
    let x2 = x1;

    // Rotation Roll autour de l'axe Z
    let (sin_z, cos_z) = rotation[2].sin_cos();
    let x3 = x2 * cos_z - y2 * sin_z;
    let y3 = x2 * sin_z + y2 * cos_z;
    let z3 = z2;

    [x3 + position[0], y3 + position[1], z3 + position[2]]
}

/// Trace un segment 3D projeté avec découpage par rapport au plan proche de la caméra
fn draw_projected_line_segment(
    p1: [f32; 3],
    p2: [f32; 3],
    cam_pos: [f32; 3],
    cy: f32,
    sy: f32,
    cp: f32,
    sp: f32,
    center: egui::Pos2,
    is_iso: bool,
    zoom_scale: f32,
    screen_height: f32,
    stroke: egui::Stroke,
    painter: &egui::Painter,
) {
    let to_cam = |pt: [f32; 3]| -> [f32; 3] {
        let rel_x = pt[0] - cam_pos[0];
        let rel_y = pt[1] - cam_pos[1];
        let rel_z = pt[2] - cam_pos[2];
        let x1 = rel_x * cy - rel_z * sy;
        let z1 = rel_x * sy + rel_z * cy;
        let y1 = rel_y * cp - z1 * sp;
        let z2 = rel_y * sp + z1 * cp;
        [x1, y1, z2]
    };

    let mut c1 = to_cam(p1);
    let mut c2 = to_cam(p2);

    if is_iso {
        let s1 = egui::pos2(center.x + c1[0] * zoom_scale, center.y - c1[1] * zoom_scale);
        let s2 = egui::pos2(center.x + c2[0] * zoom_scale, center.y - c2[1] * zoom_scale);
        painter.line_segment([s1, s2], stroke);
    } else {
        let near = 0.25f32;
        if c1[2] < near && c2[2] < near {
            return;
        }
        if c1[2] < near {
            let t = (near - c1[2]) / (c2[2] - c1[2]);
            c1[0] += t * (c2[0] - c1[0]);
            c1[1] += t * (c2[1] - c1[1]);
            c1[2] = near;
        } else if c2[2] < near {
            let t = (near - c2[2]) / (c1[2] - c2[2]);
            c2[0] += t * (c1[0] - c2[0]);
            c2[1] += t * (c1[1] - c2[1]);
            c2[2] = near;
        }

        let fov_factor = 1.0 / (PERSPECTIVE_FOV_Y_DEG * 0.5).to_radians().tan();
        let focal = (screen_height * 0.5) * fov_factor;
        let s1 = egui::pos2(center.x + (c1[0] / c1[2]) * focal, center.y - (c1[1] / c1[2]) * focal);
        let s2 = egui::pos2(center.x + (c2[0] / c2[2]) * focal, center.y - (c2[1] / c2[2]) * focal);
        painter.line_segment([s1, s2], stroke);
    }
}

/// Transforme un point du monde dans le repère caméra et le projette à l'écran
fn transform_and_project_point(
    pt: [f32; 3],
    cam_pos: [f32; 3],
    cam_cos_y: f32,
    cam_sin_y: f32,
    cam_cos_p: f32,
    cam_sin_p: f32,
    center_screen: egui::Pos2,
    is_iso: bool,
    zoom_scale: f32,
    screen_height: f32,
) -> (egui::Pos2, f32, bool) {
    let rel_x = pt[0] - cam_pos[0];
    let rel_y = pt[1] - cam_pos[1];
    let rel_z = pt[2] - cam_pos[2];

    let x1 = rel_x * cam_cos_y - rel_z * cam_sin_y;
    let z1 = rel_x * cam_sin_y + rel_z * cam_cos_y;
    let y1 = rel_y * cam_cos_p - z1 * cam_sin_p;
    let z2 = rel_y * cam_sin_p + z1 * cam_cos_p;

    if is_iso {
        let screen_pos = egui::pos2(center_screen.x + x1 * zoom_scale, center_screen.y - y1 * zoom_scale);
        (screen_pos, z2, true)
    } else {
        let fov_factor = 1.0 / (PERSPECTIVE_FOV_Y_DEG * 0.5).to_radians().tan();
        let focal = (screen_height * 0.5) * fov_factor;
        let visible = z2 > 0.25;
        let effective_dist = z2.max(0.25);
        let screen_pos = egui::pos2(
            center_screen.x + (x1 / effective_dist) * focal,
            center_screen.y - (y1 / effective_dist) * focal,
        );
        (screen_pos, z2, visible)
    }
}

impl eframe::App for MultiverseApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.last_refresh.elapsed() > std::time::Duration::from_millis(500) {
            if let Ok(guard) = self.peers.try_read() {
                self.cached_peers = guard
                    .values()
                    .filter(|p| p.reputation.suspicion < MAX_SUSPICION_THRESHOLD)
                    .cloned()
                    .collect();
                self.last_refresh = std::time::Instant::now();

                let active_peer_ids: HashSet<Uuid> = self.cached_peers.iter().map(|p| p.id).collect();
                for target in self.datatable_target_peers.values_mut() {
                    if let Some(id) = target {
                        if !active_peer_ids.contains(id) {
                            *target = None;
                        }
                    }
                }
                for target in self.selected_peer_targets.values_mut() {
                    if let Some(id) = target {
                        if !active_peer_ids.contains(id) {
                            *target = None;
                        }
                    }
                }
                if let Some(id) = self.pack_target_peer {
                    if !active_peer_ids.contains(&id) {
                        self.pack_target_peer = None;
                    }
                }
                self.open_profiles.retain(|id| active_peer_ids.contains(id));
            }
        }

        // Traitement des messages réseau reçus : réception en attente de validation manuelle
        let new_messages = if let Ok(mut incoming_guard) = self.incoming_messages.try_write() {
            incoming_guard.drain(..).collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        for msg in new_messages {
                let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
                let sender_short = &msg.sender_id.to_string()[..8];
                if msg.channel == "model_sync" {
                    if let Ok(sync_obj) = serde_json::from_value::<ModelSyncPayload>(msg.content) {
                        if sync_obj.sync_type == "delete_model" {
                            if let Some(ref m_name) = sync_obj.deleted_model_name {
                                let is_authorized = self
                                    .models
                                    .get(m_name)
                                    .map(|m| m.creator_id == msg.sender_id)
                                    .unwrap_or(false);
                                if is_authorized {
                                    self.delete_model_local(m_name);
                                    let notif = format!("Modèle « {m_name} » supprimé par son créateur ({sender_short})");
                                    self.add_log_message(notif);
                                    self.llm_status = format!("Modèle {m_name} supprimé");
                                }
                            }
                        } else if sync_obj.sync_type == "delete_instance" {
                            if let Some(inst_id) = sync_obj.deleted_instance_id {
                                let is_authorized = self
                                    .model_instances
                                    .values()
                                    .flat_map(|list| list.iter())
                                    .find(|i| i.instance_id == inst_id)
                                    .map(|i| i.creator_id == msg.sender_id)
                                    .unwrap_or(false);
                                let in_pending = self
                                    .pending_bundles
                                    .iter()
                                    .any(|b| b.sender_id == msg.sender_id && b.instances.iter().any(|i| i.instance_id == inst_id));
                                if is_authorized || in_pending {
                                    let m_name = sync_obj.deleted_model_name.as_deref().unwrap_or("");
                                    if is_authorized {
                                        self.delete_model_instance_local(m_name, inst_id);
                                    }
                                    self.pending_bundles.retain_mut(|bundle| {
                                        bundle.instances.retain(|inst| inst.instance_id != inst_id);
                                        !bundle.instances.is_empty()
                                    });
                                    let notif = format!("Instance {inst_id} supprimée par son créateur ({sender_short})");
                                    self.add_log_message(notif);
                                    self.llm_status = format!("Instance {inst_id} supprimée");
                                }
                            }
                        } else if let Some(bundle) = sync_obj.bundle {
                            let label = bundle.label.clone();
                            let asset_count = bundle.assets.len();
                            self.pending_bundles.push(bundle);
                            let notif = format!("Nouveau pack de ressources reçu de {sender_short} : « {label} » ({asset_count} fichier(s) 3D joints)");
                            self.add_log_message(notif);
                            self.llm_status = "Pack de ressources en attente de validation".to_string();
                        } else if let Some(inst) = sync_obj.instance {
                            let m_name = inst.model.model_name.clone();
                            self.pending_bundles.push(ResourceBundle {
                                bundle_id: Uuid::new_v4(),
                                sender_id: msg.sender_id,
                                label: format!("Instance individuelle ({})", inst.model.model_name),
                                models: vec![inst.model.clone()],
                                instances: vec![inst],
                                created_at: chrono::Utc::now(),
                                assets: Vec::new(),
                            });
                            let notif = format!("Nouvelle instance reçue de {sender_short} pour le modèle « {m_name} »");
                            self.add_log_message(notif);
                            self.llm_status = format!("Instance {m_name} reçue");
                        }
                    }
                } else if msg.channel == "terrain_sync" {
                    if let Ok(sync_msg) = serde_json::from_value::<TerrainSyncMessage>(msg.content) {
                        match sync_msg {
                            TerrainSyncMessage::VerifiedDelta { slab, proof } => {
                                let peer_entry = self.peer_vaults.entry(msg.sender_id).or_insert_with(|| {
                                    SpatialActionVault::new_for_peer(8.0, 60, 35.0)
                                });
                                match peer_entry.verify_and_record(msg.sender_id, &proof, slab.center, slab.op) {
                                    Ok(_) => {
                                        let was_empty = self.voxel_terrain.slabs.is_empty();
                                        if self.voxel_terrain.apply_slab(slab) {
                                            let op_label = match slab.op {
                                                TerrainOpKind::Dig => "creusement sécurisé",
                                                TerrainOpKind::Fill => "remblaiement sécurisé",
                                            };
                                            self.add_log_message(format!(
                                                "Terrain P2P ({sender_short}) : {op_label} en ({:.1}, {:.1}, {:.1}) [seq #{}]",
                                                slab.center[0], slab.center[1], slab.center[2], proof.sequence
                                            ));
                                            if !self.has_user_moved && was_empty {
                                                self.relocate_to_activity_hotspot();
                                            }
                                        }
                                        if let Ok(mut peers_guard) = self.peers.try_write() {
                                            if let Some(peer) = peers_guard.get_mut(&msg.sender_id) {
                                                peer.reputation.trust += 0.05;
                                            }
                                        }
                                    }
                                    Err(err_msg) => {
                                        self.add_log_message(format!(
                                            "Sécurité P2P ({sender_short}) : action rejetée ({err_msg})"
                                        ));
                                        self.llm_status = format!("Rejet P2P : {err_msg}");
                                        let should_suspend = if let Ok(mut peers_guard) = self.peers.try_write() {
                                            if let Some(peer) = peers_guard.get_mut(&msg.sender_id) {
                                                peer.reputation.suspicion += crate::node::SUSPICION_INCREMENT;
                                                peer.reputation.suspicion >= MAX_SUSPICION_THRESHOLD
                                            } else {
                                                false
                                            }
                                        } else {
                                            false
                                        };
                                        if should_suspend {
                                            self.add_log_message(format!("Pair {sender_short} suspendu pour violation du coffre-fort d'actions"));
                                        }
                                    }
                                }
                            }
                            TerrainSyncMessage::Delta(slab) => {
                                let was_empty = self.voxel_terrain.slabs.is_empty();
                                if self.voxel_terrain.apply_slab(slab) {
                                    let op_label = match slab.op {
                                        TerrainOpKind::Dig => "creusement",
                                        TerrainOpKind::Fill => "remblaiement",
                                    };
                                    self.add_log_message(format!(
                                        "Terrain P2P ({sender_short}) : {op_label} en ({:.1}, {:.1}, {:.1})",
                                        slab.center[0], slab.center[1], slab.center[2]
                                    ));
                                    if !self.has_user_moved && was_empty {
                                        self.relocate_to_activity_hotspot();
                                    }
                                }
                            }
                            TerrainSyncMessage::RequestChunk { chunk_coord } => {
                                let chunk_slabs = self.voxel_terrain.get_slabs_in_chunk(chunk_coord);
                                if !chunk_slabs.is_empty() {
                                    self.send_terrain_chunk(msg.sender_id, chunk_coord, chunk_slabs);
                                }
                            }
                            TerrainSyncMessage::ChunkResponse { chunk_coord, slabs } => {
                                let mut changed = false;
                                for slab in slabs {
                                    if self.voxel_terrain.apply_slab(slab) {
                                        changed = true;
                                    }
                                }
                                if changed {
                                    self.add_log_message(format!(
                                        "Terrain P2P ({sender_short}) : chunk [{}; {}] synchronisé",
                                        chunk_coord[0], chunk_coord[1]
                                    ));
                                    if !self.has_user_moved {
                                        self.relocate_to_activity_hotspot();
                                    }
                                }
                            }
                        }
                    }
                } else if msg.channel == "identity_sync" {
                    if let Some(uname) = msg.content.get("username").and_then(|v| v.as_str()) {
                        let sender_id = msg.sender_id;
                        let uname_str = uname.to_string();
                        if let Ok(mut guard) = self.peers.try_write() {
                            if let Some(p) = guard.get_mut(&sender_id) {
                                p.username = Some(uname_str.clone());
                            }
                        }
                        if let Some(p) = self.cached_peers.iter_mut().find(|p| p.id == sender_id) {
                            p.username = Some(uname_str.clone());
                        }
                        let is_reply = msg.content.get("is_reply").and_then(|v| v.as_bool()).unwrap_or(false);
                        if !is_reply && !self.username.trim().is_empty() {
                            self.send_username_reply(sender_id);
                        }
                        self.add_log_message(format!("Identité P2P ({sender_short}) : pseudonyme « {uname_str} »"));
                    }
                } else {
                    let preview = if let Some(txt) = msg.content.as_str() {
                        txt.to_string()
                    } else {
                        serde_json::to_string(&msg.content).unwrap_or_default()
                    };
                    let notif = format!("Message reçu de {sender_short} sur #{channel} : {preview}", channel = msg.channel);
                    self.add_log_message(notif);
                    self.llm_status = "Nouveau message réseau reçu".to_string();
                }
            }

        // Réception du statut de téléchargement du modèle ONNX TripoSR
        while let Ok(res) = self.triposr_model_download_receiver.try_recv() {
            match res {
                Ok(msg) => {
                    self.add_log_message(msg.clone());
                    self.llm_status = msg;
                    self.reload_tsr_engine();
                }
                Err(err) => {
                    self.add_log_message(format!("Erreur lors du téléchargement du modèle TripoSR : {err}"));
                    self.llm_status = err;
                }
            }
        }

        // Réception des résultats Stable Diffusion
        while let Ok(res) = self.image_gen_receiver.try_recv() {
            self.image_gen_is_running = false;
            match res {
                Ok(msg) => {
                    self.image_gen_status = msg.clone();
                    self.triposr_image_path = self.image_gen_output_path.clone();
                    self.add_log_message(msg);

                    if let Some(pending_cmd) = self.pending_triposr_command.take() {
                        self.handle_single_command(pending_cmd);
                    }
                }
                Err(err) => {
                    self.image_gen_status = err;
                    self.pending_triposr_command = None;
                }
            }
        }

        // Réception des résultats TripoSR
        while let Ok(res) = self.triposr_receiver.try_recv() {
            self.triposr_is_running = false;
            match res {
                Ok(result) => {
                    self.triposr_status = result.message.clone();
                    self.add_log_message(result.message.clone());

                    let offset_x = (self.placed_scene_objects.len() as f32) * 2.0;
                    let mut new_obj = ScenePlacedObject {
                        id: result.object_id.clone(),
                        label: result.label.clone(),
                        position: [offset_x, 0.0, 0.0],
                        rotation: [0.0, 0.0, 0.0],
                        scale: [1.0, 1.0, 1.0],
                        obj_path: Some(result.obj_path.clone()),
                        mtl_path: Some(result.mtl_path.clone()),
                        collider: result.collider,
                    };
                    new_obj.ensure_collider();
                    self.placed_scene_objects.push(new_obj);

                    let m_name = result.model_name.unwrap_or_else(|| "shared_object".to_string());
                    let mut data_map = result.data.unwrap_or_default();
                    let shared_mat_payload = serde_json::json!({
                        "mat_id": result.object_id.clone(),
                        "obj_path": result.obj_path.clone(),
                        "mtl_path": result.mtl_path.clone(),
                        "label": result.label.clone(),
                    });
                    data_map.insert("shared_mat".to_string(), shared_mat_payload);
                    data_map.insert("obj_path".to_string(), serde_json::Value::String(result.obj_path.clone()));
                    data_map.insert("mtl_path".to_string(), serde_json::Value::String(result.mtl_path.clone()));
                    if !data_map.contains_key("label") {
                        data_map.insert("label".to_string(), serde_json::Value::String(result.label.clone()));
                    }

                    if !self.models.contains_key(&m_name) {
                        let fields = vec![
                            FormFieldDef {
                                id: "label".to_string(),
                                label: "Libellé".to_string(),
                                field_type: "text".to_string(),
                                options: vec![],
                                required: false,
                            },
                            FormFieldDef {
                                id: "shared_mat".to_string(),
                                label: "Objet 3D".to_string(),
                                field_type: "shared_mat".to_string(),
                                options: vec![],
                                required: false,
                            },
                        ];
                        let model_def = DynamicModelDef {
                            creator_id: self.local_id,
                            created_at: chrono::Utc::now(),
                            model_name: m_name.clone(),
                            title: format!("Objets {m_name}"),
                            fields,
                        };
                        self.models.insert(m_name.clone(), model_def);
                        self.save_models_registry();
                    } else if let Some(existing_m) = self.models.get_mut(&m_name) {
                        let has_3d = existing_m.fields.iter().any(|f| f.field_type == "shared_mat" || f.id == "shared_mat" || f.field_type == "3d_object" || f.id == "3d_object");
                        if !has_3d {
                            existing_m.fields.push(FormFieldDef {
                                id: "shared_mat".to_string(),
                                label: "Objet 3D".to_string(),
                                field_type: "shared_mat".to_string(),
                                options: vec![],
                                required: false,
                            });
                            self.save_models_registry();
                        }
                    }

                    self.insert_instance_data(&m_name, data_map);
                    self.data_editor_state.load_mesh(&result.obj_path, &result.mtl_path);
                    self.active_rail_tab = Some(RailDrawerTab::ObjectGallery);
                }
                Err(err) => {
                    self.triposr_status = err;
                    self.pending_triposr_command = None;
                }
            }
        }

        // Réception des résultats DeepSeek SVG
        while let Ok(res) = self.svg_receiver.try_recv() {
            self.svg_is_running = false;
            match res {
                Ok(path) => {
                    self.triposr_image_path = path.clone();
                    let msg = format!("Fichier SVG généré : {path}");
                    self.svg_status = msg.clone();
                    self.add_log_message(msg);

                    if let Some(pending_cmd) = self.pending_triposr_command.take() {
                        self.handle_single_command(pending_cmd);
                    }
                }
                Err(err) => {
                    self.pending_triposr_command = None;
                    self.svg_status = err;
                }
            }
        }

        // Réception des résultats asynchrones émis par le pipeline LLM
        while let Ok(res) = self.action_receiver.try_recv() {
            match res {
                Ok(LlmOutput::StreamChunk(chunk)) => {
                    self.live_json_stream.push_str(&chunk);
                }
                Ok(LlmOutput::TextResponse(text)) => {
                    self.llm_status = "Réponse formulée".to_string();
                    self.add_assistant_message(text, None);
                }
                Ok(LlmOutput::UiWindow(node)) => {
                    self.llm_status = "Interface générée avec succès".to_string();
                    self.generated_windows.push((format!("Fenêtre #{}", self.generated_windows.len() + 1), node));
                    self.add_assistant_message("Interface générée avec succès".to_string(), None);
                }
                Ok(LlmOutput::CommandBatch(commands)) => {
                    let json_pretty = serde_json::to_string_pretty(&serde_json::json!({ "commands": &commands })).ok();
                    self.add_assistant_message("Lot de commandes JSON exécuté".to_string(), json_pretty.clone());
                    if let Some(ref j) = json_pretty {
                        self.live_json_stream = j.clone();
                    }
                    for cmd in commands {
                        self.handle_single_command(cmd);
                    }
                }
                Ok(LlmOutput::JsonAction(action_json)) => {
                    let json_pretty = serde_json::to_string_pretty(&action_json).ok();
                    self.add_assistant_message("Action JSON exécutée".to_string(), json_pretty.clone());
                    if let Some(ref j) = json_pretty {
                        self.live_json_stream = j.clone();
                    }
                    self.handle_single_command(action_json);
                }
                Err(err_msg) => {
                    self.llm_status = err_msg.clone();
                    self.add_log_message(format!("Erreur : {err_msg}"));
                }
            }
        }

        // 1. Bandeau supérieur : chronologie serveur horizontale et indicateurs QUIC
        egui::TopBottomPanel::top("top_server_timeline_header")
            .resizable(false)
            .frame(
                egui::Frame::none()
                    .fill(egui::Color32::from_rgb(9, 15, 18))
                    .inner_margin(egui::Margin::symmetric(14.0, 8.0))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60))),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Ancrage marque et nœud QUIC P2P
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            let (rect, _) = ui.allocate_exact_size(egui::vec2(24.0, 24.0), egui::Sense::hover());
                            ui.painter().rect_filled(rect, 4.0, egui::Color32::from_rgb(63, 229, 108));
                            ui.painter().text(
                                rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "⬡",
                                egui::FontId::monospace(14.0),
                                egui::Color32::from_rgb(0, 57, 18),
                            );
                            ui.vertical(|ui| {
                                ui.strong(egui::RichText::new("Multivers").color(egui::Color32::from_rgb(222, 227, 231)));
                                ui.small(
                                    egui::RichText::new("HTTP/3 · QUIC P2P")
                                        .monospace()
                                        .color(egui::Color32::from_rgb(187, 203, 184)),
                                );
                            });
                        });
                        ui.horizontal(|ui| {
                            let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                            ui.painter().circle_filled(dot_rect.center(), 3.5, egui::Color32::from_rgb(0, 200, 83));
                            ui.small(
                                egui::RichText::new(format!("{} pairs actifs", self.cached_peers.len()))
                                    .color(egui::Color32::from_rgb(187, 203, 184)),
                            );
                        });
                        ui.horizontal(|ui| {
                            let words = count_words_in_username(&self.username);
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut self.username)
                                    .desired_width(120.0)
                                    .hint_text("nom d'utilisateur"),
                            );
                            if resp.changed() {
                                let trimmed = self.username.trim().to_string();
                                let _ = std::fs::write(USERNAME_FILE, &trimmed);
                                self.broadcast_username();
                            }
                            let is_valid = words == 4;
                            let badge_col = if is_valid { egui::Color32::from_rgb(63, 229, 108) } else { egui::Color32::from_rgb(255, 179, 0) };
                            ui.small(egui::RichText::new(format!("({words}/4)")).monospace().color(badge_col));
                        });
                        ui.horizontal(|ui| {
                            let seed_resp = ui.add(
                                egui::TextEdit::singleline(&mut self.world_seed)
                                    .desired_width(120.0)
                                    .hint_text("graine du monde"),
                            );
                            let enter_pressed = seed_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                            let btn_resp = ui.small_button("↵").on_hover_text("Valider la graine et charger le monde (Entrée)");
                            if enter_pressed || btn_resp.clicked() {
                                self.switch_world_seed(&self.world_seed.clone());
                            }
                        });
                    });

                    ui.separator();

                    // Chronologie défilante horizontale des objets générés et des messages
                    egui::ScrollArea::horizontal()
                        .id_salt("timeline_horizontal_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let mut to_navigate = None;
                                for (idx, obj) in self.placed_scene_objects.iter().enumerate() {
                                    ui.group(|ui| {
                                        ui.set_width(120.0);
                                        ui.vertical(|ui| {
                                            let mut preview_clicked = false;
                                            if let (Some(ref obj_p), Some(ref mtl_p)) = (&obj.obj_path, &obj.mtl_path) {
                                                if let Some(mesh) = crate::data_editor::get_cached_mesh(obj_p, mtl_p) {
                                                    let time_yaw = ui.input(|i| i.time as f32 * 0.7 + idx as f32);
                                                    let resp = crate::data_editor::render_mesh_3d_preview(
                                                        ui,
                                                        &mesh,
                                                        egui::vec2(104.0, 56.0),
                                                        time_yaw,
                                                        0.22,
                                                        1.0,
                                                        crate::data_editor::MeshRenderMode::Faces,
                                                    );
                                                    if resp.on_hover_text("Cliquer pour afficher dans la table de données").clicked() {
                                                        preview_clicked = true;
                                                    }
                                                }
                                            }
                                            if preview_clicked {
                                                to_navigate = Some(obj.id.clone());
                                            }
                                            let (badge_rect, _) = ui.allocate_exact_size(egui::vec2(104.0, 48.0), egui::Sense::hover());
                                            ui.painter().rect_filled(
                                                badge_rect,
                                                4.0,
                                                egui::Color32::from_rgb(26, 32, 36),
                                            );
                                            ui.painter().text(
                                                badge_rect.center(),
                                                egui::Align2::CENTER_CENTER,
                                                "📦 3D",
                                                egui::FontId::proportional(14.0),
                                                egui::Color32::from_rgb(63, 229, 108),
                                            );
                                            ui.horizontal(|ui| {
                                                ui.strong(egui::RichText::new(&obj.label).small().color(egui::Color32::from_rgb(222, 227, 231)));
                                            });
                                            if ui.small_button("Voir maillage").clicked() {
                                                if let (Some(obj_p), Some(mtl_p)) = (&obj.obj_path, &obj.mtl_path) {
                                                    self.data_editor_state.is_open = true;
                                                    self.data_editor_state.load_mesh(obj_p, mtl_p);
                                                }
                                            }
                                        });
                                    });
                                }
                                if let Some(id) = to_navigate {
                                    self.navigate_to_instance_datatable(&id);
                                }

                                for (timestamp, text) in self.responses_history.iter().take(6) {
                                    ui.group(|ui| {
                                        ui.set_width(190.0);
                                        ui.vertical(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.small(
                                                    egui::RichText::new("Info")
                                                        .color(egui::Color32::from_rgb(73, 215, 244))
                                                        .monospace(),
                                                );
                                                ui.small(
                                                    egui::RichText::new(timestamp)
                                                        .monospace()
                                                        .color(egui::Color32::from_rgb(187, 203, 184)),
                                                );
                                            });
                                            let truncated = if text.len() > 60 {
                                                format!("{}...", &text[..60])
                                            } else {
                                                text.clone()
                                            };
                                            ui.small(egui::RichText::new(truncated).color(egui::Color32::from_rgb(222, 227, 231)));
                                        });
                                    });
                                }
                            });
                        });
                });
            });

        // 2. Dock vertical d'icônes à l'extrême droite
        egui::SidePanel::right("right_icon_dock")
            .resizable(false)
            .exact_width(56.0)
            .frame(
                egui::Frame::none()
                    .fill(egui::Color32::from_rgb(9, 15, 18))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60))),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(8.0);
                    let nav_buttons = [
                        ("📦", RailDrawerTab::ObjectGallery, "Galerie d'objets"),
                        ("📐", RailDrawerTab::Models, "Modèles de données"),
                        ("🌐", RailDrawerTab::Peers, "Pairs QUIC"),
                        ("✨", RailDrawerTab::Generation, "Génération d'objets"),
                        ("📚", RailDrawerTab::Layers, "Calques de scène"),
                        ("⚡", RailDrawerTab::QuicStreams, "Flux QUIC"),
                        ("🔮", RailDrawerTab::Essences, "Essences spirituelles"),
                    ];

                    for (icon, tab, label) in nav_buttons {
                        let is_active = self.active_rail_tab == Some(tab);
                        let btn = egui::Button::new(egui::RichText::new(icon).size(18.0))
                            .fill(if is_active {
                                egui::Color32::from_rgb(26, 32, 36)
                            } else {
                                egui::Color32::TRANSPARENT
                            })
                            .stroke(if is_active {
                                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(63, 229, 108))
                            } else {
                                egui::Stroke::NONE
                            });

                        if ui.add_sized([40.0, 40.0], btn).on_hover_text(label).clicked() {
                            self.active_rail_tab = if is_active { None } else { Some(tab) };
                        }
                        ui.add_space(4.0);
                    }

                    ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                        ui.add_space(8.0);
                        let is_settings = self.active_rail_tab == Some(RailDrawerTab::Settings);
                        let btn = egui::Button::new(egui::RichText::new("⚙").size(18.0))
                            .fill(if is_settings {
                                egui::Color32::from_rgb(26, 32, 36)
                            } else {
                                egui::Color32::TRANSPARENT
                            });
                        if ui.add_sized([40.0, 40.0], btn).on_hover_text("Paramètres").clicked() {
                            self.active_rail_tab = if is_settings { None } else { Some(RailDrawerTab::Settings) };
                        }
                    });
                });
            });

        // 3. Tiroir rétractable latéral attaché au rail droit
        if let Some(current_tab) = self.active_rail_tab {
            egui::SidePanel::right("contextual_rail_drawer")
                .resizable(true)
                .default_width(330.0)
                .frame(
                    egui::Frame::none()
                        .fill(egui::Color32::from_rgb(14, 20, 23))
                        .inner_margin(12.0)
                        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60))),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let title = match current_tab {
                            RailDrawerTab::ObjectGallery => "Galerie d'objets",
                            RailDrawerTab::Models => "Modèles de données",
                            RailDrawerTab::Peers => "Pairs QUIC",
                            RailDrawerTab::Generation => "Génération d'objets",
                            RailDrawerTab::Layers => "Calques de scène",
                            RailDrawerTab::QuicStreams => "Flux QUIC",
                            RailDrawerTab::Essences => "Essences spirituelles",
                            RailDrawerTab::Settings => "Paramètres",
                        };
                        ui.heading(title);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("✕").clicked() {
                                self.active_rail_tab = None;
                            }
                        });
                    });
                    ui.separator();

                    match current_tab {
                        RailDrawerTab::ObjectGallery => {
                            ui.label("Objets 3D générés dans leurs dossiers uniques :");
                            ui.add_space(4.0);
                            let mut gallery_to_delete = Vec::new();
                            let mut gallery_to_navigate = None;
                            let mut gallery_to_place = Vec::new();
                            egui::ScrollArea::vertical()
                                .id_salt("gallery_objects_scroll")
                                .show(ui, |ui| {
                                    for (idx, obj) in self.placed_scene_objects.iter().enumerate() {
                                        ui.group(|ui| {
                                            ui.horizontal(|ui| {
                                                let drag_btn = ui.button("⠿").on_hover_text("Glisser-déposer sur la scène 3D");
                                                if drag_btn.drag_started() {
                                                    self.dragged_asset = Some(Dragged3DAsset {
                                                        label: obj.label.clone(),
                                                        obj_path: obj.obj_path.clone().unwrap_or_default(),
                                                        mtl_path: obj.mtl_path.clone().unwrap_or_default(),
                                                        source_id: Some(obj.id.clone()),
                                                    });
                                                }
                                                ui.strong(&obj.label);
                                            });
                                            ui.small(format!("ID : {}", obj.id));
                                            if let Some(ref p) = obj.obj_path {
                                                ui.small(format!("Fichier : {p}"));
                                            }
                                            if let (Some(ref obj_p), Some(ref mtl_p)) = (&obj.obj_path, &obj.mtl_path) {
                                                if let Some(mesh) = crate::data_editor::get_cached_mesh(obj_p, mtl_p) {
                                                    let time_yaw = ui.input(|i| i.time as f32 * 0.6 + idx as f32);
                                                    let preview_resp = crate::data_editor::render_mesh_3d_preview(
                                                        ui,
                                                        &mesh,
                                                        egui::vec2(ui.available_width().min(280.0), 120.0),
                                                        time_yaw,
                                                        0.25,
                                                        1.0,
                                                        crate::data_editor::MeshRenderMode::Faces,
                                                    );
                                                    if preview_resp.on_hover_text("Cliquer pour ouvrir dans la table de données").clicked() {
                                                        gallery_to_navigate = Some(obj.id.clone());
                                                    }
                                                }
                                            }
                                            ui.horizontal(|ui| {
                                                let place_btn = ui.button("✚ Scène").on_hover_text("Ajouter cet objet dans la scène");
                                                if place_btn.clicked() {
                                                    gallery_to_place.push((obj.label.clone(), obj.obj_path.clone(), obj.mtl_path.clone()));
                                                }
                                                if ui.button("Voir en 3D").clicked() {
                                                    if let (Some(obj_p), Some(mtl_p)) = (&obj.obj_path, &obj.mtl_path) {
                                                        self.data_editor_state.is_open = true;
                                                        self.data_editor_state.load_mesh(obj_p, mtl_p);
                                                    }
                                                }
                                                if ui.button("Ouvrir datatable").clicked() {
                                                    gallery_to_navigate = Some(obj.id.clone());
                                                }
                                                if ui.button("🗑 Supprimer").clicked() {
                                                    if let Ok(u) = Uuid::parse_str(&obj.id) {
                                                        gallery_to_delete.push(u);
                                                    }
                                                }
                                            });
                                        });
                                        ui.add_space(4.0);
                                    }
                                });
                            if let Some(id) = gallery_to_navigate {
                                self.navigate_to_instance_datatable(&id);
                            }
                            for (label, obj_path, mtl_path) in gallery_to_place {
                                let offset_x = (self.placed_scene_objects.len() as f32) * 2.0;
                                let new_id = Uuid::new_v4().to_string();
                                let mut placed_obj = ScenePlacedObject {
                                    id: new_id.clone(),
                                    label,
                                    position: [offset_x, 0.0, 0.0],
                                    rotation: [0.0, 0.0, 0.0],
                                    scale: [1.0, 1.0, 1.0],
                                    obj_path,
                                    mtl_path,
                                    collider: None,
                                };
                                placed_obj.ensure_collider();
                                self.placed_scene_objects.push(placed_obj);
                                self.selected_scene_object = Some(new_id);
                            }
                            for id in gallery_to_delete {
                                self.delete_model_instance("", id);
                            }
                        }
                        RailDrawerTab::Models => {
                            ui.horizontal(|ui| {
                                if ui.button("Explorateur de collections").clicked() {
                                    self.data_editor_state.is_open = true;
                                }
                            });
                            ui.label("Rechercher :");
                            ui.text_edit_singleline(&mut self.model_search_query);
                            let q = self.model_search_query.to_lowercase();
                            let mut models_to_delete = Vec::new();
                            for m in self.models.values().filter(|m| m.model_name.to_lowercase().contains(&q) || m.title.to_lowercase().contains(&q)) {
                                ui.horizontal(|ui| {
                                    let is_open = self.open_data_tables.contains(&m.model_name);
                                    if ui.button(if is_open { "Fermer" } else { "Ouvrir" }).clicked() {
                                        if is_open { self.open_data_tables.remove(&m.model_name); }
                                        else { self.open_data_tables.insert(m.model_name.clone()); }
                                    }
                                    ui.label(&m.title);
                                    if ui.small_button("🗑").on_hover_text("Supprimer ce modèle").clicked() {
                                        models_to_delete.push(m.model_name.clone());
                                    }
                                });
                            }
                            for m_name in models_to_delete {
                                self.delete_model(&m_name);
                            }
                        }
                        RailDrawerTab::Peers => {
                            let display_name = if self.username.trim().is_empty() {
                                &self.local_endpoint
                            } else {
                                &self.username
                            };
                            ui.label(format!("Nœud local : {display_name}"));
                            for p in &self.cached_peers {
                                ui.group(|ui| {
                                    let peer_name = p
                                        .username
                                        .as_deref()
                                        .filter(|u| !u.trim().is_empty())
                                        .unwrap_or(&p.endpoint);
                                    ui.strong(peer_name);
                                    if p.username.is_some() {
                                        ui.small(&p.endpoint);
                                    }
                                    ui.small(format!("Confiance : {:.2}", p.reputation.trust));
                                });
                            }
                        }
                        RailDrawerTab::Generation => {
                            egui::ScrollArea::vertical()
                                .id_salt("drawer_generation_scroll")
                                .show(ui, |ui| {
                                    ui.heading("Génération d'images Stable Diffusion");
                                    ui.add_space(4.0);

                                    ui.label("Prompt descriptif :");
                                    ui.text_edit_multiline(&mut self.image_gen_prompt);

                                    ui.label("Prompt négatif :");
                                    ui.text_edit_singleline(&mut self.image_gen_negative_prompt);

                                    ui.label("Fichier PNG de sortie :");
                                    ui.text_edit_singleline(&mut self.image_gen_output_path);

                                    ui.horizontal(|ui| {
                                        ui.label("Résolution :");
                                        egui::ComboBox::new("image_gen_res_combo", "")
                                            .selected_text(format!("{}x{}", self.image_gen_width, self.image_gen_height))
                                            .show_ui(ui, |ui| {
                                                let is_256 = self.image_gen_width == 256 && self.image_gen_height == 256;
                                                if ui.selectable_label(is_256, "256x256").clicked() {
                                                    self.image_gen_width = 256;
                                                    self.image_gen_height = 256;
                                                }
                                                let is_512 = self.image_gen_width == 512 && self.image_gen_height == 512;
                                                if ui.selectable_label(is_512, "512x512").clicked() {
                                                    self.image_gen_width = 512;
                                                    self.image_gen_height = 512;
                                                }
                                            });
                                    });

                                    ui.horizontal(|ui| {
                                        ui.label("Nombre d'étapes :");
                                        ui.add(egui::Slider::new(&mut self.image_gen_steps, 10..=50));
                                    });

                                    ui.horizontal(|ui| {
                                        ui.label("Guidage (CFG scale) :");
                                        ui.add(egui::Slider::new(&mut self.image_gen_guidance_scale, 1.0..=15.0).step_by(0.5));
                                    });

                                    ui.add_space(4.0);
                                    let sd_btn_label = if self.image_gen_is_running { "Diffusion en cours..." } else { "Générer l'image" };
                                    ui.horizontal(|ui| {
                                        if ui.add_enabled(!self.image_gen_is_running, egui::Button::new(sd_btn_label)).clicked() {
                                            let p = self.image_gen_prompt.clone();
                                            let out = self.image_gen_output_path.clone();
                                            let neg = if self.image_gen_negative_prompt.trim().is_empty() {
                                                None
                                            } else {
                                                Some(self.image_gen_negative_prompt.clone())
                                            };
                                            self.launch_image_generation(
                                                p,
                                                out,
                                                neg,
                                                Some(self.image_gen_width),
                                                Some(self.image_gen_height),
                                                Some(self.image_gen_steps),
                                                Some(self.image_gen_guidance_scale),
                                            );
                                        }
                                        if self.image_gen_is_running {
                                            ui.spinner();
                                        }
                                    });
                                    ui.small(&self.image_gen_status);

                                    ui.add_space(8.0);
                                    ui.separator();
                                    ui.add_space(6.0);

                                    ui.heading("Génération vectorielle SVG (DeepSeek)");
                                    ui.add_space(4.0);

                                    ui.label("Clé API DeepSeek (coffre-fort système) :");
                                    if ui.add(egui::TextEdit::singleline(&mut self.deepseek_api_key).password(true)).changed() {
                                        let _ = save_secret_to_vault(VAULT_DEEPSEEK_KEY, self.deepseek_api_key.trim());
                                    }

                                    ui.label("Prompt SVG :");
                                    ui.text_edit_multiline(&mut self.svg_prompt);

                                    ui.label("Fichier SVG de sortie :");
                                    ui.text_edit_singleline(&mut self.svg_output_path);

                                    ui.add_space(4.0);
                                    let svg_btn_label = if self.svg_is_running { "Génération SVG en cours..." } else { "Générer le SVG" };
                                    ui.horizontal(|ui| {
                                        if ui.add_enabled(!self.svg_is_running, egui::Button::new(svg_btn_label)).clicked() {
                                            let p = self.svg_prompt.clone();
                                            let out = self.svg_output_path.clone();
                                            let key = self.deepseek_api_key.clone();
                                            self.launch_svg_generation(p, out, key);
                                        }
                                        if self.svg_is_running {
                                            ui.spinner();
                                        }
                                    });
                                    if std::path::Path::new(&self.svg_output_path).exists() {
                                        ui.horizontal(|ui| {
                                            if ui.button("Utiliser ce SVG pour la 3D").clicked() {
                                                let png_path = std::path::Path::new(&self.svg_output_path)
                                                    .with_extension("png")
                                                    .to_string_lossy()
                                                    .to_string();
                                                if std::path::Path::new(&png_path).exists() {
                                                    self.triposr_image_path = png_path;
                                                } else {
                                                    self.triposr_image_path = self.svg_output_path.clone();
                                                }
                                            }
                                        });
                                    }
                                    ui.small(&self.svg_status);

                                    ui.add_space(8.0);
                                    ui.separator();
                                    ui.add_space(6.0);

                                    ui.heading("Extraction 3D TripoSR");
                                    ui.add_space(4.0);

                                    let onnx_present = crate::tsr::is_valid_onnx_file(TRIPOSR_MODEL_PATH);
                                    let is_downloading = self.triposr_model_is_downloading.load(std::sync::atomic::Ordering::Relaxed);
                                    let download_status = self.triposr_model_download_status.lock().map(|s| s.clone()).unwrap_or_default();
                                    let download_pct = self.triposr_model_download_percent.lock().map(|p| *p).unwrap_or(None);

                                    ui.group(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(egui::RichText::new("Modèle ONNX (triposr_triplane.onnx)").strong().color(egui::Color32::from_rgb(222, 227, 231)));
                                            if onnx_present && !is_downloading {
                                                ui.small(egui::RichText::new("● Installé").color(egui::Color32::from_rgb(63, 229, 108)));
                                            } else if is_downloading {
                                                ui.small(egui::RichText::new("◌ En cours").color(egui::Color32::from_rgb(73, 215, 244)));
                                                ui.spinner();
                                            } else {
                                                ui.small(egui::RichText::new("○ Non installé").color(egui::Color32::from_rgb(255, 179, 0)));
                                            }
                                        });

                                        if is_downloading || download_pct.is_some() {
                                            let progress = download_pct.unwrap_or(0.0).clamp(0.0, 1.0);
                                            let bar_text = if !download_status.is_empty() {
                                                download_status.clone()
                                            } else {
                                                format!("{:.1}%", progress * 100.0)
                                            };
                                            let pbar = egui::ProgressBar::new(progress)
                                                .text(bar_text)
                                                .fill(egui::Color32::from_rgb(73, 215, 244))
                                                .animate(is_downloading);
                                            ui.add(pbar);
                                        } else if !onnx_present {
                                            ui.small(egui::RichText::new("Le modèle neuronal ONNX de reconstruction 3D est absent du stockage local.")
                                                .color(egui::Color32::from_rgb(187, 203, 184)));
                                        }

                                        ui.horizontal(|ui| {
                                            let btn_label = if is_downloading {
                                                "Téléchargement en cours..."
                                            } else if onnx_present {
                                                "Mettre à jour le modèle ONNX"
                                            } else {
                                                "Télécharger le modèle ONNX"
                                            };
                                            if ui.add_enabled(!is_downloading, egui::Button::new(btn_label)).clicked() {
                                                self.trigger_triposr_model_download();
                                            }
                                        });
                                    });
                                    ui.add_space(6.0);

                                    ui.label("Serveur HTTP (optionnel) :");
                                    ui.text_edit_singleline(&mut self.triposr_server_url);

                                    ui.label("Image source :");
                                    ui.horizontal(|ui| {
                                        ui.text_edit_singleline(&mut self.triposr_image_path);
                                        if ui.button("Parcourir...").clicked() {
                                            if let Some(path) = rfd::FileDialog::new()
                                                .add_filter("Images", &["png", "jpg", "jpeg", "webp", "svg"])
                                                .pick_file()
                                            {
                                                self.triposr_image_path = path.to_string_lossy().to_string();
                                            }
                                        }
                                    });

                                    ui.label("Fichier OBJ de sortie :");
                                    ui.text_edit_singleline(&mut self.triposr_output_path);

                                    ui.horizontal(|ui| {
                                        ui.label("Résolution voxels :");
                                        ui.add(egui::Slider::new(&mut self.triposr_resolution, 64..=256));
                                    });

                                    ui.horizontal(|ui| {
                                        ui.label("Seuil isosurface :");
                                        ui.add(egui::Slider::new(&mut self.triposr_iso_value, 5.0..=50.0));
                                    });

                                    ui.add_space(4.0);
                                    let tsr_btn_label = if self.triposr_is_running { "Extraction en cours..." } else { "Transformer en modèle 3D" };
                                    ui.horizontal(|ui| {
                                        if ui.add_enabled(!self.triposr_is_running, egui::Button::new(tsr_btn_label)).clicked() {
                                            let img = self.triposr_image_path.clone();
                                            let out = self.triposr_output_path.clone();
                                            let res = self.triposr_resolution;
                                            let iso = self.triposr_iso_value;
                                            self.launch_triposr_transformation(img, out, None, None, None, Some(res), Some(iso));
                                        }
                                        if self.triposr_is_running {
                                            ui.spinner();
                                        }
                                    });
                                    ui.small(&self.triposr_status);
                                });
                        }
                        RailDrawerTab::Layers => {
                            ui.checkbox(&mut self.show_cad_grid, "Afficher la grille perspective CAD");
                            ui.label(format!("Entités dans la scène : {}", self.placed_scene_objects.len()));
                            ui.small("En vue 1ère personne : clic gauche pour creuser, clic droit pour remblayer");
                            ui.label("Format du terrain (Ctrl + molette) :");
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut self.terrain_slab_level, 1, "Dalle x1 (1/3)");
                                ui.selectable_value(&mut self.terrain_slab_level, 2, "Dalle x2 (2/3)");
                                ui.selectable_value(&mut self.terrain_slab_level, 3, "Cube (3/3)");
                            });
                            ui.separator();
                            ui.label("Mode de visualisation :");
                            ui.horizontal(|ui| {
                                if ui.selectable_label(self.view_mode == ViewMode::Isometric, "Isométrique").clicked() {
                                    self.view_mode = ViewMode::Isometric;
                                    self.camera_yaw = std::f32::consts::FRAC_PI_4;
                                    self.camera_pitch = 0.6154;
                                    self.target_camera_yaw = std::f32::consts::FRAC_PI_4;
                                    self.target_camera_pitch = 0.6154;
                                    self.camera_velocity = [0.0; 3];
                                }
                                if ui.selectable_label(self.view_mode == ViewMode::FirstPerson, "1ère personne").clicked() {
                                    self.view_mode = ViewMode::FirstPerson;
                                    let ground_height = self.sample_environment_height(self.camera_coords[0], self.camera_coords[2], self.camera_coords[1]);
                                    self.camera_coords[1] = ground_height + 1.75;
                                    self.camera_pitch = 0.0;
                                    self.target_camera_pitch = 0.0;
                                    self.target_camera_yaw = self.camera_yaw;
                                    self.camera_velocity = [0.0; 3];
                                }
                            });
                            ui.separator();
                            ui.label("Outil de gizmo actif :");
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut self.active_gizmo, GizmoMode::Translate, "Déplacement");
                                ui.selectable_value(&mut self.active_gizmo, GizmoMode::Rotate, "Rotation");
                                ui.selectable_value(&mut self.active_gizmo, GizmoMode::Scale, "Échelle");
                            });
                            ui.checkbox(&mut self.grid_snap, "Magnétisme sur la grille");
                            ui.add(egui::Slider::new(&mut self.grid_step, 0.5..=5.0).text("Pas de grille"));
                            if ui.button("Aligner la sélection sur la grille").clicked() {
                                let step = self.grid_step;
                                for obj in &mut self.placed_scene_objects {
                                    obj.position[0] = (obj.position[0] / step).round() * step;
                                    obj.position[2] = (obj.position[2] / step).round() * step;
                                }
                            }
                        }
                        RailDrawerTab::QuicStreams => {
                            ui.label("Protocole : HTTP/3 QUIC 0-RTT");
                            ui.label("Flux d'échange de maillage actif");
                        }
                        RailDrawerTab::Essences => {
                            ui.label("Pierres semi-précieuses et essences recueillies :");
                            ui.add_space(4.0);
                            let mut all_essences = RareEssenceKind::all_variants().to_vec();
                            all_essences.sort_by(|a, b| {
                                let count_a = self.spiritual_inventory.get(a).copied().unwrap_or(0);
                                let count_b = self.spiritual_inventory.get(b).copied().unwrap_or(0);
                                count_b.cmp(&count_a)
                                    .then_with(|| b.orb_yield().cmp(&a.orb_yield()))
                                    .then_with(|| a.display_name().cmp(b.display_name()))
                            });

                            egui::ScrollArea::vertical()
                                .id_salt("essences_inventory_scroll")
                                .show(ui, |ui| {
                                    for essence in all_essences {
                                        let count = self.spiritual_inventory.get(&essence).copied().unwrap_or(0);
                                    if count > 0 || ui.input(|i| i.modifiers.alt) {
                                        ui.group(|ui| {
                                            ui.horizontal(|ui| {
                                                let (circle_rect, _) = ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
                                                ui.painter().circle_filled(circle_rect.center(), 7.0, essence.color());
                                                ui.painter().circle_stroke(circle_rect.center(), 7.0, egui::Stroke::new(1.0, egui::Color32::WHITE));
                                                ui.strong(egui::RichText::new(essence.display_name()).color(egui::Color32::from_rgb(222, 227, 231)));
                                                ui.small(egui::RichText::new(format!("({} orbes max)", essence.orb_yield())).color(egui::Color32::from_rgb(140, 175, 160)));
                                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                    ui.monospace(egui::RichText::new(format!("{count} orbes")).strong().color(essence.color()));
                                                });
                                                });
                                            ui.small(egui::RichText::new(format!("Famille : {}", essence.family_name())).color(egui::Color32::from_rgb(140, 175, 160)));
                                            ui.small(egui::RichText::new(essence.description()).color(egui::Color32::from_rgb(187, 203, 184)));
                                            });
                                        ui.add_space(4.0);
                                    }
                                    }

                                    ui.add_space(8.0);
                                    ui.separator();
                                ui.small("Astuce : les filons de pierres semi-précieuses libèrent de multiples orbes à chaque coup de pioche.");
                                });
                        }
                        RailDrawerTab::Settings => {
                            ui.heading("Configuration des générateurs");
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label("Étapes SD par défaut :");
                                ui.add(egui::Slider::new(&mut self.image_gen_steps, 10..=50));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Résolution 3D par défaut :");
                                ui.add(egui::Slider::new(&mut self.triposr_resolution, 64..=256).text("voxels"));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Seuil isosurface par défaut :");
                                ui.add(egui::Slider::new(&mut self.triposr_iso_value, 5.0..=50.0));
                            });
                            ui.separator();
                            let engine_state = self
                                .llm_engine
                                .status_message
                                .lock()
                                .map(|s| s.clone())
                                .unwrap_or_else(|_| "Statut indisponible".to_string());
                            let loading_state = self
                                .llm_engine
                                .loading_state
                                .lock()
                                .map(|guard| *guard)
                                .unwrap_or(ModelLoadingState::Unloaded);
                            let mut trigger_download = false;
                            render_llm_progress_bar(ui, loading_state, &engine_state, &mut trigger_download);
                            if trigger_download {
                                self.llm_engine.trigger_download_and_load();
                            }
                        }
                    }
                });
        }

        // 4. Espace central : Scène 3D, HUD, Gizmo et bulles utilitaires
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(egui::Color32::from_rgb(14, 20, 23)))
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                let (center_x, center_y) = (rect.center().x, rect.center().y);
                let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.1);

                let mut scene_resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());

                // Bascule de l'épaisseur du gizmo terrain avec Ctrl + molette (1 = dalle x1, 2 = dalle x2, 3 = dalle x3 / cube)
                if scene_resp.hovered() && ctx.input(|i| i.modifiers.ctrl || i.modifiers.command) {
                    let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                    if scroll_y > 2.0 {
                        self.terrain_slab_level = (self.terrain_slab_level + 1).min(3);
                        ctx.request_repaint();
                    } else if scroll_y < -2.0 {
                        self.terrain_slab_level = self.terrain_slab_level.saturating_sub(1).max(1);
                        ctx.request_repaint();
                    }
                }

                // Contrôles FPS : orientation de la vue à la souris avec glissement fluide
                if self.view_mode == ViewMode::FirstPerson {
                    ui.ctx().set_cursor_icon(if scene_resp.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Crosshair });
                    if scene_resp.dragged() {
                        self.has_user_moved = true;
                        let delta = scene_resp.drag_delta();
                        self.target_camera_yaw += delta.x * 0.0035;
                        self.target_camera_pitch = (self.target_camera_pitch - delta.y * 0.0035).clamp(-1.48, 1.48);
                    }
                } else if scene_resp.dragged() {
                    self.has_user_moved = true;
                    let delta = scene_resp.drag_delta();
                    let is_secondary = ui.input(|i| i.pointer.button_down(egui::PointerButton::Secondary));
                    if is_secondary {
                        self.target_camera_yaw += delta.x * 0.006;
                        self.target_camera_pitch = (self.target_camera_pitch - delta.y * 0.006).clamp(0.12, 1.48);
                    } else {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                        let zoom_scale = 45.0f32;
                        let right_factor = 1.0 / zoom_scale;
                        let fwd_factor = 1.0 / (zoom_scale * self.camera_pitch.sin().abs().max(0.1));
                        let (sy, cy) = (self.camera_yaw.sin(), self.camera_yaw.cos());
                        let forward = [sy, 0.0, cy];
                        let right = [cy, 0.0, -sy];
                        self.camera_coords[0] += -right[0] * delta.x * right_factor + forward[0] * delta.y * fwd_factor;
                        self.camera_coords[2] += -right[2] * delta.x * right_factor + forward[2] * delta.y * fwd_factor;
                    }
                } else if scene_resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }

                // Slerp angulaire continu sur le lacet (Yaw) et le tangage (Pitch)
                let rot_damping = 32.0f32;
                let rot_blend = 1.0 - (-rot_damping * dt).exp();
                let mut diff_yaw = (self.target_camera_yaw - self.camera_yaw) % std::f32::consts::TAU;
                if diff_yaw > std::f32::consts::PI {
                    diff_yaw -= std::f32::consts::TAU;
                } else if diff_yaw < -std::f32::consts::PI {
                    diff_yaw += std::f32::consts::TAU;
                }
                self.camera_yaw += diff_yaw * rot_blend;
                self.camera_pitch += (self.target_camera_pitch - self.camera_pitch) * rot_blend;

                let wants_kb = ctx.wants_keyboard_input();
                let is_key_active = self.view_mode == ViewMode::FirstPerson && !wants_kb && ctx.input(|i| {
                    i.key_down(egui::Key::W) || i.key_down(egui::Key::Z) || i.key_down(egui::Key::ArrowUp)
                        || i.key_down(egui::Key::S) || i.key_down(egui::Key::ArrowDown)
                        || i.key_down(egui::Key::A) || i.key_down(egui::Key::Q) || i.key_down(egui::Key::ArrowLeft)
                        || i.key_down(egui::Key::D) || i.key_down(egui::Key::ArrowRight)
                        || i.key_down(egui::Key::Space)
                });
                if is_key_active {
                    self.has_user_moved = true;
                }

                let mut is_jetpack_firing = false;

                // Déplacement caméra : physique de gravité, appui continu et vélocité amortie
                if self.view_mode == ViewMode::FirstPerson {
                    let (sy, cy) = (self.camera_yaw.sin(), self.camera_yaw.cos());
                    let forward = [sy, 0.0, cy];
                    let right = [cy, 0.0, -sy];

                    let mut input_dir = [0.0f32; 3];
                    let is_sprint = !wants_kb && ctx.input(|i| i.modifiers.shift);
                    let player_feet = self.camera_coords[1] - 1.75;
                    let mut do_jump = false;

                    if !wants_kb {
                        ctx.input(|i| {
                            if i.key_down(egui::Key::W) || i.key_down(egui::Key::Z) || i.key_down(egui::Key::ArrowUp) {
                                input_dir[0] += forward[0];
                                input_dir[2] += forward[2];
                            }
                            if i.key_down(egui::Key::S) || i.key_down(egui::Key::ArrowDown) {
                                input_dir[0] -= forward[0];
                                input_dir[2] -= forward[2];
                            }
                            if i.key_down(egui::Key::A) || i.key_down(egui::Key::Q) || i.key_down(egui::Key::ArrowLeft) {
                                input_dir[0] -= right[0];
                                input_dir[2] -= right[2];
                            }
                            if i.key_down(egui::Key::D) || i.key_down(egui::Key::ArrowRight) {
                                input_dir[0] += right[0];
                                input_dir[2] += right[2];
                            }
                            if i.key_pressed(egui::Key::Space) || i.key_down(egui::Key::Space) {
                                do_jump = true;
                            }
                        });
                    }

                    let current_ground = self.sample_environment_height(self.camera_coords[0], self.camera_coords[2], self.camera_coords[1]);
                    let mut is_on_ground = (self.camera_coords[1] - (current_ground + 1.75)).abs() <= 0.12 && self.camera_velocity[1].abs() <= 1.0;

                    let has_energy = self.solar_charge > 0.01;
                    let is_jetpack_active = !is_on_ground && do_jump && has_energy;
                    is_jetpack_firing = is_jetpack_active;

                    let top_speed = if is_jetpack_active {
                        if is_sprint { 13.5 } else { 8.5 }
                    } else if !is_on_ground && !has_energy {
                        1.4
                    } else if is_sprint {
                        11.0
                    } else {
                        5.2
                    };

                    let len_sq = input_dir[0] * input_dir[0] + input_dir[2] * input_dir[2];
                    let target_vel = if len_sq > 1e-4 {
                        let inv_len = top_speed / len_sq.sqrt();
                        [input_dir[0] * inv_len, 0.0, input_dir[2] * inv_len]
                    } else {
                        [0.0; 3]
                    };

                    let accel_rate = if is_on_ground {
                        if len_sq > 1e-4 { 16.0f32 } else { 12.0f32 }
                    } else if !has_energy {
                        1.2f32
                    } else {
                        if len_sq > 1e-4 { 13.0f32 } else { 2.2f32 }
                    };
                    let move_blend = 1.0 - (-accel_rate * dt).exp();
                    for k in [0, 2] {
                        self.camera_velocity[k] += (target_vel[k] - self.camera_velocity[k]) * move_blend;
                    }

                    // Déplacement horizontal avec enjambement souple des corniches et plateformes
                    let next_x = self.camera_coords[0] + self.camera_velocity[0] * dt;
                    let next_z = self.camera_coords[2] + self.camera_velocity[2] * dt;
                    let mantle_reach = if is_jetpack_active && has_energy {
                        1.90f32
                    } else if !is_on_ground && has_energy {
                        1.35f32
                    } else if !is_on_ground {
                        0.45f32
                    } else {
                        0.75f32
                    };

                    let next_ground = self.sample_environment_height(next_x, next_z, self.camera_coords[1]);
                    let next_ceiling = self.sample_environment_ceiling(next_x, next_z, next_ground + 1.75 + 0.15);
                    let can_fit_height = next_ground + 1.75 + 0.18 <= next_ceiling;
                    let alt_drop = player_feet - next_ground;

                    let effective_ground = if next_ground <= player_feet + mantle_reach && can_fit_height {
                        self.camera_coords[0] = next_x;
                        self.camera_coords[2] = next_z;
                        if next_ground > player_feet {
                            if is_on_ground {
                                self.camera_coords[1] = next_ground + 1.75;
                            } else if has_energy {
                                let lift = next_ground - player_feet;
                                self.solar_charge = (self.solar_charge - lift * 0.05).max(0.0);
                                self.camera_coords[1] = next_ground + 1.75;
                            } else {
                                self.camera_coords[1] = next_ground + 1.75;
                            }
                        } else if alt_drop > 0.28 {
                            // Rupture de contiguïté altimétrique : libération immédiate de l'appui au sol pour chute libre fluide
                            is_on_ground = false;
                        }
                        next_ground
                    } else if !is_on_ground && !has_energy && next_ground > player_feet {
                        self.camera_velocity[0] = 0.0;
                        self.camera_velocity[2] = 0.0;
                        current_ground
                    } else {
                        let ground_x = self.sample_environment_height(next_x, self.camera_coords[2], self.camera_coords[1]);
                        let ceil_x = self.sample_environment_ceiling(next_x, self.camera_coords[2], ground_x + 1.75 + 0.15);
                        let can_move_x = ground_x <= player_feet + mantle_reach && (ground_x + 1.75 + 0.18 <= ceil_x) && (is_on_ground || has_energy || ground_x <= player_feet);
                        if can_move_x {
                            self.camera_coords[0] = next_x;
                            if ground_x > player_feet {
                                if is_on_ground {
                                    self.camera_coords[1] = ground_x + 1.75;
                                } else if has_energy {
                                    let lift = ground_x - player_feet;
                                    self.solar_charge = (self.solar_charge - lift * 0.05).max(0.0);
                                    self.camera_coords[1] = ground_x + 1.75;
                                }
                            } else if player_feet - ground_x > 0.28 {
                                is_on_ground = false;
                            }
                        } else {
                            self.camera_velocity[0] = 0.0;
                        }

                        let ground_z = self.sample_environment_height(self.camera_coords[0], next_z, self.camera_coords[1]);
                        let ceil_z = self.sample_environment_ceiling(self.camera_coords[0], next_z, ground_z + 1.75 + 0.15);
                        let can_move_z = ground_z <= player_feet + mantle_reach && (ground_z + 1.75 + 0.18 <= ceil_z) && (is_on_ground || has_energy || ground_z <= player_feet);
                        if can_move_z {
                            self.camera_coords[2] = next_z;
                            if ground_z > player_feet {
                                if is_on_ground {
                                    self.camera_coords[1] = ground_z + 1.75;
                                } else if has_energy {
                                    let lift = ground_z - player_feet;
                                    self.solar_charge = (self.solar_charge - lift * 0.05).max(0.0);
                                    self.camera_coords[1] = ground_z + 1.75;
                                }
                            } else if player_feet - ground_z > 0.28 {
                                is_on_ground = false;
                            }
                        } else {
                            self.camera_velocity[2] = 0.0;
                        }

                        self.sample_environment_height(self.camera_coords[0], self.camera_coords[2], self.camera_coords[1])
                    };

                    let min_cam_y = effective_ground + 1.75;
                    let head_y = self.camera_coords[1] + 0.20;
                    let ceiling = self.sample_environment_ceiling(self.camera_coords[0], self.camera_coords[2], head_y);
                    let max_cam_y = (ceiling - 0.22).max(min_cam_y);

                    // Simulation de pesanteur et propulsion jetpack solaire
                    const GRAVITY: f32 = 14.0;
                    if is_on_ground {
                        let can_jump = do_jump
                            && self.last_jump_time.elapsed() >= std::time::Duration::from_millis(250)
                            && self.camera_coords[1] + 0.10 < max_cam_y;
                        if can_jump {
                            self.last_jump_time = std::time::Instant::now();
                            self.camera_velocity[1] = 6.8;
                            is_on_ground = false;
                        } else {
                            self.camera_velocity[1] = 0.0;
                            self.camera_coords[1] = min_cam_y;
                        }
                    } else if is_jetpack_active {
                        if self.camera_coords[1] + 0.05 < max_cam_y {
                            let thrust = 23.0f32;
                            self.camera_velocity[1] = (self.camera_velocity[1] + thrust * dt).min(8.2);
                        } else {
                            self.camera_velocity[1] = 0.0;
                        }
                        self.solar_charge = (self.solar_charge - dt / 5.2).max(0.0);
                    } else {
                        self.camera_velocity[1] -= GRAVITY * dt;
                        self.camera_velocity[1] = self.camera_velocity[1].max(-24.0);
                    }

                    let sunlight = sample_cloud_overhead_transmittance(self.camera_coords[0], self.camera_coords[1], self.camera_coords[2]);

                    // La régénération solaire est suspendue en l'air dès l'épuisement de l'énergie
                    if is_on_ground {
                        self.solar_charge = (self.solar_charge + (dt / 2.8) * sunlight).min(1.0);
                    } else if has_energy && !is_jetpack_active {
                        self.solar_charge = (self.solar_charge + (dt / 6.0) * sunlight).min(1.0);
                    }

                    self.camera_coords[1] += self.camera_velocity[1] * dt;
                    if self.camera_coords[1] < min_cam_y {
                        self.camera_coords[1] = min_cam_y;
                        self.camera_velocity[1] = self.camera_velocity[1].max(0.0);
                    } else if self.camera_coords[1] > max_cam_y {
                        self.camera_coords[1] = max_cam_y;
                        if self.camera_velocity[1] > 0.0 {
                            self.camera_velocity[1] = 0.0;
                        }
                    }
                } else {
                    self.camera_velocity = [0.0; 3];
                    let ground_height = self.sample_environment_height(self.camera_coords[0], self.camera_coords[2], self.camera_coords[1]);
                    let blend = 1.0 - (-12.0f32 * dt).exp();
                    self.camera_coords[1] += (ground_height - self.camera_coords[1]) * blend;
                    let sunlight = sample_cloud_overhead_transmittance(self.camera_coords[0], self.camera_coords[1], self.camera_coords[2]);
                    self.solar_charge = (self.solar_charge + (dt / 2.0) * sunlight).min(1.0);
                }

                // Réévaluation continue du rafraîchissement pendant les déplacements et transitions cinématiques
                let vel_sq = self.camera_velocity[0] * self.camera_velocity[0]
                    + self.camera_velocity[1] * self.camera_velocity[1]
                    + self.camera_velocity[2] * self.camera_velocity[2];
                if is_key_active
                    || is_jetpack_firing
                    || self.solar_charge < 0.999
                    || vel_sq > 1e-4
                    || diff_yaw.abs() > 1e-4
                    || (self.target_camera_pitch - self.camera_pitch).abs() > 1e-4
                    || scene_resp.dragged()
                    || self.voxel_terrain.is_generating.load(std::sync::atomic::Ordering::Relaxed)
                    || self.triposr_model_is_downloading.load(std::sync::atomic::Ordering::Relaxed)
                {
                    ctx.request_repaint();
                }

                let is_iso = self.view_mode == ViewMode::Isometric;
                // Demande automatique de synchronisation de chunk P2P lors de la navigation
                let center_chunk_x = (self.camera_coords[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
                let center_chunk_z = (self.camera_coords[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32;
                let current_chunk = [center_chunk_x, center_chunk_z];
                if self.last_synced_chunk != Some(current_chunk) && !self.cached_peers.is_empty() {
                    self.last_synced_chunk = Some(current_chunk);
                    for dx in -2..=2 {
                        for dz in -2..=2 {
                            self.broadcast_chunk_request([center_chunk_x + dx, center_chunk_z + dz]);
                        }
                    }
                }

                // Confinement cinématique de la caméra dans l'emprise physique du terrain pour éviter le traversée des tranches ou du vide
                {
                    let voxel_scale = if is_iso { 0.50f32 } else { TERRAIN_VOXEL_SCALE_PERSPECTIVE };
                    let cam_margin = 2.8f32;
                    let bound_min_x = self.voxel_terrain.origin[0] + cam_margin;
                    let bound_max_x = self.voxel_terrain.origin[0] + (TERRAIN_GRID_X as f32 - 1.0) * voxel_scale - cam_margin;
                    let bound_min_z = self.voxel_terrain.origin[2] + cam_margin;
                    let bound_max_z = self.voxel_terrain.origin[2] + (TERRAIN_GRID_Z as f32 - 1.0) * voxel_scale - cam_margin;
                    if bound_max_x > bound_min_x && bound_max_z > bound_min_z {
                        if self.camera_coords[0] < bound_min_x || self.camera_coords[0] > bound_max_x {
                            self.camera_coords[0] = self.camera_coords[0].clamp(bound_min_x, bound_max_x);
                            self.camera_velocity[0] = 0.0;
                        }
                        if self.camera_coords[2] < bound_min_z || self.camera_coords[2] > bound_max_z {
                            self.camera_coords[2] = self.camera_coords[2].clamp(bound_min_z, bound_max_z);
                            self.camera_velocity[2] = 0.0;
                        }
                    }
                }

                let cy = self.camera_yaw.cos();
                let sy = self.camera_yaw.sin();
                let is_iso = self.view_mode == ViewMode::Isometric;
                let (sp, cp) = if is_iso {
                    (-self.camera_pitch).sin_cos()
                } else {
                    self.camera_pitch.sin_cos()
                };
                let zoom_scale = if is_iso { 45.0 } else { 38.0 };

                let painter = ui.painter_at(rect);

                let center_screen = egui::pos2(center_x, center_y);
                let light_dir = {
                    let l = [0.42f32, 0.84, 0.34];
                    let len = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
                    [l[0] / len, l[1] / len, l[2] / len]
                };

                let cam_coords = self.camera_coords;
                let screen_height = rect.height();
                let project_point = move |pt: [f32; 3]| -> egui::Pos2 {
                    transform_and_project_point(
                        pt,
                        cam_coords,
                        cy,
                        sy,
                        cp,
                        sp,
                        center_screen,
                        is_iso,
                        zoom_scale,
                        screen_height,
                    ).0
                };

                // Gestion du dépôt (drop) d'un asset 3D sur le plan du sol de la scène
                let pointer_pos = ctx.input(|i| i.pointer.hover_pos());
                let mouse_released = ctx.input(|i| i.pointer.any_released());

                if let Some(ref dragged) = self.dragged_asset {
                    if let Some(pos) = pointer_pos {
                        // Rendu du curseur / vignette flottante d'aperçu de drag
                        let drag_badge = egui::Rect::from_center_size(pos + egui::vec2(22.0, 22.0), egui::vec2(120.0, 26.0));
                        painter.rect_filled(drag_badge, 4.0, egui::Color32::from_rgba_premultiplied(9, 15, 18, 230));
                        painter.rect_stroke(drag_badge, 4.0, egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(63, 229, 108)));
                        painter.text(
                            drag_badge.center(),
                            egui::Align2::CENTER_CENTER,
                            format!("📦 {}", dragged.label),
                            egui::FontId::monospace(10.0),
                            egui::Color32::from_rgb(222, 227, 231),
                        );
                    }

                    if mouse_released {
                        if let Some(drop_pos) = pointer_pos {
                            if rect.contains(drop_pos) {
                                // Déprojection inverse de l'écran 2D vers le plan du sol Y = 0
                                let x1 = (drop_pos.x - center_x) / zoom_scale;
                                let y1 = (center_y - drop_pos.y) / zoom_scale;
                                let rel_y = -self.camera_coords[1];

                                let z1 = if sp.abs() > 0.05 {
                                    (rel_y * cp - y1) / sp
                                } else {
                                    0.0
                                };

                                let mut world_x = self.camera_coords[0] + (x1 * cy + z1 * sy);
                                let mut world_z = self.camera_coords[2] + (-x1 * sy + z1 * cy);

                                if self.grid_snap {
                                    world_x = (world_x / self.grid_step).round() * self.grid_step;
                                    world_z = (world_z / self.grid_step).round() * self.grid_step;
                                }

                                let new_id = Uuid::new_v4().to_string();
                                let mut placed = ScenePlacedObject {
                                    id: new_id.clone(),
                                    label: dragged.label.clone(),
                                    position: [world_x, 0.0, world_z],
                                    rotation: [0.0, 0.0, 0.0],
                                    scale: [1.0, 1.0, 1.0],
                                    obj_path: if dragged.obj_path.is_empty() { None } else { Some(dragged.obj_path.clone()) },
                                    mtl_path: if dragged.mtl_path.is_empty() { None } else { Some(dragged.mtl_path.clone()) },
                                    collider: None,
                                };
                                placed.ensure_collider();
                                self.placed_scene_objects.push(placed);
                                self.selected_scene_object = Some(new_id);
                                self.llm_status = format!("« {} » déposé sur la scène 3D", dragged.label);
                            }
                        }
                        self.dragged_asset = None;
                    }
                }

                // Sol infini directionnel centré sur la caméra avec axe Z et repères de navigation
                if self.show_cad_grid {
                    let grid_extent: i32 = 42;
                    let step = self.grid_step;
                    let snap_cam_x = (self.camera_coords[0] / step).floor() * step;
                    let snap_cam_z = (self.camera_coords[2] / step).floor() * step;
                    let axis_stroke_x = egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(220, 60, 60));
                    let axis_stroke_z = egui::Stroke::new(2.2_f32, egui::Color32::from_rgb(40, 160, 255));

                    for i in -grid_extent..=grid_extent {
                        let wx = snap_cam_x + i as f32 * step;
                        let is_origin_z = wx.abs() < step * 0.5;
                        let dist_ratio = (i.abs() as f32 / grid_extent as f32).clamp(0.0, 1.0);
                        let alpha = ((1.0 - dist_ratio * 0.85) * 28.0) as u8;
                        let grid_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_premultiplied(63, 229, 108, alpha));

                        let s = if is_origin_z { axis_stroke_z } else { grid_stroke };
                        let z_min = snap_cam_z - grid_extent as f32 * step;
                        let z_max = snap_cam_z + grid_extent as f32 * step;
                        draw_projected_line_segment(
                            [wx, 0.0, z_min],
                            [wx, 0.0, z_max],
                            self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), s, &painter,
                        );

                        let wz = snap_cam_z + i as f32 * step;
                        let is_origin_x = wz.abs() < step * 0.5;
                        let dist_ratio = (i.abs() as f32 / grid_extent as f32).clamp(0.0, 1.0);
                        let alpha = ((1.0 - dist_ratio * 0.85) * 28.0) as u8;
                        let grid_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_premultiplied(63, 229, 108, alpha));
                        let s2 = if is_origin_x { axis_stroke_x } else { grid_stroke };
                        let x_min = snap_cam_x - grid_extent as f32 * step;
                        let x_max = snap_cam_x + grid_extent as f32 * step;
                        draw_projected_line_segment(
                            [x_min, 0.0, wz],
                            [x_max, 0.0, wz],
                            self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), s2, &painter,
                        );
                    }

                    let start_chevron = ((snap_cam_z - grid_extent as f32 * step) / (step * 2.0)).floor() as i32;
                    let end_chevron = ((snap_cam_z + grid_extent as f32 * step) / (step * 2.0)).ceil() as i32;
                    for z_idx in start_chevron..=end_chevron {
                        let z_pos = (z_idx as f32) * (step * 2.0);
                        let rel_dist = ((z_pos - self.camera_coords[2]).abs() / (grid_extent as f32 * step)).clamp(0.0, 1.0);
                        let ch_alpha = ((1.0 - rel_dist * 0.85) * 255.0) as u8;
                        let chevron_stroke = egui::Stroke::new(1.8_f32, egui::Color32::from_rgba_premultiplied(73, 215, 244, ch_alpha));

                        draw_projected_line_segment(
                            [-0.45, 0.02, z_pos - 0.7],
                            [0.0, 0.02, z_pos],
                            self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), chevron_stroke, &painter,
                        );
                        draw_projected_line_segment(
                            [0.45, 0.02, z_pos - 0.7],
                            [0.0, 0.02, z_pos],
                            self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), chevron_stroke, &painter,
                        );
                    }
                }

                // Rayon sous le curseur (perspective FPS ou isométrique)
                let hover_pointer = scene_resp.hover_pos().or_else(|| ctx.input(|i| i.pointer.hover_pos()));
                let is_hovering_scene = self.dragged_asset.is_none() && hover_pointer.map_or(false, |p| rect.contains(p));

                let terrain_ray: Option<([f32; 3], [f32; 3])> = if is_hovering_scene {
                    let m_pos = hover_pointer.unwrap();
                    let ndc_x = (m_pos.x - center_x) / (rect.width() * 0.5).max(1.0);
                    let ndc_y = (center_y - m_pos.y) / (rect.height() * 0.5).max(1.0);

                    let (sy, cy) = (self.camera_yaw.sin(), self.camera_yaw.cos());
                    let (sp, cp) = if is_iso {
                        (-self.camera_pitch).sin_cos()
                    } else {
                        self.camera_pitch.sin_cos()
                    };

                    let cam_right = [cy, 0.0, -sy];
                    let cam_up = [-sp * sy, cp, -sp * cy];
                    let cam_forward = [cp * sy, sp, cp * cy];

                    if is_iso {
                        let rel_x = (m_pos.x - center_x) / zoom_scale;
                        let rel_y = (center_y - m_pos.y) / zoom_scale;
                        let r_orig = [
                            self.camera_coords[0] + cam_right[0] * rel_x + cam_up[0] * rel_y - cam_forward[0] * 50.0,
                            self.camera_coords[1] + cam_right[1] * rel_x + cam_up[1] * rel_y - cam_forward[1] * 50.0,
                            self.camera_coords[2] + cam_right[2] * rel_x + cam_up[2] * rel_y - cam_forward[2] * 50.0,
                        ];
                        Some((r_orig, cam_forward))
                    } else {
                        let aspect = rect.width() / rect.height().max(1.0);
        let fov_factor = (PERSPECTIVE_FOV_Y_DEG * 0.5).to_radians().tan();
                        let tan_x = ndc_x * aspect * fov_factor;
                        let tan_y = ndc_y * fov_factor;
                        let dx = cam_forward[0] + cam_right[0] * tan_x + cam_up[0] * tan_y;
                        let dy = cam_forward[1] + cam_right[1] * tan_x + cam_up[1] * tan_y;
                        let dz = cam_forward[2] + cam_right[2] * tan_x + cam_up[2] * tan_y;
                        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                        Some((self.camera_coords, [dx / len, dy / len, dz / len]))
                    }
                } else {
                    None
                };

                let terrain_hit = terrain_ray.and_then(|(r_orig, r_dir)| {
                    self.voxel_terrain.raycast(r_orig, r_dir, 140.0).map(|(hit, norm)| (r_dir, hit, norm))
                });

                // Creusement au clic gauche, empilement au clic droit
                // En vue orthographique (isométrique), la modification du terrain est strictement interdite
                let can_modify_terrain = self.view_mode == ViewMode::FirstPerson && self.dragged_asset.is_none();
                let clicked_dig = can_modify_terrain && scene_resp.clicked_by(egui::PointerButton::Primary);
                let clicked_fill = can_modify_terrain && scene_resp.clicked_by(egui::PointerButton::Secondary);

                if let Some((_ray_dir, hit, normal)) = terrain_hit {
                    if clicked_dig || clicked_fill {
                        let abs_x = normal[0].abs();
                        let abs_y = normal[1].abs();
                        let abs_z = normal[2].abs();
                        let dominant_normal = if abs_y >= abs_x && abs_y >= abs_z {
                            [0.0, normal[1].signum(), 0.0]
                        } else if abs_x >= abs_z {
                            [normal[0].signum(), 0.0, 0.0]
                        } else {
                            [0.0, 0.0, normal[2].signum()]
                        };

                        let step = self.grid_step.max(0.5);
                        let half_size = step * 0.5;
                        let unit_h = step / 3.0;
                        let level = self.terrain_slab_level.clamp(1, 3);
                        let half_height = if level == 3 { half_size } else { (unit_h * level as f32) * 0.5 };
                        let h_step = if level == 3 { step } else { unit_h };

                        let shift = 0.20f32;
                        let target_pt = if clicked_dig {
                            [hit[0] - dominant_normal[0] * shift, hit[1] - dominant_normal[1] * shift, hit[2] - dominant_normal[2] * shift]
                        } else {
                            [hit[0] + dominant_normal[0] * shift, hit[1] + dominant_normal[1] * shift, hit[2] + dominant_normal[2] * shift]
                        };

                        let center = [
                            (target_pt[0] / step).floor() * step + half_size,
                            (target_pt[1] / h_step).floor() * h_step + half_height,
                            (target_pt[2] / step).floor() * step + half_size,
                        ];

                        if clicked_dig {
                            match self.action_vault.validate_and_record(self.local_id, self.camera_coords, center, TerrainOpKind::Dig) {
                                Ok(proof) => {
                                    if self.voxel_terrain.dig_slab(center, half_size, half_height) {
                                        self.broadcast_terrain_slab(TerrainSlab { center, half_size, half_height, op: TerrainOpKind::Dig }, proof);
                                        self.check_and_spawn_essence_orb(center);
                                        ctx.request_repaint();
                                    }
                                    self.llm_status = format!("Terrain creusé ({}/3) en ({:.1}, {:.1}, {:.1})", self.terrain_slab_level, center[0], center[1], center[2]);
                                }
                                Err(reason) => self.llm_status = format!("Refus d'action géologique : {reason}"),
                            }
                        } else {
                            match self.action_vault.validate_and_record(self.local_id, self.camera_coords, center, TerrainOpKind::Fill) {
                                Ok(proof) => {
                                    if self.voxel_terrain.fill_slab(center, half_size, half_height) {
                                        self.broadcast_terrain_slab(TerrainSlab { center, half_size, half_height, op: TerrainOpKind::Fill }, proof);
                                        ctx.request_repaint();
                                    }
                                    self.llm_status = format!("Terrain posé ({}/3) en ({:.1}, {:.1}, {:.1})", self.terrain_slab_level, center[0], center[1], center[2]);
                                }
                                Err(reason) => self.llm_status = format!("Refus d'action géologique : {reason}"),
                            }
                        }
                    }
                }

                // 4.2 Rendu 3D natif matériel GPU (DirectX 12 / Vulkan / Metal via wgpu)
                if let Some(render_state) = _frame.wgpu_render_state() {
                    let renderer = self.gpu_scene_renderer.get_or_insert_with(|| {
                        GpuSceneRenderer::new(&render_state.device, wgpu::TextureFormat::Rgba8UnormSrgb)
                    });
                    let pixel_w = (rect.width() * ctx.pixels_per_point()).round() as u32;
                    let pixel_h = (rect.height() * ctx.pixels_per_point()).round() as u32;
                    if let Some(tex_id) = renderer.render(
                        render_state,
                        pixel_w.max(1),
                        pixel_h.max(1),
                        rect.size(),
                        self.camera_coords,
                        self.camera_yaw,
                        self.camera_pitch,
                        self.view_mode,
                        zoom_scale,
                        &self.placed_scene_objects,
                        &mut self.voxel_terrain,
                    ) {
                        painter.image(
                            tex_id,
                            rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );
                    }
                }

                // Prévisualisation de la dalle/cube sous le curseur (coins aux traits rouges) et tooltip en vue perspective
                if !is_iso {
                    if let Some((_ray_dir, hit, normal)) = terrain_hit {
                        let is_fill_mode = ui.input(|i| i.pointer.button_down(egui::PointerButton::Secondary));
                        let abs_x = normal[0].abs();
                    let abs_y = normal[1].abs();
                    let abs_z = normal[2].abs();
                    let dominant_normal = if abs_y >= abs_x && abs_y >= abs_z {
                        [0.0, normal[1].signum(), 0.0]
                    } else if abs_x >= abs_z {
                        [normal[0].signum(), 0.0, 0.0]
                    } else {
                        [0.0, 0.0, normal[2].signum()]
                    };

                    let step = self.grid_step.max(0.5);
                    let half_size = step * 0.5;
                    let unit_h = step / 3.0;
                    let level = self.terrain_slab_level.clamp(1, 3);
                    let half_height = if level == 3 { half_size } else { (unit_h * level as f32) * 0.5 };
                    let h_step = if level == 3 { step } else { unit_h };

                    let shift = 0.20f32;
                    let preview_pt = [
                        hit[0] + if is_fill_mode { dominant_normal[0] } else { -dominant_normal[0] } * shift,
                        hit[1] + if is_fill_mode { dominant_normal[1] } else { -dominant_normal[1] } * shift,
                        hit[2] + if is_fill_mode { dominant_normal[2] } else { -dominant_normal[2] } * shift,
                    ];
                    let center = [
                        (preview_pt[0] / step).floor() * step + half_size,
                        (preview_pt[1] / h_step).floor() * h_step + half_height,
                        (preview_pt[2] / step).floor() * step + half_size,
                    ];

                    let min_x = center[0] - half_size;
                    let max_x = center[0] + half_size;
                    let min_y = center[1] - half_height;
                    let max_y = center[1] + half_height;
                    let min_z = center[2] - half_size;
                    let max_z = center[2] + half_size;

                        // Rendu des 8 coins uniquement avec traits rouges
                        let corner_color = egui::Color32::from_rgb(240, 45, 45);
                        let corner_stroke = egui::Stroke::new(2.2_f32, corner_color);
                        let clen_x = half_size * 0.35;
                        let clen_y = half_height * 0.35;
                        let clen_z = half_size * 0.35;

                        for &cx in &[min_x, max_x] {
                            let sx = if cx == min_x { clen_x } else { -clen_x };
                            for &cy_val in &[min_y, max_y] {
                                let sy_val = if cy_val == min_y { clen_y } else { -clen_y };
                                for &cz in &[min_z, max_z] {
                                    let sz = if cz == min_z { clen_z } else { -clen_z };
                                    let corner = [cx, cy_val, cz];
                                    draw_projected_line_segment(corner, [cx + sx, cy_val, cz], self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), corner_stroke, &painter);
                                    draw_projected_line_segment(corner, [cx, cy_val + sy_val, cz], self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), corner_stroke, &painter);
                                    draw_projected_line_segment(corner, [cx, cy_val, cz + sz], self.camera_coords, cy, sy, cp, sp, center_screen, is_iso, zoom_scale, rect.height(), corner_stroke, &painter);
                                }
                            }
                        }

                        // Infobulle sur la nature du terrain rencontré
                        let ground_y = procedural_base_height(hit[0], hit[2]);
                        let depth = ground_y - hit[1];
                        let biome = sample_biome(hit[0], hit[2]);
                        let nature_str = match biome {
                            BiomeKind::Plains => {
                                if depth <= 0.35 { "Herbe fertile (surface)" }
                                else if depth <= 1.8 { "Terre meuble" }
                                else if depth <= 4.5 { "Sous-sol rocheux" }
                                else { "Roche profonde" }
                            }
                            BiomeKind::Desert => {
                                if depth <= 0.50 { "Sable fin désertique" }
                                else if depth <= 2.2 { "Grès meuble" }
                                else { "Socle rocheux aride" }
                            }
                            BiomeKind::Snow => {
                                if depth <= 0.45 { "Neige tassée" }
                                else if depth <= 1.6 { "Glace / pergélisol" }
                                else { "Roche gelée" }
                            }
                            BiomeKind::Plateau => {
                                if depth <= 0.35 { "Argile cuite" }
                                else { "Strate sédimentaire" }
                            }
                            BiomeKind::Mountains => {
                                if hit[1] > 12.0 && depth <= 0.45 { "Névé d'altitude" }
                                else if depth <= 0.40 { "Granite affleurant" }
                                else { "Massif rocheux compact" }
                            }
                        };

                        let rare_essence = sample_rare_material(center);
                        let dx = center[0] - self.camera_coords[0];
                        let dy = center[1] - self.camera_coords[1];
                        let dz = center[2] - self.camera_coords[2];
                        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                        let is_in_reach = distance <= self.action_vault.max_reach_distance;
                        let player_chunk = [
                            (self.camera_coords[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32,
                            (self.camera_coords[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32,
                        ];
                        let target_chunk = [
                            (center[0] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32,
                            (center[2] / TERRAIN_CHUNK_WORLD_SIZE).floor() as i32,
                        ];
                        let is_neighbor_chunk = (player_chunk[0] - target_chunk[0]).abs() <= 1
                            && (player_chunk[1] - target_chunk[1]).abs() <= 1;
                        let can_modify = is_in_reach && is_neighbor_chunk;

                        if !scene_resp.dragged() {
                            egui::show_tooltip_at_pointer(
                                ui.ctx(),
                                ui.layer_id(),
                                egui::Id::new("terrain_nature_tooltip"),
                                |ui: &mut egui::Ui| {
                                    ui.label(egui::RichText::new("Nature du terrain").strong().color(egui::Color32::from_rgb(222, 227, 231)));
                                    ui.small(format!("Biome : {}", biome.display_name()));
                                    ui.small(format!("Matière : {nature_str} (prof. : {:.1} m)", depth.max(0.0)));
                                    if let Some(essence) = rare_essence {
                                        ui.small(egui::RichText::new(format!("✦ Filon détecté : {}", essence.display_name())).color(essence.color()));
                                    }
                                    if can_modify {
                                        ui.small(egui::RichText::new(format!("Proximité immédiate ({:.1} m) — modifiable", distance)).color(egui::Color32::from_rgb(63, 229, 108)));
                                    } else {
                                        ui.small(egui::RichText::new(format!("Hors de portée ({:.1} m > {:.1} m)", distance, self.action_vault.max_reach_distance)).color(egui::Color32::from_rgb(255, 100, 100)));
                                    }
                                },
                            );
                        }
                    }
                }

                // Simulation physique, attraction magnétique et rendu 3D des orbes spirituels
                let player_pos = self.camera_coords;
                let now_inst = std::time::Instant::now();
                let mut collected_indices = Vec::new();

                for (orb_idx, orb) in self.spiritual_orbs.iter_mut().enumerate() {
                    let elapsed = orb.created_at.elapsed().as_secs_f32();
                    let bob = (elapsed * 2.8).sin() * 0.14;
                    orb.current_position[1] = orb.base_position[1] + bob;

                    let dx = player_pos[0] - orb.current_position[0];
                    let dy = (player_pos[1] - 0.7) - orb.current_position[1];
                    let dz = player_pos[2] - orb.current_position[2];
                    let dist_sq = dx * dx + dy * dy + dz * dz;

                    // Attraction magnétique vers la caméra à portée
                    if dist_sq < 36.0 && dist_sq > 0.04 {
                        let dist = dist_sq.sqrt();
                        let speed = (8.0 - dist).max(2.5) * dt;
                        orb.current_position[0] += (dx / dist) * speed;
                        orb.current_position[1] += (dy / dist) * speed;
                        orb.current_position[2] += (dz / dist) * speed;
                        orb.base_position[0] = orb.current_position[0];
                        orb.base_position[2] = orb.current_position[2];
                    }

                    // Absorption de l'orbe spirituel au contact
                    if dist_sq < 1.44 {
                        collected_indices.push(orb_idx);
                        continue;
                    }

                    let (screen_pos, dist_z, visible) = transform_and_project_point(
                        orb.current_position,
                        self.camera_coords,
                        cy,
                        sy,
                        cp,
                        sp,
                        center_screen,
                        is_iso,
                        zoom_scale,
                        rect.height(),
                    );
                    if visible {
                        let col = orb.essence.color();
                        let pulse = 1.0 + (elapsed * 4.0).sin() * 0.25;
                        let dist_factor = if is_iso { 1.0 } else { (3.5 / dist_z.max(0.8)).clamp(0.55, 1.35) };
                        let halo_col = egui::Color32::from_rgba_premultiplied(col.r() / 3, col.g() / 3, col.b() / 3, 50);
                        painter.circle_filled(screen_pos, 7.0 * pulse * dist_factor, halo_col);
                        painter.circle_filled(screen_pos, 3.8 * pulse * dist_factor, col);
                        painter.circle_filled(screen_pos, 1.6 * dist_factor, egui::Color32::WHITE);
                    }
                }

                if !collected_indices.is_empty() {
                    for idx in collected_indices.into_iter().rev() {
                        let orb = self.spiritual_orbs.remove(idx);
                        *self.spiritual_inventory.entry(orb.essence).or_insert(0) += 1;
                        self.save_spiritual_inventory();
                        self.add_log_message(format!("Orbe d'essence ({}) recueilli", orb.essence.display_name()));
                        self.llm_status = format!("Essence spirituelle recueillie : {}", orb.essence.display_name());
                    }
                }

                // Sélection précise de l'objet au clic
                let mut clicked_object = None;
                if scene_resp.clicked() {
                    if let Some(click_pos) = scene_resp.interact_pointer_pos() {
                        for obj in &self.placed_scene_objects {
                            let screen_pt = project_point(obj.position);
                            let select_radius = (40.0 * obj.scale[0].max(obj.scale[1]).max(obj.scale[2])).clamp(24.0, 120.0);
                            if (screen_pt - click_pos).length() <= select_radius {
                                clicked_object = Some(obj.id.clone());
                                break;
                            }
                        }
                    }
                }

                // Réticule central immersif en vue première personne
                if self.view_mode == ViewMode::FirstPerson {
                    let ch_color = egui::Color32::from_rgba_premultiplied(222, 227, 231, 160);
                    let ch_len = 7.0;
                    painter.line_segment([egui::pos2(center_x - ch_len, center_y), egui::pos2(center_x - 2.0, center_y)], egui::Stroke::new(1.2_f32, ch_color));
                    painter.line_segment([egui::pos2(center_x + 2.0, center_y), egui::pos2(center_x + ch_len, center_y)], egui::Stroke::new(1.2_f32, ch_color));
                    painter.line_segment([egui::pos2(center_x, center_y - ch_len), egui::pos2(center_x, center_y - 2.0)], egui::Stroke::new(1.2_f32, ch_color));
                    painter.line_segment([egui::pos2(center_x, center_y + 2.0), egui::pos2(center_x, center_y + ch_len)], egui::Stroke::new(1.2_f32, ch_color));
                }

                // Ancrages, étiquettes et encadrements de sélection
                for obj in &self.placed_scene_objects {
                    let (screen_pt, _, visible) = transform_and_project_point(
                        obj.position,
                        self.camera_coords,
                        cy,
                        sy,
                        cp,
                        sp,
                        center_screen,
                        is_iso,
                        zoom_scale,
                        rect.height(),
                    );
                    if !visible {
                        continue;
                    }
                    let is_selected = self.selected_scene_object.as_deref() == Some(&obj.id);

                    // Boîte englobante dorée autour de l'objet sélectionné
                    if is_selected {
                        let bound_half = 0.8 * obj.scale[0].max(obj.scale[1]).max(obj.scale[2]);
                        let p_min = project_point([obj.position[0] - bound_half, obj.position[1], obj.position[2] - bound_half]);
                        let p_max = project_point([obj.position[0] + bound_half, obj.position[1] + bound_half * 1.5, obj.position[2] + bound_half]);
                        let sel_rect = egui::Rect::from_two_pos(p_min, p_max);
                        painter.rect_stroke(sel_rect, 4.0, egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 215, 0)));
                    }

                    // Point d'ancrage visuel
                    let dot_color = if is_selected {
                        egui::Color32::from_rgb(255, 215, 0)
                    } else {
                        egui::Color32::from_rgb(63, 229, 108)
                    };
                    painter.circle_filled(screen_pt, 4.0, dot_color);
                    painter.circle_stroke(screen_pt, 4.0, egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(9, 15, 18)));

                    // Étiquette textuelle
                    let label_rect = egui::Rect::from_center_size(screen_pt - egui::vec2(0.0, 20.0), egui::vec2(100.0, 18.0));
                    painter.rect_filled(label_rect, 3.0, egui::Color32::from_rgba_premultiplied(9, 15, 18, 210));
                    painter.rect_stroke(label_rect, 3.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60)));
                    painter.text(
                        label_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        &obj.label,
                        egui::FontId::monospace(9.5),
                        egui::Color32::from_rgb(222, 227, 231),
                    );

                    if scene_resp.clicked() && (screen_pt - scene_resp.interact_pointer_pos().unwrap_or_default()).length() < 24.0 {
                        clicked_object = Some(obj.id.clone());
                    }
                }
                if let Some(id) = clicked_object {
                    self.selected_scene_object = Some(id);
                }

                // Gizmos de transformation en vue isométrique
                if is_iso {
                    if let Some(sel_id) = self.selected_scene_object.clone() {
                        if let Some(obj) = self.placed_scene_objects.iter_mut().find(|o| o.id == sel_id) {
                            let origin = project_point(obj.position);
                            let gizmo_len = 78.0;

                            match self.active_gizmo {
                                GizmoMode::Translate => {
                                    let axis_offset = 1.8f32;
                                    let pt_x = project_point([obj.position[0] + axis_offset, obj.position[1], obj.position[2]]);
                                    let pt_y = project_point([obj.position[0], obj.position[1] + axis_offset, obj.position[2]]);
                                    let pt_z = project_point([obj.position[0], obj.position[1], obj.position[2] + axis_offset]);

                                    let dir_x = pt_x - origin;
                                    let len_sq_x = dir_x.length_sq().max(1e-4);
                                    let dir_y = pt_y - origin;
                                    let len_sq_y = dir_y.length_sq().max(1e-4);
                                    let dir_z = pt_z - origin;
                                    let len_sq_z = dir_z.length_sq().max(1e-4);

                                    let handle_size = egui::vec2(30.0, 30.0);
                                    let handle_x = ui.allocate_rect(egui::Rect::from_center_size(pt_x, handle_size), egui::Sense::drag());
                                    let handle_y = ui.allocate_rect(egui::Rect::from_center_size(pt_y, handle_size), egui::Sense::drag());
                                    let handle_z = ui.allocate_rect(egui::Rect::from_center_size(pt_z, handle_size), egui::Sense::drag());

                                    let col_x = if handle_x.hovered() || handle_x.dragged() { egui::Color32::from_rgb(255, 110, 110) } else { egui::Color32::from_rgb(235, 65, 65) };
                                    let col_y = if handle_y.hovered() || handle_y.dragged() { egui::Color32::from_rgb(110, 255, 110) } else { egui::Color32::from_rgb(65, 235, 65) };
                                    let col_z = if handle_z.hovered() || handle_z.dragged() { egui::Color32::from_rgb(110, 160, 255) } else { egui::Color32::from_rgb(65, 120, 235) };

                                    painter.line_segment([origin, pt_x], egui::Stroke::new(3.5_f32, col_x));
                                    painter.line_segment([origin, pt_y], egui::Stroke::new(3.5_f32, col_y));
                                    painter.line_segment([origin, pt_z], egui::Stroke::new(3.5_f32, col_z));

                                    let draw_handle = |pos: egui::Pos2, color: egui::Color32, active: bool| {
                                        let r = if active { 8.5 } else { 7.0 };
                                        painter.circle_filled(pos, r, color);
                                        painter.circle_stroke(pos, r, egui::Stroke::new(1.5, egui::Color32::from_rgb(14, 20, 23)));
                                    };
                                    draw_handle(pt_x, col_x, handle_x.hovered() || handle_x.dragged());
                                    draw_handle(pt_y, col_y, handle_y.hovered() || handle_y.dragged());
                                    draw_handle(pt_z, col_z, handle_z.hovered() || handle_z.dragged());

                                    if handle_x.hovered() || handle_y.hovered() || handle_z.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                                    }

                                    if handle_x.dragged() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                        let d = handle_x.drag_delta();
                                        let delta = (d.x * dir_x.x + d.y * dir_x.y) / len_sq_x * axis_offset;
                                        obj.position[0] += delta;
                                        if self.grid_snap {
                                            obj.position[0] = (obj.position[0] / self.grid_step).round() * self.grid_step;
                                        }
                                    }
                                    if handle_y.dragged() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                        let d = handle_y.drag_delta();
                                        let delta = (d.x * dir_y.x + d.y * dir_y.y) / len_sq_y * axis_offset;
                                        obj.position[1] += delta;
                                        if self.grid_snap {
                                            obj.position[1] = (obj.position[1] / self.grid_step).round() * self.grid_step;
                                        }
                                    }
                                    if handle_z.dragged() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                        let d = handle_z.drag_delta();
                                        let delta = (d.x * dir_z.x + d.y * dir_z.y) / len_sq_z * axis_offset;
                                        obj.position[2] += delta;
                                        if self.grid_snap {
                                            obj.position[2] = (obj.position[2] / self.grid_step).round() * self.grid_step;
                                        }
                                    }
                                }
                                GizmoMode::Rotate => {
                                    let rot_handle_pos = origin + egui::vec2(gizmo_len, 0.0);
                                    let rot_handle = ui.allocate_rect(egui::Rect::from_center_size(rot_handle_pos, egui::vec2(30.0, 30.0)), egui::Sense::drag());
                                    let is_active = rot_handle.hovered() || rot_handle.dragged();
                                    let ring_color = if is_active { egui::Color32::from_rgb(255, 235, 80) } else { egui::Color32::from_rgb(255, 215, 0) };

                                    painter.circle_stroke(origin, gizmo_len, egui::Stroke::new(3.0_f32, ring_color));

                                    let knob_radius = if is_active { 9.0 } else { 7.0 };
                                    painter.circle_filled(rot_handle_pos, knob_radius, ring_color);
                                    painter.circle_stroke(rot_handle_pos, knob_radius, egui::Stroke::new(1.5, egui::Color32::from_rgb(14, 20, 23)));

                                    if rot_handle.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                                    }
                                    if rot_handle.dragged() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                        obj.rotation[1] += rot_handle.drag_delta().x * 0.03;
                                    }
                                }
                                GizmoMode::Scale => {
                                    let scale_handle_pos = origin + egui::vec2(gizmo_len * 0.75, -gizmo_len * 0.75);
                                    let scale_handle = ui.allocate_rect(egui::Rect::from_center_size(scale_handle_pos, egui::vec2(30.0, 30.0)), egui::Sense::drag());
                                    let is_active = scale_handle.hovered() || scale_handle.dragged();
                                    let scale_color = if is_active { egui::Color32::from_rgb(230, 140, 255) } else { egui::Color32::from_rgb(200, 100, 255) };

                                    painter.line_segment([origin, scale_handle_pos], egui::Stroke::new(3.0_f32, scale_color));

                                    let box_size = if is_active { 16.0 } else { 12.0 };
                                    let handle_rect = egui::Rect::from_center_size(scale_handle_pos, egui::vec2(box_size, box_size));
                                    painter.rect_filled(handle_rect, 3.0, scale_color);
                                    painter.rect_stroke(handle_rect, 3.0, egui::Stroke::new(1.5, egui::Color32::from_rgb(14, 20, 23)));

                                    if scale_handle.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNorthWest);
                                    }
                                    if scale_handle.dragged() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                        let factor = 1.0 + (scale_handle.drag_delta().x - scale_handle.drag_delta().y) * 0.02;
                                        obj.scale[0] = (obj.scale[0] * factor).clamp(0.2, 5.0);
                                        obj.scale[1] = (obj.scale[1] * factor).clamp(0.2, 5.0);
                                        obj.scale[2] = (obj.scale[2] * factor).clamp(0.2, 5.0);
                                    }
                                }
                            }
                        }
                    }
                }

                // HUD supérieur gauche de télémétrie
                let hud_rect = egui::Rect::from_min_size(rect.min + egui::vec2(16.0, 16.0), egui::vec2(320.0, 48.0));
                ui.painter().rect_filled(hud_rect, 6.0, egui::Color32::from_rgba_premultiplied(9, 15, 18, 235));
                ui.painter().rect_stroke(hud_rect, 6.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60)));
                ui.allocate_ui_at_rect(hud_rect.shrink(8.0), |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            let mode_txt = if self.view_mode == ViewMode::Isometric { "vue isométrique" } else { "mode première personne" };
                            let slab_label = match self.terrain_slab_level {
                                1 => "dalle x1 (1/3)",
                                2 => "dalle x2 (2/3)",
                                _ => "cube (3/3)",
                            };
                            let current_biome = sample_biome(self.camera_coords[0], self.camera_coords[2]);
                            let biome_name = current_biome.display_name();
                            let cloud_tier_suffix = if !is_iso {
                                if let Some(tier) = classify_cloud_tier(self.camera_coords[1]) {
                                    format!(" · {}", tier.display_name())
                                } else {
                                    String::new()
                                }
                            } else {
                                String::new()
                            };
                            ui.strong(egui::RichText::new(format!("Scène 3D — {mode_txt} [{slab_label}] · {biome_name}{cloud_tier_suffix}")).small().color(egui::Color32::from_rgb(222, 227, 231)));
                            ui.small(
                                egui::RichText::new(format!(
                                    "Caméra: X {:.1} · Y {:.1} · Z {:.1} | Yaw: {:.1}°",
                                    self.camera_coords[0], self.camera_coords[1], self.camera_coords[2], self.camera_yaw.to_degrees()
                                ))
                                .monospace()
                                .color(egui::Color32::from_rgb(187, 203, 184)),
                            );
                        });
                    });
                });

                // Barre d'outils et sélecteur de mode en bas à gauche
                let gizmo_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.min.x + 16.0, rect.max.y - 56.0),
                    egui::vec2(360.0, 40.0),
                );
                ui.painter().rect_filled(gizmo_rect, 6.0, egui::Color32::from_rgba_premultiplied(9, 15, 18, 235));
                ui.painter().rect_stroke(gizmo_rect, 6.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60)));
                ui.allocate_ui_at_rect(gizmo_rect.shrink(6.0), |ui| {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(self.view_mode == ViewMode::Isometric, "Isométrique").clicked() {
                            self.view_mode = ViewMode::Isometric;
                            self.camera_yaw = std::f32::consts::FRAC_PI_4;
                            self.camera_pitch = 0.6154;
                            self.target_camera_yaw = std::f32::consts::FRAC_PI_4;
                            self.target_camera_pitch = 0.6154;
                            self.camera_velocity = [0.0; 3];
                        }
                        if ui.selectable_label(self.view_mode == ViewMode::FirstPerson, "1ère personne").clicked() {
                            self.view_mode = ViewMode::FirstPerson;
                            let ground_height = self.sample_environment_height(self.camera_coords[0], self.camera_coords[2], self.camera_coords[1]);
                            self.camera_coords[1] = ground_height + 1.75;
                            self.camera_pitch = 0.0;
                            self.target_camera_pitch = 0.0;
                            self.target_camera_yaw = self.camera_yaw;
                            self.camera_velocity = [0.0; 3];
                        }
                        ui.separator();
                        if self.view_mode == ViewMode::Isometric {
                            if ui.selectable_label(self.active_gizmo == GizmoMode::Translate, "Pos").on_hover_text("Gizmo de déplacement").clicked() {
                                self.active_gizmo = GizmoMode::Translate;
                            }
                            if ui.selectable_label(self.active_gizmo == GizmoMode::Rotate, "Rot").on_hover_text("Gizmo de rotation").clicked() {
                                self.active_gizmo = GizmoMode::Rotate;
                            }
                            if ui.selectable_label(self.active_gizmo == GizmoMode::Scale, "Éch").on_hover_text("Gizmo d'échelle").clicked() {
                                self.active_gizmo = GizmoMode::Scale;
                            }
                            if ui.selectable_label(self.grid_snap, "🧲").on_hover_text("Activer/Désactiver le magnétisme grille").clicked() {
                                self.grid_snap = !self.grid_snap;
                            }
                        }
                        if ui.small_button("Grille").clicked() {
                            self.show_cad_grid = !self.show_cad_grid;
                        }
                    });
                });

                // Jauge verticale de charge solaire du jetpack en bas à droite
                let solar_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.max.x - 176.0, rect.max.y - 122.0),
                    egui::vec2(26.0, 110.0),
                );
                painter.rect_filled(solar_rect, 6.0, egui::Color32::from_rgba_premultiplied(9, 15, 18, 235));
                painter.rect_stroke(solar_rect, 6.0, egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 60)));

                let sunlight = sample_cloud_overhead_transmittance(self.camera_coords[0], self.camera_coords[1], self.camera_coords[2]);
                let icon_str = if sunlight < 0.05 {
                    "🌑"
                } else if sunlight < 0.60 {
                    "⛅"
                } else {
                    "☀"
                };
                let icon_color = if is_jetpack_firing {
                    egui::Color32::from_rgb(255, 245, 140)
                } else if self.solar_charge < 0.20 {
                    egui::Color32::from_rgb(255, 90, 60)
                } else if sunlight < 0.20 {
                    egui::Color32::from_rgb(180, 185, 190)
                } else {
                    egui::Color32::from_rgb(255, 195, 35)
                };
                painter.text(
                    egui::pos2(solar_rect.center().x, solar_rect.min.y + 13.0),
                    egui::Align2::CENTER_CENTER,
                    icon_str,
                    egui::FontId::proportional(11.0),
                    icon_color,
                );

                let track_rect = egui::Rect::from_min_max(
                    egui::pos2(solar_rect.min.x + 8.0, solar_rect.min.y + 25.0),
                    egui::pos2(solar_rect.max.x - 8.0, solar_rect.max.y - 8.0),
                );
                painter.rect_filled(track_rect, 3.0, egui::Color32::from_rgb(20, 26, 30));
                painter.rect_stroke(track_rect, 3.0, egui::Stroke::new(1.0, egui::Color32::from_rgb(42, 54, 46)));

                let fill_height = (track_rect.height() * self.solar_charge.clamp(0.0, 1.0)).round();
                if fill_height > 1.0 {
                    let fill_rect = egui::Rect::from_min_max(
                        egui::pos2(track_rect.min.x + 1.0, track_rect.max.y - fill_height),
                        egui::pos2(track_rect.max.x - 1.0, track_rect.max.y),
                    );
                    let bar_color = if is_jetpack_firing {
                        egui::Color32::from_rgb(255, 235, 100)
                    } else if self.solar_charge < 0.20 {
                        egui::Color32::from_rgb(255, 85, 55)
                    } else {
                        egui::Color32::from_rgb(255, 185, 35)
                    };
                    painter.rect_filled(fill_rect, 2.0, bar_color);
                }

                let solar_resp = ui.allocate_rect(solar_rect, egui::Sense::hover());
                solar_resp.on_hover_text(format!(
                    "Énergie cinétique solaire : {:.0}%\nLumière solaire incidente : {:.0}%{}\nLa propulsion jetpack requiert de la charge solaire (Espace en l'air)",
                    self.solar_charge * 100.0,
                    sunlight * 100.0,
                    if sunlight < 0.05 {
                        " (obscurité souterraine)"
                    } else if sunlight < 0.40 {
                        " (atténuation par nuages denses)"
                    } else if sunlight < 0.85 {
                        " (voile nuageux partiel)"
                    } else {
                        " (ensoleillement direct optimal)"
                    }
                ));

                // Bulles d'actions et bouton IA en bas à droite
                let buttons_origin = egui::pos2(rect.max.x - 140.0, rect.max.y - 56.0);
                let btns_rect = egui::Rect::from_min_size(buttons_origin, egui::vec2(124.0, 44.0));
                ui.allocate_ui_at_rect(btns_rect, |ui| {
                    ui.horizontal(|ui| {
                        if ui.add_sized([36.0, 36.0], egui::Button::new("⌖")).on_hover_text("Recentrer la caméra 3D").clicked() {
                            self.relocate_to_activity_hotspot();
                        }
                        if ui.add_sized([36.0, 36.0], egui::Button::new("🔄")).on_hover_text("Forcer la synchronisation QUIC").clicked() {
                            self.last_refresh = std::time::Instant::now() - std::time::Duration::from_secs(10);
                        }
                        let ai_btn = egui::Button::new(egui::RichText::new("🤖").size(16.0))
                            .fill(egui::Color32::from_rgb(63, 229, 108));
                        if ui.add_sized([40.0, 40.0], ai_btn).on_hover_text("Assistant multivers").clicked() {
                            self.show_ai_modal = !self.show_ai_modal;
                        }
                    });
                });
            });

        // 5. Fenêtre de l'assistant IA
        if self.show_ai_modal {
            let mut is_ai_open = true;
            let mut trigger_pipeline = false;
            let mut trigger_download = false;

            egui::Window::new("Assistant multivers")
                .id(egui::Id::new("ai_assistant_floating_modal"))
                .open(&mut is_ai_open)
                .default_size([440.0, 540.0])
                .resizable(true)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.small(
                            egui::RichText::new("LLM + Génération 3D · QUIC")
                                .monospace()
                                .color(egui::Color32::from_rgb(187, 203, 184)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.checkbox(&mut self.show_chat_logs, "Logs système");
                        });
                    });
                    ui.separator();

                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Clé API DeepSeek :").small());
                        let mut key_input = self.deepseek_api_key.clone();
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut key_input)
                                .password(true)
                                .desired_width(180.0)
                                .hint_text("sk-..."),
                        );
                        if resp.changed() {
                            let clean = key_input.trim().to_string();
                            self.deepseek_api_key = clean.clone();
                            let _ = save_secret_to_vault(VAULT_DEEPSEEK_KEY, &clean);
                        }
                        if !self.deepseek_api_key.trim().is_empty() {
                            ui.label(egui::RichText::new("✓").color(egui::Color32::from_rgb(63, 229, 108)));
                        } else {
                            ui.small(egui::RichText::new("(Requis pour la 3D)").color(egui::Color32::from_rgb(255, 179, 0)));
                        }
                    });
                    ui.separator();

                    let engine_state = self
                        .llm_engine
                        .status_message
                        .lock()
                        .map(|s| s.clone())
                        .unwrap_or_else(|_| "Statut indisponible".to_string());
                    let loading_state = self
                        .llm_engine
                        .loading_state
                        .lock()
                        .map(|guard| *guard)
                        .unwrap_or(ModelLoadingState::Unloaded);

                    let state_str = format!("{loading_state:?}");
                    let is_ready = state_str.contains("Loaded") || state_str.contains("Ready");
                    if !is_ready {
                        render_llm_progress_bar(ui, loading_state, &engine_state, &mut trigger_download);
                        ui.separator();
                    }

                    egui::ScrollArea::vertical()
                        .id_salt("ai_chat_modal_scroll")
                        .max_height(320.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for entry in &self.chat_entries {
                                if entry.role == ChatRole::Log && !self.show_chat_logs {
                                    continue;
                                }
                                match entry.role {
                                    ChatRole::User => {
                                        ui.group(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.strong(egui::RichText::new("Vous").color(egui::Color32::from_rgb(73, 215, 244)));
                                                ui.small(egui::RichText::new(&entry.timestamp).monospace().color(egui::Color32::from_rgb(187, 203, 184)));
                                            });
                                            ui.label(&entry.message);
                                        });
                                    }
                                    ChatRole::Assistant => {
                                        ui.group(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.strong(egui::RichText::new("Multivers IA").color(egui::Color32::from_rgb(63, 229, 108)));
                                                ui.small(egui::RichText::new(&entry.timestamp).monospace().color(egui::Color32::from_rgb(187, 203, 184)));
                                            });
                                            ui.label(&entry.message);
                                            if let Some(ref json) = entry.json_payload {
                                                ui.collapsing("Détail JSON", |ui| {
                                                    ui.monospace(json);
                                                });
                                            }
                                        });
                                    }
                                    ChatRole::Log => {
                                        ui.group(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.small(egui::RichText::new("Log").strong().color(egui::Color32::from_rgb(255, 179, 0)));
                                                ui.small(egui::RichText::new(&entry.timestamp).monospace().color(egui::Color32::from_rgb(187, 203, 184)));
                                            });
                                            ui.small(egui::RichText::new(&entry.message).color(egui::Color32::from_rgb(200, 205, 210)));
                                        });
                                    }
                                }
                                ui.add_space(2.0);
                            }

                            if !self.live_json_stream.is_empty() {
                                ui.add_space(4.0);
                                ui.group(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.strong(egui::RichText::new("Stream JSON temps réel").color(egui::Color32::from_rgb(255, 215, 0)));
                                        ui.spinner();
                                        if ui.small_button("Arrêter").clicked() {
                                            self.stop_ai_action();
                                        }
                                        if ui.small_button("Effacer").clicked() {
                                            self.live_json_stream.clear();
                                        }
                                    });
                                    ui.separator();
                                    egui::ScrollArea::horizontal()
                                        .id_salt("live_json_stream_horizontal")
                                        .max_height(140.0)
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(&self.live_json_stream)
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(egui::Color32::from_rgb(115, 230, 140)),
                                                )
                                                .wrap(),
                                            );
                                        });
                                });
                            }
                        });

                    ui.separator();
            ui.horizontal(|ui| {
                        let is_generating = self.llm_engine.is_generating.load(std::sync::atomic::Ordering::Relaxed);
                        let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let edit = ui.text_edit_singleline(&mut self.prompt_input);
                        if is_generating {
                            if ui.button(egui::RichText::new("Arrêter").color(egui::Color32::from_rgb(255, 100, 100))).clicked() {
                                self.stop_ai_action();
                            }
                        } else if (ui.button("Envoyer").clicked() || (edit.lost_focus() && enter_pressed))
                            && !self.prompt_input.trim().is_empty()
                        {
                            trigger_pipeline = true;
                        }
                    });
                });

            self.show_ai_modal = is_ai_open;
            if trigger_download {
                self.llm_engine.trigger_download_and_load();
            }
            if trigger_pipeline {
                self.trigger_llm_pipeline();
            }
        }

        // Fenêtre d'acceptation manuelle des packs de ressources reçus
        if !self.pending_bundles.is_empty() {
            let mut accepted_indices = Vec::new();
            let mut rejected_indices = Vec::new();
            egui::Window::new("Packs de ressources en attente d'acceptation")
                .id(egui::Id::new("pending_resource_bundles_window"))
                .resizable(true)
                .default_width(500.0)
                .show(ctx, |ui| {
                    ui.label("Les ressources reçues ne sont enregistrées localement qu'après validation explicite :");
                    ui.separator();

                    for (idx, bundle) in self.pending_bundles.iter().enumerate() {
                        ui.group(|ui| {
                            ui.heading(&bundle.label);
                            ui.label(format!("Expéditeur : {}", bundle.sender_id));
                            ui.label(format!("Modèles inclus : {}", bundle.models.len()));
                            let mut instance_models: Vec<&str> = Vec::new();
                            for inst in &bundle.instances {
                                if !instance_models.contains(&inst.model.model_name.as_str()) {
                                    instance_models.push(inst.model.model_name.as_str());
                                }
                            }
                            let preview_models = if instance_models.is_empty() {
                                "aucun".to_string()
                            } else if instance_models.len() <= 3 {
                                instance_models.join(", ")
                            } else {
                                format!("{}, ...", instance_models[..3].join(", "))
                            };
                            ui.label(format!("Instances incluses : {} ({})", bundle.instances.len(), preview_models));
                            if !bundle.assets.is_empty() {
                                ui.label(format!("Fichiers 3D joints : {}", bundle.assets.len()));
                            }
                            ui.small(format!("Date : {}", bundle.created_at.format("%Y-%m-%d %H:%M:%S")));

                            ui.horizontal(|ui| {
                                if ui.button("Accepter et sauvegarder").clicked() {
                                    accepted_indices.push(idx);
                                }
                                if ui.button("Rejeter").clicked() {
                                    rejected_indices.push(idx);
                                }
                            });
                        });
                    }
                });

            for &idx in &accepted_indices {
                if let Some(bundle) = self.pending_bundles.get(idx) {
                    // Sauvegarde locale sur disque en JSON
                    self.save_bundle_locally(bundle);

                    // Validation et écriture sécurisée sur disque des fichiers 3D joints (.obj, .mtl)
                    for asset in &bundle.assets {
                        let safe_path = match crate::data_editor::validate_3d_asset(&asset.relative_path, &asset.content) {
                            Ok(p) => p,
                            Err(err) => {
                                tracing::warn!(%err, path = %asset.relative_path, "Fichier 3D reçu rejeté pour des raisons de sécurité");
                                continue;
                            }
                        };

                        if let Some(parent) = safe_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                        }
                        if let Err(err) = std::fs::write(&safe_path, &asset.content) {
                            tracing::warn!(%err, path = %safe_path.display(), "Impossible d'écrire le fichier 3D reçu");
                        }
                    }

                    // Intégration en mémoire dans l'application
                    for model in &bundle.models {
                        self.models.insert(model.model_name.clone(), model.clone());
                        self.open_data_tables.insert(model.model_name.clone());
                    }
                    self.save_models_registry();
                    self.save_instances_registry();
                    for inst in &bundle.instances {
                        self.model_instances
                            .entry(inst.model.model_name.clone())
                            .or_default()
                            .push(inst.clone());

                        let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(None, &inst.data);
                        if !obj_p.is_empty() {
                            let label = inst.data.get("label").and_then(|v| v.as_str()).unwrap_or("Objet 3D").to_string();
                            let offset_x = (self.placed_scene_objects.len() as f32) * 2.0;
                            let mut placed_obj = ScenePlacedObject {
                                id: inst.instance_id.to_string(),
                                label,
                                position: [offset_x, 0.0, 0.0],
                                rotation: [0.0, 0.0, 0.0],
                                scale: [1.0, 1.0, 1.0],
                                obj_path: Some(obj_p),
                                mtl_path: Some(mtl_p),
                                collider: None,
                            };
                            placed_obj.ensure_collider();
                            self.placed_scene_objects.push(placed_obj);
                        }
                    }
                    let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
                    self.responses_history.insert(0, (timestamp, format!("Pack « {} » accepté : modèles et fichiers 3D synchronisés localement", bundle.label)));
                    self.llm_status = format!("Pack « {} » intégré", bundle.label);
                    if !self.has_user_moved && !bundle.instances.is_empty() {
                        self.relocate_to_activity_hotspot();
                    }
                }
            }

            let mut to_remove: Vec<usize> = accepted_indices.into_iter().chain(rejected_indices).collect();
            to_remove.sort_unstable();
            to_remove.dedup();
            for idx in to_remove.into_iter().rev() {
                if idx < self.pending_bundles.len() {
                    self.pending_bundles.remove(idx);
                }
            }
        }

        // Fiches de multivers natives
        let mut to_close = Vec::new();
        for peer_id in &self.open_profiles {
            if let Some(peer) = self.cached_peers.iter().find(|p| p.id == *peer_id) {
                let mut is_open = true;
                egui::Window::new(format!("Fiche multivers : {}", peer.id))
                    .id(egui::Id::new(peer.id))
                    .open(&mut is_open)
                    .resizable(true)
                    .default_size([460.0, 320.0])
                    .show(ctx, |ui| {
                        render_peer_multiverse_sheet(ui, peer);
                    });

                if !is_open {
                    to_close.push(*peer_id);
                }
            }
        }
        for id in to_close {
            self.open_profiles.remove(&id);
        }

        // Fenêtres flottantes générées dynamiquement par le LLM
        let mut closed_gen_idx = Vec::new();
        for (idx, (win_id, node)) in self.generated_windows.iter().enumerate() {
            let mut is_open = true;
            egui::Window::new(win_id)
                .id(egui::Id::new(win_id))
                .open(&mut is_open)
                .resizable(true)
                .show(ctx, |ui| {
                    render_xml_ui(ui, node);
                });
            if !is_open {
                closed_gen_idx.push(idx);
            }
        }
        for idx in closed_gen_idx.into_iter().rev() {
            self.generated_windows.remove(idx);
        }

        // Fenêtres de formulaires dynamiques générés par le LLM
        let mut closed_form_idx = Vec::new();
        let mut submitted_instance: Option<ModelInstance> = None;
        let mut api_key_to_save: Option<String> = None;
        let local_id = self.local_id;

        for (idx, form) in self.active_forms.iter_mut().enumerate() {
            let mut is_open = true;
            let window_title = if form.title.is_empty() {
                format!("Formulaire #{}", idx + 1)
            } else {
                form.title.clone()
            };

            let mut form_submitted = false;
            egui::Window::new(&window_title)
                .id(egui::Id::new(format!("form_window_{idx}")))
                .open(&mut is_open)
                .resizable(true)
                .default_width(380.0)
                .show(ctx, |ui| {
                    ui.heading(&form.title);
                    ui.separator();

                    for field in &mut form.fields {
                        ui.horizontal(|ui| {
                            let label_text = if field.required {
                                format!("{} * :", field.label)
                            } else {
                                format!("{} :", field.label)
                            };
                            ui.label(label_text);

                            match field.field_type.as_str() {
                                "select" => {
                                    egui::ComboBox::new(format!("combo_{}_{}", idx, field.id), "")
                                        .selected_text(&field.value)
                                        .show_ui(ui, |ui| {
                                            for opt in &field.options {
                                                ui.selectable_value(&mut field.value, opt.clone(), opt);
                                            }
                                        });
                                }
                                "3d_object" | "shared_mat" => {
                                    ui.text_edit_singleline(&mut field.value);
                                    if ui.button("Parcourir...").clicked() {
                                        if let Some(p) = rfd::FileDialog::new()
                                            .add_filter("Objet 3D (*.obj)", &["obj"])
                                            .pick_file()
                                        {
                                            field.value = p.to_string_lossy().to_string();
                                        }
                                    }
                                }
                                _ => {
                                    if field.id == "deepseek_api_key" {
                                        ui.add(egui::TextEdit::singleline(&mut field.value).password(true));
                                    } else {
                                        ui.text_edit_singleline(&mut field.value);
                                    }
                                }
                            }
                        });
                    }

                    ui.separator();
                    if ui.button("Valider le formulaire").clicked() {
                        let mut answers = serde_json::Map::new();
                        for field in &form.fields {
                            if field.field_type == "3d_object" || field.field_type == "shared_mat" {
                                let obj_path = field.value.clone();
                                let mtl_path = std::path::Path::new(&obj_path)
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .map(|s| format!("{s}.mtl"))
                                    .unwrap_or_else(|| "output_mesh.mtl".to_string());
                                answers.insert(
                                    field.id.clone(),
                                    serde_json::json!({
                                        "mat_id": Uuid::new_v4().to_string(),
                                        "obj_path": obj_path,
                                        "mtl_path": mtl_path,
                                    }),
                                );
                            } else {
                                answers.insert(
                                    field.id.clone(),
                                    serde_json::Value::String(field.value.clone()),
                                );
                            }
                        }
                        if form.model_name == "api_config" {
                            if let Some(key_val) = answers.get("deepseek_api_key").and_then(|v| v.as_str()) {
                                let clean_key = key_val.trim().to_string();
                                if !clean_key.is_empty() {
                                    api_key_to_save = Some(clean_key);
                                }
                            }
                        } else {
                        let model_def = DynamicModelDef {
                            creator_id: local_id,
                            created_at: chrono::Utc::now(),
                            model_name: form.model_name.clone(),
                            title: form.title.clone(),
                            fields: form
                                .fields
                                .iter()
                                .map(|f| FormFieldDef {
                                    id: f.id.clone(),
                                    label: f.label.clone(),
                                    field_type: f.field_type.clone(),
                                    options: f.options.clone(),
                                    required: f.required,
                                })
                                .collect(),
                        };
                        submitted_instance = Some(ModelInstance {
                            instance_id: Uuid::new_v4(),
                            model: model_def,
                            creator_id: local_id,
                            created_at: chrono::Utc::now(),
                            data: answers,
                        });
                        }
                        form_submitted = true;
                    }
                });

            if !is_open || form_submitted {
                closed_form_idx.push(idx);
            }
        }

        for idx in closed_form_idx.into_iter().rev() {
            self.active_forms.remove(idx);
        }

        if let Some(clean_key) = api_key_to_save {
            self.deepseek_api_key = clean_key.clone();
            if let Err(err) = save_secret_to_vault(VAULT_DEEPSEEK_KEY, &clean_key) {
                tracing::warn!(%err, "Impossible d'enregistrer la clé DeepSeek dans le coffre-fort système");
            }
            self.add_assistant_message("Clé API DeepSeek enregistrée avec succès dans le coffre-fort système".to_string(), None);
            self.llm_status = "Clé API DeepSeek enregistrée dans le coffre-fort".to_string();
            if !self.svg_prompt.is_empty() && !self.svg_is_running {
                self.launch_svg_generation(self.svg_prompt.clone(), self.svg_output_path.clone(), clean_key);
            }
        }

        if let Some(instance) = submitted_instance {
            let m_name = instance.model.model_name.clone();
            self.models.insert(m_name.clone(), instance.model.clone());
            let instances = self.model_instances
                .entry(m_name.clone())
                .or_default();
            instances.push(instance.clone());
            let total_count = instances.len();
            self.open_data_tables.insert(m_name.clone());
            self.save_models_registry();
            self.save_instances_registry();

            // Ouverture et positionnement automatique de l'éditeur de données
            let target_page = if total_count == 0 { 0 } else { (total_count - 1) / self.data_editor_state.page_size.max(1) };
            self.data_editor_state.is_open = true;
            self.data_editor_state.set_page(&m_name, target_page);
            self.data_editor_state.selected_models.insert(m_name);
            self.data_editor_state.save();
            self.selected_instances.insert(instance.instance_id);

            self.broadcast_model_instance(instance.clone());

            let prompt = format!(
                "Donnée enregistrée pour le modèle {}. Valeurs : {}",
                instance.model.model_name,
                serde_json::to_string(&instance.data).unwrap_or_default()
            );
            self.execute_prompt(prompt);
        }

        // Fenêtre de l'éditeur avancé de données et collections
        let mut editor_actions = DataEditorAction::default();
        render_data_editor_window(
            ctx,
            &mut self.data_editor_state,
            &self.models,
            &self.model_instances,
            &mut self.selected_instances,
            &self.cached_peers,
            &mut self.datatable_target_peers,
            &mut editor_actions,
        );
        for (inst, target_id) in editor_actions.send_instances {
            self.send_instance_to_peer(inst, target_id);
        }
        for inst in editor_actions.broadcast_instances {
            self.broadcast_model_instance(inst);
        }
        for (model_name, inst_id) in editor_actions.delete_instances {
            self.delete_model_instance(&model_name, inst_id);
        }
        for model_name in editor_actions.delete_models {
            self.delete_model(&model_name);
        }
        if let Some(ref mesh) = self.data_editor_state.active_3d_mesh {
            // Possibilité de glisser le maillage actuellement visualisé dans la visionneuse vers la scène
            ctx.input(|i| {
                if i.pointer.is_decidedly_dragging() && self.dragged_asset.is_none() {
                    if let Some(pos) = i.pointer.press_origin() {
                        if pos.y > 400.0 && pos.x < 360.0 {
                            self.dragged_asset = Some(Dragged3DAsset {
                                label: "Objet visionneuse".to_string(),
                                obj_path: mesh.obj_path.clone(),
                                mtl_path: mesh.mtl_path.clone(),
                                source_id: None,
                            });
                        }
                    }
                }
            });
        }

        // Fenêtres DataTable associées aux modèles enregistrés
        let mut closed_tables = Vec::new();
        let mut send_requests: Vec<(ModelInstance, Uuid)> = Vec::new();
        let mut datatable_delete_requests: Vec<(String, Uuid)> = Vec::new();
        let mut datatable_models_to_delete: Vec<String> = Vec::new();

        let open_tables: Vec<String> = self.open_data_tables.iter().cloned().collect();
        for model_name in &open_tables {
            let mut is_open = true;
            let model_opt = self.models.get(model_name).cloned();
            let instances_opt = self.model_instances.get(model_name).cloned();

            if let (Some(model), Some(instances)) = (model_opt, instances_opt) {
                egui::Window::new(format!("Tableau de données : {} ({})", model.title, model.model_name))
                    .id(egui::Id::new(format!("datatable_{}", model.model_name)))
                    .open(&mut is_open)
                    .resizable(true)
                    .default_width(800.0)
                    .default_height(480.0)
                    .min_height(140.0)
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            if ui.button("Tout sélectionner").clicked() {
                                for inst in &instances {
                                    self.selected_instances.insert(inst.instance_id);
                                }
                            }
                            if ui.button("Tout désélectionner").clicked() {
                                for inst in &instances {
                                    self.selected_instances.remove(&inst.instance_id);
                                }
                            }

                            let model_selected_count = instances
                                .iter()
                                .filter(|inst| self.selected_instances.contains(&inst.instance_id))
                                .count();

                            ui.separator();
                            ui.label(format!("Sélectionnés : {model_selected_count}"));

                            if model_selected_count > 0 {
                                ui.separator();
                                let target_entry = self
                                    .datatable_target_peers
                                    .entry(model.model_name.clone())
                                    .or_insert(None);

                                if let Some(id) = *target_entry {
                                    if !self.cached_peers.iter().any(|p| p.id == id) {
                                        *target_entry = None;
                                    }
                                }

                                let selected_text = target_entry
                                    .and_then(|id| self.cached_peers.iter().find(|p| p.id == id))
                                    .map(|p| format!("{} ({})", p.endpoint, &p.id.to_string()[..6]))
                                    .unwrap_or_else(|| {
                                        if self.cached_peers.is_empty() {
                                            "Aucun pair connecté".to_string()
                                        } else {
                                            "Sélectionner pair destinataire".to_string()
                                        }
                                    });

                                egui::ComboBox::new(format!("dt_combo_{}", model.model_name), "")
                                    .selected_text(selected_text)
                                    .show_ui(ui, |ui| {
                                        if self.cached_peers.is_empty() {
                                            ui.label("Aucun pair disponible");
                                        } else {
                                            for peer in &self.cached_peers {
                                                let label = format!("{} ({})", peer.endpoint, &peer.id.to_string()[..6]);
                                                ui.selectable_value(target_entry, Some(peer.id), label);
                                            }
                                        }
                                    });

                                if let Some(target_id) = *target_entry {
                                    if ui.button("Envoyer la sélection au pair").clicked() {
                                        let selected_list: Vec<ModelInstance> = instances
                                            .iter()
                                            .filter(|inst| self.selected_instances.contains(&inst.instance_id))
                                            .cloned()
                                            .collect();
                                        let bundle = self.build_bundle_for_instances(selected_list, format!("Données {}", model.model_name));
                                        self.send_bundle_to_peer(bundle, target_id);
                                    }
                                }
                                if ui.button("Diffuser la sélection").clicked() {
                                    let selected_list: Vec<ModelInstance> = instances
                                        .iter()
                                        .filter(|inst| self.selected_instances.contains(&inst.instance_id))
                                        .cloned()
                                        .collect();
                                    let bundle = self.build_bundle_for_instances(selected_list, format!("Données {}", model.model_name));
                                    self.broadcast_bundle(bundle);
                                }
                                if ui.button("🗑 Supprimer la sélection").clicked() {
                                    let selected_list: Vec<Uuid> = instances
                                        .iter()
                                        .filter(|inst| self.selected_instances.contains(&inst.instance_id))
                                        .map(|inst| inst.instance_id)
                                        .collect();
                                    for id in selected_list {
                                        datatable_delete_requests.push((model.model_name.clone(), id));
                                    }
                                }
                            }
                        });
                        ui.separator();

                        ui.horizontal(|ui| {
                            ui.label(format!("Modèle : {}", model.model_name));
                            ui.separator();
                            ui.label(format!("Créateur : {}", model.creator_id));
                            ui.separator();
                            ui.label(format!("Date : {}", model.created_at.format("%Y-%m-%d %H:%M:%S")));
                            ui.separator();
                            if ui.small_button("🗑 Supprimer ce modèle").on_hover_text("Supprimer définitivement ce modèle et ses données").clicked() {
                                datatable_models_to_delete.push(model.model_name.clone());
                            }
                        });
                        ui.small(format!("Identifiant unique du type : {}", model.unique_key()));
                        ui.separator();

                        egui::ScrollArea::both()
                            .id_salt(format!("scroll_datatable_{}", model.model_name))
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                            egui::Grid::new(format!("grid_{}", model.model_name))
                                .striped(true)
                                .spacing([12.0, 6.0])
                                .show(ui, |ui| {
                                    // Entêtes
                                    ui.strong("Sélection");
                                    ui.strong("ID instance");
                                    ui.strong("Créateur");
                                    for field in &model.fields {
                                        ui.strong(&field.label);
                                    }
                                    ui.strong("Action");
                                    ui.strong("Partager au pair");
                                    ui.end_row();

                                    // Données
                                    for inst in &instances {
                                        let mut is_selected = self.selected_instances.contains(&inst.instance_id);
                                        if ui.checkbox(&mut is_selected, "").changed() {
                                            if is_selected {
                                                self.selected_instances.insert(inst.instance_id);
                                            } else {
                                                self.selected_instances.remove(&inst.instance_id);
                                            }
                                        }

                                        ui.monospace(inst.instance_id.to_string()[..8].to_string());
                                        ui.monospace(inst.creator_id.to_string()[..8].to_string());
                                        for field in &model.fields {
                                            let raw_val = inst.data.get(&field.id);
                                            if field.field_type == "3d_object" || field.id == "3d_object" || field.field_type == "shared_mat" || field.id == "shared_mat" {
                                                let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(raw_val, &inst.data);
                                                ui.horizontal(|ui| {
                                                    if !obj_p.is_empty() {
                                                        if let Some(mesh) = crate::data_editor::get_cached_mesh(&obj_p, &mtl_p) {
                                                            let time_yaw = ui.input(|i| i.time as f32 * 0.7);
                                                            let resp = crate::data_editor::render_mesh_3d_preview(
                                                                ui,
                                                                &mesh,
                                                                egui::vec2(52.0, 42.0),
                                                                time_yaw,
                                                                0.22,
                                                                1.0,
                                                                self.data_editor_state.render_mode,
                                                            );
                                                            if resp.on_hover_text("Cliquer pour charger dans la visionneuse 3D").clicked() {
                                                                self.data_editor_state.is_open = true;
                                                                self.data_editor_state.load_mesh(&obj_p, &mtl_p);
                                                            }
                                                        }
                                                    }
                                                    if !obj_p.is_empty() {
                                                        if ui.small_button("👁 3D").clicked() {
                                                            self.data_editor_state.is_open = true;
                                                            self.data_editor_state.load_mesh(&obj_p, &mtl_p);
                                                        }
                                                        let fname = std::path::Path::new(&obj_p).file_name().and_then(|s| s.to_str()).unwrap_or(&obj_p);
                                                        ui.label(fname);
                                                    } else {
                                                        ui.label("-");
                                                    }
                                                });
                                            } else {
                                                let val_str = raw_val.and_then(|v| v.as_str()).unwrap_or("-");
                                                ui.label(val_str);
                                            }
                                        }
                                        if ui.small_button("🗑").on_hover_text("Supprimer cet élément et ses fichiers").clicked() {
                                            datatable_delete_requests.push((model.model_name.clone(), inst.instance_id));
                                        }

                                        ui.horizontal(|ui| {
                                            let current_target = self.selected_peer_targets.entry(inst.instance_id).or_insert(None);
                                            if let Some(id) = *current_target {
                                                if !self.cached_peers.iter().any(|p| p.id == id) {
                                                    *current_target = None;
                                                }
                                            }
                                            let selected_text = current_target
                                                .and_then(|id| self.cached_peers.iter().find(|p| p.id == id))
                                                .map(|p| format!("{}...", &p.endpoint[..p.endpoint.len().min(20)]))
                                                .unwrap_or_else(|| {
                                                    if self.cached_peers.is_empty() {
                                                        "Aucun pair".to_string()
                                                    } else {
                                                        "Sélectionner pair".to_string()
                                                    }
                                                });

                                            egui::ComboBox::new(format!("combo_peer_{}", inst.instance_id), "")
                                                .selected_text(selected_text)
                                                .show_ui(ui, |ui| {
                                                    if self.cached_peers.is_empty() {
                                                        ui.label("Aucun pair disponible");
                                                    } else {
                                                        for peer in &self.cached_peers {
                                                            let label = format!("{} ({})", peer.endpoint, &peer.id.to_string()[..6]);
                                                            ui.selectable_value(current_target, Some(peer.id), label);
                                                        }
                                                    }
                                                });

                                            if let Some(target_id) = *current_target {
                                                if ui.button("Envoyer").clicked() {
                                                    send_requests.push((inst.clone(), target_id));
                                                }
                                            }
                                        });
                                        ui.end_row();
                                    }
                                });
                        });
                    });
            }

            if !is_open {
                closed_tables.push(model_name.clone());
            }
        }

        for table_name in closed_tables {
            self.open_data_tables.remove(&table_name);
        }

        for (model_name, inst_id) in datatable_delete_requests {
            self.delete_model_instance(&model_name, inst_id);
        }

        for model_name in datatable_models_to_delete {
            self.delete_model(&model_name);
        }

        for (inst, target_id) in send_requests {
            self.send_instance_to_peer(inst, target_id);
        }

        ctx.request_repaint_after(std::time::Duration::from_millis(500));
    }
}

pub fn rasterize_svg_to_png(
    svg_path: &std::path::Path,
    png_path: &std::path::Path,
    target_dimension: u32,
) -> Result<(), String> {
    let svg_data = std::fs::read(svg_path)
        .map_err(|e| format!("Impossible de lire le fichier SVG : {e}"))?;

    let opt = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(&svg_data, &opt, &resvg::usvg::Resolvers::default())
        .map_err(|e| format!("Erreur de syntaxe SVG : {e}"))?;

    let size = tree.size();
    let width = size.width();
    let height = size.height();

    if width <= 0.0 || height <= 0.0 {
        return Err("Dimensions SVG invalides".to_string());
    }

    let scale = (target_dimension as f32 / width).min(target_dimension as f32 / height);
    let out_w = (width * scale).round().max(1.0) as u32;
    let out_h = (height * scale).round().max(1.0) as u32;

    let mut pixmap = resvg::tiny_skia::Pixmap::new(out_w, out_h)
        .ok_or_else(|| "Allocation mémoire du pixmap impossible".to_string())?;

    let transform = resvg::tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    pixmap
        .save_png(png_path)
        .map_err(|e| format!("Impossible d'écrire le fichier PNG : {e}"))?;
    Ok(())
}

fn delete_instance_disk_files(obj_p: &str, mtl_p: &str) {
    crate::data_editor::invalidate_cached_mesh(obj_p);
    if !obj_p.is_empty() {
        let path = std::path::Path::new(obj_p);
        if let Some(parent) = path.parent() {
            let is_under_objects = parent.starts_with("objects") || parent.components().any(|c| c.as_os_str() == "objects");
            let is_objects_root = parent == std::path::Path::new("objects") || parent == std::path::Path::new("objects/") || parent == std::path::Path::new("objects\\");
            if is_under_objects && !is_objects_root && parent.exists() {
                let _ = std::fs::remove_dir_all(parent);
                return;
            }
        }
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
    }
    if !mtl_p.is_empty() {
        let mtl_path = std::path::Path::new(mtl_p);
        if mtl_path.exists() {
            let _ = std::fs::remove_file(mtl_path);
        }
    }
}

impl MultiverseApp {
    /// Calcule la hauteur du sol physique en tenant compte du relief et des formes TripoSR
    pub fn sample_environment_height(&mut self, world_x: f32, world_z: f32, current_cam_y: f32) -> f32 { let ground = self.voxel_terrain.sample_height(world_x, world_z);
        let player_feet = current_cam_y - 1.75;
        let feet_ref = if self.view_mode == ViewMode::FirstPerson {
            Some(player_feet)
        } else {
            None
        };
        let mut ground = self.voxel_terrain.sample_height_at(world_x, world_z, feet_ref);

        for obj in &mut self.placed_scene_objects {
            obj.ensure_collider();
            if let Some(obj_y) = obj.sample_floor_height(world_x, world_z, feet_ref) {
                if feet_ref.is_some() {
                    if (obj_y - player_feet).abs() < (ground - player_feet).abs() || (obj_y > ground && player_feet >= obj_y - 1.50) {
                        ground = obj_y;
                    }
                } else if obj_y > ground {
                    ground = obj_y;
                }
            }
        }
        if let Some(cumulus_top) = sample_cumulus_platform_height(world_x, world_z) {
            if cumulus_top > ground && player_feet >= cumulus_top - 1.80 {
                ground = cumulus_top;
            }
        }
        ground
    }

    pub fn sample_environment_ceiling(&mut self, world_x: f32, world_z: f32, head_y: f32) -> f32 {
        let mut min_ceiling = f32::INFINITY;

        for obj in &mut self.placed_scene_objects {
            obj.ensure_collider();
            if let Some(ceil) = obj.sample_ceiling_height(world_x, world_z, head_y) {
                if ceil < min_ceiling {
                    min_ceiling = ceil;
                }
            }
        }

        let mut test_y = head_y + 0.05;
        let max_test = head_y + 4.0;
        while test_y <= max_test {
            if self.voxel_terrain.sample_sdf([world_x, test_y, world_z]) <= 0.0 {
                if test_y < min_ceiling {
                    min_ceiling = test_y;
                }
                break;
            }
            test_y += 0.15;
        }

        min_ceiling
    }

    fn gather_assets_for_instances(instances: &[ModelInstance]) -> Vec<crate::model::AssetAttachment> {
        let mut assets = Vec::new();
        let mut seen = HashSet::new();
        for inst in instances {
            let (obj_p, mtl_p) = crate::data_editor::extract_obj_and_mtl_paths(None, &inst.data);
            for p in [obj_p, mtl_p] {
                if !p.is_empty() && seen.insert(p.clone()) {
                    if let Ok(content) = std::fs::read_to_string(&p) {
                        assets.push(crate::model::AssetAttachment {
                            relative_path: p,
                            content,
                        });
                    }
                }
            }
        }
        assets
    }

    fn build_bundle_from_selection(&self) -> ResourceBundle {
        let mut gathered_instances = Vec::new();
        let mut gathered_models = HashMap::new();

        for instances in self.model_instances.values() {
            for inst in instances {
                if self.selected_instances.contains(&inst.instance_id) {
                    gathered_instances.push(inst.clone());
                    gathered_models.insert(inst.model.model_name.clone(), inst.model.clone());
                }
            }
        }

        let assets = Self::gather_assets_for_instances(&gathered_instances);
        ResourceBundle {
            bundle_id: Uuid::new_v4(),
            sender_id: self.local_id,
            label: self.pack_label_input.clone(),
            models: gathered_models.into_values().collect(),
            instances: gathered_instances,
            created_at: chrono::Utc::now(),
            assets,
        }
    }

    fn build_bundle_for_instances(&self, instances: Vec<ModelInstance>, label: String) -> ResourceBundle {
        let mut gathered_models = HashMap::new();
        for inst in &instances {
            gathered_models.insert(inst.model.model_name.clone(), inst.model.clone());
        }

        let assets = Self::gather_assets_for_instances(&instances);
        ResourceBundle {
            bundle_id: Uuid::new_v4(),
            sender_id: self.local_id,
            label,
            models: gathered_models.into_values().collect(),
            instances,
            created_at: chrono::Utc::now(),
            assets,
        }
    }
}

fn extract_percentage_from_status(status: &str) -> Option<f32> {
    for word in status.split_whitespace() {
        if let Some(pct_str) = word.strip_suffix('%') {
            if let Ok(val) = pct_str.parse::<f32>() {
                return Some((val / 100.0).clamp(0.0, 1.0));
            }
        }
    }
    None
}

fn render_llm_progress_bar(
    ui: &mut egui::Ui,
    loading_state: ModelLoadingState,
    engine_state: &str,
    trigger_download: &mut bool,
) {
    let state_str = format!("{loading_state:?}");
    let is_unloaded = matches!(loading_state, ModelLoadingState::Unloaded);
    let is_error = matches!(loading_state, ModelLoadingState::Error);
    let is_ready = state_str.contains("Loaded") || state_str.contains("Ready");

    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Moteur LLM").strong().color(egui::Color32::from_rgb(222, 227, 231)));
            if is_ready {
                ui.small(
                    egui::RichText::new("● Prêt")
                        .color(egui::Color32::from_rgb(63, 229, 108)),
                );
            } else if is_unloaded {
                ui.small(
                    egui::RichText::new("○ Non chargé")
                        .color(egui::Color32::from_rgb(255, 179, 0)),
                );
            } else if is_error {
                ui.small(
                    egui::RichText::new("✕ Erreur")
                        .color(egui::Color32::from_rgb(255, 100, 100)),
                );
            } else {
                ui.small(
                    egui::RichText::new("◌ En cours")
                        .color(egui::Color32::from_rgb(73, 215, 244)),
                );
                ui.spinner();
            }
        });

        ui.add_space(2.0);

        let (progress, text, fill_color, animate) = if is_ready {
            (
                1.0,
                if engine_state.is_empty() {
                    "Modèle opérationnel (100%)".to_string()
                } else {
                    engine_state.to_string()
                },
                egui::Color32::from_rgb(63, 229, 108),
                false,
            )
        } else if is_error {
            (
                0.0,
                if engine_state.is_empty() {
                    "Erreur d'initialisation".to_string()
                } else {
                    engine_state.to_string()
                },
                egui::Color32::from_rgb(180, 50, 50),
                false,
            )
        } else if is_unloaded {
            (
                0.0,
                "Téléchargement et initialisation requis (0%)".to_string(),
                egui::Color32::from_rgb(60, 74, 60),
                false,
            )
        } else {
            let pct = extract_percentage_from_status(engine_state).unwrap_or(0.65);
            let display_text = if engine_state.is_empty() {
                format!("Téléchargement / Initialisation... ({:.0}%)", pct * 100.0)
            } else {
                engine_state.to_string()
            };
            (
                pct,
                display_text,
                egui::Color32::from_rgb(73, 215, 244),
                true,
            )
        };

        let mut pbar = egui::ProgressBar::new(progress)
            .text(text)
            .fill(fill_color);
        if animate {
            pbar = pbar.animate(true);
        }
        ui.add(pbar);

        if is_unloaded || is_error {
            ui.add_space(4.0);
            let btn_label = if is_error {
                "Relancer l'initialisation"
            } else {
                "Télécharger et initialiser le modèle"
            };
            if ui.button(btn_label).clicked() {
                *trigger_download = true;
            }
        }
    });
}

fn format_relative_time(dt: chrono::DateTime<chrono::Utc>) -> String {
    let now = chrono::Utc::now();
    let diff = now.signed_duration_since(dt);
    let secs = diff.num_seconds();
    if secs < 0 {
        "dans le futur".to_string()
    } else if secs < 60 {
        format!("il y a {secs} sec")
    } else if secs < 3600 {
        let mins = secs / 60;
        format!("il y a {mins} min")
    } else if secs < 86400 {
        let hours = secs / 3600;
        format!("il y a {hours} h")
    } else {
        let days = secs / 86400;
        format!("il y a {days} j")
    }
}

fn render_peer_multiverse_sheet(ui: &mut egui::Ui, peer: &PeerInfo) {
    ui.heading("Identité et coordonnées");
    ui.label(format!("Identifiant : {}", peer.id));
    ui.label(format!("Endpoint : {}", peer.endpoint));
    ui.separator();

    ui.heading("Score de confiance");
    ui.label(format!("Confiance : {:.2}", peer.reputation.trust));
    ui.label(format!("Suspicion : {:.2}", peer.reputation.suspicion));
    ui.label(format!("Dernier contact : {}", format_relative_time(peer.reputation.last_seen)))
        .on_hover_text(peer.reputation.last_seen.to_rfc3339());
    ui.label(format!("Interactions : {}", peer.reputation.interactions_count));
    ui.separator();

    ui.heading("Empreinte multivers");
    ui.label(format!("Premier contact : {}", format_relative_time(peer.multiverse.first_contact)))
        .on_hover_text(peer.multiverse.first_contact.to_rfc3339());
    if let Some(last_op) = &peer.multiverse.last_interaction_type {
        ui.label(format!("Dernière opération : {last_op}"));
    }

    ui.collapsing("Canaux fréquentés", |ui| {
        if peer.multiverse.known_channels.is_empty() {
            ui.label("Aucun canal recensé");
        }
        for ch in &peer.multiverse.known_channels {
            ui.label(format!("• {ch}"));
        }
    });
}

fn render_xml_ui(ui: &mut egui::Ui, node: &UiNode) {
    match node {
        UiNode::Window { children, .. } => {
            for child in children {
                render_xml_ui(ui, child);
            }
        }
        UiNode::Column { children } => {
            ui.vertical(|ui| {
                for child in children {
                    render_xml_ui(ui, child);
                }
            });
        }
        UiNode::Row { children } => {
            ui.horizontal(|ui| {
                for child in children {
                    render_xml_ui(ui, child);
                }
            });
        }
        UiNode::Group { title, children } => {
            ui.group(|ui| {
                if !title.is_empty() {
                    ui.heading(title);
                    ui.separator();
                }
                for child in children {
                    render_xml_ui(ui, child);
                }
            });
        }
        UiNode::Label { text, style } => {
            if style == "heading" {
                ui.heading(text);
            } else if style == "monospace" {
                ui.monospace(text);
            } else {
                ui.label(text);
            }
        }
        UiNode::Metric { label, value, unit } => {
            if unit.is_empty() {
                ui.label(format!("{label} : {value}"));
            } else {
                ui.label(format!("{label} : {value} {unit}"));
            }
        }
        UiNode::Button { label, .. } => {
            let _ = ui.button(label);
        }
        UiNode::Separator => {
            ui.separator();
        }
    }
}

/// Expédie un message P2P direct en appliquant la transition mathématique d'état
pub fn send_peer_direct_message(
    peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
    local_id: Uuid,
    target_peer_id: Uuid,
    channel: String,
    content: serde_json::Value,
    priority: MessagePriority,
    client: reqwest::Client,
) {
    tokio::spawn(async move {
        let message_payload = {
            let mut guard = peers.write().await;
            if let Some(peer) = guard.get_mut(&target_peer_id) {
                peer.outgoing_sequence += 1;
                let content_str = serde_json::to_string(&content).unwrap_or_default();
                peer.outgoing_state_hash = compute_protocol_state_hash(
                    &peer.outgoing_state_hash,
                    &local_id,
                    peer.outgoing_sequence,
                    &channel,
                    &content_str,
                );
                let msg = DirectMessage {
                    id: Uuid::new_v4(),
                    sender_id: local_id,
                    channel,
                    content,
                    timestamp: chrono::Utc::now(),
                    auth_token: peer.outgoing_token.clone(),
                    priority,
                    sequence: peer.outgoing_sequence,
                    state_proof: peer.outgoing_state_hash,
                };
                Some((peer.endpoint.clone(), msg))
            } else {
                None
            }
        };

        if let Some((endpoint, msg)) = message_payload {
            let url = format!("{}/message", endpoint.trim_end_matches('/'));
            let _ = client.post(&url).json(&msg).send().await;
        }
    });
}

pub fn run_ui(
    peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
    local_id: Uuid,
    local_endpoint: String,
    incoming_messages: Arc<RwLock<Vec<DirectMessage>>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1020.0, 680.0])
            .with_title("Muystery - Nœud P2P et assistant LLM"),
        ..Default::default()
    };

    eframe::run_native(
        "Muystery P2P",
        options,
        Box::new(move |_cc| {
            Ok(Box::new(MultiverseApp::new(peers, local_id, local_endpoint, incoming_messages)))
        }),
    )?;

    Ok(())
}