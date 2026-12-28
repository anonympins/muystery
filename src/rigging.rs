use std::path::{Path, PathBuf};
use std::process::Command;
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

/// Définition d'une articulation du squelette
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointDefinition {
    pub index: usize,
    pub name: String,
    pub parent: i32,
    pub relative_y: f32,
}

/// Résultat structuré du processus d'auto-rigging
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RiggingResult {
    pub obj_path: String,
    pub skeleton_type: String,
    pub vertex_count: usize,
    pub joints_count: usize,
    pub joints: Vec<JointDefinition>,
    pub hierarchy: Vec<i32>,
}

/// Gestionnaire de la chaîne de production de rigging
pub struct RiggingPipeline {
    pub models_dir: PathBuf,
}

impl Default for RiggingPipeline {
    fn default() -> Self {
        Self {
            models_dir: PathBuf::from("models/rignet"),
        }
    }
}

impl RiggingPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    /// Vérifie la présence des modèles ONNX ou lance l'exportateur Python
    pub fn ensure_onnx_models(&self) -> Result<(), String> {
        let jointnet = self.models_dir.join("rignet_jointnet.onnx");
        let weightnet = self.models_dir.join("rignet_weightnet.onnx");

        if jointnet.exists() && weightnet.exists() {
            return Ok(());
        }

        info!(dir = ?self.models_dir, "Modèles ONNX RigNet absents, exportation en cours...");
        let script_path = Path::new("scripts/export_rignet_onnx.py");
        if !script_path.exists() {
            return Err(format!("Le script d'export '{}' est introuvable", script_path.display()));
        }

        let output = Command::new("python")
            .arg(script_path)
            .arg("--export-onnx")
            .arg(&self.models_dir)
            .output()
            .map_err(|e| format!("Impossible d'exécuter Python : {e}"))?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(format!("Échec de l'exportation des modèles ONNX RigNet : {err}"));
        }

        info!("Modèles ONNX RigNet prêts à l'emploi");
        Ok(())
    }

    /// Lance le rigging automatique d'un fichier OBJ
    pub fn rig_mesh(
        &self,
        obj_path: &str,
        skeleton_type: &str,
    ) -> Result<RiggingResult, String> {
        let path_ref = Path::new(obj_path);
        if !path_ref.exists() {
            return Err(format!("Fichier OBJ source introuvable : {obj_path}"));
        }

        let _ = self.ensure_onnx_models();

        let out_json_path = path_ref
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("rigged_skeleton.json");

        let script_path = Path::new("scripts/export_rignet_onnx.py");
        if script_path.exists() {
            let status = Command::new("python")
                .arg(script_path)
                .arg("--process-obj")
                .arg(obj_path)
                .arg("--output-json")
                .arg(&out_json_path)
                .arg("--skeleton-type")
                .arg(skeleton_type)
                .status()
                .map_err(|e| format!("Erreur lors de l'exécution du pipeline Python : {e}"))?;

            if status.success() && out_json_path.exists() {
                if let Ok(content) = std::fs::read_to_string(&out_json_path) {
                    if let Ok(result) = serde_json::from_str::<RiggingResult>(&content) {
                        info!(joints = result.joints_count, "Rigging appliqué avec succès via RigNet");
                        return Ok(result);
                    }
                }
            }
        }

        // Repli déterministe autonome en Rust pur si Python n'est pas disponible
        warn!("Exécution du rigging en mode de repli autonome Rust");
        self.fallback_procedural_rig(obj_path, skeleton_type)
    }

    fn fallback_procedural_rig(
        &self,
        obj_path: &str,
        skeleton_type: &str,
    ) -> Result<RiggingResult, String> {
        let content = std::fs::read_to_string(obj_path)
            .map_err(|e| format!("Impossible de lire le maillage OBJ : {e}"))?;

        let mut count = 0;
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;

        for line in content.lines() {
            if line.starts_with("v ") {
                count += 1;
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 4 {
                    if let Ok(y) = parts[2].parse::<f32>() {
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
        }

        let total_height = (max_y - min_y).max(0.1);
        let names = if skeleton_type == "humanoid" {
            vec![
                "root", "pelvis", "spine", "chest", "neck", "head",
                "arm_l", "forearm_l", "hand_l",
                "arm_r", "forearm_r", "hand_r",
                "thigh_l", "shin_l", "foot_l",
                "thigh_r", "shin_r", "foot_r",
            ]
        } else {
            vec!["root", "body_01", "body_02", "body_03", "tail", "head"]
        };

        let mut joints = Vec::new();
        let mut hierarchy = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let parent = if i == 0 { -1 } else { (i - 1) as i32 };
            joints.push(JointDefinition {
                index: i,
                name: name.to_string(),
                parent,
                relative_y: min_y + (i as f32 / names.len() as f32) * total_height,
            });
            hierarchy.push(parent);
        }

        Ok(RiggingResult {
            obj_path: obj_path.to_string(),
            skeleton_type: skeleton_type.to_string(),
            vertex_count: count,
            joints_count: joints.len(),
            joints,
            hierarchy,
        })
    }
}