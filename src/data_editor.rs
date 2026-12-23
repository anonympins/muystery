use crate::model::{DynamicModelDef, ModelInstance, PeerInfo};
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

const EDITOR_STATE_FILE: &str = "data_editor_state.json";

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DataEditorState {
    #[serde(default)]
    pub port: u16,
    pub is_open: bool,
    pub selected_models: HashSet<String>,
    pub page_size: usize,
    pub current_pages: HashMap<String, usize>,
    pub search_filter: String,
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
}

pub struct DataEditorAction {
    pub send_instances: Vec<(ModelInstance, Uuid)>,
    pub broadcast_instances: Vec<ModelInstance>,
    pub delete_instances: Vec<(String, Uuid)>,
}

impl Default for DataEditorAction {
    fn default() -> Self {
        Self {
            send_instances: Vec::new(),
            broadcast_instances: Vec::new(),
            delete_instances: Vec::new(),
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

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                        ui.set_width(220.0);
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

                        egui::ScrollArea::vertical()
                            .id_source("models_checkbox_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if sorted_models.is_empty() {
                                    ui.label("Aucun modèle enregistré.");
                                }
                                for model in sorted_models {
                                    let mut is_checked = state.selected_models.contains(&model.model_name);
                                    let label = format!("{} ({})", model.title, model.model_name);
                                    if ui.checkbox(&mut is_checked, label).changed() {
                                        if is_checked {
                                            state.selected_models.insert(model.model_name.clone());
                                        } else {
                                            state.selected_models.remove(&model.model_name);
                                        }
                                        state.save();
                                    }
                                }
                            });
                });

                ui.separator();

                ui.vertical(|ui| {
                    if state.selected_models.is_empty() {
                        ui.vertical_centered(|ui| {
                            ui.add_space(40.0);
                            ui.label("Cochez un ou plusieurs modèles dans la liste de gauche pour afficher leurs données.");
                        });
                        return;
                    }

                    let available_content_height = ui.available_height();

                    egui::ScrollArea::vertical()
                        .id_source("editor_instances_vertical_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let active_models: Vec<String> = state.selected_models.iter().cloned().collect();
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

                                        let table_max_height = if active_models.len() == 1 {
                                            (available_content_height - 110.0).max(150.0)
                                        } else {
                                            (available_content_height * 0.6).clamp(150.0, 400.0)
                                        };

                                        egui::ScrollArea::both()
                                            .id_source(format!("scroll_table_{}", model.model_name))
                                            .auto_shrink([false, true])
                                            .max_height(table_max_height)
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
                                                                let val = inst
                                                                    .data
                                                                    .get(&field.id)
                                                                    .and_then(|v| v.as_str())
                                                                    .unwrap_or("-");
                                                                ui.label(val);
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
        });

    if state.is_open != open_flag {
        state.is_open = open_flag;
        state.save();
    }
}