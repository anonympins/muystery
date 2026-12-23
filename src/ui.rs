use crate::data_editor::{render_data_editor_window, DataEditorAction, DataEditorState};
use crate::llm::{LlmEngine, LlmOutput, ModelLoadingState, UiNode};
use crate::llm_rules::RULE_INSTANCE_INJECTION;
use crate::model::{
    DirectMessage, DynamicModelDef, FormFieldDef, ModelInstance, ModelSyncPayload, PeerInfo, ResourceBundle,
};
use crate::node::MAX_SUSPICION_THRESHOLD;
use eframe::egui;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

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

pub struct MultiverseApp {
    pub peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
    pub local_id: Uuid,
    pub local_endpoint: String,
    pub open_profiles: HashSet<Uuid>,
    pub prompt_input: String,
    pub responses_history: Vec<(String, String)>,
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
    cached_peers: Vec<PeerInfo>,
    last_refresh: std::time::Instant,
    llm_engine: LlmEngine,
    action_receiver: std::sync::mpsc::Receiver<Result<LlmOutput, String>>,
    action_sender: std::sync::mpsc::Sender<Result<LlmOutput, String>>,
    http_client: reqwest::Client,
}

impl MultiverseApp {
    pub fn new(
        peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
        local_id: Uuid,
        local_endpoint: String,
        incoming_messages: Arc<RwLock<Vec<DirectMessage>>>,
    ) -> Self {
        let (action_sender, action_receiver) = std::sync::mpsc::channel();
        let models = Self::load_models_registry();
        Self {
            peers,
            local_id,
            local_endpoint,
            open_profiles: HashSet::new(),
            prompt_input: String::new(),
            responses_history: Vec::new(),
            llm_status: "Prêt pour les requêtes".to_string(),
            generated_windows: Vec::new(),
            active_forms: Vec::new(),
            models,
            model_instances: HashMap::new(),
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
            cached_peers: Vec::new(),
            last_refresh: std::time::Instant::now() - std::time::Duration::from_secs(10),
            llm_engine: LlmEngine::new_plug_and_play(),
            action_receiver,
            action_sender,
            http_client: reqwest::Client::builder()
                .danger_accept_invalid_certs(true)
                .build()
                .unwrap_or_default(),
        }
    }

    fn load_models_registry() -> HashMap<String, DynamicModelDef> {
        if let Ok(content) = std::fs::read_to_string("models_registry.json") {
            if let Ok(loaded) = serde_json::from_str::<HashMap<String, DynamicModelDef>>(&content) {
                return loaded;
            }
        }
        HashMap::new()
    }

    fn save_models_registry(&self) {
        if let Ok(json) = serde_json::to_string_pretty(&self.models) {
            let _ = std::fs::write("models_registry.json", json);
        }
    }

    fn execute_prompt(&mut self, prompt: String) {
        if prompt.is_empty() {
            return;
        }

        self.llm_status = "Compréhension de l'intention en cours...".to_string();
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
        let context_payload = serde_json::json!({
            "peers": self.cached_peers,
            "available_models": models_summary,
        });
        let peers_context = serde_json::to_string(&context_payload).unwrap_or_else(|_| "{}".to_string());

        tokio::task::spawn_blocking(move || {
            match engine.process_intention(&prompt, &peers_context) {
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

        tokio::task::spawn_blocking(move || {
            match engine.process_with_rule(RULE_INSTANCE_INJECTION, &user_prompt, &schema_json) {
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

        // Interception directe si la commande JSON est injectée directement dans le prompt
        if (prompt.starts_with('{') && prompt.ends_with('}')) || (prompt.starts_with('[') && prompt.ends_with(']')) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&prompt) {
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
        let action_clone = action_json.clone();
        tokio::spawn(async move {
            if let Some(endpoint) = action_clone.get("target_endpoint").and_then(|v| v.as_str()) {
                let url = format!("{}/message", endpoint.trim_end_matches('/'));
                let payload = serde_json::json!({
                    "id": Uuid::new_v4(),
                    "sender_id": Uuid::new_v4(),
                    "channel": action_clone.get("channel").and_then(|v| v.as_str()).unwrap_or("general"),
                    "content": action_clone.get("content").unwrap_or(&serde_json::Value::Null),
                    "timestamp": chrono::Utc::now(),
                });
                let _ = client.post(&url).json(&payload).send().await;
            } else if action_clone.get("action").and_then(|v| v.as_str()) == Some("broadcast") {
                let url = format!("{}/broadcast", self_ep.trim_end_matches('/'));
                let payload = serde_json::json!({
                    "channel": action_clone.get("channel").and_then(|v| v.as_str()).unwrap_or("general"),
                    "content": action_clone.get("content").unwrap_or(&serde_json::Value::Null),
                });
                let _ = client.post(&url).json(&payload).send().await;
            }
        });
    }

    fn handle_single_command(&mut self, cmd: serde_json::Value) {
        let cmd_type = cmd.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match cmd_type {
            "narrate" => {
                if let Some(msg) = cmd.get("message").and_then(|v| v.as_str()) {
                    let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
                    self.responses_history.insert(0, (timestamp, msg.to_string()));
                    self.llm_status = "Message narratif reçu".to_string();
                }
            }
            "form" => {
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
                        let initial_value = if field_type == "select" {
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
                    let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
                    self.responses_history.insert(
                        0,
                        (
                            timestamp,
                            format!("Le modèle « {model_name} » est introuvable dans le registre."),
                        ),
                    );
                    self.llm_status = format!("Modèle introuvable : {model_name}");
                }
            }
            "insert_instance" => {
                let model_name = cmd.get("model_name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if let Some(data_obj) = cmd.get("data").and_then(|v| v.as_object()) {
                    self.insert_instance_data(&model_name, data_obj.clone());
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
            "network_action" => {
                self.execute_network_action(&cmd);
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

    fn send_instance_to_peer(&mut self, instance: ModelInstance, target_peer_id: Uuid) {
        let target_endpoint = self
            .cached_peers
            .iter()
            .find(|p| p.id == target_peer_id)
            .map(|p| p.endpoint.clone());

        if let Some(endpoint) = target_endpoint {
            let payload = serde_json::json!({
                "id": Uuid::new_v4(),
                "sender_id": self.local_id,
                "channel": "model_sync",
                "content": serde_json::to_value(ModelSyncPayload {
                    sync_type: "bundle".to_string(),
                    instance: Some(instance.clone()),
                    bundle: Some(ResourceBundle {
                        bundle_id: Uuid::new_v4(),
                        sender_id: self.local_id,
                        label: format!("Instance {}", instance.model.model_name),
                        models: vec![instance.model.clone()],
                        instances: vec![instance],
                        created_at: chrono::Utc::now(),
                    }),
                }).unwrap_or(serde_json::Value::Null),
                "timestamp": chrono::Utc::now(),
            });

            let client = self.http_client.clone();
            let ep_clone = endpoint.clone();
            let peers_arc = self.peers.clone();
            tokio::spawn(async move {
                let url = format!("{}/message", ep_clone.trim_end_matches('/'));
                if let Err(err) = client.post(&url).json(&payload).send().await {
                    tracing::warn!(%err, endpoint = %ep_clone, "Échec d'envoi : pair déconnecté");
                    let mut guard = peers_arc.write().await;
                    guard.remove(&target_peer_id);
                }
            });
            self.llm_status = format!("Instance envoyée avec succès au pair {endpoint}");
        }
    }

    fn send_bundle_to_peer(&mut self, bundle: ResourceBundle, target_peer_id: Uuid) {
        let target_endpoint = self
            .cached_peers
            .iter()
            .find(|p| p.id == target_peer_id)
            .map(|p| p.endpoint.clone());

        if let Some(endpoint) = target_endpoint {
            let payload = serde_json::json!({
                "id": Uuid::new_v4(),
                "sender_id": self.local_id,
                "channel": "model_sync",
                "content": serde_json::to_value(ModelSyncPayload {
                    sync_type: "bundle".to_string(),
                    instance: None,
                    bundle: Some(bundle),
                }).unwrap_or(serde_json::Value::Null),
                "timestamp": chrono::Utc::now(),
            });

            let client = self.http_client.clone();
            let ep_clone = endpoint.clone();
            let peers_arc = self.peers.clone();
            tokio::spawn(async move {
                let url = format!("{}/message", ep_clone.trim_end_matches('/'));
                if let Err(err) = client.post(&url).json(&payload).send().await {
                    tracing::warn!(%err, endpoint = %ep_clone, "Échec d'envoi du pack : pair déconnecté");
                    let mut guard = peers_arc.write().await;
                    guard.remove(&target_peer_id);
                }
            });
            self.llm_status = format!("Pack de ressources envoyé au pair {endpoint}");
        }
    }

    fn broadcast_bundle(&mut self, bundle: ResourceBundle) {
        let sync_payload = ModelSyncPayload {
            sync_type: "bundle".to_string(),
            instance: None,
            bundle: Some(bundle),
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
        self.llm_status = "Pack de ressources diffusé sur le réseau P2P".to_string();
    }

    fn broadcast_model_instance(&mut self, instance: ModelInstance) {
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
            }),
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
        if let Ok(mut incoming_guard) = self.incoming_messages.try_write() {
            for msg in incoming_guard.drain(..) {
                if msg.channel == "model_sync" {
                    if let Ok(sync_obj) = serde_json::from_value::<ModelSyncPayload>(msg.content) {
                        if let Some(bundle) = sync_obj.bundle {
                            self.pending_bundles.push(bundle);
                        } else if let Some(inst) = sync_obj.instance {
                            self.pending_bundles.push(ResourceBundle {
                                bundle_id: Uuid::new_v4(),
                                sender_id: msg.sender_id,
                                label: format!("Instance individuelle ({})", inst.model.model_name),
                                models: vec![inst.model.clone()],
                                instances: vec![inst],
                                created_at: chrono::Utc::now(),
                            });
                        }
                    }
                }
            }
        }

        // Réception des résultats asynchrones émis par le pipeline LLM
        while let Ok(res) = self.action_receiver.try_recv() {
            match res {
                Ok(LlmOutput::TextResponse(text)) => {
                    self.llm_status = "Réponse formulée".to_string();
                    let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
                    self.responses_history.insert(0, (timestamp, text));
                }
                Ok(LlmOutput::UiWindow(node)) => {
                    self.llm_status = "Interface générée avec succès".to_string();
                    self.generated_windows.push((format!("Fenêtre #{}", self.generated_windows.len() + 1), node));
                }
                Ok(LlmOutput::CommandBatch(commands)) => {
                    for cmd in commands {
                        self.handle_single_command(cmd);
                    }
                }
                Ok(LlmOutput::JsonAction(action_json)) => {
                    self.handle_single_command(action_json);
                }
                Err(err_msg) => {
                    self.llm_status = err_msg;
                }
            }
        }

        // Panneau de contrôle central
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Console d'orchestration");
            ui.label(format!("Nœud local : {} ({})", self.local_id, self.local_endpoint));
            ui.separator();

            // Zone de saisie du prompt pour le LLM
            ui.horizontal(|ui| {
                ui.label("Instruction en langage naturel pour le LLM :");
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

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if matches!(loading_state, ModelLoadingState::Unloaded | ModelLoadingState::Error) {
                        if ui.button("Télécharger le modèle").clicked() {
                            self.llm_engine.trigger_download_and_load();
                        }
                    }
                    ui.small(format!("Statut du modèle : {engine_state}"));
                });
            });
            ui.horizontal(|ui| {
                let response = ui.text_edit_singleline(&mut self.prompt_input);
                if ui.button("Envoyer au LLM").clicked() || (response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                    self.trigger_llm_pipeline();
                }
            });
            ui.small(format!("Activité : {}", self.llm_status));
            ui.separator();

            // Réponses du LLM affichées directement sous l'input, dernière réponse en haut
            ui.heading("Réponses de l'assistant LLM");
            egui::ScrollArea::vertical()
                .id_source("responses_scroll")
                .max_height(200.0)
                .show(ui, |ui| {
                    if self.responses_history.is_empty() {
                        ui.label("Aucune réponse pour le moment.");
                    } else {
                        for (timestamp, response_text) in &self.responses_history {
                            ui.group(|ui| {
                                ui.horizontal(|ui| {
                                    ui.strong(format!("[{timestamp}]"));
                                });
                                ui.label(response_text);
                            });
                        }
                    }
                });
            ui.separator();

            // Modèles de données enregistrés dans une listbox recherchable
            ui.horizontal(|ui| {
                ui.heading("Modèles de données enregistrés");
                if ui.button("Ouvrir l'explorateur de collections").clicked() {
                    self.data_editor_state.is_open = true;
                    self.data_editor_state.save();
                }
            });
            ui.horizontal(|ui| {
                ui.label("Rechercher un modèle :");
                ui.text_edit_singleline(&mut self.model_search_query);
            });

            let search_term = self.model_search_query.to_lowercase();
            let filtered_models: Vec<DynamicModelDef> = self
                .models
                .values()
                .filter(|m| {
                    m.model_name.to_lowercase().contains(&search_term)
                        || m.title.to_lowercase().contains(&search_term)
                })
                .cloned()
                .collect();

            egui::ScrollArea::vertical()
                .id_source("models_listbox_scroll")
                .max_height(140.0)
                .show(ui, |ui| {
                    if filtered_models.is_empty() {
                        ui.label("Aucun modèle correspondant dans le registre.");
                    } else {
                        for model in filtered_models {
                            ui.horizontal(|ui| {
                                let is_open = self.open_data_tables.contains(&model.model_name);
                                let btn_label = if is_open { "Fermer tableau" } else { "Ouvrir tableau" };
                                if ui.button(btn_label).clicked() {
                                    if is_open {
                                        self.open_data_tables.remove(&model.model_name);
                                    } else {
                                        self.open_data_tables.insert(model.model_name.clone());
                                    }
                                }
                                ui.label(format!("{} ({})", model.title, model.model_name));
                                ui.small(format!("— {} champs", model.fields.len()));
                            });
                        }
                    }
                });
            ui.separator();

            // Gestionnaire de packs de ressources sélectionnées
            ui.heading("Gestionnaire de packs de ressources");
            let selected_count = self.selected_instances.len();
            ui.horizontal(|ui| {
                ui.label(format!("Instances sélectionnées : {selected_count}"));
                if selected_count > 0 && ui.button("Vider la sélection").clicked() {
                    self.selected_instances.clear();
                }
            });

            if selected_count > 0 {
                ui.horizontal(|ui| {
                    ui.label("Libellé du pack :");
                    ui.text_edit_singleline(&mut self.pack_label_input);
                });
                ui.horizontal(|ui| {
                    let target_name = self.pack_target_peer
                        .and_then(|id| self.cached_peers.iter().find(|p| p.id == id))
                        .map(|p| format!("{} ({})", p.endpoint, &p.id.to_string()[..6]))
                        .unwrap_or_else(|| "Sélectionner un pair".to_string());

                    egui::ComboBox::from_id_source("pack_target_combo")
                        .selected_text(target_name)
                        .show_ui(ui, |ui| {
                            for peer in &self.cached_peers {
                                ui.selectable_value(&mut self.pack_target_peer, Some(peer.id), format!("{} ({})", peer.endpoint, &peer.id.to_string()[..6]));
                            }
                        });

                    if let Some(target_id) = self.pack_target_peer {
                        if ui.button("Envoyer le pack au pair sélectionné").clicked() {
                            let bundle = self.build_bundle_from_selection();
                            self.send_bundle_to_peer(bundle, target_id);
                        }
                    }
                    if ui.button("Diffuser le pack à tous les pairs").clicked() {
                        let bundle = self.build_bundle_from_selection();
                        self.broadcast_bundle(bundle);
                    }
                });
            }
            ui.separator();

            ui.heading("Pairs actifs observés");
            egui::ScrollArea::vertical().show(ui, |ui| {
                if self.cached_peers.is_empty() {
                    ui.label("Aucun pair détecté pour l'instant.");
                }
                for peer in &self.cached_peers {
                    ui.horizontal(|ui| {
                        let is_open = self.open_profiles.contains(&peer.id);
                        let button_label = if is_open { "Fermer fiche" } else { "Fiche multivers" };
                        if ui.button(button_label).clicked() {
                            if is_open {
                                self.open_profiles.remove(&peer.id);
                            } else {
                                self.open_profiles.insert(peer.id);
                            }
                        }
                        ui.label(format!("{} [{}]", peer.endpoint, peer.id));
                    });
                }
            });
        });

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

                    // Intégration en mémoire dans l'application
                    for model in &bundle.models {
                        self.models.insert(model.model_name.clone(), model.clone());
                        self.open_data_tables.insert(model.model_name.clone());
                    }
                    self.save_models_registry();
                    for inst in &bundle.instances {
                        self.model_instances
                            .entry(inst.model.model_name.clone())
                            .or_default()
                            .push(inst.clone());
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
                                    egui::ComboBox::from_id_source(format!("combo_{}_{}", idx, field.id))
                                        .selected_text(&field.value)
                                        .show_ui(ui, |ui| {
                                            for opt in &field.options {
                                                ui.selectable_value(&mut field.value, opt.clone(), opt);
                                            }
                                        });
                                }
                                _ => {
                                    ui.text_edit_singleline(&mut field.value);
                                }
                            }
                        });
                    }

                    ui.separator();
                    if ui.button("Valider le formulaire").clicked() {
                        let mut answers = serde_json::Map::new();
                        for field in &form.fields {
                            answers.insert(
                                field.id.clone(),
                                serde_json::Value::String(field.value.clone()),
                            );
                        }
                        let model_def = DynamicModelDef {
                            creator_id: self.local_id,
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
                            creator_id: self.local_id,
                            created_at: chrono::Utc::now(),
                            data: answers,
                        });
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
            if let Some(instances) = self.model_instances.get_mut(&model_name) {
                instances.retain(|i| i.instance_id != inst_id);
            }
            self.selected_instances.remove(&inst_id);
        }

        // Fenêtres DataTable associées aux modèles enregistrés
        let mut closed_tables = Vec::new();
        let mut send_requests: Vec<(ModelInstance, Uuid)> = Vec::new();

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
                    .min_height(140.0)
                    .max_height(600.0)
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

                                egui::ComboBox::from_id_source(format!("dt_combo_{}", model.model_name))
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
                            }
                        });
                        ui.separator();

                        ui.horizontal(|ui| {
                            ui.label(format!("Modèle : {}", model.model_name));
                            ui.separator();
                            ui.label(format!("Créateur : {}", model.creator_id));
                            ui.separator();
                            ui.label(format!("Date : {}", model.created_at.format("%Y-%m-%d %H:%M:%S")));
                        });
                        ui.small(format!("Identifiant unique du type : {}", model.unique_key()));
                        ui.separator();

                        egui::ScrollArea::both()
                            .id_source(format!("scroll_datatable_{}", model.model_name))
                            .auto_shrink([false, true])
                            .max_height(420.0)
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
                                            let val_str = inst
                                                .data
                                                .get(&field.id)
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("-");
                                            ui.label(val_str);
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

                                            egui::ComboBox::from_id_source(format!("combo_peer_{}", inst.instance_id))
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

        for (inst, target_id) in send_requests {
            self.send_instance_to_peer(inst, target_id);
        }

        ctx.request_repaint_after(std::time::Duration::from_millis(500));
    }
}

impl MultiverseApp {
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

        ResourceBundle {
            bundle_id: Uuid::new_v4(),
            sender_id: self.local_id,
            label: self.pack_label_input.clone(),
            models: gathered_models.into_values().collect(),
            instances: gathered_instances,
            created_at: chrono::Utc::now(),
        }
    }

    fn build_bundle_for_instances(&self, instances: Vec<ModelInstance>, label: String) -> ResourceBundle {
        let mut gathered_models = HashMap::new();
        for inst in &instances {
            gathered_models.insert(inst.model.model_name.clone(), inst.model.clone());
        }

        ResourceBundle {
            bundle_id: Uuid::new_v4(),
            sender_id: self.local_id,
            label,
            models: gathered_models.into_values().collect(),
            instances,
            created_at: chrono::Utc::now(),
        }
    }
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