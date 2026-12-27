use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MessagePriority {
    Low = 0,
    #[default]
    Normal = 1,
    High = 2,
    Critical = 3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerReputation {
    pub trust: f32,
    pub suspicion: f32,
    pub last_seen: DateTime<Utc>,
    pub interactions_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MultiverseTrace {
    pub known_channels: Vec<String>,
    pub hops: Vec<String>,
    pub first_contact: DateTime<Utc>,
    pub last_interaction_type: Option<String>,
    pub metadata: std::collections::HashMap<String, String>,
}

impl Default for PeerReputation {
    fn default() -> Self {
        Self {
            trust: 1.0,
            suspicion: 0.0,
            last_seen: Utc::now(),
            interactions_count: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerInfo {
    pub id: Uuid,
    pub endpoint: String,
    pub reputation: PeerReputation,
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub outgoing_token: Option<String>,
    #[serde(default)]
    pub incoming_token: Option<String>,
    #[serde(default)]
    pub multiverse: MultiverseTrace,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeRequest {
    pub id: Uuid,
    pub endpoint: String,
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub auth_token: Option<String>,
    #[serde(default)]
    pub priority: MessagePriority,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeResponse {
    pub id: Uuid,
    pub accepted: bool,
    pub known_peers: Vec<String>,
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisconnectRequest {
    pub id: Uuid,
    #[serde(default)]
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PingRequest {
    pub id: Uuid,
    #[serde(default)]
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectMessage {
    pub id: Uuid,
    pub sender_id: Uuid,
    #[serde(default = "default_channel")]
    pub channel: String,
    pub content: serde_json::Value,
    pub timestamp: DateTime<Utc>,
    #[serde(default)]
    pub auth_token: Option<String>,
    #[serde(default)]
    pub priority: MessagePriority,
}

fn default_channel() -> String {
    "general".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutgoingMessageRequest {
    #[serde(default = "default_channel")]
    pub channel: String,
    pub content: serde_json::Value,
    #[serde(default)]
    pub priority: MessagePriority,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubPeerInfo {
    pub id: Uuid,
    pub endpoint: String,
    pub last_seen: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterRequest {
    pub id: Uuid,
    pub endpoint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatRequest {
    pub id: Uuid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagePayload {
    pub id: Uuid,
    pub sender_id: Uuid,
    pub target_id: Option<Uuid>,
    pub content: serde_json::Value,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DispatchSummary {
    pub total_targets: usize,
    pub succeeded: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkStats {
    pub node_id: Uuid,
    pub active_peers: usize,
    pub total_known_endpoints: usize,
    pub estimated_network_size: usize,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormFieldDef {
    pub id: String,
    pub label: String,
    pub field_type: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicModelDef {
    pub creator_id: Uuid,
    pub created_at: DateTime<Utc>,
    pub model_name: String,
    pub title: String,
    pub fields: Vec<FormFieldDef>,
}

impl DynamicModelDef {
    pub fn unique_key(&self) -> String {
        format!("{}:{}:{}", self.creator_id, self.created_at.to_rfc3339(), self.model_name)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInstance {
    pub instance_id: Uuid,
    pub model: DynamicModelDef,
    pub creator_id: Uuid,
    pub created_at: DateTime<Utc>,
    pub data: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSyncPayload {
    pub sync_type: String,
    #[serde(default)]
    pub instance: Option<ModelInstance>,
    #[serde(default)]
    pub bundle: Option<ResourceBundle>,
    #[serde(default)]
    pub deleted_model_name: Option<String>,
    #[serde(default)]
    pub deleted_instance_id: Option<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AssetAttachment {
    pub relative_path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceBundle {
    pub bundle_id: Uuid,
    pub sender_id: Uuid,
    pub label: String,
    pub models: Vec<DynamicModelDef>,
    pub instances: Vec<ModelInstance>,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub assets: Vec<AssetAttachment>,
}