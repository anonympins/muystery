use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerReputation {
    pub trust: f32,
    pub suspicion: f32,
    pub last_seen: DateTime<Utc>,
    pub interactions_count: u64,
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
    pub outgoing_token: Option<String>,
    #[serde(default)]
    pub incoming_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeRequest {
    pub id: Uuid,
    pub endpoint: String,
    #[serde(default)]
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeResponse {
    pub id: Uuid,
    pub accepted: bool,
    pub known_peers: Vec<String>,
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
}

fn default_channel() -> String {
    "general".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutgoingMessageRequest {
    #[serde(default = "default_channel")]
    pub channel: String,
    pub content: serde_json::Value,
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