use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const PROTOCOL_MAGIC: &[u8; 8] = b"MUYSTERY";
pub const PROTOCOL_VERSION: u32 = 1;
pub const HANDSHAKE_DIFFICULTY_BITS: u32 = 12;

/// Hachage SHA-256 standard (FIPS 180-4) déterministe et autonome
pub fn compute_sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let k: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() + 8) % 64 != 0 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut h_val = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h_val.wrapping_add(s1).wrapping_add(ch).wrapping_add(k[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h_val = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(h_val);
    }

    let mut out = [0u8; 32];
    for (i, val) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}

pub fn compute_handshake_hash(id: &Uuid, endpoint: &str, nonce: u64) -> [u8; 32] {
    let mut data = Vec::with_capacity(8 + 4 + 16 + endpoint.len() + 8);
    data.extend_from_slice(PROTOCOL_MAGIC);
    data.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    data.extend_from_slice(id.as_bytes());
    data.extend_from_slice(endpoint.as_bytes());
    data.extend_from_slice(&nonce.to_le_bytes());
    compute_sha256(&data)
}

pub fn verify_handshake_pow(id: &Uuid, endpoint: &str, nonce: u64, claimed_hash: [u8; 32]) -> bool {
    if claimed_hash[0] != 0 || (claimed_hash[1] & 0xF0) != 0 {
        return false;
    }
    let actual = compute_handshake_hash(id, endpoint, nonce);
    actual == claimed_hash
}

pub fn solve_handshake_pow(id: &Uuid, endpoint: &str) -> (u64, [u8; 32]) {
    let mut nonce: u64 = 0;
    loop {
        let h = compute_handshake_hash(id, endpoint, nonce);
        if h[0] == 0 && (h[1] & 0xF0) == 0 {
            return (nonce, h);
        }
        nonce = nonce.wrapping_add(1);
    }
}

pub fn compute_protocol_state_hash(
    prev_hash: &[u8; 32],
    sender_id: &Uuid,
    sequence: u64,
    channel: &str,
    content_canonical: &str,
) -> [u8; 32] {
    let mut data = Vec::with_capacity(32 + 16 + 8 + channel.len() + content_canonical.len());
    data.extend_from_slice(prev_hash);
    data.extend_from_slice(sender_id.as_bytes());
    data.extend_from_slice(&sequence.to_le_bytes());
    data.extend_from_slice(channel.as_bytes());
    data.extend_from_slice(content_canonical.as_bytes());
    compute_sha256(&data)
}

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
    #[serde(default)]
    pub incoming_sequence: u64,
    #[serde(default)]
    pub incoming_state_hash: [u8; 32],
    #[serde(default)]
    pub outgoing_sequence: u64,
    #[serde(default)]
    pub outgoing_state_hash: [u8; 32],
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
    #[serde(default)]
    pub nonce: u64,
    #[serde(default)]
    pub genesis_hash: [u8; 32],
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
    #[serde(default)]
    pub nonce: u64,
    #[serde(default)]
    pub genesis_hash: [u8; 32],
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
    #[serde(default)]
    pub sequence: u64,
    #[serde(default)]
    pub state_proof: [u8; 32],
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