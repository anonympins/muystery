use crate::model::{DispatchSummary, HeartbeatRequest, HubPeerInfo, MessagePayload, RegisterRequest};
use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use chrono::Utc;
use futures::stream::{self, StreamExt};
use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::Arc,
    time::Duration,
};
use tokio::sync::RwLock;
use tracing::{error, info, warn};
use uuid::Uuid;

#[derive(Clone)]
pub struct HubState {
    pub peers: Arc<RwLock<HashMap<Uuid, HubPeerInfo>>>,
    pub http_client: reqwest::Client,
    pub heartbeat_timeout_secs: i64,
}

pub struct Hub;

impl Hub {
    pub async fn run(addr: SocketAddr, timeout_secs: u64) -> Result<(), Box<dyn std::error::Error>> {
        let state = HubState {
            peers: Arc::new(RwLock::new(HashMap::new())),
            http_client: reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .http2_prior_knowledge()
                .tcp_keepalive(Duration::from_secs(60))
                .build()?,
            heartbeat_timeout_secs: timeout_secs as i64,
        };

        // Tâche de nettoyage pour maintenir la résilience du registre
        let monitor_state = state.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(5));
            loop {
                interval.tick().await;
                let now = Utc::now();
                let mut peers = monitor_state.peers.write().await;
                peers.retain(|id, info| {
                    let is_alive = (now - info.last_seen).num_seconds() <= monitor_state.heartbeat_timeout_secs;
                    if !is_alive {
                        warn!(peer_id = %id, endpoint = %info.endpoint, "Pair purgé pour inactivité");
                    }
                    is_alive
                });
            }
        });

        let app = Router::new()
            .route("/register", post(register_peer))
            .route("/heartbeat", post(peer_heartbeat))
            .route("/peers", get(list_peers))
            .route("/relay", post(relay_message))
            .with_state(state);

        let listener = tokio::net::TcpListener::bind(addr).await?;
        info!(listen_addr = %addr, "Hub central démarré");
        axum::serve(listener, app).await?;
        Ok(())
    }
}

async fn register_peer(
    State(state): State<HubState>,
    Json(payload): Json<RegisterRequest>,
) -> (StatusCode, Json<HubPeerInfo>) {
    let mut peers = state.peers.write().await;
    let info = HubPeerInfo {
        id: payload.id,
        endpoint: payload.endpoint.trim_end_matches('/').to_string(),
        last_seen: Utc::now(),
    };
    peers.insert(payload.id, info.clone());
    info!(peer_id = %payload.id, endpoint = %info.endpoint, "Nouveau pair enregistré");
    (StatusCode::CREATED, Json(info))
}

async fn peer_heartbeat(
    State(state): State<HubState>,
    Json(payload): Json<HeartbeatRequest>,
) -> StatusCode {
    let mut peers = state.peers.write().await;
    if let Some(peer) = peers.get_mut(&payload.id) {
        peer.last_seen = Utc::now();
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }
}

async fn list_peers(State(state): State<HubState>) -> Json<Vec<HubPeerInfo>> {
    let peers = state.peers.read().await;
    Json(peers.values().cloned().collect())
}

async fn relay_message(
    State(state): State<HubState>,
    Json(message): Json<MessagePayload>,
) -> (StatusCode, Json<DispatchSummary>) {
    let targets: Vec<String> = {
        let peers = state.peers.read().await;
        match message.target_id {
            Some(target) => peers
                .get(&target)
                .map(|p| vec![p.endpoint.clone()])
                .unwrap_or_default(),
            None => peers
                .values()
                .filter(|p| p.id != message.sender_id)
                .map(|p| p.endpoint.clone())
                .collect(),
        }
    };

    if targets.is_empty() {
        return (
            StatusCode::ACCEPTED,
            Json(DispatchSummary {
                total_targets: 0,
                succeeded: 0,
                failed: 0,
            }),
        );
    }

    let total_targets = targets.len();
    let client = state.http_client.clone();
    let message_arc = Arc::new(message);

    // Envoi concurrent vers les pairs avec parallélisme borné
    let results = stream::iter(targets)
        .map(|endpoint| {
            let client = client.clone();
            let msg = message_arc.clone();
            async move {
                let url = format!("{}/inbox", endpoint);
                match client.post(&url).json(&*msg).send().await {
                    Ok(res) if res.status().is_success() => Ok(()),
                    Ok(res) => {
                        error!(status = %res.status(), %url, "Échec de livraison");
                        Err(())
                    }
                    Err(err) => {
                        error!(%err, %url, "Erreur réseau lors de la distribution");
                        Err(())
                    }
                }
            }
        })
        .buffer_unordered(32)
        .collect::<Vec<Result<(), ()>>>()
        .await;

    let succeeded = results.iter().filter(|r| r.is_ok()).count();
    let failed = total_targets - succeeded;

    (
        StatusCode::OK,
        Json(DispatchSummary {
            total_targets,
            succeeded,
            failed,
        }),
    )
}