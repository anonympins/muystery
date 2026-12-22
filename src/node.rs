use crate::model::{
    DirectMessage, HandshakeRequest, HandshakeResponse, PeerInfo, PeerReputation, PingRequest,
};
use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use chrono::Utc;
use futures::stream::{self, StreamExt};
use std::{
    collections::{HashMap, HashSet},
    future::Future,
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    time::Duration,
};
use tokio::sync::RwLock;
use tracing::{error, info, warn};
use uuid::Uuid;

const MAX_SUSPICION_THRESHOLD: f32 = 5.0;
const TRUST_INCREMENT: f32 = 0.5;
const SUSPICION_INCREMENT: f32 = 1.5;

#[derive(Clone)]
pub struct NodeState {
    pub id: Uuid,
    pub self_endpoint: String,
    pub peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
    pub http_client: reqwest::Client,
}

pub struct P2pNode;

impl P2pNode {
    pub async fn run(
        addr: Option<SocketAddr>,
        public_endpoint: Option<String>,
        mut bootstrap_peers: Vec<String>,
        cache_file: Option<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (listener, local_addr) = match addr {
            Some(specified) => {
                let listener = tokio::net::TcpListener::bind(specified).await?;
                let local_addr = listener.local_addr()?;
                (listener, local_addr)
            }
            None => {
                let default_addr: SocketAddr = "127.0.0.1:8080".parse()?;
                match tokio::net::TcpListener::bind(default_addr).await {
                    Ok(listener) => {
                        let local_addr = listener.local_addr()?;
                        (listener, local_addr)
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                        let fallback_addr: SocketAddr = "127.0.0.1:0".parse()?;
                        let listener = tokio::net::TcpListener::bind(fallback_addr).await?;
                        let local_addr = listener.local_addr()?;
                        warn!(
                            fallback_port = local_addr.port(),
                            "Port 8080 occupé, attribution automatique d'un port disponible"
                        );
                        if bootstrap_peers.is_empty() {
                            bootstrap_peers.push("http://127.0.0.1:8080".to_string());
                        }
                        (listener, local_addr)
                    }
                    Err(err) => return Err(Box::new(err)),
                }
            }
        };

        let resolved_endpoint = public_endpoint.unwrap_or_else(|| {
            let host = if local_addr.ip().is_unspecified() {
                "127.0.0.1".to_string()
            } else {
                local_addr.ip().to_string()
            };
            format!("http://{host}:{}", local_addr.port())
        });

        let cache_path = cache_file.unwrap_or_else(|| format!("peers_cache_{}.json", local_addr.port()));

        // Enregistrement initial de l'instance locale pour que les pairs locaux la découvrent
        save_seeds_to_cache(&cache_path, &[resolved_endpoint.clone()]).await;

        let initial_seeds = load_cached_seeds(&cache_path, &resolved_endpoint, bootstrap_peers).await;

        let state = NodeState {
            id: Uuid::new_v4(),
            self_endpoint: resolved_endpoint.trim_end_matches('/').to_string(),
            peers: Arc::new(RwLock::new(HashMap::new())),
            http_client: reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .tcp_keepalive(Duration::from_secs(60))
                .build()?,
        };

        // Tâche de fond pour entretenir le réseau (ping, ajustement de réputation, découverte)
        let background_state = state.clone();
        let background_cache_path = cache_path.clone();
        tokio::spawn(async move {
            background_maintenance_loop(background_state, initial_seeds, background_cache_path).await;
        });

        let app = Router::new()
            .route("/handshake", post(handle_handshake))
            .route("/ping", post(handle_ping))
            .route("/message", post(handle_message))
            .route("/peers", get(handle_get_peers))
            .with_state(state.clone());

        info!(node_id = %state.id, listen_addr = %local_addr, endpoint = %state.self_endpoint, "Nœud P2P démarré");
        let serve_res = axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await;
        let _ = tokio::fs::remove_file(&cache_path).await;
        serve_res?;
        Ok(())
    }
}

async fn handle_handshake(
    State(state): State<NodeState>,
    Json(payload): Json<HandshakeRequest>,
) -> (StatusCode, Json<HandshakeResponse>) {
    let normalized_endpoint = payload.endpoint.trim_end_matches('/').to_string();
    let mut peers = state.peers.write().await;
    let entry = peers.entry(payload.id).or_insert_with(|| PeerInfo {
        id: payload.id,
        endpoint: normalized_endpoint.clone(),
        reputation: PeerReputation {
            trust: 1.0,
            suspicion: 0.0,
            last_seen: Utc::now(),
            interactions_count: 0,
        },
    });

    entry.endpoint = normalized_endpoint;
    if entry.reputation.suspicion >= MAX_SUSPICION_THRESHOLD {
        warn!(peer_id = %payload.id, "Négociation refusée : pair suspect");
        return (
            StatusCode::FORBIDDEN,
            Json(HandshakeResponse {
                id: state.id,
                accepted: false,
                known_peers: vec![],
            }),
        );
    }

    entry.reputation.trust += TRUST_INCREMENT;
    entry.reputation.last_seen = Utc::now();
    let current_trust = entry.reputation.trust;

    let known_endpoints: Vec<String> = peers
        .values()
        .filter(|p| {
            p.id != payload.id
                && p.endpoint != state.self_endpoint
                && p.reputation.suspicion < MAX_SUSPICION_THRESHOLD
        })
        .map(|p| p.endpoint.clone())
        .collect();

    info!(peer_id = %payload.id, trust = current_trust, "Poignée de main acceptée");
    (
        StatusCode::OK,
        Json(HandshakeResponse {
            id: state.id,
            accepted: true,
            known_peers: known_endpoints,
        }),
    )
}

async fn handle_ping(State(state): State<NodeState>, Json(payload): Json<PingRequest>) -> StatusCode {
    let mut peers = state.peers.write().await;
    if let Some(peer) = peers.get_mut(&payload.id) {
        if peer.reputation.suspicion >= MAX_SUSPICION_THRESHOLD {
            return StatusCode::FORBIDDEN;
        }
        peer.reputation.last_seen = Utc::now();
        peer.reputation.trust += 0.1;
        if peer.reputation.suspicion > 0.0 {
            peer.reputation.suspicion = (peer.reputation.suspicion - 0.2).max(0.0);
        }
        StatusCode::OK
    } else {
        StatusCode::UNAUTHORIZED
    }
}

async fn handle_message(
    State(state): State<NodeState>,
    Json(msg): Json<DirectMessage>,
) -> StatusCode {
    let mut peers = state.peers.write().await;
    if let Some(peer) = peers.get_mut(&msg.sender_id) {
        if peer.reputation.suspicion >= MAX_SUSPICION_THRESHOLD {
            warn!(sender_id = %msg.sender_id, "Message rejeté : expéditeur suspect");
            return StatusCode::FORBIDDEN;
        }
        peer.reputation.trust += TRUST_INCREMENT;
        info!(
            sender_id = %msg.sender_id,
            message_id = %msg.id,
            content = %msg.content,
            "Message reçu et validé"
        );
        StatusCode::OK
    } else {
        warn!(sender_id = %msg.sender_id, "Message rejeté : expéditeur non authentifié");
        StatusCode::UNAUTHORIZED
    }
}

async fn handle_get_peers(State(state): State<NodeState>) -> Json<Vec<PeerInfo>> {
    let peers = state.peers.read().await;
    Json(peers.values().cloned().collect())
}

async fn background_maintenance_loop(
    state: NodeState,
    bootstrap_peers: Vec<String>,
    cache_file: String,
) {
    // Phase initiale de raccordement aux nœuds d'amorce
    for endpoint in &bootstrap_peers {
        tokio::spawn(connect_to_peer(state.clone(), endpoint.clone()));
    }

    let mut interval = tokio::time::interval_at(
        tokio::time::Instant::now() + Duration::from_secs(5),
        Duration::from_secs(5),
    );
    let mut cycle: u64 = 0;
    loop {
        interval.tick().await;
        let peers_snapshot: Vec<(Uuid, String)> = {
            let peers = state.peers.read().await;
            peers.iter().map(|(id, info)| (*id, info.endpoint.clone())).collect()
        };

        // Envoi concurrent des pings avec mise à jour du score de suspicion
        let client = state.http_client.clone();
        let my_id = state.id;

        stream::iter(peers_snapshot)
            .for_each_concurrent(16, |(id, endpoint)| {
                let client = client.clone();
                let state = state.clone();
                async move {
                    let ping_url = format!("{}/ping", endpoint);
                    let ping_body = PingRequest { id: my_id };
                    let success = match client.post(&ping_url).json(&ping_body).send().await {
                        Ok(res) => res.status().is_success(),
                        Err(_) => false,
                    };

                    let mut peers = state.peers.write().await;
                    if let Some(peer) = peers.get_mut(&id) {
                        if success {
                            peer.reputation.last_seen = Utc::now();
                        } else {
                            peer.reputation.suspicion += SUSPICION_INCREMENT;
                            warn!(
                                peer_id = %id,
                                suspicion = peer.reputation.suspicion,
                                "Échec du ping, niveau de suspicion augmenté"
                            );
                        }
                    }
                }
            })
            .await;

        // Purge des nœuds dont le niveau de suspicion dépasse le double du seuil maximal
        let mut peers = state.peers.write().await;
        peers.retain(|id, info| {
            let keep = info.reputation.suspicion < (MAX_SUSPICION_THRESHOLD * 2.0);
            if !keep {
                error!(peer_id = %id, "Pair banni et retiré du réseau");
            }
            keep
        });

        // Sauvegarde des pairs sains pour servir de seeds au prochain redémarrage
        let healthy_endpoints: Vec<String> = peers
            .values()
            .filter(|p| p.reputation.suspicion < MAX_SUSPICION_THRESHOLD)
            .map(|p| p.endpoint.clone())
            .collect();

        // Maintien de notre présence dans le cache local partagé
        let mut local_presence = healthy_endpoints.clone();
        if !local_presence.contains(&state.self_endpoint) {
            local_presence.push(state.self_endpoint.clone());
        }
        save_seeds_to_cache(&cache_file, &local_presence).await;

        // Découverte périodique des nouvelles instances locales démarrées sur la machine
        cycle = cycle.wrapping_add(1);
        if cycle % 3 == 0 {
            discover_local_machine_nodes(&state).await;
        }

        // Découverte continue (gossip) auprès d'un échantillon de pairs actifs
        let sample_targets: Vec<String> = healthy_endpoints.iter().take(3).cloned().collect();
        for target in sample_targets {
            tokio::spawn(discover_peers_from(state.clone(), target));
        }

        // Rétablissement automatique si le nœud est totalement isolé
        if healthy_endpoints.is_empty() {
            for endpoint in &bootstrap_peers {
                tokio::spawn(connect_to_peer(state.clone(), endpoint.clone()));
            }
        }
    }
}

fn connect_to_peer(
    state: NodeState,
    target_endpoint: String,
) -> Pin<Box<dyn Future<Output = ()> + Send>> {
    Box::pin(async move {
    let normalized_target = target_endpoint.trim_end_matches('/');
    if normalized_target.is_empty() || normalized_target == state.self_endpoint {
        return;
    }

    // Évite d'initier une négociation si le pair est déjà connu
    {
        let peers = state.peers.read().await;
        if peers.values().any(|p| p.endpoint == normalized_target) {
            return;
        }
    }

    let handshake_url = format!("{}/handshake", normalized_target);
    let req = HandshakeRequest {
        id: state.id,
        endpoint: state.self_endpoint.clone(),
    };

    match state.http_client.post(&handshake_url).json(&req).send().await {
        Ok(res) if res.status().is_success() => {
            if let Ok(body) = res.json::<HandshakeResponse>().await {
                if body.accepted {
                    let peers_to_discover: Vec<String> = {
                        let mut peers = state.peers.write().await;
                        peers.insert(
                            body.id,
                            PeerInfo {
                                id: body.id,
                                endpoint: normalized_target.to_string(),
                                reputation: PeerReputation {
                                    trust: 1.0,
                                    suspicion: 0.0,
                                    last_seen: Utc::now(),
                                    interactions_count: 0,
                                },
                            },
                        );

                        let registered_endpoints: HashSet<String> =
                            peers.values().map(|p| p.endpoint.clone()).collect();

                        body.known_peers
                            .into_iter()
                            .map(|ep| ep.trim_end_matches('/').to_string())
                            .filter(|ep| {
                                !ep.is_empty()
                                    && ep != &state.self_endpoint
                                    && !registered_endpoints.contains(ep)
                            })
                            .collect()
                    };

                    info!(remote_peer_id = %body.id, "Connexion établie avec succès");

                    // Découverte récursive des pairs retournés par la réponse de poignée de main
                    for peer_endpoint in peers_to_discover {
                        tokio::spawn(connect_to_peer(state.clone(), peer_endpoint));
                    }
                }
            }
        }
        Ok(res) => warn!(status = %res.status(), %target_endpoint, "Négociation refusée"),
        Err(err) => {
            warn!(%err, %target_endpoint, "Impossible de joindre le pair");
            if let Some(port) = extract_local_port(normalized_target) {
                let stale_cache = format!("peers_cache_{port}.json");
                let _ = tokio::fs::remove_file(&stale_cache).await;
            }
        }
    }
    })
}

async fn discover_peers_from(state: NodeState, target_endpoint: String) {
    let url = format!("{}/peers", target_endpoint.trim_end_matches('/'));
    if let Ok(res) = state.http_client.get(&url).send().await {
        if res.status().is_success() {
            if let Ok(remote_peers) = res.json::<Vec<PeerInfo>>().await {
                let to_connect: Vec<String> = {
                    let peers = state.peers.read().await;
                    let known: HashSet<String> =
                        peers.values().map(|p| p.endpoint.clone()).collect();
                    remote_peers
                        .into_iter()
                        .map(|p| p.endpoint.trim_end_matches('/').to_string())
                        .filter(|ep| {
                            !ep.is_empty() && ep != &state.self_endpoint && !known.contains(ep)
                        })
                        .collect()
                };

                for endpoint in to_connect {
                    tokio::spawn(connect_to_peer(state.clone(), endpoint));
                }
            }
        }
    }
}

async fn load_cached_seeds(
    cache_file: &str,
    self_endpoint: &str,
    bootstrap_peers: Vec<String>,
) -> Vec<String> {
    let mut seed_set: HashSet<String> = bootstrap_peers.into_iter().collect();

    // Découverte des instances locales actives via leurs balises de présence
    if let Ok(mut dir) = tokio::fs::read_dir(".").await {
        while let Ok(Some(entry)) = dir.next_entry().await {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("peers_cache_") && name.ends_with(".json") {
                if let Ok(content) = tokio::fs::read_to_string(entry.path()).await {
                    if let Ok(cached) = serde_json::from_str::<Vec<String>>(&content) {
                        for ep in cached {
                            let normalized = ep.trim_end_matches('/').to_string();
                            if !normalized.is_empty() && normalized != self_endpoint {
                                seed_set.insert(normalized);
                            }
                        }
                    }
                }
            }
        }
    }

    if let Ok(content) = tokio::fs::read_to_string(cache_file).await {
        if let Ok(cached_seeds) = serde_json::from_str::<Vec<String>>(&content) {
            info!(count = cached_seeds.len(), %cache_file, "Seeds restaurées depuis le cache local");
            for seed in cached_seeds {
                let normalized = seed.trim_end_matches('/').to_string();
                if !normalized.is_empty() && normalized != self_endpoint {
                    seed_set.insert(normalized);
                }
            }
        }
    }

    seed_set.into_iter().collect()
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

fn extract_local_port(endpoint: &str) -> Option<u16> {
    let url = reqwest::Url::parse(endpoint).ok()?;
    if url.host_str() == Some("127.0.0.1") || url.host_str() == Some("localhost") {
        url.port()
    } else {
        None
    }
}

async fn discover_local_machine_nodes(state: &NodeState) {
    if let Ok(mut dir) = tokio::fs::read_dir(".").await {
        let known_endpoints: HashSet<String> = {
            let peers = state.peers.read().await;
            peers.values().map(|p| p.endpoint.clone()).collect()
        };

        while let Ok(Some(entry)) = dir.next_entry().await {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("peers_cache_") && name.ends_with(".json") {
                if let Ok(content) = tokio::fs::read_to_string(entry.path()).await {
                    if let Ok(endpoints) = serde_json::from_str::<Vec<String>>(&content) {
                        for ep in endpoints {
                            let normalized = ep.trim_end_matches('/').to_string();
                            if !normalized.is_empty()
                                && normalized != state.self_endpoint
                                && !known_endpoints.contains(&normalized)
                            {
                                tokio::spawn(connect_to_peer(state.clone(), normalized));
                            }
                        }
                    }
                }
            }
        }
    }
}

async fn save_seeds_to_cache(cache_file: &str, endpoints: &[String]) {
    if endpoints.is_empty() {
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(endpoints) {
        if let Err(err) = tokio::fs::write(cache_file, json).await {
            warn!(%err, %cache_file, "Impossible de sauvegarder le cache des pairs");
        }
    }
}