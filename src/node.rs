use crate::model::{
    compute_protocol_state_hash, solve_handshake_pow, verify_handshake_pow, DirectMessage,
    DisconnectRequest, HandshakeRequest, HandshakeResponse, MessagePriority, MultiverseTrace,
    NetworkStats, OutgoingMessageRequest, PeerInfo, PeerReputation, PingRequest,
};
use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use chrono::Utc;
use http::header::ALT_SVC;
use http::HeaderValue;
use futures::stream::{self, StreamExt};
use std::{
    collections::{HashMap, HashSet},
    future::Future,
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};
use tokio::sync::RwLock;
use tracing::{error, info, warn};
use uuid::Uuid;

pub const MAX_SUSPICION_THRESHOLD: f32 = 5.0;
pub const TRUST_INCREMENT: f32 = 0.5;
pub const SUSPICION_INCREMENT: f32 = 1.5;
const MAX_GOSSIP_FANOUT: usize = 5;
const MAX_DISCOVERY_DEPTH: u8 = 3;
const MAX_ACTIVE_PEERS: usize = 200;
const MIN_CONFIDENT_TRUST: f32 = 2.0;

#[derive(Debug)]
pub struct MessageRegulator {
    last_reset: std::sync::Mutex<std::time::Instant>,
    counts: [AtomicU64; 4],
}

impl MessageRegulator {
    pub fn new() -> Self {
        Self {
            last_reset: std::sync::Mutex::new(std::time::Instant::now()),
            counts: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    pub fn acquire_permit(&self, priority: MessagePriority) -> bool {
        let max_per_second = match priority {
            MessagePriority::Low => 6,
            MessagePriority::Normal => 18,
            MessagePriority::High => 45,
            MessagePriority::Critical => 150,
        };

        if let Ok(mut last) = self.last_reset.try_lock() {
            if last.elapsed() >= Duration::from_secs(1) {
                *last = std::time::Instant::now();
                for c in &self.counts {
                    c.store(0, Ordering::Relaxed);
                }
            }
        }

        let idx = priority as usize;
        let prev = self.counts[idx].fetch_add(1, Ordering::Relaxed);
        prev < max_per_second
    }
}

#[derive(Clone)]
pub struct NodeState {
    pub id: Uuid,
    pub self_endpoint: String,
    pub peers: Arc<RwLock<HashMap<Uuid, PeerInfo>>>,
    pub in_flight: Arc<std::sync::Mutex<HashSet<String>>>,
    pub seen_messages: Arc<std::sync::Mutex<HashSet<Uuid>>>,
    pub http_client: reqwest::Client,
    pub received_messages: Arc<tokio::sync::RwLock<Vec<DirectMessage>>>,
    pub regulator: Arc<MessageRegulator>,
}

pub struct NodeHandle {
    pub state: NodeState,
    pub shutdown_handle: axum_server::Handle<SocketAddr>,
    pub quic_endpoint: quinn::Endpoint,
    pub cache_path: String,
}

pub struct P2pNode;

struct InFlightGuard {
    in_flight: Arc<std::sync::Mutex<HashSet<String>>>,
    target: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = self.in_flight.lock() {
            set.remove(&self.target);
        }
    }
}

impl P2pNode {
    pub async fn start(
        addr: Option<SocketAddr>,
        public_endpoint: Option<String>,
        mut bootstrap_peers: Vec<String>,
        cache_file: Option<String>,
        cert_path: Option<String>,
        key_path: Option<String>,
    ) -> Result<NodeHandle, Box<dyn std::error::Error>> {
        let (std_listener, local_addr) = match addr {
            Some(specified) => {
                let listener = std::net::TcpListener::bind(specified)?;
                let local_addr = listener.local_addr()?;
                (listener, local_addr)
            }
            None => {
                let default_addr: SocketAddr = "127.0.0.1:8080".parse()?;
                match std::net::TcpListener::bind(default_addr) {
                    Ok(listener) => {
                        let local_addr = listener.local_addr()?;
                        (listener, local_addr)
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                        let fallback_addr: SocketAddr = "127.0.0.1:0".parse()?;
                        let listener = std::net::TcpListener::bind(fallback_addr)?;
                        let local_addr = listener.local_addr()?;
                        warn!(
                            fallback_port = local_addr.port(),
                            "Port 8080 occupé, attribution automatique d'un port disponible"
                        );
                        if bootstrap_peers.is_empty() {
                            bootstrap_peers.push("https://127.0.0.1:8080".to_string());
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
            format!("https://{host}:{}", local_addr.port())
        });

        let (rustls_config, cert_pem, key_pem) =
            resolve_or_generate_tls_config(cert_path, key_path, &local_addr).await?;

        let cache_path = cache_file.unwrap_or_else(|| format!("peers_cache_{}.json", local_addr.port()));

        // Enregistrement initial de l'instance locale pour que les pairs locaux la découvrent
        save_seeds_to_cache(&cache_path, &[resolved_endpoint.clone()]).await;

        let initial_seeds = load_cached_seeds(&cache_path, &resolved_endpoint, bootstrap_peers).await;

        let quic_config = create_quic_server_config(&cert_pem, &key_pem)?;
        let quic_endpoint = quinn::Endpoint::server(quic_config, local_addr)?;
        info!(listen_addr = %local_addr, "Serveur HTTP/3 et QUIC initialisé sur UDP");

        let state = NodeState {
            id: Uuid::new_v4(),
            self_endpoint: resolved_endpoint.trim_end_matches('/').to_string(),
            peers: Arc::new(RwLock::new(HashMap::new())),
            in_flight: Arc::new(std::sync::Mutex::new(HashSet::new())),
            seen_messages: Arc::new(std::sync::Mutex::new(HashSet::new())),
            received_messages: Arc::new(tokio::sync::RwLock::new(Vec::new())),
            regulator: Arc::new(MessageRegulator::new()),
            http_client: reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .connect_timeout(Duration::from_secs(2))
                .danger_accept_invalid_certs(true)
                .tcp_keepalive(Duration::from_secs(60))
                .build()?,
        };

        // Tâche de fond pour entretenir le réseau (ping, ajustement de réputation, découverte)
        let background_state = state.clone();
        let background_cache_path = cache_path.clone();
        tokio::spawn(async move {
            discover_local_machine_nodes(&background_state).await;
            background_maintenance_loop(background_state, initial_seeds, background_cache_path).await;
        });

        let port = local_addr.port();
        let app = Router::new()
            .route("/handshake", post(handle_handshake))
            .route("/ping", post(handle_ping))
            .route("/disconnect", post(handle_disconnect))
            .route("/message", post(handle_message))
            .route("/peers", get(handle_get_peers))
            .route("/stats", get(handle_stats))
            .route("/broadcast", post(handle_broadcast))
            .layer(axum::middleware::from_fn(move |req: axum::extract::Request, next: axum::middleware::Next| {
                let alt_svc = format!("h3=\":{port}\"; ma=2592000");
                async move {
                    let mut res = next.run(req).await;
                    if let Ok(val) = HeaderValue::from_str(&alt_svc) {
                        res.headers_mut().insert(ALT_SVC, val);
                    }
                    res
                }
            }))
            .with_state(state.clone());

        let quic_app = app.clone();
        let quic_server_endpoint = quic_endpoint.clone();
        tokio::spawn(async move {
            run_quic_http3_server(quic_server_endpoint, quic_app).await;
        });

        info!(node_id = %state.id, listen_addr = %local_addr, endpoint = %state.self_endpoint, "Nœud P2P démarré en HTTPS/TLS");
        std_listener.set_nonblocking(true)?;

        let handle = axum_server::Handle::new();
        let shutdown_handle = handle.clone();
        let quic_shutdown_endpoint = quic_endpoint.clone();
        let shutdown_state = state.clone();
        tokio::spawn(async move {
            shutdown_signal().await;
            broadcast_disconnect(&shutdown_state).await;
            shutdown_handle.graceful_shutdown(Some(Duration::from_secs(2)));
            quic_shutdown_endpoint.close(0u32.into(), b"shutdown");
        });

        let server = axum_server::from_tcp_rustls(std_listener, rustls_config)?
            .handle(handle.clone());
        tokio::spawn(async move {
            if let Err(err) = server.serve(app.into_make_service()).await {
                error!(%err, "Erreur du serveur HTTP/TLS");
            }
        });

        Ok(NodeHandle {
            state,
            shutdown_handle: handle,
            quic_endpoint,
            cache_path,
        })
    }

    #[allow(dead_code)]
    pub async fn run(
        addr: Option<SocketAddr>,
        public_endpoint: Option<String>,
        bootstrap_peers: Vec<String>,
        cache_file: Option<String>,
        cert_path: Option<String>,
        key_path: Option<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let handle = Self::start(addr, public_endpoint, bootstrap_peers, cache_file, cert_path, key_path).await?;
        shutdown_signal().await;
        broadcast_disconnect(&handle.state).await;
        handle.shutdown_handle.graceful_shutdown(Some(Duration::from_secs(2)));
        handle.quic_endpoint.close(0u32.into(), b"shutdown");
        let _ = tokio::fs::remove_file(&handle.cache_path).await;
        Ok(())
    }
}

async fn handle_handshake(
    State(state): State<NodeState>,
    Json(payload): Json<HandshakeRequest>,
) -> (StatusCode, Json<HandshakeResponse>) {
    let normalized_endpoint = payload.endpoint.trim_end_matches('/').to_string();
    if payload.id == state.id || is_self_endpoint(&state.self_endpoint, &normalized_endpoint) {
        return (
            StatusCode::BAD_REQUEST,
            Json(HandshakeResponse {
                id: state.id,
                accepted: false,
                known_peers: vec![],
                username: None,
                auth_token: None,
                nonce: 0,
                genesis_hash: [0u8; 32],
            }),
        );
    }

    // Vérification mathématique stricte de la preuve de travail et du protocole
    if !verify_handshake_pow(&payload.id, &normalized_endpoint, payload.nonce, payload.genesis_hash) {
        warn!(peer_id = %payload.id, endpoint = %normalized_endpoint, "Poignée de main rejetée : preuve mathématique invalide ou protocole incompatible");
        return (
            StatusCode::UNAUTHORIZED,
            Json(HandshakeResponse {
                id: state.id,
                accepted: false,
                known_peers: vec![],
                username: None,
                auth_token: None,
                nonce: 0,
                genesis_hash: [0u8; 32],
            }),
        );
    }

    let session_token = Uuid::new_v4().to_string();
    let local_user = std::fs::read_to_string("local_username.txt")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut peers = state.peers.write().await;

    // Contrôle de saturation : protection contre l'explosion du nombre de pairs
    if !peers.contains_key(&payload.id) && peers.len() >= MAX_ACTIVE_PEERS {
        // Recherche d'un pair non-confidentiel (faible confiance) à évincer
        let evictable_id = peers
            .iter()
            .filter(|(_, info)| info.reputation.trust < MIN_CONFIDENT_TRUST)
            .min_by(|a, b| {
                a.1.reputation.trust
                    .partial_cmp(&b.1.reputation.trust)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.reputation.last_seen.cmp(&b.1.reputation.last_seen))
            })
            .map(|(id, _)| *id);

        if let Some(to_evict) = evictable_id {
            peers.remove(&to_evict);
            warn!(evicted_peer_id = %to_evict, "Capacité maximale atteinte : éviction d'un pair peu fiable");
        } else {
            // La table est remplie de confident ones : redirection du pair vers d'autres nœuds
            let redirect_endpoints: Vec<String> = peers
                .values()
                .filter(|p| p.endpoint != state.self_endpoint && p.reputation.suspicion < MAX_SUSPICION_THRESHOLD)
                .take(MAX_GOSSIP_FANOUT)
                .map(|p| p.endpoint.clone())
                .collect();
            drop(peers);

            warn!(peer_id = %payload.id, "Table saturée de pairs de confiance : redirection");
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(HandshakeResponse {
                    id: state.id,
                    accepted: false,
                    known_peers: redirect_endpoints,
                    username: None,
                    auth_token: None,
                    nonce: 0,
                    genesis_hash: [0u8; 32],
                }),
            );
        }
    }

    let entry = peers.entry(payload.id).or_insert_with(|| PeerInfo {
        incoming_sequence: 0,
        incoming_state_hash: payload.genesis_hash,
        id: payload.id,
        endpoint: normalized_endpoint.clone(),
        reputation: PeerReputation {
            trust: 1.0,
            suspicion: 0.0,
            last_seen: Utc::now(),
            interactions_count: 0,
        },
        username: payload.username.clone(),
        outgoing_token: payload.auth_token.clone(),
        incoming_token: Some(session_token.clone()),
        multiverse: MultiverseTrace {
            first_contact: Utc::now(),
            ..Default::default()
        },
        outgoing_sequence: 0,
        outgoing_state_hash: [0u8; 32],
    });

    entry.endpoint = normalized_endpoint;
    if payload.username.is_some() {
        entry.username = payload.username;
    }
    if payload.auth_token.is_some() {
        entry.outgoing_token = payload.auth_token;
    }
    entry.incoming_token = Some(session_token.clone());
    entry.incoming_sequence = 0;
    entry.incoming_state_hash = payload.genesis_hash;
    if entry.reputation.suspicion >= MAX_SUSPICION_THRESHOLD {
        warn!(peer_id = %payload.id, "Négociation refusée : pair suspect");
        return (
            StatusCode::FORBIDDEN,
            Json(HandshakeResponse {
                id: state.id,
                accepted: false,
                known_peers: vec![],
                username: None,
                auth_token: None,
                nonce: 0,
                genesis_hash: [0u8; 32],
            }),
        );
    }

    entry.reputation.trust += TRUST_INCREMENT;
    entry.reputation.last_seen = Utc::now();
    let current_trust = entry.reputation.trust;

    let (resp_nonce, resp_genesis_hash) = solve_handshake_pow(&state.id, &state.self_endpoint);
    entry.outgoing_sequence = 0;
    entry.outgoing_state_hash = resp_genesis_hash;
    let known_endpoints: Vec<String> = peers
        .values()
        .filter(|p| {
            p.id != payload.id
                && p.endpoint != state.self_endpoint
                && p.reputation.suspicion < MAX_SUSPICION_THRESHOLD
        })
        .take(10)
        .map(|p| p.endpoint.clone())
        .collect();
    drop(peers);

    info!(peer_id = %payload.id, trust = current_trust, "Poignée de main acceptée");
    (
        StatusCode::OK,
        Json(HandshakeResponse {
            id: state.id,
            accepted: true,
            known_peers: known_endpoints,
            username: local_user,
            auth_token: Some(session_token),
            nonce: resp_nonce,
            genesis_hash: resp_genesis_hash,
        }),
    )
}

async fn handle_disconnect(
    State(state): State<NodeState>,
    Json(payload): Json<DisconnectRequest>,
) -> StatusCode {
    let mut peers = state.peers.write().await;
    if let Some(peer) = peers.remove(&payload.id) {
        info!(peer_id = %payload.id, endpoint = %peer.endpoint, "Pair déconnecté explicitement");
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }
}

async fn broadcast_disconnect(state: &NodeState) {
    let peers_snapshot: Vec<(String, Option<String>)> = {
        let peers = state.peers.read().await;
        peers.values().map(|p| (p.endpoint.clone(), p.outgoing_token.clone())).collect()
    };
    let client = state.http_client.clone();
    let my_id = state.id;
    let futures = peers_snapshot.into_iter().map(|(endpoint, token)| {
        let client = client.clone();
        async move {
            let url = format!("{}/disconnect", endpoint.trim_end_matches('/'));
            let req = DisconnectRequest { id: my_id, auth_token: token };
            let _ = client.post(&url).json(&req).timeout(Duration::from_millis(800)).send().await;
        }
    });
    futures::future::join_all(futures).await;
}

async fn handle_ping(State(state): State<NodeState>, Json(payload): Json<PingRequest>) -> StatusCode {
    let mut peers = state.peers.write().await;
    if let Some(peer) = peers.get_mut(&payload.id) {
        if peer.reputation.suspicion >= MAX_SUSPICION_THRESHOLD {
            return StatusCode::FORBIDDEN;
        }
        if peer.incoming_token.is_some() && peer.incoming_token != payload.auth_token {
            warn!(peer_id = %payload.id, "Ping rejeté : jeton d'authentification invalide");
            peer.reputation.suspicion += SUSPICION_INCREMENT;
            return StatusCode::UNAUTHORIZED;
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
    if !state.regulator.acquire_permit(msg.priority) {
        warn!(sender_id = %msg.sender_id, priority = ?msg.priority, "Message rejeté : régulation de trafic activée");
        return StatusCode::TOO_MANY_REQUESTS;
    }

    // Déduplication des messages pour prévenir les boucles de relayage
    {
        let mut seen = match state.seen_messages.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !seen.insert(msg.id) {
            return StatusCode::OK;
        }
        if seen.len() > 10_000 {
            seen.clear();
        }
    }

    let mut peers = state.peers.write().await;
    if let Some(peer) = peers.get_mut(&msg.sender_id) {
        if peer.reputation.suspicion >= MAX_SUSPICION_THRESHOLD {
            warn!(sender_id = %msg.sender_id, "Message rejeté : expéditeur suspect");
            return StatusCode::FORBIDDEN;
        }
        if peer.incoming_token.is_some() && peer.incoming_token != msg.auth_token {
            warn!(sender_id = %msg.sender_id, "Message rejeté : jeton d'authentification invalide");
            peer.reputation.suspicion += SUSPICION_INCREMENT;
            return StatusCode::UNAUTHORIZED;
        }

        // Vérification mathématique de la transition d'état et de la séquence
        let expected_sequence = peer.incoming_sequence + 1;
        if msg.sequence != expected_sequence {
            warn!(
                sender_id = %msg.sender_id,
                received_seq = msg.sequence,
                expected_seq = expected_sequence,
                "Violation de transition d'état : séquence discontinue"
            );
            peer.reputation.suspicion += SUSPICION_INCREMENT * 1.5;
            return StatusCode::FORBIDDEN;
        }

        let content_str = serde_json::to_string(&msg.content).unwrap_or_default();
        let expected_hash = compute_protocol_state_hash(
            &peer.incoming_state_hash,
            &msg.sender_id,
            msg.sequence,
            &msg.channel,
            &content_str,
        );

        if msg.state_proof != expected_hash {
            warn!(
                sender_id = %msg.sender_id,
                sequence = msg.sequence,
                "Violation de transition d'état : preuve cryptographique invalide"
            );
            peer.reputation.suspicion += SUSPICION_INCREMENT * 2.0;
            return StatusCode::UNAUTHORIZED;
        }
        peer.reputation.trust += TRUST_INCREMENT;
        peer.incoming_sequence = msg.sequence;
        peer.incoming_state_hash = msg.state_proof;
        if msg.channel == "identity_sync" {
            if let Some(uname) = msg.content.get("username").and_then(|v| v.as_str()) {
                peer.username = Some(uname.to_string());
            }
        }
        state.received_messages.write().await.push(msg.clone());
        info!(
            sender_id = %msg.sender_id,
            message_id = %msg.id,
            channel = %msg.channel,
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

async fn handle_stats(State(state): State<NodeState>) -> Json<NetworkStats> {
    let peers = state.peers.read().await;
    let active_peers = peers
        .values()
        .filter(|p| p.reputation.suspicion < MAX_SUSPICION_THRESHOLD)
        .count();
    let total_known = peers.len();
    let estimated_network_size = if active_peers == 0 {
        1
    } else {
        (active_peers * MAX_GOSSIP_FANOUT).max(total_known + 1)
    };

    Json(NetworkStats {
        node_id: state.id,
        active_peers,
        total_known_endpoints: total_known,
        estimated_network_size,
        timestamp: Utc::now(),
    })
}

async fn handle_broadcast(
    State(state): State<NodeState>,
    Json(payload): Json<OutgoingMessageRequest>,
) -> (StatusCode, Json<serde_json::Value>) {
    if !state.regulator.acquire_permit(payload.priority) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(serde_json::json!({ "error": "rate_limited", "priority": payload.priority })),
        );
    }

    let fanout = match payload.priority {
        MessagePriority::Low => 2,
        MessagePriority::Normal => 3,
        MessagePriority::High | MessagePriority::Critical => MAX_GOSSIP_FANOUT,
    };
    let messages_to_dispatch: Vec<(Uuid, String, DirectMessage)> = {
        let mut peers = state.peers.write().await;
        let my_id = state.id;
        let ch = payload.channel.clone();
        let content = payload.content.clone();
        let content_str = serde_json::to_string(&content).unwrap_or_default();

        peers
            .iter_mut()
            .filter(|(_, p)| p.reputation.suspicion < MAX_SUSPICION_THRESHOLD)
            .take(fanout)
            .map(|(id, p)| {
                p.outgoing_sequence += 1;
                p.outgoing_state_hash = compute_protocol_state_hash(
                    &p.outgoing_state_hash,
                    &my_id,
                    p.outgoing_sequence,
                    &ch,
                    &content_str,
                );
                let msg = DirectMessage {
                    id: Uuid::new_v4(),
                    sender_id: my_id,
                    channel: ch.clone(),
                    content: content.clone(),
                    timestamp: Utc::now(),
                    auth_token: p.outgoing_token.clone(),
                    priority: payload.priority,
                    sequence: p.outgoing_sequence,
                    state_proof: p.outgoing_state_hash,
                };
                (*id, p.endpoint.clone(), msg)
            })
            .collect()
    };

    let total = messages_to_dispatch.len();
    let client = state.http_client.clone();

    let results = stream::iter(messages_to_dispatch)
        .map(|(id, endpoint, msg)| {
            let client = client.clone();
            async move {
                let url = format!("{}/message", endpoint);
                match client.post(&url).json(&msg).send().await {
                    Ok(res) if res.status().is_success() => Ok(id),
                    _ => Err(id),
                }
            }
        })
        .buffer_unordered(16)
        .collect::<Vec<Result<Uuid, Uuid>>>()
        .await;

    let delivered = results.iter().filter(|r| r.is_ok()).count();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "total_recipients": total,
            "delivered": delivered,
        })),
    )
}

async fn background_maintenance_loop(
    state: NodeState,
    bootstrap_peers: Vec<String>,
    cache_file: String,
) {
    // Phase initiale de raccordement aux nœuds d'amorce
    for endpoint in &bootstrap_peers {
        tokio::spawn(connect_to_peer(state.clone(), endpoint.clone(), MAX_DISCOVERY_DEPTH));
    }

    let mut interval = tokio::time::interval_at(
        tokio::time::Instant::now() + Duration::from_secs(5),
        Duration::from_secs(5),
    );
    let mut cycle: u64 = 0;
    loop {
        interval.tick().await;
        let now = Utc::now();
        let peers_snapshot: Vec<(Uuid, String, Option<String>)> = {
            let peers = state.peers.read().await;
            peers
                .iter()
                // Piggybacking : seuls les pairs inactifs depuis plus de 5s sont testés
                .filter(|(_, info)| (now - info.reputation.last_seen).num_seconds() >= 5)
                .map(|(id, info)| (*id, info.endpoint.clone(), info.outgoing_token.clone()))
                .collect()
        };

        // Envoi concurrent des pings avec mise à jour du score de suspicion
        let client = state.http_client.clone();
        let my_id = state.id;

        let ping_results = stream::iter(peers_snapshot)
            .map(|(id, endpoint, token)| {
                let client = client.clone();
                async move {
                    let ping_url = format!("{}/ping", endpoint);
                    let ping_body = PingRequest {
                        id: my_id,
                        auth_token: token,
                    };
                    let success = match client.post(&ping_url).json(&ping_body).send().await {
                        Ok(res) => res.status().is_success(),
                        Err(_) => false,
                    };
                    (id, success)
                }
            })
            .buffer_unordered(16)
            .collect::<Vec<(Uuid, bool)>>()
            .await;

        let healthy_endpoints: Vec<String> = {
            let mut peers = state.peers.write().await;
            for (id, success) in ping_results {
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

            // Retrait immédiat des pairs déconnectés ou suspects
            peers.retain(|id, info| {
                let is_connected = info.reputation.suspicion < MAX_SUSPICION_THRESHOLD;
                if !is_connected {
                    warn!(peer_id = %id, endpoint = %info.endpoint, "Pair déconnecté retiré de la table active");
                }
                is_connected
            });
            peers
                .values()
                .filter(|p| p.reputation.suspicion < MAX_SUSPICION_THRESHOLD)
                .map(|p| p.endpoint.clone())
                .collect()
        };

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
                tokio::spawn(connect_to_peer(state.clone(), endpoint.clone(), MAX_DISCOVERY_DEPTH));
            }
        }
    }
}

async fn resolve_or_generate_tls_config(
    cert_path: Option<String>,
    key_path: Option<String>,
    local_addr: &SocketAddr,
) -> Result<(axum_server::tls_rustls::RustlsConfig, Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
    if let (Some(cert), Some(key)) = (cert_path, key_path) {
        info!(%cert, %key, "Chargement du certificat TLS existant");
        let cert_pem = tokio::fs::read(&cert).await?;
        let key_pem = tokio::fs::read(&key).await?;
        let config = axum_server::tls_rustls::RustlsConfig::from_pem(cert_pem.clone(), key_pem.clone()).await?;
        return Ok((config, cert_pem, key_pem));
    }

    info!("Aucun certificat fourni : génération automatique d'un certificat auto-signé");
    let mut subject_alt_names = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        local_addr.ip().to_string(),
    ];
    subject_alt_names.dedup();

    let cert = rcgen::generate_simple_self_signed(subject_alt_names)?;
    let cert_pem = cert.cert.pem().into_bytes();
    let key_pem = cert.signing_key.serialize_pem().into_bytes();

    let config = axum_server::tls_rustls::RustlsConfig::from_pem(
        cert_pem.clone(),
        key_pem.clone(),
    )
    .await?;

    Ok((config, cert_pem, key_pem))
}

fn normalize_endpoint(endpoint: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("https://{rest}")
    } else {
        trimmed.to_string()
    }
}

fn is_self_endpoint(self_endpoint: &str, target_endpoint: &str) -> bool {
    let norm_self = normalize_endpoint(self_endpoint);
    let norm_target = normalize_endpoint(target_endpoint);
    if norm_self == norm_target {
        return true;
    }
    if let (Ok(u1), Ok(u2)) = (reqwest::Url::parse(&norm_self), reqwest::Url::parse(&norm_target)) {
        return u1.host_str() == u2.host_str() && u1.port() == u2.port();
    }
    false
}

fn create_quic_server_config(
    cert_pem: &[u8],
    key_pem: &[u8],
) -> Result<quinn::ServerConfig, Box<dyn std::error::Error>> {
    let certs: Vec<rustls::pki_types::CertificateDer<'static>> =
        rustls_pemfile::certs(&mut &cert_pem[..])
            .collect::<Result<Vec<_>, _>>()?;
    let key = rustls_pemfile::private_key(&mut &key_pem[..])?
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "Clé privée introuvable"))?;

    #[allow(deprecated)]
    let mut quic_tls_config = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)?;
    quic_tls_config.alpn_protocols = vec![b"h3".to_vec()];

    let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(Arc::new(quic_tls_config))?;
    let quic_config = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
    Ok(quic_config)
}

async fn run_quic_http3_server(endpoint: quinn::Endpoint, app: Router) {
    while let Some(incoming) = endpoint.accept().await {
        let app = app.clone();
        tokio::spawn(async move {
            match incoming.await {
                Ok(conn) => {
                    match h3::server::Connection::new(h3_quinn::Connection::new(conn)).await {
                        Ok(h3_conn) => {
                            handle_h3_connection(h3_conn, app).await;
                        }
                        Err(err) => {
                            tracing::debug!(%err, "Erreur d'initialisation de connexion HTTP/3");
                        }
                    }
                }
                Err(err) => {
                    tracing::debug!(%err, "Échec de poignée de main QUIC");
                }
            }
        });
    }
}

async fn handle_h3_connection(
    mut h3_conn: h3::server::Connection<h3_quinn::Connection, bytes::Bytes>,
    app: Router,
) {
    while let Ok(Some(resolver)) = h3_conn.accept().await {
        let app = app.clone();
        tokio::spawn(async move {
            let (req, mut stream) = match resolver.resolve_request().await {
                Ok(pair) => pair,
                Err(err) => {
                    tracing::debug!(%err, "Erreur lors de la résolution de la requête HTTP/3");
                    return;
                }
            };

            let (parts, _) = req.into_parts();
            let mut body_bytes = bytes::BytesMut::new();
            while let Ok(Some(mut chunk)) = stream.recv_data().await {
                use bytes::Buf;
                while chunk.has_remaining() {
                    let slice = chunk.copy_to_bytes(chunk.remaining());
                    body_bytes.extend_from_slice(&slice);
                }
            }

            let axum_req = http::Request::from_parts(parts, axum::body::Body::from(body_bytes.freeze()));
            let axum_res = match tower::ServiceExt::oneshot(app, axum_req).await {
                Ok(res) => res,
                Err(_) => return,
            };

            let (res_parts, res_body) = axum_res.into_parts();
            let h3_res = http::Response::from_parts(res_parts, ());

            if stream.send_response(h3_res).await.is_ok() {
                use http_body_util::BodyExt;
                let mut body = res_body;
                while let Some(Ok(frame)) = body.frame().await {
                    if let Some(data) = frame.data_ref() {
                        if stream.send_data(data.clone()).await.is_err() {
                            break;
                        }
                    }
                }
                let _ = stream.finish().await;
            }
        });
    }
}

fn connect_to_peer(
    state: NodeState,
    target_endpoint: String,
    depth: u8,
) -> Pin<Box<dyn Future<Output = ()> + Send>> {
    Box::pin(async move {
    let normalized_target = normalize_endpoint(&target_endpoint);
    if normalized_target.is_empty() || is_self_endpoint(&state.self_endpoint, &normalized_target) || depth == 0 {
        return;
    }

    // Évite d'initier une négociation si le pair est déjà connu ou en cours de négociation
    {
        let peers = state.peers.read().await;
        if peers.values().any(|p| normalize_endpoint(&p.endpoint) == normalized_target) {
            return;
        }
    }

    {
        let mut in_flight = match state.in_flight.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !in_flight.insert(normalized_target.clone()) {
            return;
        }
    }

    let _guard = InFlightGuard { in_flight: state.in_flight.clone(), target: normalized_target.clone() };

    let local_user = std::fs::read_to_string("local_username.txt")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let outgoing_secret = Uuid::new_v4().to_string();
    let (my_nonce, my_genesis_hash) = solve_handshake_pow(&state.id, &state.self_endpoint);
    let handshake_url = format!("{}/handshake", normalized_target);
    let req = HandshakeRequest {
        id: state.id,
        endpoint: state.self_endpoint.clone(),
        username: local_user,
        auth_token: Some(outgoing_secret.clone()),
        priority: MessagePriority::Critical,
        nonce: my_nonce,
        genesis_hash: my_genesis_hash,
    };

    match state.http_client.post(&handshake_url).json(&req).send().await {
        Ok(res) if res.status().is_success() => {
            if let Ok(body) = res.json::<HandshakeResponse>().await {
                if body.accepted {
                    if !verify_handshake_pow(&body.id, &normalized_target, body.nonce, body.genesis_hash) {
                        warn!(remote_peer_id = %body.id, "Réponse de poignée de main rejetée : preuve mathématique invalide");
                        return;
                    }

                    let peers_to_discover: Vec<String> = {
                        let mut peers = state.peers.write().await;
                        peers.insert(
                            body.id,
                            PeerInfo {
                                incoming_sequence: 0,
                                incoming_state_hash: body.genesis_hash,
                                id: body.id,
                                endpoint: normalized_target.to_string(),
                                reputation: PeerReputation {
                                    trust: 1.0,
                                    suspicion: 0.0,
                                    last_seen: Utc::now(),
                                    interactions_count: 0,
                                },
                                username: body.username,
                                outgoing_token: body.auth_token,
                                incoming_token: Some(outgoing_secret),
                                multiverse: MultiverseTrace {
                                    first_contact: Utc::now(),
                                    ..Default::default()
                                },
                                outgoing_sequence: 0,
                                outgoing_state_hash: my_genesis_hash,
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
                            .take(MAX_GOSSIP_FANOUT)
                            .collect()
                    };

                    info!(remote_peer_id = %body.id, "Connexion établie avec succès");

                    // Découverte récursive bornée par la profondeur
                    for peer_endpoint in peers_to_discover {
                        tokio::spawn(connect_to_peer(state.clone(), peer_endpoint, depth - 1));
                    }
                }
            }
        }
        Ok(res) if res.status() == reqwest::StatusCode::TOO_MANY_REQUESTS => {
            if let Ok(body) = res.json::<HandshakeResponse>().await {
                info!(%target_endpoint, count = body.known_peers.len(), "Nœud saturé : exploitation des pairs redirigés");
                if depth > 0 {
                    for peer_endpoint in body.known_peers.into_iter().take(MAX_GOSSIP_FANOUT) {
                        let ep = peer_endpoint.trim_end_matches('/').to_string();
                        if !ep.is_empty() && !is_self_endpoint(&state.self_endpoint, &ep) {
                            tokio::spawn(connect_to_peer(state.clone(), ep, depth - 1));
                        }
                    }
                }
            }
        }
        Ok(res) => warn!(status = %res.status(), %target_endpoint, "Négociation refusée"),
        Err(err) => {
            warn!(%err, %target_endpoint, "Impossible de joindre le pair");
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
                        .take(MAX_GOSSIP_FANOUT)
                        .collect()
                };

                for endpoint in to_connect {
                    tokio::spawn(connect_to_peer(state.clone(), endpoint, 1));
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
    let mut seed_set: HashSet<String> = bootstrap_peers
        .into_iter()
        .map(|ep| normalize_endpoint(&ep))
        .filter(|ep| !is_self_endpoint(self_endpoint, ep))
        .collect();

    // Découverte des instances locales actives via leurs balises de présence
    if let Ok(mut dir) = tokio::fs::read_dir(".").await {
        while let Ok(Some(entry)) = dir.next_entry().await {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("peers_cache_") && name.ends_with(".json") {
                if let Ok(content) = tokio::fs::read_to_string(entry.path()).await {
                    if let Ok(cached) = serde_json::from_str::<Vec<String>>(&content) {
                        for ep in cached {
                            let normalized = normalize_endpoint(&ep);
                            if !normalized.is_empty() && !is_self_endpoint(self_endpoint, &normalized) {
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
                let normalized = normalize_endpoint(&seed);
                if !normalized.is_empty() && !is_self_endpoint(self_endpoint, &normalized) {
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

async fn discover_local_machine_nodes(state: &NodeState) {
    if let Ok(mut dir) = tokio::fs::read_dir(".").await {
        let known_endpoints: HashSet<String> = {
            let peers = state.peers.read().await;
            peers.values().map(|p| normalize_endpoint(&p.endpoint)).collect()
        };

        while let Ok(Some(entry)) = dir.next_entry().await {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("peers_cache_") && name.ends_with(".json") {
                if let Ok(content) = tokio::fs::read_to_string(entry.path()).await {
                    if let Ok(endpoints) = serde_json::from_str::<Vec<String>>(&content) {
                        for ep in endpoints {
                            let normalized = normalize_endpoint(&ep);
                            if !normalized.is_empty()
                                && !is_self_endpoint(&state.self_endpoint, &normalized)
                                && !known_endpoints.contains(&normalized)
                            {
                                tokio::spawn(connect_to_peer(state.clone(), normalized, 1));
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