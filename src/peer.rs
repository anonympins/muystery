use crate::model::{HeartbeatRequest, MessagePayload, RegisterRequest};
use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use chrono::Utc;
use std::{net::SocketAddr, sync::Arc, time::Duration};
use tokio::time::sleep;
use tracing::{error, info, warn};
use uuid::Uuid;

#[derive(Clone)]
pub struct PeerNode {
    pub id: Uuid,
    pub hub_url: String,
    pub self_endpoint: String,
    pub http_client: reqwest::Client,
}

impl PeerNode {
    pub async fn run(
        addr: SocketAddr,
        hub_url: String,
        self_endpoint: String,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let node = Arc::new(Self {
            id: Uuid::new_v4(),
            hub_url: hub_url.trim_end_matches('/').to_string(),
            self_endpoint,
            http_client: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .http2_prior_knowledge()
                .tcp_keepalive(Duration::from_secs(60))
                .build()?,
        });

        // Boucle d'enregistrement et de heartbeat résiliente
        let heartbeat_node = node.clone();
        tokio::spawn(async move {
            heartbeat_node.run_registration_and_heartbeats().await;
        });

        let app = Router::new()
            .route("/inbox", post(receive_message))
            .with_state(node.clone());

        let listener = tokio::net::TcpListener::bind(addr).await?;
        info!(peer_id = %node.id, listen_addr = %addr, "Pair démarré");
        axum::serve(listener, app).await?;
        Ok(())
    }

    async fn run_registration_and_heartbeats(&self) {
        loop {
            let reg_req = RegisterRequest {
                id: self.id,
                endpoint: self.self_endpoint.clone(),
            };

            let reg_url = format!("{}/register", self.hub_url);
            match self.http_client.post(&reg_url).json(&reg_req).send().await {
                Ok(res) if res.status().is_success() => {
                    info!("Enregistrement réussi auprès du hub");
                    break;
                }
                Ok(res) => warn!(status = %res.status(), "Refus d'enregistrement, nouvelle tentative..."),
                Err(err) => warn!(%err, "Hub inaccessible, reconnexion en cours..."),
            }
            sleep(Duration::from_secs(2)).await;
        }

        // Émission régulière du heartbeat
        let hb_url = format!("{}/heartbeat", self.hub_url);
        let hb_req = HeartbeatRequest { id: self.id };
        loop {
            sleep(Duration::from_secs(5)).await;
            if let Err(err) = self.http_client.post(&hb_url).json(&hb_req).send().await {
                error!(%err, "Échec de l'envoi du battement de cœur");
            }
        }
    }

    pub async fn send_message(
        &self,
        target_id: Option<Uuid>,
        content: serde_json::Value,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let message = MessagePayload {
            id: Uuid::new_v4(),
            sender_id: self.id,
            target_id,
            content,
            timestamp: Utc::now(),
        };

        let url = format!("{}/relay", self.hub_url);
        let res = self.http_client.post(&url).json(&message).send().await?;
        if res.status().is_success() {
            info!(msg_id = %message.id, "Message envoyé pour routage");
        } else {
            warn!(status = %res.status(), "Rejet du message par le hub");
        }
        Ok(())
    }
}

async fn receive_message(
    State(node): State<Arc<PeerNode>>,
    Json(message): Json<MessagePayload>,
) -> StatusCode {
    info!(
        local_peer_id = %node.id,
        sender_id = %message.sender_id,
        message_id = %message.id,
        content = %message.content,
        "Nouveau message reçu dans la boîte de réception"
    );
    StatusCode::OK
}