pub mod data_editor;
pub mod dinov2;
pub mod hub;
pub mod llm;
pub mod llm_rules;
pub mod onair;
pub mod rigging;
pub mod triposr;
pub mod tsr;
mod model;
mod node;
pub mod peer;
pub mod ui;

use clap::Parser;
use std::net::SocketAddr;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(author, version, about = "Nœud P2P décentralisé avec négociation par confiance")]
struct Cli {
    #[arg(short, long)]
    listen: Option<SocketAddr>,

    #[arg(short, long)]
    public_endpoint: Option<String>,

    #[arg(short, long, value_delimiter = ',')]
    bootstrap: Vec<String>,

    #[arg(long)]
    cache_file: Option<String>,

    #[arg(long)]
    cert: Option<String>,

    #[arg(long)]
    key: Option<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Enregistre ring comme fournisseur cryptographique par défaut pour le processus
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    // Démarrage initial des services réseau dans l'environnement asynchrone
    let node_handle = rt.block_on(async {
        node::P2pNode::start(
            cli.listen,
            cli.public_endpoint,
            cli.bootstrap,
            cli.cache_file,
            cli.cert,
            cli.key,
        )
        .await
    })?;

    // Lancement de l'UI sur le thread principal avec le contexte du runtime actif
    let ui_res = {
        let _runtime_guard = rt.enter();
        ui::run_ui(
            node_handle.state.peers.clone(),
            node_handle.state.id,
            node_handle.state.self_endpoint.clone(),
            node_handle.state.received_messages.clone(),
        )
    };

    // Nettoyage et extinction après fermeture de la fenêtre
    rt.block_on(async move {
        node_handle.shutdown_handle.graceful_shutdown(Some(std::time::Duration::from_secs(2)));
        node_handle.quic_endpoint.close(0u32.into(), b"shutdown");
        let _ = tokio::fs::remove_file(&node_handle.cache_path).await;
    });

    if let Err(err) = ui_res {
        tracing::error!(%err, "Erreur survenue dans l'interface graphique");
    }

    Ok(())
}