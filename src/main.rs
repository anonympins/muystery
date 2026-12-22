pub mod hub;
mod model;
mod node;
pub mod peer;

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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Enregistre ring comme fournisseur cryptographique par défaut pour le processus
    let _ = rustls::crypto::ring::default_provider().install_default();

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    node::P2pNode::run(
        cli.listen,
        cli.public_endpoint,
        cli.bootstrap,
        cli.cache_file,
        cli.cert,
        cli.key,
    )
    .await?;

    Ok(())
}