pub mod config;
pub mod gpu;
pub mod manager;
pub mod process;
pub mod proxy;
pub mod sessions;

use anyhow::Result;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

use crate::config::AppConfig;
use crate::manager::BackendManager;
use crate::proxy::build_router;

/// Start the embedded Axum HTTP proxy server until shutdown signal completes.
pub async fn serve_proxy(
    manager: Arc<BackendManager>,
    ui_index_path: Option<PathBuf>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<()> {
    manager.spawn_watchdogs();
    if manager.config.server.auto_load_on_startup {
        let _ = manager.load(None, true, None).await;
    }

    let addr: SocketAddr = format!(
        "{}:{}",
        manager.config.server.proxy_host, manager.config.server.proxy_port
    )
    .parse()?;

    let router = build_router(manager.clone(), ui_index_path);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("llamasmores proxy listening on http://{addr}");

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await?;

    manager.shutdown().await;
    Ok(())
}

pub fn load_config(path: &std::path::Path) -> Result<AppConfig> {
    AppConfig::load_from_file(path)
}
