use anyhow::Result;
use llamasmores_core::config::AppConfig;
use llamasmores_core::manager::BackendManager;
use llamasmores_core::serve_proxy;
use std::path::PathBuf;
use tracing::info;

fn find_config_path() -> PathBuf {
    if let Some(arg) = std::env::args().nth(1) {
        return PathBuf::from(arg);
    }
    if let Ok(env_p) = std::env::var("LLAMASMORES_CONFIG") {
        return PathBuf::from(env_p);
    }
    PathBuf::from("llamasmores.toml")
}

fn find_ui_index(cfg_path: &std::path::Path) -> Option<PathBuf> {
    let base = cfg_path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let candidates = [base.join("ui/index.html"), PathBuf::from("ui/index.html")];
    candidates.into_iter().find(|p| p.is_file())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "llamasmores_core=info,llamasmores_daemon=info".into()),
        )
        .init();

    let cfg_path = find_config_path();
    info!("Loading config from {}", cfg_path.display());
    let cfg = AppConfig::load_from_file(&cfg_path)?;
    let ui_index = find_ui_index(&cfg_path);
    let manager = BackendManager::new(cfg);

    serve_proxy(manager, ui_index, shutdown_signal()).await
}
