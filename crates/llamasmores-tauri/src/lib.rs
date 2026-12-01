use llamasmores_core::config::AppConfig;
use llamasmores_core::manager::BackendManager;
use llamasmores_core::serve_proxy;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, WindowEvent};
use tokio::sync::Notify;
use tracing::{error, info};

fn resolve_config_path() -> PathBuf {
    if let Ok(env_p) = std::env::var("LLAMASMORES_CONFIG") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return p;
        }
    }
    for candidate in [
        PathBuf::from("llamasmores.toml"),
        PathBuf::from("../llamasmores.toml"),
        PathBuf::from("../../llamasmores.toml"),
    ] {
        if candidate.is_file() {
            return candidate;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("llamasmores.toml");
            if p.is_file() {
                return p;
            }
        }
    }
    PathBuf::from("llamasmores.toml")
}

pub fn run() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "llamasmores_core=info,llamasmores_tauri=info".into()),
        )
        .init();

    let cfg_path = resolve_config_path();
    let cfg = AppConfig::load_from_file(&cfg_path)
        .unwrap_or_else(|e| panic!("Failed to load {}: {e}", cfg_path.display()));
    let ui_index = cfg_path
        .parent()
        .map(|d| d.join("ui/index.html"))
        .filter(|p| p.is_file());

    let model_list: Vec<(String, String)> = cfg
        .models
        .iter()
        .map(|(id, p)| (id.clone(), p.display_name.clone().unwrap_or_else(|| id.clone())))
        .collect();

    let backend_mgr = BackendManager::new(cfg);
    let shutdown_notify = Arc::new(Notify::new());
    let shutting_down = Arc::new(AtomicBool::new(false));

    // Launch embedded Axum HTTP proxy + watchdogs on a dedicated Tokio runtime.
    let rt = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to start Tokio runtime"),
    );

    {
        let mgr = backend_mgr.clone();
        let shut = shutdown_notify.clone();
        rt.spawn(async move {
            if let Err(e) = serve_proxy(mgr, ui_index, async move { shut.notified().await }).await {
                error!("Embedded proxy server exited with error: {e}");
            }
        });
    }

    let trigger_clean_exit = {
        let mgr = backend_mgr.clone();
        let rt = rt.clone();
        let shut = shutdown_notify.clone();
        let flag = shutting_down.clone();
        Arc::new(move |app_h: tauri::AppHandle| {
            if flag.swap(true, Ordering::SeqCst) {
                return;
            }
            info!("Shutting down LlamaSmores cleanly (saving session, flushing NVMe, stopping backend)...");
            let m = mgr.clone();
            let r = rt.clone();
            let s = shut.clone();
            std::thread::spawn(move || {
                r.block_on(async move {
                    m.shutdown().await;
                });
                s.notify_waiters();
                app_h.exit(0);
            });
        })
    };

    let mgr_for_tray = backend_mgr.clone();
    let rt_for_tray = rt.clone();
    let exit_for_tray = trigger_clean_exit.clone();
    let exit_for_sig = trigger_clean_exit.clone();
    let exit_for_win = trigger_clean_exit.clone();

    tauri::Builder::default()
        .setup(move |app| {
            // Also catch Ctrl+C / SIGTERM so terminal launches shut down just as cleanly.
            {
                let app_h_sig = app.handle().clone();
                let exit_sig = exit_for_sig.clone();
                rt_for_tray.spawn(async move {
                    let ctrl_c = async {
                        let _ = tokio::signal::ctrl_c().await;
                    };
                    #[cfg(unix)]
                    let terminate = async {
                        if let Ok(mut sig) = tokio::signal::unix::signal(
                            tokio::signal::unix::SignalKind::terminate(),
                        ) {
                            sig.recv().await;
                        }
                    };
                    #[cfg(not(unix))]
                    let terminate = std::future::pending::<()>();

                    tokio::select! {
                        _ = ctrl_c => {},
                        _ = terminate => {},
                    }
                    exit_sig(app_h_sig);
                });
            }

            let open_i = MenuItem::with_id(app, "open", "Open Dashboard", true, None::<&str>)?;
            let load_i = MenuItem::with_id(app, "load", "Load Default Model", true, None::<&str>)?;
            let unload_i = MenuItem::with_id(app, "unload", "Unload (Free VRAM)", true, None::<&str>)?;
            let flush_i = MenuItem::with_id(app, "flush", "Flush SHM -> NVMe", true, None::<&str>)?;
            let sep1 = PredefinedMenuItem::separator(app)?;
            let sep2 = PredefinedMenuItem::separator(app)?;
            let quit_i = MenuItem::with_id(app, "quit", "Quit LlamaSmores", true, None::<&str>)?;

            let mut model_items: Vec<MenuItem<tauri::Wry>> = Vec::new();
            for (id, label) in &model_list {
                model_items.push(MenuItem::with_id(
                    app,
                    format!("switch:{id}"),
                    label,
                    true,
                    None::<&str>,
                )?);
            }
            let model_refs: Vec<&dyn tauri::menu::IsMenuItem<tauri::Wry>> = model_items
                .iter()
                .map(|m| m as &dyn tauri::menu::IsMenuItem<tauri::Wry>)
                .collect();
            let switch_sub = Submenu::with_items(app, "Switch Model", true, &model_refs)?;

            let menu = Menu::with_items(
                app,
                &[&open_i, &sep1, &load_i, &unload_i, &flush_i, &switch_sub, &sep2, &quit_i],
            )?;

            let mgr_ev = mgr_for_tray.clone();
            let rt_ev = rt_for_tray.clone();
            let exit_ev = exit_for_tray.clone();

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("LlamaSmores — Model & KV Cache Manager")
                .on_menu_event(move |app, event| {
                    let id = event.id.as_ref();
                    match id {
                        "open" => {
                            if let Some(win) = app.get_webview_window("main") {
                                let _ = win.show();
                                let _ = win.set_focus();
                            }
                        }
                        "load" => {
                            let m = mgr_ev.clone();
                            rt_ev.spawn(async move {
                                let _ = m.load(None, true, None).await;
                            });
                        }
                        "unload" => {
                            let m = mgr_ev.clone();
                            rt_ev.spawn(async move {
                                let _ = m.unload(true, None, false).await;
                            });
                        }
                        "flush" => {
                            let m = mgr_ev.clone();
                            rt_ev.spawn(async move {
                                let _ = m.flush(false).await;
                            });
                        }
                        "quit" => {
                            exit_ev(app.clone());
                        }
                        other if other.starts_with("switch:") => {
                            let model_id = other.trim_start_matches("switch:").to_string();
                            let m = mgr_ev.clone();
                            rt_ev.spawn(async move {
                                let _ = m.load(Some(&model_id), true, None).await;
                            });
                        }
                        _ => {}
                    }
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            tray_builder.build(app)?;
            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
                exit_for_win(window.app_handle().clone());
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running LlamaSmores Tauri application");
}
