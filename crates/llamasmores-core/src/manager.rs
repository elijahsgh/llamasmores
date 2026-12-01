use anyhow::{bail, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Notify};
use tracing::{info, warn};

use crate::config::AppConfig;
use crate::gpu::{read_gpu_vram_mib, VramInfo};
use crate::process::BackendProcess;
use crate::sessions::{
    normalize_model_id, normalize_session_name, now_unix_secs, SessionEntry, TierUsage,
    TieredSessionStore,
};

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: String,
    pub model_path: String,
    pub ctx_size: u32,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub loaded: bool,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct LastSavedInfo {
    pub model: String,
    pub filename: String,
    pub tier: String,
    pub n_saved: Option<u32>,
    pub size_mib: f64,
    pub save_ms: f64,
    pub timestamp: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusSnapshot {
    pub loaded: bool,
    pub pid: Option<u32>,
    pub in_flight: usize,
    pub proxy_url: String,
    pub backend_url: String,
    pub default_model: String,
    pub loaded_model: Option<String>,
    pub auto_sessions: bool,
    pub active_session: Option<String>,
    pub in_ram_sessions: Vec<String>,
    pub default_session: String,
    pub last_saved: Option<LastSavedInfo>,
    pub idle_seconds: Option<f64>,
    pub idle_timeout_seconds: u64,
    pub vram: Option<VramInfo>,
    pub tiers: TierUsage,
    pub models: Vec<ModelInfo>,
    pub sessions: Vec<SessionEntry>,
}

struct InnerState {
    proc: Option<BackendProcess>,
    loaded_model: Option<String>,
    active_session: Option<String>,
    in_ram_sessions: HashSet<String>,
    has_used_slot: bool,
    last_activity: Instant,
    last_saved: Option<LastSavedInfo>,
    store: TieredSessionStore,
}

pub struct BackendManager {
    pub config: AppConfig,
    pub http: reqwest::Client,
    inner: Mutex<InnerState>,
    in_flight: AtomicUsize,
    idle_notify: Notify,
}

pub struct InFlightGuard {
    mgr: Arc<BackendManager>,
    mark_used: bool,
    session: Option<String>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let prev = self.mgr.in_flight.fetch_sub(1, Ordering::SeqCst);
        if prev <= 1 {
            self.mgr.idle_notify.notify_waiters();
        }
        let mgr = self.mgr.clone();
        let mark_used = self.mark_used;
        let session = self.session.take();
        tokio::spawn(async move {
            let mut st = mgr.inner.lock().await;
            st.last_activity = Instant::now();
            if mark_used {
                st.has_used_slot = true;
                if let Some(s) = session {
                    st.active_session = Some(s.clone());
                    st.in_ram_sessions.insert(s);
                }
            }
        });
    }
}

impl BackendManager {
    pub fn new(config: AppConfig) -> Arc<Self> {
        let store = TieredSessionStore::new(&config.sessions);
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("failed to build reqwest client");

        Arc::new(Self {
            config,
            http,
            inner: Mutex::new(InnerState {
                proc: None,
                loaded_model: None,
                active_session: None,
                in_ram_sessions: HashSet::new(),
                has_used_slot: false,
                last_activity: Instant::now(),
                last_saved: None,
                store,
            }),
            in_flight: AtomicUsize::new(0),
            idle_notify: Notify::new(),
        })
    }

    pub fn spawn_watchdogs(self: &Arc<Self>) {
        let mgr = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(15));
            loop {
                ticker.tick().await;
                if mgr.in_flight.load(Ordering::SeqCst) > 0 {
                    continue;
                }
                // 1. Demote stale /dev/shm snapshots -> NVMe
                if mgr.config.sessions.hot_dir.is_some() && mgr.config.sessions.hot_to_disk_seconds > 0 {
                    let mut st = mgr.inner.lock().await;
                    let active_pair = match (&st.loaded_model, &st.active_session) {
                        (Some(m), Some(s)) => Some((m.clone(), s.clone())),
                        _ => None,
                    };
                    let res = st
                        .store
                        .demote_stale_hot(active_pair.as_ref().map(|(m, s)| (m.as_str(), s.as_str())))
                        .await;
                    if let Err(e) = res {
                        warn!("Tier watchdog error: {e}");
                    }
                }
                // 2. Idle auto-unload
                let idle_limit = mgr.config.server.idle_timeout_seconds;
                if idle_limit > 0 {
                    let should_unload = {
                        let mut st = mgr.inner.lock().await;
                        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
                        running
                            && mgr.in_flight.load(Ordering::SeqCst) == 0
                            && st.last_activity.elapsed().as_secs() >= idle_limit
                    };
                    if should_unload {
                        info!("Idle timeout ({idle_limit}s) reached; saving session & unloading backend");
                        if let Err(e) = mgr.unload(true, None, false).await {
                            warn!("Idle unload error: {e}");
                        }
                    }
                }
            }
        });
    }

    async fn wait_for_idle(&self) {
        loop {
            if self.in_flight.load(Ordering::SeqCst) == 0 {
                return;
            }
            self.idle_notify.notified().await;
        }
    }

    async fn wait_for_health(&self, proc: &mut BackendProcess) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(self.config.server.startup_timeout_seconds);
        let url = format!("{}/health", self.config.backend_url());
        while Instant::now() < deadline {
            if let Some(code) = proc.try_exit_code() {
                bail!("llama-server exited early with code {code}");
            }
            if let Ok(resp) = self.http.get(&url).timeout(Duration::from_secs(2)).send().await {
                if resp.status().is_success() {
                    return Ok(());
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        bail!(
            "llama-server did not become healthy within {}s",
            self.config.server.startup_timeout_seconds
        );
    }

    async fn save_slot_locked(&self, st: &mut InnerState, filename: &str) -> Result<Value> {
        let model_id = st
            .loaded_model
            .clone()
            .ok_or_else(|| anyhow::anyhow!("No model is currently loaded"))?;
        let url = format!("{}/slots/0?action=save", self.config.backend_url());
        let resp = self
            .http
            .post(&url)
            .json(&json!({ "filename": filename }))
            .timeout(Duration::from_secs(60))
            .send()
            .await?
            .error_for_status()?;
        let data: Value = resp.json().await?;

        let n_saved = data.get("n_saved").and_then(|v| v.as_u64()).map(|v| v as u32);
        let n_written = data.get("n_written").and_then(|v| v.as_u64()).unwrap_or(0);
        let save_ms = data
            .get("timings")
            .and_then(|t| t.get("save_ms"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let size_mib = ((n_written as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0;

        st.active_session = Some(filename.to_string());
        st.in_ram_sessions.insert(filename.to_string());
        st.store.mark_saved(&model_id, filename, n_saved, None);
        st.store.enforce_caps(Some((&model_id, filename)));
        st.last_saved = Some(LastSavedInfo {
            model: model_id.clone(),
            filename: filename.to_string(),
            tier: if st.store.hot_dir.is_some() { "hot".into() } else { "disk".into() },
            n_saved,
            size_mib,
            save_ms: (save_ms * 100.0).round() / 100.0,
            timestamp: now_unix_secs(),
        });
        info!("Saved {model_id}/{filename} ({n_saved:?} tok, {size_mib:.2} MiB, {save_ms:.1} ms)");
        Ok(data)
    }

    async fn restore_slot_locked(&self, st: &mut InnerState, filename: &str) -> Result<Option<Value>> {
        let model_id = st
            .loaded_model
            .clone()
            .ok_or_else(|| anyhow::anyhow!("No model is currently loaded"))?;
        if !st.store.ensure_in_backend_dir(&model_id, filename).await? {
            return Ok(None);
        }
        let url = format!("{}/slots/0?action=restore", self.config.backend_url());
        let resp = self
            .http
            .post(&url)
            .json(&json!({ "filename": filename }))
            .timeout(Duration::from_secs(60))
            .send()
            .await?
            .error_for_status()?;
        let data: Value = resp.json().await?;
        let n_restored = data.get("n_restored").and_then(|v| v.as_u64()).unwrap_or(0);
        let restore_ms = data
            .get("timings")
            .and_then(|t| t.get("restore_ms"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        st.active_session = Some(filename.to_string());
        st.in_ram_sessions.insert(filename.to_string());
        st.has_used_slot = true;
        st.store.touch(&model_id, filename, None);
        info!("Restored {model_id}/{filename} ({n_restored} tok, {restore_ms:.1} ms)");
        Ok(Some(data))
    }

    async fn stop_backend_locked(
        &self,
        st: &mut InnerState,
        save: bool,
        save_name: Option<&str>,
        evict_hot: bool,
    ) -> Result<(Option<Value>, Vec<String>)> {
        let mut saved = None;
        let prev_model = st.loaded_model.clone();

        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
        if running && save && (st.has_used_slot || save_name.is_some()) {
            let target = match save_name {
                Some(s) => normalize_session_name(s)?,
                None => st
                    .active_session
                    .clone()
                    .unwrap_or_else(|| normalize_session_name(&self.config.sessions.default_session).unwrap_or_else(|_| "last.bin".into())),
            };
            match self.save_slot_locked(st, &target).await {
                Ok(v) => saved = Some(v),
                Err(e) => {
                    warn!("Save before stop failed: {e}");
                    saved = Some(json!({ "error": e.to_string() }));
                }
            }
        }

        if let Some(mut proc) = st.proc.take() {
            proc.terminate().await;
        }
        st.loaded_model = None;
        st.has_used_slot = false;
        st.in_ram_sessions.clear();

        let flushed = st
            .store
            .flush_to_disk(prev_model.as_deref(), evict_hot)
            .await?;
        Ok((saved, flushed))
    }

    async fn start_backend_locked(
        &self,
        st: &mut InnerState,
        model_id: &str,
        restore: bool,
        session: Option<&str>,
    ) -> Result<Value> {
        let profile = self
            .config
            .models
            .get(model_id)
            .ok_or_else(|| anyhow::anyhow!("Unknown model id: '{model_id}'"))?
            .clone();

        let t0 = Instant::now();
        let slot_dir = st.store.backend_save_dir_for(model_id);
        let log_path = self.config.sessions.cold_dir.join(".llama-server.log");
        let args = profile.build_llama_args(
            model_id,
            &self.config.server.backend_host,
            self.config.server.backend_port,
            &slot_dir,
        );

        info!("Starting llama-server for model '{model_id}' (slot_dir={})", slot_dir.display());
        let mut proc = BackendProcess::spawn(&self.config.server.llama_server_bin, &args, &log_path)?;
        if let Err(e) = self.wait_for_health(&mut proc).await {
            proc.terminate().await;
            return Err(e);
        }

        let pid = proc.pid();
        let startup_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        st.proc = Some(proc);
        st.loaded_model = Some(model_id.to_string());
        st.active_session = None;
        st.in_ram_sessions.clear();
        st.has_used_slot = false;
        st.last_activity = Instant::now();
        info!("Model '{model_id}' healthy in {startup_ms:.1} ms (pid={pid})");

        let mut restored = None;
        if restore {
            let target = match session {
                Some(s) => normalize_session_name(s)?,
                None => normalize_session_name(&self.config.sessions.default_session)?,
            };
            if st.store.exists(model_id, &target) {
                restored = self.restore_slot_locked(st, &target).await?;
            }
        }

        Ok(json!({
            "started": true,
            "model": model_id,
            "pid": pid,
            "startup_ms": startup_ms,
            "restored": restored,
            "vram": read_gpu_vram_mib(),
        }))
    }

    pub async fn load(
        &self,
        model_id: Option<&str>,
        restore: bool,
        session: Option<&str>,
    ) -> Result<Value> {
        let target_model = model_id
            .map(normalize_model_id)
            .transpose()?
            .unwrap_or_else(|| self.config.server.default_model.clone());
        if !self.config.models.contains_key(&target_model) {
            bail!("Unknown model: '{target_model}'");
        }

        let mut st = self.inner.lock().await;
        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);

        if running && st.loaded_model.as_deref() == Some(target_model.as_str()) {
            let mut restored = None;
            if restore {
                if let Some(sess) = session {
                    let fname = normalize_session_name(sess)?;
                    if !st.store.exists(&target_model, &fname) {
                        bail!("Session not found: {target_model}/{fname}");
                    }
                    self.wait_for_idle().await;
                    if st.has_used_slot && st.active_session.as_deref() != Some(fname.as_str()) {
                        if let Some(prev) = st.active_session.clone() {
                            let _ = self.save_slot_locked(&mut st, &prev).await;
                        }
                    }
                    restored = self.restore_slot_locked(&mut st, &fname).await?;
                }
            }
            return Ok(json!({
                "already_loaded": true,
                "model": target_model,
                "pid": st.proc.as_ref().map(|p| p.pid()),
                "restored": restored,
                "vram": read_gpu_vram_mib(),
            }));
        }

        if running {
            self.wait_for_idle().await;
            let _ = self.stop_backend_locked(&mut st, true, None, false).await?;
        }
        self.start_backend_locked(&mut st, &target_model, restore, session)
            .await
    }

    pub async fn unload(
        &self,
        save: bool,
        session: Option<&str>,
        evict_hot: bool,
    ) -> Result<Value> {
        let mut st = self.inner.lock().await;
        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
        if !running {
            let flushed = st.store.flush_to_disk(None, evict_hot).await?;
            return Ok(json!({
                "already_unloaded": true,
                "saved": null,
                "flushed_to_disk": flushed,
                "vram": read_gpu_vram_mib(),
            }));
        }

        self.wait_for_idle().await;
        let vram_before = read_gpu_vram_mib();
        let (saved, mut flushed) = self.stop_backend_locked(&mut st, save, session, evict_hot).await?;
        let extra = st.store.flush_to_disk(None, evict_hot).await?;
        flushed.extend(extra);
        tokio::time::sleep(Duration::from_millis(150)).await;
        let vram_after = read_gpu_vram_mib();

        Ok(json!({
            "unloaded": true,
            "saved": saved,
            "flushed_to_disk": flushed,
            "vram_before": vram_before,
            "vram_after": vram_after,
        }))
    }

    pub async fn save(&self, session: &str) -> Result<Value> {
        let fname = normalize_session_name(session)?;
        let mut st = self.inner.lock().await;
        if !st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false) {
            bail!("Backend is currently unloaded; nothing to save");
        }
        self.wait_for_idle().await;
        self.save_slot_locked(&mut st, &fname).await
    }

    pub async fn restore(&self, model_id: Option<&str>, session: &str) -> Result<Value> {
        let fname = normalize_session_name(session)?;
        let target_model = {
            let st = self.inner.lock().await;
            match model_id {
                Some(m) => normalize_model_id(m)?,
                None => st
                    .loaded_model
                    .clone()
                    .unwrap_or_else(|| self.config.server.default_model.clone()),
            }
        };
        let mut st = self.inner.lock().await;
        if !st.store.exists(&target_model, &fname) {
            bail!("Session not found: {target_model}/{fname}");
        }
        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
        if !running || st.loaded_model.as_deref() != Some(target_model.as_str()) {
            if running {
                self.wait_for_idle().await;
                let _ = self.stop_backend_locked(&mut st, true, None, false).await?;
            }
            return self
                .start_backend_locked(&mut st, &target_model, true, Some(&fname))
                .await;
        }
        self.wait_for_idle().await;
        if st.has_used_slot && st.active_session.as_deref() != Some(fname.as_str()) {
            if let Some(prev) = st.active_session.clone() {
                let _ = self.save_slot_locked(&mut st, &prev).await;
            }
        }
        let restored = self.restore_slot_locked(&mut st, &fname).await?;
        Ok(json!({ "model": target_model, "restored": restored }))
    }

    pub async fn erase(&self) -> Result<Value> {
        let mut st = self.inner.lock().await;
        if !st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false) {
            return Ok(json!({ "already_unloaded": true }));
        }
        self.wait_for_idle().await;
        let url = format!("{}/slots/0?action=erase", self.config.backend_url());
        let data: Value = self.http.post(&url).send().await?.error_for_status()?.json().await?;
        st.has_used_slot = false;
        st.active_session = None;
        Ok(data)
    }

    pub async fn flush(&self, evict_hot: bool) -> Result<Value> {
        let mut st = self.inner.lock().await;
        self.wait_for_idle().await;
        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
        if running && st.has_used_slot {
            if let Some(act) = st.active_session.clone() {
                let _ = self.save_slot_locked(&mut st, &act).await;
            }
        }
        let flushed = st.store.flush_to_disk(None, evict_hot).await?;
        Ok(json!({
            "flushed": flushed,
            "evict_hot": evict_hot,
            "tiers": st.store.tier_usage(),
        }))
    }

    pub async fn delete_session(&self, model_id: &str, name: &str) -> Result<bool> {
        let mid = normalize_model_id(model_id)?;
        let fname = normalize_session_name(name)?;
        let mut st = self.inner.lock().await;
        if st.loaded_model.as_deref() == Some(mid.as_str()) {
            st.in_ram_sessions.remove(&fname);
        }
        Ok(st.store.delete(&mid, &fname))
    }

    pub async fn session_download_path(&self, model_id: &str, name: &str) -> Result<Option<std::path::PathBuf>> {
        let mid = normalize_model_id(model_id)?;
        let fname = normalize_session_name(name)?;
        let st = self.inner.lock().await;
        Ok(st.store.get_latest_path(&mid, &fname))
    }

    pub async fn register_uploaded_session(&self, model_id: &str, fname: &str, tokens: Option<u32>) {
        let mut st = self.inner.lock().await;
        if st.loaded_model.as_deref() == Some(model_id) {
            st.in_ram_sessions.remove(fname);
        }
        st.store.mark_uploaded(model_id, fname, tokens);
    }

    pub async fn acquire_for_request(
        self: &Arc<Self>,
        target_model: Option<&str>,
        target_session: Option<&str>,
        preview: Option<&str>,
        mark_used: bool,
    ) -> Result<InFlightGuard> {
        let mut st = self.inner.lock().await;
        let model_id = match target_model {
            Some(m) if self.config.models.contains_key(m) => m.to_string(),
            _ => st
                .loaded_model
                .clone()
                .unwrap_or_else(|| self.config.server.default_model.clone()),
        };

        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
        if !running || st.loaded_model.as_deref() != Some(model_id.as_str()) {
            if running {
                self.wait_for_idle().await;
                let _ = self.stop_backend_locked(&mut st, true, None, false).await?;
            }
            self.start_backend_locked(&mut st, &model_id, true, target_session)
                .await?;
            if let Some(sess) = target_session {
                st.active_session = Some(sess.to_string());
                st.store.touch(&model_id, sess, preview);
            }
        } else if let Some(sess) = target_session {
            if st.active_session.as_deref() != Some(sess) {
                self.wait_for_idle().await;
                if st.has_used_slot {
                    if let Some(prev) = st.active_session.clone() {
                        if let Err(e) = self.save_slot_locked(&mut st, &prev).await {
                            warn!("Auto-save of outgoing session {prev} failed: {e}");
                        }
                    }
                }
                if st.in_ram_sessions.contains(sess) {
                    st.active_session = Some(sess.to_string());
                    st.store.touch(&model_id, sess, preview);
                } else if st.store.exists(&model_id, sess) {
                    if let Err(e) = self.restore_slot_locked(&mut st, sess).await {
                        warn!("Auto-restore of {model_id}/{sess} failed: {e}");
                        st.active_session = Some(sess.to_string());
                    } else {
                        st.store.touch(&model_id, sess, preview);
                    }
                } else {
                    st.active_session = Some(sess.to_string());
                    st.store.touch(&model_id, sess, preview);
                }
            } else {
                st.store.touch(&model_id, sess, preview);
            }
        }

        self.in_flight.fetch_add(1, Ordering::SeqCst);
        st.last_activity = Instant::now();

        Ok(InFlightGuard {
            mgr: self.clone(),
            mark_used,
            session: target_session.map(|s| s.to_string()),
        })
    }

    pub async fn status(&self) -> StatusSnapshot {
        let mut st = self.inner.lock().await;
        let running = st.proc.as_mut().map(|p| p.is_running()).unwrap_or(false);
        let loaded_model = if running { st.loaded_model.clone() } else { None };
        let idle_seconds = if running {
            Some((st.last_activity.elapsed().as_secs_f64() * 10.0).round() / 10.0)
        } else {
            None
        };

        let models: Vec<ModelInfo> = self
            .config
            .models
            .iter()
            .map(|(id, p)| ModelInfo {
                id: id.clone(),
                display_name: p.display_name.clone().unwrap_or_else(|| id.clone()),
                model_path: p.model_path.to_string_lossy().into_owned(),
                ctx_size: p.ctx_size,
                cache_type_k: p.cache_type_k.clone(),
                cache_type_v: p.cache_type_v.clone(),
                loaded: loaded_model.as_deref() == Some(id.as_str()),
                is_default: id == &self.config.server.default_model,
            })
            .collect();

        let mut in_ram: Vec<String> = st.in_ram_sessions.iter().cloned().collect();
        in_ram.sort();

        StatusSnapshot {
            loaded: running,
            pid: if running { st.proc.as_ref().map(|p| p.pid()) } else { None },
            in_flight: self.in_flight.load(Ordering::SeqCst),
            proxy_url: self.config.proxy_url(),
            backend_url: self.config.backend_url(),
            default_model: self.config.server.default_model.clone(),
            loaded_model,
            auto_sessions: self.config.sessions.auto_sessions,
            active_session: st.active_session.clone(),
            in_ram_sessions: in_ram,
            default_session: self.config.sessions.default_session.clone(),
            last_saved: st.last_saved.clone(),
            idle_seconds,
            idle_timeout_seconds: self.config.server.idle_timeout_seconds,
            vram: read_gpu_vram_mib(),
            tiers: st.store.tier_usage(),
            models,
            sessions: st.store.list_all(),
        }
    }

    pub async fn shutdown(&self) {
        info!("Shutting down llamasmores backend manager...");
        if let Err(e) = self.unload(true, None, true).await {
            warn!("Shutdown unload error: {e}");
        }
    }
}
