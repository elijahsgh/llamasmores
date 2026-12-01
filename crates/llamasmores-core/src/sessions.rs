use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tracing::{info, warn};

use crate::config::SessionsConfig;

pub fn now_unix_secs() -> f64 {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    (d.as_secs_f64() * 10.0).round() / 10.0
}

pub fn normalize_session_name(raw: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty() || s.contains('/') || s.contains('\\') || s.contains("..") || s.starts_with('.') {
        bail!("Invalid session name: {:?}", raw);
    }
    if s.ends_with(".bin") {
        Ok(s.to_string())
    } else {
        Ok(format!("{s}.bin"))
    }
}

pub fn normalize_model_id(raw: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty() || s.contains('/') || s.contains('\\') || s.contains("..") || s.starts_with('.') {
        bail!("Invalid model id: {:?}", raw);
    }
    Ok(s.to_string())
}

/// Validate a llama.cpp `qsgg` snapshot header and extract token count if v4 server_tokens.
pub fn parse_qsgg_header(header: &[u8]) -> Result<Option<u32>> {
    if header.len() < 24 || &header[0..4] != b"qsgg" {
        bail!("Invalid snapshot file: expected llama.cpp 'qsgg' magic header");
    }
    let ver = u32::from_le_bytes(header[4..8].try_into()?);
    let raw_len = u32::from_le_bytes(header[8..12].try_into()?);
    let sentinel = i32::from_le_bytes(header[12..16].try_into()?);
    let fmt = i32::from_le_bytes(header[16..20].try_into()?);
    let tok_cnt = u32::from_le_bytes(header[20..24].try_into()?);

    if ver == 4 && sentinel == -1 && fmt == 1 && raw_len == tok_cnt.saturating_add(4) {
        Ok(Some(tok_cnt))
    } else {
        Ok(None)
    }
}

fn extract_text(content: &serde_json::Value) -> String {
    match content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(|v| v.as_str()) == Some("text") {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            parts.push(t.to_string());
                        }
                    } else if obj.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                        let url = obj
                            .get("image_url")
                            .and_then(|v| v.get("url"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let digest = format!("{:x}", Sha256::digest(url.as_bytes()));
                        parts.push(format!("[img:{}]", &digest[..12]));
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

/// Hash immutable conversation root (leading system/developer msgs + first user msg).
pub fn fingerprint_conversation(messages: &[serde_json::Value]) -> Option<(String, String)> {
    let mut root_parts = Vec::new();
    let mut preview = String::new();

    for m in messages {
        let Some(obj) = m.as_object() else { continue };
        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let text = obj
            .get("content")
            .map(extract_text)
            .unwrap_or_default();

        match role {
            "system" | "developer" => root_parts.push(format!("{role}:{text}")),
            "user" => {
                root_parts.push(format!("user:{text}"));
                preview = text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(80)
                    .collect();
                break;
            }
            _ => break,
        }
    }

    if preview.is_empty() {
        return None;
    }

    let joined = root_parts.join("\x1f");
    let digest = format!("{:x}", Sha256::digest(joined.as_bytes()));
    Some((format!("conv-{}.bin", &digest[..12]), preview))
}

pub fn atomic_copy_sync(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_extension(format!("bin.tmp.{}", std::process::id()));
    std::fs::copy(src, &tmp)?;
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionMeta {
    pub last_used: f64,
    pub tokens: Option<u32>,
    #[serde(default)]
    pub preview: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionEntry {
    pub model: String,
    pub name: String,
    pub tier: String,
    pub dirty: bool,
    pub size_mib: f64,
    pub tokens: Option<u32>,
    pub last_used: f64,
    pub preview: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TierUsage {
    pub hot_dir: Option<String>,
    pub hot_used_mib: f64,
    pub hot_max_mib: u64,
    pub hot_dirty_count: usize,
    pub hot_to_disk_seconds: u64,
    pub disk_dir: String,
    pub disk_used_mib: f64,
    pub disk_max_mib: u64,
}

/// Manages per-model namespaced hot RAM (/dev/shm) and cold NVMe (./sessions) snapshot tiers.
pub struct TieredSessionStore {
    pub cold_dir: PathBuf,
    pub hot_dir: Option<PathBuf>,
    pub hot_to_disk_seconds: u64,
    pub hot_max_mib: u64,
    pub disk_max_mib: u64,
    /// Set of (model_id, filename) present in hot tier but not yet flushed to NVMe.
    pub dirty: HashSet<(String, String)>,
    /// Metadata keyed by model_id -> filename -> SessionMeta.
    pub meta: BTreeMap<String, HashMap<String, SessionMeta>>,
}

impl TieredSessionStore {
    pub fn new(cfg: &SessionsConfig) -> Self {
        let _ = std::fs::create_dir_all(&cfg.cold_dir);
        if let Some(ref hd) = cfg.hot_dir {
            let _ = std::fs::create_dir_all(hd);
        }
        let mut store = Self {
            cold_dir: cfg.cold_dir.clone(),
            hot_dir: cfg.hot_dir.clone(),
            hot_to_disk_seconds: cfg.hot_to_disk_seconds,
            hot_max_mib: cfg.hot_max_mib,
            disk_max_mib: cfg.disk_max_mib,
            dirty: HashSet::new(),
            meta: BTreeMap::new(),
        };
        store.load_index();
        store
    }

    fn index_path(&self) -> PathBuf {
        self.cold_dir.join(".llamasmores-index.json")
    }

    fn load_index(&mut self) {
        if let Ok(raw) = std::fs::read_to_string(self.index_path()) {
            if let Ok(parsed) = serde_json::from_str(&raw) {
                self.meta = parsed;
            }
        }
    }

    pub fn save_index(&self) {
        let _ = std::fs::create_dir_all(&self.cold_dir);
        let tmp = self.cold_dir.join(format!(".llamasmores-index.tmp.{}", std::process::id()));
        if let Ok(json) = serde_json::to_string_pretty(&self.meta) {
            if std::fs::write(&tmp, json).is_ok() {
                if let Err(e) = std::fs::rename(&tmp, self.index_path()) {
                    warn!("Failed to persist session index: {e}");
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }

    pub fn backend_save_dir_for(&self, model_id: &str) -> PathBuf {
        let dir = match &self.hot_dir {
            Some(hd) => hd.join(model_id),
            None => self.cold_dir.join(model_id),
        };
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    pub fn hot_path(&self, model_id: &str, fname: &str) -> Option<PathBuf> {
        self.hot_dir.as_ref().map(|hd| hd.join(model_id).join(fname))
    }

    pub fn cold_path(&self, model_id: &str, fname: &str) -> PathBuf {
        self.cold_dir.join(model_id).join(fname)
    }

    pub fn exists_hot(&self, model_id: &str, fname: &str) -> bool {
        self.hot_path(model_id, fname).map(|p| p.is_file()).unwrap_or(false)
    }

    pub fn exists_cold(&self, model_id: &str, fname: &str) -> bool {
        self.cold_path(model_id, fname).is_file()
    }

    pub fn exists(&self, model_id: &str, fname: &str) -> bool {
        self.exists_hot(model_id, fname) || self.exists_cold(model_id, fname)
    }

    pub fn get_latest_path(&self, model_id: &str, fname: &str) -> Option<PathBuf> {
        if let Some(hp) = self.hot_path(model_id, fname) {
            if hp.is_file() {
                return Some(hp);
            }
        }
        let cp = self.cold_path(model_id, fname);
        if cp.is_file() { Some(cp) } else { None }
    }

    pub fn mark_saved(&mut self, model_id: &str, fname: &str, tokens: Option<u32>, preview: Option<&str>) {
        let entry = self
            .meta
            .entry(model_id.to_string())
            .or_default()
            .entry(fname.to_string())
            .or_default();
        entry.last_used = now_unix_secs();
        if let Some(t) = tokens {
            entry.tokens = Some(t);
        }
        if let Some(p) = preview {
            if !p.is_empty() {
                entry.preview = p.to_string();
            }
        }
        if self.hot_dir.is_some() {
            self.dirty.insert((model_id.to_string(), fname.to_string()));
        }
        self.save_index();
    }

    pub fn mark_uploaded(&mut self, model_id: &str, fname: &str, tokens: Option<u32>) {
        if let Some(hp) = self.hot_path(model_id, fname) {
            let _ = std::fs::remove_file(hp);
        }
        self.dirty.remove(&(model_id.to_string(), fname.to_string()));
        let entry = self
            .meta
            .entry(model_id.to_string())
            .or_default()
            .entry(fname.to_string())
            .or_default();
        entry.last_used = now_unix_secs();
        entry.tokens = tokens;
        entry.preview = "Uploaded snapshot".into();
        self.save_index();
        self.enforce_caps(Some((model_id, fname)));
    }

    pub fn touch(&mut self, model_id: &str, fname: &str, preview: Option<&str>) {
        let entry = self
            .meta
            .entry(model_id.to_string())
            .or_default()
            .entry(fname.to_string())
            .or_default();
        entry.last_used = now_unix_secs();
        if let Some(p) = preview {
            if !p.is_empty() && entry.preview.is_empty() {
                entry.preview = p.to_string();
            }
        }
        self.save_index();
    }

    /// Promote snapshot from cold NVMe -> hot /dev/shm if needed before restore.
    pub async fn ensure_in_backend_dir(&self, model_id: &str, fname: &str) -> Result<bool> {
        let Some(hot_p) = self.hot_path(model_id, fname) else {
            return Ok(self.exists_cold(model_id, fname));
        };
        if hot_p.is_file() {
            return Ok(true);
        }
        let cold_p = self.cold_path(model_id, fname);
        if !cold_p.is_file() {
            return Ok(false);
        }
        let t0 = Instant::now();
        let src = cold_p.clone();
        let dst = hot_p.clone();
        tokio::task::spawn_blocking(move || atomic_copy_sync(&src, &dst)).await??;
        info!(
            "Promoted {model_id}/{fname} NVMe -> RAM tier in {:.1} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(true)
    }

    pub async fn flush_to_disk(
        &mut self,
        only_model: Option<&str>,
        evict_hot: bool,
    ) -> Result<Vec<String>> {
        let Some(ref hot_root) = self.hot_dir else {
            return Ok(Vec::new());
        };

        let mut targets: HashSet<(String, String)> = self
            .dirty
            .iter()
            .filter(|(m, _)| only_model.map(|om| om == m).unwrap_or(true))
            .cloned()
            .collect();

        // If evicting hot tier, also include clean files currently in hot_root.
        if evict_hot {
            for (m, f, _) in scan_bin_files(hot_root) {
                if only_model.map(|om| om == m).unwrap_or(true) {
                    targets.insert((m, f));
                }
            }
        }

        let mut flushed = Vec::new();
        for (model_id, fname) in targets {
            let hot_p = hot_root.join(&model_id).join(&fname);
            let cold_p = self.cold_path(&model_id, &fname);
            if hot_p.is_file() {
                if self.dirty.contains(&(model_id.clone(), fname.clone())) || !cold_p.is_file() {
                    let t0 = Instant::now();
                    let src = hot_p.clone();
                    let dst = cold_p.clone();
                    tokio::task::spawn_blocking(move || atomic_copy_sync(&src, &dst)).await??;
                    info!(
                        "Flushed {model_id}/{fname} RAM -> NVMe in {:.1} ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                    flushed.push(format!("{model_id}/{fname}"));
                }
                self.dirty.remove(&(model_id.clone(), fname.clone()));
                if evict_hot {
                    let _ = std::fs::remove_file(&hot_p);
                }
            }
        }
        self.enforce_caps(None);
        Ok(flushed)
    }

    pub async fn demote_stale_hot(&mut self, active: Option<(&str, &str)>) -> Result<Vec<String>> {
        let Some(ref hot_root) = self.hot_dir else {
            return Ok(Vec::new());
        };
        if self.hot_to_disk_seconds == 0 {
            return Ok(Vec::new());
        }
        let now = now_unix_secs();
        let mut demoted = Vec::new();

        for (model_id, fname, path) in scan_bin_files(hot_root) {
            if let Some((am, af)) = active {
                if am == model_id && af == fname {
                    continue;
                }
            }
            let last_used = self
                .meta
                .get(&model_id)
                .and_then(|m| m.get(&fname))
                .map(|e| e.last_used)
                .unwrap_or_else(|| file_mtime_secs(&path));

            if (now - last_used) >= self.hot_to_disk_seconds as f64 {
                let cold_p = self.cold_path(&model_id, &fname);
                if self.dirty.contains(&(model_id.clone(), fname.clone())) || !cold_p.is_file() {
                    let src = path.clone();
                    let dst = cold_p.clone();
                    tokio::task::spawn_blocking(move || atomic_copy_sync(&src, &dst)).await??;
                }
                self.dirty.remove(&(model_id.clone(), fname.clone()));
                let _ = std::fs::remove_file(&path);
                demoted.push(format!("{model_id}/{fname}"));
            }
        }
        if !demoted.is_empty() {
            info!("Demoted {} stale snapshot(s) from RAM -> NVMe", demoted.len());
            self.enforce_caps(active);
        }
        Ok(demoted)
    }

    pub fn enforce_caps(&mut self, protected: Option<(&str, &str)>) {
        let mib = 1024 * 1024;

        // 1. Hot RAM cap
        if let Some(ref hot_root) = self.hot_dir {
            if self.hot_max_mib > 0 {
                let mut files = scan_bin_files(hot_root);
                let mut total: u64 = files
                    .iter()
                    .filter_map(|(_, _, p)| p.metadata().ok().map(|m| m.len()))
                    .sum();
                if total > self.hot_max_mib * mib {
                    files.sort_by(|a, b| {
                        let ta = self.last_used_of(&a.0, &a.1, &a.2);
                        let tb = self.last_used_of(&b.0, &b.1, &b.2);
                        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    for (m, f, p) in files {
                        if total <= self.hot_max_mib * mib {
                            break;
                        }
                        if protected == Some((m.as_str(), f.as_str())) {
                            continue;
                        }
                        let cold_p = self.cold_path(&m, &f);
                        if self.dirty.contains(&(m.clone(), f.clone())) || !cold_p.is_file() {
                            if atomic_copy_sync(&p, &cold_p).is_err() {
                                continue;
                            }
                            self.dirty.remove(&(m.clone(), f.clone()));
                        }
                        let sz = p.metadata().map(|md| md.len()).unwrap_or(0);
                        if std::fs::remove_file(&p).is_ok() {
                            total = total.saturating_sub(sz);
                            info!("Evicted {m}/{f} from RAM tier (cap {} MiB)", self.hot_max_mib);
                        }
                    }
                }
            }
        }

        // 2. Cold NVMe cap: prune oldest auto-fingerprinted conv-* snapshots first
        if self.disk_max_mib > 0 {
            let mut files = scan_bin_files(&self.cold_dir);
            let mut total: u64 = files
                .iter()
                .filter_map(|(_, _, p)| p.metadata().ok().map(|m| m.len()))
                .sum();
            if total > self.disk_max_mib * mib {
                files.sort_by(|a, b| {
                    let pa = if a.1.starts_with("conv-") { 0u8 } else { 1u8 };
                    let pb = if b.1.starts_with("conv-") { 0u8 } else { 1u8 };
                    let ta = self.last_used_of(&a.0, &a.1, &a.2);
                    let tb = self.last_used_of(&b.0, &b.1, &b.2);
                    pa.cmp(&pb).then_with(|| ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal))
                });
                let mut changed = false;
                for (m, f, p) in files {
                    if total <= self.disk_max_mib * mib {
                        break;
                    }
                    if protected == Some((m.as_str(), f.as_str())) {
                        continue;
                    }
                    let sz = p.metadata().map(|md| md.len()).unwrap_or(0);
                    if std::fs::remove_file(&p).is_ok() {
                        total = total.saturating_sub(sz);
                        if let Some(map) = self.meta.get_mut(&m) {
                            map.remove(&f);
                        }
                        changed = true;
                        info!("Pruned {m}/{f} from NVMe (cap {} MiB)", self.disk_max_mib);
                    }
                }
                if changed {
                    self.save_index();
                }
            }
        }
    }

    fn last_used_of(&self, model_id: &str, fname: &str, path: &Path) -> f64 {
        self.meta
            .get(model_id)
            .and_then(|m| m.get(fname))
            .map(|e| e.last_used)
            .unwrap_or_else(|| file_mtime_secs(path))
    }

    pub fn delete(&mut self, model_id: &str, fname: &str) -> bool {
        let mut removed = false;
        if let Some(hp) = self.hot_path(model_id, fname) {
            if hp.is_file() && std::fs::remove_file(hp).is_ok() {
                removed = true;
            }
        }
        let cp = self.cold_path(model_id, fname);
        if cp.is_file() && std::fs::remove_file(cp).is_ok() {
            removed = true;
        }
        self.dirty.remove(&(model_id.to_string(), fname.to_string()));
        if let Some(map) = self.meta.get_mut(model_id) {
            map.remove(fname);
        }
        self.save_index();
        removed
    }

    pub fn list_all(&self) -> Vec<SessionEntry> {
        let mut keys: HashSet<(String, String)> = HashSet::new();
        if let Some(ref hd) = self.hot_dir {
            for (m, f, _) in scan_bin_files(hd) {
                keys.insert((m, f));
            }
        }
        for (m, f, _) in scan_bin_files(&self.cold_dir) {
            keys.insert((m, f));
        }

        let mib = 1024.0 * 1024.0;
        let mut entries: Vec<SessionEntry> = keys
            .into_iter()
            .filter_map(|(model, name)| {
                let in_hot = self.exists_hot(&model, &name);
                let in_cold = self.exists_cold(&model, &name);
                let path = self.get_latest_path(&model, &name)?;
                let sz = path.metadata().ok()?.len();
                let meta = self.meta.get(&model).and_then(|m| m.get(&name));
                let tier = match (in_hot, in_cold) {
                    (true, true) => "hot+disk",
                    (true, false) => "hot",
                    (false, true) => "disk",
                    (false, false) => return None,
                };
                Some(SessionEntry {
                    dirty: self.dirty.contains(&(model.clone(), name.clone())),
                    size_mib: ((sz as f64 / mib) * 100.0).round() / 100.0,
                    tokens: meta.and_then(|m| m.tokens),
                    last_used: meta.map(|m| m.last_used).unwrap_or_else(|| file_mtime_secs(&path)),
                    preview: meta.map(|m| m.preview.clone()).unwrap_or_default(),
                    model,
                    name,
                    tier: tier.into(),
                })
            })
            .collect();

        entries.sort_by(|a, b| {
            b.last_used
                .partial_cmp(&a.last_used)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        entries
    }

    pub fn tier_usage(&self) -> TierUsage {
        let mib = 1024.0 * 1024.0;
        let hot_bytes: u64 = self
            .hot_dir
            .as_ref()
            .map(|hd| {
                scan_bin_files(hd)
                    .iter()
                    .filter_map(|(_, _, p)| p.metadata().ok().map(|m| m.len()))
                    .sum()
            })
            .unwrap_or(0);
        let cold_bytes: u64 = scan_bin_files(&self.cold_dir)
            .iter()
            .filter_map(|(_, _, p)| p.metadata().ok().map(|m| m.len()))
            .sum();

        TierUsage {
            hot_dir: self.hot_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
            hot_used_mib: ((hot_bytes as f64 / mib) * 100.0).round() / 100.0,
            hot_max_mib: self.hot_max_mib,
            hot_dirty_count: self.dirty.len(),
            hot_to_disk_seconds: self.hot_to_disk_seconds,
            disk_dir: self.cold_dir.to_string_lossy().into_owned(),
            disk_used_mib: ((cold_bytes as f64 / mib) * 100.0).round() / 100.0,
            disk_max_mib: self.disk_max_mib,
        }
    }
}

fn scan_bin_files(root: &Path) -> Vec<(String, String, PathBuf)> {
    let mut out = Vec::new();
    let Ok(model_dirs) = std::fs::read_dir(root) else {
        return out;
    };
    for m_entry in model_dirs.flatten() {
        let m_path = m_entry.path();
        if !m_path.is_dir() {
            continue;
        }
        let m_name = m_entry.file_name().to_string_lossy().into_owned();
        if m_name.starts_with('.') {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&m_path) else {
            continue;
        };
        for f_entry in files.flatten() {
            let f_path = f_entry.path();
            if !f_path.is_file() {
                continue;
            }
            let f_name = f_entry.file_name().to_string_lossy().into_owned();
            if f_name.ends_with(".bin") && !f_name.starts_with('.') {
                out.push((m_name.clone(), f_name, f_path));
            }
        }
    }
    out
}

fn file_mtime_secs(p: &Path) -> f64 {
    p.metadata()
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_normalize_names() {
        assert_eq!(normalize_session_name("demo").unwrap(), "demo.bin");
        assert_eq!(normalize_session_name("demo.bin").unwrap(), "demo.bin");
        assert!(normalize_session_name("../evil").is_err());
        assert!(normalize_session_name("a/b").is_err());
        assert!(normalize_session_name(".hidden").is_err());
        assert!(normalize_model_id("inkling-2-mini-iq4").is_ok());
        assert!(normalize_model_id("../bad").is_err());
    }

    #[test]
    fn test_fingerprint_stable_across_turns() {
        let t1 = vec![
            json!({"role": "system", "content": "Be concise."}),
            json!({"role": "user", "content": "Explain NoPE vs RoPE."}),
        ];
        let t2 = vec![
            json!({"role": "system", "content": "Be concise."}),
            json!({"role": "user", "content": "Explain NoPE vs RoPE."}),
            json!({"role": "assistant", "content": "Causal masking breaks symmetry."}),
            json!({"role": "user", "content": "Give an example."}),
        ];
        let (k1, p1) = fingerprint_conversation(&t1).unwrap();
        let (k2, _) = fingerprint_conversation(&t2).unwrap();
        assert_eq!(k1, k2);
        assert!(k1.starts_with("conv-"));
        assert_eq!(p1, "Explain NoPE vs RoPE.");
    }

    #[test]
    fn test_qsgg_header_parser() {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"qsgg");
        hdr.extend_from_slice(&4u32.to_le_bytes());
        hdr.extend_from_slice(&(1234u32 + 4).to_le_bytes());
        hdr.extend_from_slice(&(-1i32).to_le_bytes());
        hdr.extend_from_slice(&1i32.to_le_bytes());
        hdr.extend_from_slice(&1234u32.to_le_bytes());
        assert_eq!(parse_qsgg_header(&hdr).unwrap(), Some(1234));
        assert!(parse_qsgg_header(b"bad_magic_header_12345678").is_err());
    }

    #[tokio::test]
    async fn test_tiered_store_flush_and_promote() {
        let tmp_cold = tempfile::tempdir().unwrap();
        let tmp_hot = tempfile::tempdir().unwrap();
        let cfg = SessionsConfig {
            auto_sessions: true,
            default_session: "last.bin".into(),
            cold_dir: tmp_cold.path().to_path_buf(),
            hot_dir: Some(tmp_hot.path().to_path_buf()),
            hot_to_disk_seconds: 600,
            hot_max_mib: 1024,
            disk_max_mib: 1024,
        };
        let mut store = TieredSessionStore::new(&cfg);
        let hot_dir = store.backend_save_dir_for("inkling-2-mini-iq4");
        std::fs::write(hot_dir.join("demo.bin"), b"qsgg_dummy").unwrap();
        store.mark_saved("inkling-2-mini-iq4", "demo.bin", Some(42), Some("hello"));

        assert!(store.exists_hot("inkling-2-mini-iq4", "demo.bin"));
        assert!(!store.exists_cold("inkling-2-mini-iq4", "demo.bin"));

        let flushed = store.flush_to_disk(None, true).await.unwrap();
        assert_eq!(flushed, vec!["inkling-2-mini-iq4/demo.bin"]);
        assert!(!store.exists_hot("inkling-2-mini-iq4", "demo.bin"));
        assert!(store.exists_cold("inkling-2-mini-iq4", "demo.bin"));

        assert!(store.ensure_in_backend_dir("inkling-2-mini-iq4", "demo.bin").await.unwrap());
        assert!(store.exists_hot("inkling-2-mini-iq4", "demo.bin"));
    }
}
