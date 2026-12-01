use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub sessions: SessionsConfig,
    pub models: BTreeMap<String, ModelProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub proxy_host: String,
    #[serde(default = "default_proxy_port")]
    pub proxy_port: u16,
    #[serde(default = "default_host")]
    pub backend_host: String,
    #[serde(default = "default_backend_port")]
    pub backend_port: u16,
    pub llama_server_bin: PathBuf,
    pub default_model: String,
    #[serde(default)]
    pub auto_load_on_startup: bool,
    #[serde(default)]
    pub idle_timeout_seconds: u64,
    #[serde(default = "default_startup_timeout")]
    pub startup_timeout_seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionsConfig {
    #[serde(default = "default_true")]
    pub auto_sessions: bool,
    #[serde(default = "default_session_name")]
    pub default_session: String,
    pub cold_dir: PathBuf,
    #[serde(default)]
    pub hot_dir: Option<PathBuf>,
    #[serde(default = "default_hot_to_disk")]
    pub hot_to_disk_seconds: u64,
    #[serde(default = "default_hot_max_mib")]
    pub hot_max_mib: u64,
    #[serde(default = "default_disk_max_mib")]
    pub disk_max_mib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub display_name: Option<String>,
    pub model_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    #[serde(default)]
    pub mmproj_offload: bool,
    pub mmproj_device: Option<String>,
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default = "default_ctx_size")]
    pub ctx_size: u32,
    #[serde(default = "default_kv_type")]
    pub cache_type_k: String,
    #[serde(default = "default_kv_type")]
    pub cache_type_v: String,
    #[serde(default = "default_cache_ram")]
    pub cache_ram: u32,
    #[serde(default = "default_batch")]
    pub batch_size: u32,
    #[serde(default = "default_ubatch")]
    pub ubatch_size: u32,
    #[serde(default = "default_threads")]
    pub threads: u32,
    #[serde(default = "default_ngl")]
    pub n_gpu_layers: u32,
    #[serde(default = "default_parallel")]
    pub parallel: u32,
    #[serde(default = "default_flash_attn")]
    pub flash_attn: String,
    #[serde(default = "default_true")]
    pub jinja: bool,
    #[serde(default = "default_true")]
    pub backend_sampling: bool,
    #[serde(default)]
    pub no_op_offload: bool,
    pub override_tensor: Option<String>,
    #[serde(default)]
    pub moe_cache_mib: u32,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

fn default_host() -> String { "127.0.0.1".into() }
fn default_proxy_port() -> u16 { 20499 }
fn default_backend_port() -> u16 { 20498 }
fn default_startup_timeout() -> u64 { 120 }
fn default_true() -> bool { true }
fn default_session_name() -> String { "last.bin".into() }
fn default_hot_to_disk() -> u64 { 600 }
fn default_hot_max_mib() -> u64 { 4096 }
fn default_disk_max_mib() -> u64 { 10240 }
fn default_device() -> String { "Vulkan0".into() }
fn default_ctx_size() -> u32 { 65536 }
fn default_kv_type() -> String { "q4_0".into() }
fn default_cache_ram() -> u32 { 32768 }
fn default_batch() -> u32 { 2048 }
fn default_ubatch() -> u32 { 512 }
fn default_threads() -> u32 { 16 }
fn default_ngl() -> u32 { 99 }
fn default_parallel() -> u32 { 1 }
fn default_flash_attn() -> String { "on".into() }

fn resolve_rel(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

impl AppConfig {
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file {}", path.display()))?;
        let mut cfg: AppConfig = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML in {}", path.display()))?;

        let base = path.parent().unwrap_or_else(|| Path::new("."));
        cfg.server.llama_server_bin = resolve_rel(base, &cfg.server.llama_server_bin);
        cfg.sessions.cold_dir = resolve_rel(base, &cfg.sessions.cold_dir);

        // Hot tmpfs tier is only active on Linux (and when non-empty).
        #[cfg(not(target_os = "linux"))]
        {
            cfg.sessions.hot_dir = None;
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(ref hd) = cfg.sessions.hot_dir {
                if hd.as_os_str().is_empty() {
                    cfg.sessions.hot_dir = None;
                }
            }
        }

        for profile in cfg.models.values_mut() {
            profile.model_path = resolve_rel(base, &profile.model_path);
            if let Some(ref mm) = profile.mmproj_path {
                profile.mmproj_path = Some(resolve_rel(base, mm));
            }
        }

        // Optional environment overrides
        if let Ok(v) = std::env::var("PROXY_HOST") {
            cfg.server.proxy_host = v;
        }
        if let Ok(v) = std::env::var("PROXY_PORT") {
            if let Ok(p) = v.parse() { cfg.server.proxy_port = p; }
        }
        if let Ok(v) = std::env::var("BACKEND_PORT") {
            if let Ok(p) = v.parse() { cfg.server.backend_port = p; }
        }
        if let Ok(v) = std::env::var("IDLE_TIMEOUT_SECONDS") {
            if let Ok(s) = v.parse() { cfg.server.idle_timeout_seconds = s; }
        }

        if cfg.models.is_empty() {
            anyhow::bail!("Config must define at least one [models.<id>] entry");
        }
        if !cfg.models.contains_key(&cfg.server.default_model) {
            anyhow::bail!(
                "server.default_model '{}' not found in [models.*]",
                cfg.server.default_model
            );
        }

        Ok(cfg)
    }

    pub fn backend_url(&self) -> String {
        format!("http://{}:{}", self.server.backend_host, self.server.backend_port)
    }

    pub fn proxy_url(&self) -> String {
        format!("http://{}:{}", self.server.proxy_host, self.server.proxy_port)
    }
}

impl ModelProfile {
    pub fn build_llama_args(
        &self,
        alias: &str,
        host: &str,
        port: u16,
        slot_save_dir: &Path,
    ) -> Vec<String> {
        let mut args = vec![
            "--model".into(),
            self.model_path.to_string_lossy().into_owned(),
            "--alias".into(),
            alias.into(),
            "--host".into(),
            host.into(),
            "--port".into(),
            port.to_string(),
            "--ctx-size".into(),
            self.ctx_size.to_string(),
            "--cache-type-k".into(),
            self.cache_type_k.clone(),
            "--cache-type-v".into(),
            self.cache_type_v.clone(),
            "--cache-ram".into(),
            self.cache_ram.to_string(),
            "--batch-size".into(),
            self.batch_size.to_string(),
            "--ubatch-size".into(),
            self.ubatch_size.to_string(),
            "--threads".into(),
            self.threads.to_string(),
            "--n-gpu-layers".into(),
            self.n_gpu_layers.to_string(),
            "--parallel".into(),
            self.parallel.to_string(),
            "--flash-attn".into(),
            self.flash_attn.clone(),
            "--slot-save-path".into(),
            slot_save_dir.to_string_lossy().into_owned(),
        ];

        if !self.device.is_empty() {
            args.push("--device".into());
            args.push(self.device.clone());
        }
        if self.jinja {
            args.push("--jinja".into());
        }
        if self.backend_sampling {
            args.push("--backend-sampling".into());
        }
        if self.no_op_offload {
            args.push("--no-op-offload".into());
        }
        if let Some(ref ot) = self.override_tensor {
            if !ot.is_empty() {
                args.push("--override-tensor".into());
                args.push(ot.clone());
            }
        }
        if self.moe_cache_mib > 0 {
            args.push("--moe-cache-mib".into());
            args.push(self.moe_cache_mib.to_string());
        }
        if let Some(ref mm) = self.mmproj_path {
            args.push("--mmproj".into());
            args.push(mm.to_string_lossy().into_owned());
            if !self.mmproj_offload {
                args.push("--no-mmproj-offload".into());
            } else if let Some(ref mdev) = self.mmproj_device {
                args.push("--mmproj-device".into());
                args.push(mdev.clone());
            }
        }
        args.extend(self.extra_args.iter().cloned());
        args
    }
}
