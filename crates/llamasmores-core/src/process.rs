use anyhow::{Context, Result};
use std::fs::OpenOptions;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::{Child, Command};
use tracing::warn;

pub struct BackendProcess {
    child: Child,
    pid: u32,
}

impl BackendProcess {
    pub fn spawn(bin: &Path, args: &[String], log_path: &Path) -> Result<Self> {
        if let Some(parent) = log_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let log_out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .with_context(|| format!("Failed to open backend log {}", log_path.display()))?;
        let log_err = log_out.try_clone()?;

        let mut cmd = Command::new(bin);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err));

        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn llama-server binary {}", bin.display()))?;
        let pid = child.id().unwrap_or(0);
        Ok(Self { child, pid })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn try_exit_code(&mut self) -> Option<i32> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.code().unwrap_or(-1)),
            _ => None,
        }
    }

    pub async fn terminate(&mut self) {
        if !self.is_running() {
            return;
        }

        #[cfg(unix)]
        {
            if self.pid > 0 {
                unsafe {
                    libc::killpg(self.pid as libc::pid_t, libc::SIGTERM);
                }
            }
            match tokio::time::timeout(Duration::from_secs(10), self.child.wait()).await {
                Ok(_) => return,
                Err(_) => {
                    warn!("llama-server (pid={}) ignored SIGTERM; sending SIGKILL", self.pid);
                    if self.pid > 0 {
                        unsafe {
                            libc::killpg(self.pid as libc::pid_t, libc::SIGKILL);
                        }
                    }
                    let _ = self.child.wait().await;
                }
            }
        }

        #[cfg(not(unix))]
        {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        }
    }
}
