use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct VramInfo {
    pub total_mib: f64,
    pub used_mib: f64,
    pub free_mib: f64,
}

#[cfg(target_os = "linux")]
pub fn read_gpu_vram_mib() -> Option<VramInfo> {
    let drm = std::path::Path::new("/sys/class/drm");
    let entries = std::fs::read_dir(drm).ok()?;
    let mut best: Option<(u64, u64)> = None;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if !name_s.starts_with("card") || name_s.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let total_s = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok();
        let used_s = std::fs::read_to_string(dev.join("mem_info_vram_used")).ok();
        if let (Some(ts), Some(us)) = (total_s, used_s) {
            if let (Ok(total), Ok(used)) = (ts.trim().parse::<u64>(), us.trim().parse::<u64>()) {
                if best.map(|(bt, _)| total > bt).unwrap_or(true) {
                    best = Some((total, used));
                }
            }
        }
    }

    let (total_b, used_b) = best?;
    let mib = 1024.0 * 1024.0;
    let total_mib = ((total_b as f64 / mib) * 10.0).round() / 10.0;
    let used_mib = ((used_b as f64 / mib) * 10.0).round() / 10.0;
    let free_mib = (((total_b.saturating_sub(used_b)) as f64 / mib) * 10.0).round() / 10.0;
    Some(VramInfo { total_mib, used_mib, free_mib })
}

#[cfg(not(target_os = "linux"))]
pub fn read_gpu_vram_mib() -> Option<VramInfo> {
    // Platform adapters for macOS Metal / Windows DXGI can be added here.
    None
}
