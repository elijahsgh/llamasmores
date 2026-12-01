# LlamaSmores

**Keep the KV cache warm.**

LlamaSmores is a modular Rust + Tauri v2 desktop application and headless daemon that manages `llama.cpp` (`llama-server`) across multiple GGUF models on a local workstation. It frees **100% of model VRAM** whenever you unload (e.g., for gaming or media), automatically hot-swaps models on demand, and persists per-model KV/recurrent session caches across restarts via a two-tier RAM (`/dev/shm`) → NVMe store so even multi-thousand-token conversations resume in **~2.9 seconds**.

![LlamaSmores Dashboard](docs/screenshot.png)

---

## Architecture & Ports

| Component | Address / Path | Purpose |
|---|---|---|
| **Embedded Axum Proxy & Dashboard** | `http://127.0.0.1:20499` | Always-on OpenAI-compatible API (`/v1/*`), unbuffered SSE streaming, `/admin/*` controls, and web dashboard (`0 MiB` model VRAM while unloaded) |
| **Managed `llama-server` Sidecar** | `http://127.0.0.1:20498` | Spawned and terminated on demand by LlamaSmores for whichever model is requested |
| **Hot RAM Tier (Linux)** | `/dev/shm/llamasmores/<model>/` | Absorbs active session saves in `tmpfs` with zero SSD wear |
| **Cold NVMe Tier** | `../sessions/<model>/` | Durable per-model snapshots flushed on unload, idle demote timeout (`10 min`), or clean exit |

### Choosing a Binary (Run One, Not Both)

Both binaries embed the exact same `llamasmores-core` engine and bind `:20499`:

* **`llamasmores-tauri` (All-in-One Desktop App):** Native GUI window + system tray + embedded proxy. Closing the window cleanly saves the active session, flushes `/dev/shm` to NVMe, stops `llama-server`, and exits.
* **`llamasmores-daemon` (Headless Binary):** Same embedded proxy and browser dashboard with zero GTK/WebKit dependencies—ideal for SSH, `systemd --user`, or running on KDE without installing `webkit2gtk4.1`.

---

## Prerequisites: `llama.cpp` Backend & Models

LlamaSmores orchestrates `llama-server` from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and serves GGUF models configured in [`llamasmores.toml`](llamasmores.toml). By default, [`llamasmores.toml`](llamasmores.toml) expects this layout next to the `llamasmores/` directory (you can also point to any absolute path):

```text
<workspace>/
├── llama.cpp/          # llama-server + its shared libraries (libllama.*, libggml*, libmtmd.*)
├── models/             # .gguf model weights + optional mmproj-F16.gguf
├── sessions/           # Created automatically for cold NVMe KV-cache snapshots
└── llamasmores/        # This Rust + Tauri workspace
```

### 1. Install `llama.cpp` (`llama-server`)

Use a recent `llama.cpp` build that supports `--slot-save-path` and `--cache-ram` (for **Inkling 2 Mini**, use a build with looped-layer + `NVFP4` support, e.g. `1.1.0-dev` / build `b12816` or newer).

#### Option A: Prebuilt Release Binaries (Recommended)

Download the release archive matching your OS and GPU backend from the [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases) page:

* **Linux (AMD / Intel / NVIDIA Vulkan, or CUDA / ROCm):**
  Download the appropriate `llama-*-bin-ubuntu-vulkan-x64.tar.gz` (or CUDA/ROCm archive) and extract it into `../llama.cpp/`:
  ```bash
  mkdir -p ../llama.cpp
  tar -xzf llama-*-bin-ubuntu-vulkan-x64.tar.gz -C ../llama.cpp --strip-components=1
  ```
  > **Important:** Keep all bundled shared libraries (`libllama.so*`, `libggml*.so*`, `libmtmd.so*`) in the same directory as `llama-server`. Ensure your Vulkan driver is installed (e.g., Mesa RADV on AMD Linux).
* **macOS (Apple Silicon / Intel):**
  Install via Homebrew or extract the macOS arm64 release tarball:
  ```bash
  brew install llama.cpp
  which llama-server   # e.g., /opt/homebrew/bin/llama-server
  ```
  Then set `llama_server_bin = "/opt/homebrew/bin/llama-server"` and `device = ""` (Metal) in [`llamasmores.toml`](llamasmores.toml).
* **Windows (Vulkan or CUDA):**
  Download the `llama-*-bin-win-vulkan-x64.zip` (or CUDA zip), extract `llama-server.exe` and all accompanying `.dll` files into a folder (e.g., `C:/llama.cpp/`), and set `llama_server_bin = "C:/llama.cpp/llama-server.exe"` in [`llamasmores.toml`](llamasmores.toml).

#### Option B: Build `llama.cpp` from Source

```bash
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp-src
cd /tmp/llama.cpp-src

# Linux/Windows Vulkan (swap -DGGML_VULKAN=ON for -DGGML_CUDA=ON or -DGGML_METAL=ON):
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server -j

mkdir -p /path/to/workspace/llama.cpp
cp -a build/bin/* /path/to/workspace/llama.cpp/
```

#### Verify `llama-server` & Check Your GPU Device ID

```bash
../llama.cpp/llama-server --version
../llama.cpp/llama-server --list-devices
```

Use the device identifier printed by `--list-devices` (e.g., `Vulkan0`, `CUDA0`, `ROCm0`, or `""` on macOS Metal) for each model's `device` setting in [`llamasmores.toml`](llamasmores.toml). Note that `llama_server_bin` in [`llamasmores.toml`](llamasmores.toml) must be either a path relative to `llamasmores.toml` (like `../llama.cpp/llama-server`) or an absolute path (like `/opt/homebrew/bin/llama-server`).

---

### 2. Download Models (GGUF + Optional Vision `mmproj`)

#### Pre-Configured Inkling 2 Mini Models

The default [`llamasmores.toml`](llamasmores.toml) is pre-wired for Unsloth's [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) quantizations inside `../models/`. You only need to download the quant(s) you plan to use (`UD-IQ4_XS` is the default):

Using the Hugging Face CLI (`pip install huggingface_hub` or `uv tool install huggingface_hub`):

```bash
mkdir -p ../models

# Default model (14.65 GiB — best quality/speed on 16 GB VRAM) + vision projector (610 MiB):
hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf \
  mmproj-F16.gguf \
  --local-dir ../models

# Optional: smaller/faster zero-offload quant (12.7 GiB):
hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --local-dir ../models
```

Or with plain `curl` (no Python/CLI needed):

```bash
mkdir -p ../models

curl -L -C - -o ../models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ4_XS.gguf"

curl -L -C - -o ../models/mmproj-F16.gguf \
  "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-F16.gguf"

# Optional Q3 quant:
curl -L -C - -o ../models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q3_K_XL.gguf"
```

#### Adding Any Other GGUF Model (Qwen, Llama, Gemma, Mistral, etc.)

1. Download any `.gguf` file into `../models/` (or anywhere on disk).
2. Add a `[models.<your-model-id>]` section to [`llamasmores.toml`](llamasmores.toml) pointing `model_path` to that file (see [Configuration](#configuration-llamasmorestoml) below; omit `mmproj_path` and `override_tensor` for text-only or fully GPU-resident models).
3. Optionally update `default_model = "<your-model-id>"` under `[server]`.

### 3. Linux GUI Runtime (Only for `llamasmores-tauri`)

If you run `llamasmores-tauri` on a KDE/non-GNOME Linux desktop, install the WebKitGTK 4.1 runtime library (not needed for `llamasmores-daemon`):

```bash
# Fedora:
sudo dnf install webkit2gtk4.1

# Debian / Ubuntu:
sudo apt install libwebkit2gtk-4.1-0
```

---

## Quick Start

### 1. Launch LlamaSmores

```bash
# Option A: Headless daemon (works out of the box on Fedora 45, no extra host packages)
./target/release/llamasmores-daemon ./llamasmores.toml

# Option B: Tauri desktop + system tray app
# (Fedora KDE requires the webkit2gtk4.1 runtime library: `sudo dnf install webkit2gtk4.1`)
# (On AMD/NVIDIA Wayland, prefix with WEBKIT_DISABLE_DMABUF_RENDERER=1 if webview renders blank)
./target/release/llamasmores-tauri
```

### 2. Open the Dashboard

* In the **Tauri app:** Opens automatically (or click **Open Dashboard** in the system tray).
* In any **browser:** `http://127.0.0.1:20499/` (or `/dashboard`).

The dashboard polls `/admin/status` every **2 seconds only while the window has focus** (`Live (2s)` vs. `Paused (unfocused)`) and never wakes the GPU. From the dashboard you can:

* Inspect live GPU VRAM, `/dev/shm` hot tier, and NVMe cold tier usage.
* Pick any configured model and click **Load Model** / **Switch Model**, **Unload**, **Unload + Evict SHM**, **Flush SHM → NVMe**, or **Erase Slot 0**.
* View every active and saved session across all models with location badges (`GPU SLOT 0`, `LLAMA RAM`, `SHM (RAM)`, `NVME`, `UNFLUSHED`), token counts, and preview snippets.
* **Restore**, **Download** (`.bin`), **Upload .bin** (with `qsgg` header validation and automatic token-count detection to transfer caches between identical hosts), or **Delete** sessions.

### 3. Connect OpenAI Clients or Goose CLI

Point any OpenAI-compatible client, IDE, or chat UI at:

```text
http://127.0.0.1:20499/v1
```

#### Example: Using Goose CLI with Named Proxy Sessions

Override Goose's provider, model, and host with environment variables, appending `#<session-name>` to `GOOSE_MODEL`. LlamaSmores strips `#my-session` before forwarding to `llama-server` and pins the KV cache to `sessions/<model>/my-session.bin`:

```bash
# Start a new Goose session backed by sessions/inkling-2-mini-iq4/my-session.bin
GOOSE_PROVIDER=openai \
GOOSE_MODEL=inkling-2-mini-iq4#my-session \
GOOSE_CONTEXT_LIMIT=65536 \
OPENAI_HOST=http://127.0.0.1:20499 \
OPENAI_API_KEY=not-needed \
goose session -n my-session

# Later, after unloading to free VRAM, resume both Goose and the warm KV cache:
GOOSE_PROVIDER=openai \
GOOSE_MODEL=inkling-2-mini-iq4#my-session \
GOOSE_CONTEXT_LIMIT=65536 \
OPENAI_HOST=http://127.0.0.1:20499 \
OPENAI_API_KEY=not-needed \
goose session --resume -n my-session
```

One-shot `goose run` example:

```bash
GOOSE_PROVIDER=openai \
GOOSE_MODEL=inkling-2-mini-iq4#hello-world \
GOOSE_CONTEXT_LIMIT=65536 \
OPENAI_HOST=http://127.0.0.1:20499 \
OPENAI_API_KEY=not-needed \
goose run -n hello-world -t "Hello world! Introduce yourself in one short sentence."
```

---

## Multi-Model Switching & Session Strategy

### Multi-Model Hot-Swapping

Configure as many GGUF models as you want under `[models.<id>]` in [`llamasmores.toml`](llamasmores.toml). Every model gets its own isolated snapshot namespace (`sessions/<model_id>/`) so incompatible KV caches never collide.

When an incoming request targets a different model—for example, sending `"model": "inkling-2-mini-q3#quick-chat"` while `inkling-2-mini-iq4` is loaded—LlamaSmores automatically:

1. Waits for any in-flight stream to finish cleanly.
2. Saves the outgoing model's active slot to `/dev/shm/<old_model>/` and flushes dirty snapshots to NVMe.
3. Terminates the outgoing `llama-server` process group (releasing 100% of VRAM).
4. Starts `llama-server` for the requested model and restores `<new_model>/<session>.bin` if it exists.

Background polls to `/`, `/favicon.ico`, `/health`, `/v1/models`, and `/admin/status` respond immediately without waking the GPU.

### How Sessions Are Resolved (4-Level Priority)

1. **`X-Session-Id` header** *(highest priority)* — explicit session name sent by a client.
2. **`#<session-name>` model suffix** — e.g., `"model": "inkling-2-mini-iq4#my-session"` (works in any OpenAI UI without custom headers).
3. **Automatic conversation root fingerprint** *(default fallback when `auto_sessions = true`)* — hashes leading `system`/`developer` messages plus the first `user` message into `conv-<12hex>.bin` and records an 80-character preview snippet for the dashboard.
4. **`default_session` (`last.bin`)** — fallback for raw `/v1/completions` calls without a `messages` array.

### Two-Tier Storage (`/dev/shm` → NVMe)

* **While running:** Active chat switches use `llama-server`'s in-RAM `--cache-ram` pool (`32768 MiB`) while snapshotting outgoing sessions to `/dev/shm/llamasmores/<model>/` with zero NVMe writes.
* **Persistence & demotion:** Dirty `/dev/shm` snapshots flush atomically to NVMe (`../sessions/<model>/`) on `/admin/unload`, `/admin/flush`, after `hot_to_disk_seconds` (`600s` default) of idleness, or on clean shutdown.
* **Auto-promotion & LRU caps:** Restoring a cold NVMe-only snapshot promotes it back to `/dev/shm` automatically (~30 ms). `hot_max_mib` (`4096`) and `disk_max_mib` (`10240`) bound storage, pruning oldest auto-fingerprinted `conv-*` files before user-named snapshots.

---

## Configuration (`llamasmores.toml`)

Relative paths in [`llamasmores.toml`](llamasmores.toml) resolve against the config file's directory. Key sections:

```toml
[server]
proxy_host = "127.0.0.1"
proxy_port = 20499
backend_host = "127.0.0.1"
backend_port = 20498
llama_server_bin = "../llama.cpp/llama-server"
default_model = "inkling-2-mini-iq4"
auto_load_on_startup = false
idle_timeout_seconds = 0        # e.g., 1200 to auto-save & unload after 20 min idle
startup_timeout_seconds = 120

[sessions]
auto_sessions = true
default_session = "last.bin"
cold_dir = "../sessions"
hot_dir = "/dev/shm/llamasmores" # Linux only; automatically direct-NVMe on macOS/Windows
hot_to_disk_seconds = 600
hot_max_mib = 4096
disk_max_mib = 10240

[models.my-new-model]
display_name = "Qwen 3.8 (Q4_K_M)"
model_path = "/path/to/Qwen-3.8-Q4_K_M.gguf"
device = "Vulkan0"              # Leave empty "" on macOS Metal
ctx_size = 65536
cache_type_k = "q4_0"
cache_type_v = "q4_0"
cache_ram = 32768
threads = 16
n_gpu_layers = 99
parallel = 1
flash_attn = "on"
jinja = true
backend_sampling = true
```

Environment overrides supported by `llamasmores-daemon` and `llamasmores-tauri`:
`LLAMASMORES_CONFIG`, `PROXY_HOST`, `PROXY_PORT`, `BACKEND_PORT`, `IDLE_TIMEOUT_SECONDS`, `RUST_LOG`.

---

## Admin HTTP API Reference

All endpoints live on `http://127.0.0.1:20499`:

| Method & Path | Body / Purpose |
|---|---|
| `GET /` or `GET /dashboard` | Web dashboard (zero GPU wake) |
| `GET /health` | Proxy health + `backend_loaded` / `loaded_model` |
| `GET /v1/models` | Lists all configured models with `loaded` state (zero GPU wake) |
| `GET /admin/status` | Full JSON state (backend, VRAM, tiers, models, sessions) |
| `POST /admin/load` | `{"model": "id", "session": "name", "restore": true}` (all fields optional) |
| `POST /admin/unload` | `{"save": true, "evict_hot": false, "session": null}` — saves, flushes to NVMe, stops `llama-server` |
| `POST /admin/flush` | `{"evict_hot": false}` — flushes dirty `/dev/shm` snapshots to NVMe |
| `POST /admin/save` | `{"session": "name"}` — saves active slot to hot tier without unloading |
| `POST /admin/restore` | `{"model": "id", "session": "name"}` — wakes/switches model if needed and restores snapshot |
| `POST /admin/erase` | Clears slot 0 in memory without deleting snapshots |
| `GET /admin/sessions` | Lists all sessions across tiers |
| `DELETE /admin/sessions/{model}/{name}` | Deletes snapshot from both RAM and NVMe |
| `GET /admin/sessions/{model}/{name}/download` | Streams raw `.bin` snapshot |
| `POST /admin/sessions/{model}/{name}/upload` | Streams raw `application/octet-stream` `.bin` upload (`qsgg` validated) |

---

## Performance & Tuning Notes (RX 9070 XT 16 GB + Inkling 2 Mini)

* **Measured warm-resume scaling (`UD-IQ4_XS`, `q4_0` KV, `blk.20–21` CPU offload + `--no-op-offload`):**
  * **1K → 16K warm wake from `0 MiB` model VRAM:** stays flat at **~2.84–2.91 s** (`~2.4 s` model load from OS page cache + `24–38 ms` snapshot restore + `~0.4 s` new turn eval), compared to **18.30 s** cold wake at 16K (**6.3× faster**).
  * **Loaded session switch (`restore`):** stays flat at **~0.40–0.46 s** vs. **15.85 s** cold prefill at 16K (**35.8× faster**).
  * **Real Goose CLI (`4,777` tokens):** cold wake `real 0m12.27s` (TTFT `8.80 s`) → warm wake `real 0m7.12s` (TTFT `3.52 s`, **100% cache hit**).
* **Why `inkling-2-mini-iq4` is the default:** Keeps all 20 layers `blk.0–19` (including all 12 looped layers = 75% of compute) in lossless native `NVFP4`, offloads only 2 non-looped tail layers (`blk.20–21`) with `--no-op-offload` (saving ~351 MiB VRAM), keeps `mmproj` on CPU (`mmproj_offload = false`), and runs **~39–41 t/s** alongside a KDE Plasma desktop.
* **Why snapshots stay tiny:** Inkling 2 Mini's 40 SWA-1024 layers cap out at `~145 MiB`, and only the 8 effective global NoPE layers grow with context (`~9.5 MiB` per 1K tokens at `q4_0`), restoring 16K tokens in `<40 ms`.

---

## Building from Source & Cross-Platform Notes

### Building in Podman (Fedora 45 — Host Untouched)

```bash
# Run unit tests
./build-in-podman.sh cargo test --workspace

# Build release binaries (target/release/llamasmores-daemon and target/release/llamasmores-tauri)
./build-in-podman.sh cargo build --release --workspace
```

### Workspace Layout

```text
llamasmores/
├── Cargo.toml                         # Workspace manifest
├── Containerfile.dev                  # Fedora 45 Rust + Tauri v2 build container
├── build-in-podman.sh                 # Containerized build/test helper
├── llamasmores.toml                   # Multi-model configuration
├── docs/screenshot.png                # Dashboard preview
├── ui/index.html                      # Multi-model web dashboard
└── crates/
    ├── llamasmores-core/              # Config, VRAM, sidecar process, tiered sessions, manager, Axum proxy
    ├── llamasmores-daemon/            # Standalone headless binary
    └── llamasmores-tauri/             # Tauri v2 GUI + native system tray app
```

### Cross-Platform Support

* **Linux:** Full support — `/dev/shm` hot tier → NVMe cold tier, Unix process-group cleanup (`setsid` + `killpg`), AMD DRM `sysfs` VRAM telemetry, GTK3/WebKitGTK Tauri tray app.
* **macOS (Apple Silicon / Intel):** Builds natively on macOS (`cargo build --release`). Automatically skips `/dev/shm` (`hot_dir = None`, relying on macOS's Unified Buffer Cache), uses Unix process-group cleanup, and gracefully shows VRAM as `N/A` until a Metal telemetry adapter is added. Set `device = ""` in `llamasmores.toml` for Metal.
* **Windows:** Core, daemon, and Tauri compile without Unix dependencies (`libc` is Unix-only; `/dev/shm` is skipped automatically). Note: overwriting an existing snapshot/index file on Windows needs a replace-existing rename helper (`MoveFileExW`), and bundling a Windows installer needs an `icons/icon.ico`.
