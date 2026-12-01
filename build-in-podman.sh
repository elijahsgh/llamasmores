#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${LLAMASMORES_BUILD_IMAGE:-llamasmores-dev:fc45}"
CARGO_CACHE_VOL="${LLAMASMORES_CARGO_VOL:-llamasmores-cargo-cache}"

if ! podman image exists "${IMAGE}"; then
  echo "Building Podman dev image ${IMAGE}..."
  podman build -t "${IMAGE}" -f "${SCRIPT_DIR}/Containerfile.dev" "${SCRIPT_DIR}"
fi

CMD=("$@")
if [ ${#CMD[@]} -eq 0 ]; then
  CMD=(cargo build --release)
fi

exec podman run --rm \
  -v "${SCRIPT_DIR}:/workspace:Z" \
  -v "${CARGO_CACHE_VOL}:/usr/local/cargo-cache" \
  -e CARGO_HOME=/usr/local/cargo-cache \
  -w /workspace \
  "${IMAGE}" \
  "${CMD[@]}"
