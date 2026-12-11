#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${NEUROFORGE_REPO_URL:-https://github.com/neuroforge/neuroforge.git}"
DEST="${NEUROFORGE_DIR:-$HOME/neuroforge}"
IMAGE="${NEUROFORGE_IMAGE:-neuroforge:local}"
DATA_DIR="${NEUROFORGE_DATA:-$DEST/data}"
PORT="${NEUROFORGE_PORT:-8000}"

echo "==> NeuroForge setup"

if [[ -d "$DEST/.git" ]]; then
  echo "==> Updating existing checkout at $DEST"
  git -C "$DEST" pull --ff-only
elif [[ -e "$DEST" ]]; then
  echo "ERROR: $DEST exists but is not a git checkout. Set NEUROFORGE_DIR to another path." >&2
  exit 1
else
  echo "==> Cloning $REPO_URL into $DEST"
  git clone "$REPO_URL" "$DEST"
fi

mkdir -p "$DATA_DIR"

echo "==> Building image $IMAGE"
docker build -f "$DEST/docker/Dockerfile" -t "$IMAGE" "$DEST"

GPU_ARGS=()
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "==> NVIDIA GPU detected; enabling --gpus all"
  GPU_ARGS=(--gpus all)
else
  echo "==> No NVIDIA GPU detected; training on CPU"
fi

if docker ps -a --format '{{.Names}}' | grep -qx neuroforge; then
  echo "==> Removing previous neuroforge container"
  docker rm -f neuroforge >/dev/null
fi

echo "==> Starting NeuroForge on http://localhost:$PORT"
docker run -d --name neuroforge \
  -p "$PORT:8000" \
  -v "$DATA_DIR:/data" \
  "${GPU_ARGS[@]}" \
  "$IMAGE"

echo "==> Ready. Open http://localhost:$PORT"
echo "    Training data folder: $DATA_DIR"
echo "    Logs: docker logs -f neuroforge"
