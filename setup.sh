#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${NEUROFORGE_REPO_URL:-https://github.com/Nicegraduate66/NeuroForge.git}"
USER_HOME="${NEUROFORGE_HOME:-$HOME}"
DEST="${NEUROFORGE_DIR:-$USER_HOME/NeuroForge}"
IMAGE="${NEUROFORGE_IMAGE:-neuroforge:local}"
DATA_DIR="${NEUROFORGE_DATA:-$DEST/data}"
PORT="${NEUROFORGE_PORT:-8000}"

echo "==> NeuroForge setup"

# Re-exec as root with our variables preserved without relying on `sudo -E`,
# which some machines ignore. Only needed when docker is not usable as-is.
if [[ $EUID -ne 0 ]] && ! docker info >/dev/null 2>&1; then
  echo "==> Docker needs elevated access; re-running with sudo"
  exec sudo env \
    "NEUROFORGE_REPO_URL=$REPO_URL" \
    "NEUROFORGE_DIR=$DEST" \
    "NEUROFORGE_IMAGE=$IMAGE" \
    "NEUROFORGE_DATA=$DATA_DIR" \
    "NEUROFORGE_PORT=$PORT" \
    "NEUROFORGE_HOME=$HOME" \
    bash "$(readlink -f "$0")"
fi

# Start the daemon if it is not already running.
if ! docker info >/dev/null 2>&1; then
  echo "==> Starting Docker daemon"
  (service docker start || dockerd >/var/log/neuroforge-dockerd.log 2>&1 &) || true
  for _ in $(seq 1 30); do
    docker info >/dev/null 2>&1 && break
    sleep 1
  done
fi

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
