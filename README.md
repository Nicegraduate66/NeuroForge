# NeuroForge

Build and train AI models visually, without writing code. Drag layer nodes onto a canvas, connect them, choose a training target, and watch live metrics.

## Quick start

```bash
./setup.sh
```

Open <http://localhost:8000>. The script clones/pulls the repo, builds the Docker image, mounts `./data` for training files, enables NVIDIA GPUs when detected, and starts the container.

If the repo path or port should differ:

```bash
NEUROFORGE_DIR=~/my-neuroforge NEUROFORGE_PORT=9000 ./setup.sh
```

The image installs CPU-only PyTorch by default, so it never downloads multi-GB CUDA wheels on a machine without an NVIDIA GPU. On a CUDA host, build with GPU torch instead:

```bash
docker build -f docker/Dockerfile -t neuroforge:gpu \
  --build-arg TORCH_VERSION=2.5.1 \
  --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 \
  .
```

`setup.sh` needs Docker. If your user is not in the `docker` group yet, it re-execs itself with `sudo` while preserving the `NEUROFORGE_*` variables; log out and back in after `usermod -aG docker $USER` to avoid the password prompt.

## What it does

- **Node canvas** (React Flow) with typed connection points and drag-to-connect layers.
- **Layer palette**: Input, Dense, Conv2D, Flatten, Dropout, Embedding, LSTM, attention, transformer blocks and Output.
- **Templates**: Transformer Block, Encoder and Classifier Head drop in as grouped nodes; click a sub-component to edit it.
- **Live validation**: shape inference and plain-English fixes, e.g. "Dense needs a flattened input. Add a Flatten node."
- **Training**: choose Local Docker, a remote trainer URL, or a Google Colab link from the always-available target menu.
- **Data**: local folders via the browser File System Access API, plus Creative-Commons/public web sources (Wikipedia, GitHub) fetched by the backend with attribution recorded.
- **Feedback**: loss/accuracy charts, plain-English status, advanced logs, and activation glow on nodes during inference/debug events.

## Architecture

```
apps/web          React + Vite + React Flow editor
packages/shared   GraphSpec types, validation, templates (TypeScript)
apps/trainer      FastAPI: graph -> PyTorch codegen, isolated subprocess, WebSocket streaming
docker/Dockerfile Multi-stage image serving the editor and trainer together
```

The JSON graph is the single source of truth. The trainer generates a readable PyTorch script from it and runs that script in a per-job directory. Users edit the graph, not generated Python.

## Development

```bash
cd packages/shared && npm install && npm test && npm run typecheck
cd apps/web && npm install && npm run typecheck && npm run build
cd apps/trainer && python3 -m venv .venv && .venv/bin/pip install -e .[dev] && .venv/bin/python -m pytest tests
```

Run the editor with `npm run dev` and the API with `uvicorn neuroforge.main:app --port 8000`.

## License

Apache-2.0.
