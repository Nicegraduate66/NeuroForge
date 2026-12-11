from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.websockets import WebSocket, WebSocketDisconnect

from .runner import DATA_DIR, JobManager
from .sources import fetch, save

app = FastAPI(title="NeuroForge Trainer", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = JobManager()


class TrainRequest(BaseModel):
    spec: dict = Field(..., description="GraphSpec JSON from the visual editor")
    sources: list[str] = []


class SourceRequest(BaseModel):
    url: str


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "service": "neuroforge-trainer", "data_dir": str(DATA_DIR)}


@app.post("/api/train")
async def train(request: TrainRequest) -> dict:
    spec = request.spec
    if spec.get("version") != 1:
        raise HTTPException(400, "Unsupported GraphSpec version")
    if not spec.get("nodes") or not spec.get("edges"):
        raise HTTPException(400, "Graph must contain nodes and connections")
    kinds = {n.get("kind") for n in spec["nodes"]}
    if "input" not in kinds or "output" not in kinds:
        raise HTTPException(400, "Graph needs an Input and an Output node")

    job = manager.create(spec, request.sources)
    asyncio.create_task(manager.start(job))
    return {"job_id": job.id, "status": "queued", "target": spec.get("target", "local")}


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return {"job_id": job.id, "status": job.status, "events": job.log}


@app.post("/api/sources")
async def add_source(request: SourceRequest) -> dict:
    try:
        fetched = fetch(request.url)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Could not fetch source: {exc}") from exc
    path = save(fetched, str(DATA_DIR))
    return {
        "source": fetched.source,
        "license": fetched.license,
        "records": len(fetched.records),
        "path": path,
    }


WEB_DIR = Path(os.environ.get("NEUROFORGE_WEB_DIR", "/app/web"))
if WEB_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def web_app(path: str) -> FileResponse:
        if path.startswith("api/") or path.startswith("ws/"):
            raise HTTPException(404, "Not found")
        target = WEB_DIR / path
        return FileResponse(target if target.is_file() else WEB_DIR / "index.html")


@app.websocket("/ws/train")
async def train_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    queue = manager.subscribe()
    try:
        while True:
            event = await queue.get()
            await websocket.send_text(json.dumps(event))
    except WebSocketDisconnect:
        pass
    finally:
        manager.unsubscribe(queue)
