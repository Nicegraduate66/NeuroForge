"""Isolated training job runner.

Generated code is written into a per-job directory and executed as a Python
subprocess. It cannot be injected from the browser: only graph-derived code is
ever run. Output is JSON lines consumed by the WebSocket broadcaster.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .codegen import generate_source

DATA_DIR = Path(os.environ.get("NEUROFORGE_DATA_DIR", "/data"))
JOBS_DIR = Path(os.environ.get("NEUROFORGE_JOBS_DIR", "/tmp/neuroforge-jobs"))


@dataclass
class Job:
    id: str
    spec: dict[str, Any]
    sources: list[str]
    status: str = "queued"
    log: list[dict[str, Any]] = field(default_factory=list)
    process: asyncio.subprocess.Process | None = None


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.listeners: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self.listeners.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self.listeners.discard(queue)

    async def broadcast(self, job_id: str, event: dict[str, Any]) -> None:
        payload = {"job_id": job_id, **event}
        for queue in list(self.listeners):
            await queue.put(payload)

    def create(self, spec: dict[str, Any], sources: list[str]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], spec=spec, sources=sources)
        self.jobs[job.id] = job
        return job

    async def start(self, job: Job) -> None:
        if job.status != "queued":
            return
        job.status = "running"
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        workdir = JOBS_DIR / job.id
        workdir.mkdir(parents=True, exist_ok=True)
        source = generate_source(job.spec, job.sources)
        script = workdir / "train.py"
        script.write_text(source)
        await self.broadcast(job.id, {"event": "status", "message": "Generated PyTorch training script"})
        await self.broadcast(job.id, {"event": "code", "message": source})

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["NEUROFORGE_JOB_ID"] = job.id

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(script),
            cwd=str(workdir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        job.process = proc
        assert proc.stdout is not None
        assert proc.stderr is not None
        await asyncio.gather(
            self._consume(job, proc.stdout),
            self._consume_stderr(job, proc.stderr),
        )
        code = await proc.wait()
        if code == 0:
            job.status = "done"
            if not any(entry.get("event") == "done" for entry in job.log):
                await self.broadcast(job.id, {"event": "done", "message": "Training complete"})
        else:
            job.status = "failed"
            await self.broadcast(job.id, {"event": "error", "message": f"Trainer exited with code {code}"})

    async def _consume(self, job: Job, stream: asyncio.StreamReader) -> None:
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode(errors="replace").strip()
            if not text:
                continue
            try:
                import json

                event = json.loads(text)
            except json.JSONDecodeError:
                event = {"event": "log", "message": text}
            job.log.append(event)
            if event.get("event") == "metric":
                event = {
                    "event": "metric",
                    "epoch": event.get("epoch"),
                    "loss": event.get("loss"),
                    "accuracy": event.get("accuracy"),
                    "val_loss": event.get("val_loss"),
                    "val_accuracy": event.get("val_accuracy"),
                }
            await self.broadcast(job.id, event)

    async def _consume_stderr(self, job: Job, stream: asyncio.StreamReader) -> None:
        while True:
            line = await stream.readline()
            if not line:
                break
            message = line.decode(errors="replace").strip()
            if message:
                await self.broadcast(job.id, {"event": "log", "message": f"[stderr] {message}"})

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)
