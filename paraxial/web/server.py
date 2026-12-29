"""Local web server. One photo is analyzed at a time; others wait their turn."""

import io
import json
import logging
import queue
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..clients.ollama import OllamaDown, missing_models
from ..clues.metadata import UnreadablePhoto, open_photo
from ..config import Settings, load
from ..pipeline import build_services, run

log = logging.getLogger(__name__)
HERE = Path(__file__).parent
MAX_BYTES = 40 * 1024 * 1024
KEEP = 20


class Job:
    def __init__(self, folder: tempfile.TemporaryDirectory, path: Path, preview: bytes, offline: bool):
        self.folder, self.path, self.preview, self.offline = folder, path, preview, offline
        self.events: list[tuple[str, str]] = []
        self.finished = False
        self.changed = threading.Condition()

    def add(self, kind: str, data: str, last: bool = False) -> None:
        with self.changed:
            self.events.append((kind, data))
            self.finished = self.finished or last
            self.changed.notify_all()

    def stream(self):
        """Replay everything so far, then follow until the end."""
        sent = 0
        while True:
            with self.changed:
                if sent == len(self.events) and not self.finished:
                    self.changed.wait(timeout=15)
                fresh, finished = self.events[sent:], self.finished
            sent += len(fresh)
            for kind, data in fresh:
                yield f"event: {kind}\ndata: {data}\n\n"
            if finished:
                return
            if not fresh:
                yield ": waiting\n\n"


def create_app(settings: Settings | None = None, analyze: Callable | None = None,
               missing: Callable = missing_models, hosts: Iterable[str] = ()) -> FastAPI:
    settings = settings or load()
    jobs: OrderedDict[str, Job] = OrderedDict()
    waiting: queue.Queue[Job] = queue.Queue()

    if analyze is None:
        services = None

        def analyze(path, on_event, offline):
            nonlocal services
            services = services or build_services(settings)
            return run(path, services, on_event, offline=offline)

    def work() -> None:
        while True:
            job = waiting.get()
            try:
                result = analyze(job.path, lambda e: job.add("progress", e.model_dump_json()), job.offline)
                job.add("result", result.model_dump_json(), last=True)
            except Exception as error:
                log.exception("Analysis failed")
                known = isinstance(error, (OllamaDown, UnreadablePhoto))
                message = str(error) if known else "Something went wrong while analyzing this photo. Try again."
                job.add("error", json.dumps({"message": message}), last=True)
            finally:
                job.folder.cleanup()

    threading.Thread(target=work, daemon=True).start()
    app = FastAPI(title="paraxial", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver", *hosts])

    @app.get("/api/status")
    def status():
        try:
            commands, message = missing(settings), ""
        except OllamaDown as error:
            commands, message = [], str(error)
        except Exception:
            log.exception("Could not check models")
            commands, message = [], "Ollama isn't answering properly. Restart it, then reload this page."
        return {"ready": not commands and not message, "commands": commands, "message": message,
                "offline": settings.offline, "tile_url": None if settings.offline else settings.tile_url}

    @app.post("/api/photos")
    def upload(photo: UploadFile, offline: bool = Form(False)):
        data = photo.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "This photo is over 40 MB. Try a smaller copy.")
        folder = tempfile.TemporaryDirectory(prefix="paraxial-")
        path = Path(folder.name) / "photo"
        path.write_bytes(data)
        try:
            image, _ = open_photo(path)
        except UnreadablePhoto as error:
            folder.cleanup()
            raise HTTPException(400, str(error)) from error
        image.thumbnail((1600, 1600))
        preview = io.BytesIO()
        image.save(preview, "JPEG", quality=85)
        job, job_id = Job(folder, path, preview.getvalue(), offline or settings.offline), uuid.uuid4().hex
        if not waiting.empty() or any(not j.finished for j in list(jobs.values())):
            job.add("queued", "{}")
        jobs[job_id] = job
        for old in [k for k, j in list(jobs.items()) if j.finished][: max(0, len(jobs) - KEEP)]:
            jobs.pop(old, None)
        waiting.put(job)
        return {"id": job_id}

    def find(job_id: str) -> Job:
        if job_id not in jobs:
            raise HTTPException(404, "This result is no longer available. Add the photo again.")
        return jobs[job_id]

    @app.get("/api/photos/{job_id}/events")
    def events(job_id: str):
        return StreamingResponse(find(job_id).stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/photos/{job_id}/image")
    def preview(job_id: str):
        return Response(find(job_id).preview, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/")
    def page():
        return FileResponse(HERE / "index.html")

    app.mount("/vendor", StaticFiles(directory=HERE / "vendor"))

    @app.get("/{name}")
    def asset(name: str):
        if name not in ("app.js", "motion.js", "style.css"):
            raise HTTPException(404)
        return FileResponse(HERE / name)

    return app
