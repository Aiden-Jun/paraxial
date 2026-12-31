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
from .gallery import Gallery

log = logging.getLogger(__name__)
HERE = Path(__file__).parent
MAX_BYTES = 40 * 1024 * 1024
KEEP = 20
FRESH = {"Cache-Control": "no-cache"}  # browsers must check for a newer page before using a saved one


class Job:
    def __init__(self, folder: tempfile.TemporaryDirectory, path: Path, preview: bytes, offline: bool, id: str, name: str):
        self.folder, self.path, self.preview, self.offline = folder, path, preview, offline
        self.id, self.name = id, name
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
    gallery = Gallery(settings.data_dir / "gallery")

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
                done = ("result", result.model_dump_json())
                try:
                    gallery.add(job.id, job.name, job.preview, [e for e in job.events if e[0] == "progress"] + [done], result)
                except Exception:  # a full disk must not hide the answer
                    log.exception("Could not save the result to the gallery")
                job.add(*done, last=True)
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
        job_id = uuid.uuid4().hex
        job = Job(folder, path, preview.getvalue(), offline or settings.offline, job_id, (photo.filename or "Photo")[:255])
        if not waiting.empty() or any(not j.finished for j in list(jobs.values())):
            job.add("queued", "{}")
        jobs[job_id] = job
        for old in [k for k, j in list(jobs.items()) if j.finished][: max(0, len(jobs) - KEEP)]:
            jobs.pop(old, None)
        waiting.put(job)
        return {"id": job_id}

    def gone() -> HTTPException:
        return HTTPException(404, "This result is no longer available. Add the photo again.")

    @app.get("/api/gallery")
    def saved():
        return Response(json.dumps(gallery.newest_first()), media_type="application/json", headers={"Cache-Control": "no-store"})

    @app.delete("/api/photos/{job_id}", status_code=204)
    def remove(job_id: str):
        if not gallery.remove(job_id):
            raise gone()
        jobs.pop(job_id, None)

    @app.get("/api/photos/{job_id}/events")
    def events(job_id: str):
        if job := jobs.get(job_id):
            stream = job.stream()
        elif job_id in gallery.items:
            stream = (f"event: {kind}\ndata: {data}\n\n" for kind, data in gallery.events(job_id))
        else:
            raise gone()
        return StreamingResponse(stream, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/photos/{job_id}/image")
    def preview(job_id: str, small: bool = False):
        job = jobs.get(job_id)
        if job_id not in gallery.items and not job:
            raise gone()
        photo = gallery.photo(job_id, small) if job_id in gallery.items else job.preview
        return Response(photo, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/")
    def page():
        return FileResponse(HERE / "index.html", headers=FRESH)

    app.mount("/vendor", StaticFiles(directory=HERE / "vendor"))

    @app.get("/{name}")
    def asset(name: str):
        if name not in ("app.js", "motion.js", "style.css"):
            raise HTTPException(404)
        return FileResponse(HERE / name, headers=FRESH)

    return app
