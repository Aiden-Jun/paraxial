import io
import json
import threading

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from paraxial.clients.ollama import OllamaDown
from paraxial.config import load
from paraxial.pipeline import Event
from paraxial.records import Answer, Clues, Result
from paraxial.web.server import MAX_BYTES, create_app


def result(label):
    a = Answer(level="unknown", label=label)
    return Result(answer=a, visual_only=a, metadata_trust="none", clues=Clues(), triage=None)


def png(width=20):
    out = io.BytesIO()
    Image.new("RGB", (width, 10)).save(out, "PNG")
    return out.getvalue()


def client(analyze=None, missing=lambda s: [], **settings):
    return TestClient(create_app(load().model_copy(update=settings), analyze or
                                 (lambda path, on_event, offline: result("x")), missing))


def send(c, data):
    return c.post("/api/photos", files={"photo": ("a.jpg", data)})


def events(c, id):
    blocks = c.get(f"/api/photos/{id}/events").text.strip().split("\n\n")
    return [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in blocks if b.startswith("event")]


def test_unreadable_and_oversized():
    c = client()
    bad = send(c, b"hello")
    assert (bad.status_code, bad.json()["detail"]) == (400, "This file isn't a photo we can read.")
    assert send(c, b"0" * (MAX_BYTES + 1)).status_code == 413


def test_two_photos_run_in_turn_without_mixing():
    gate, running, most = threading.Event(), [], []

    def analyze(path, on_event, offline):
        running.append(1)
        most.append(len(running))
        gate.wait(5)
        width = str(Image.open(path).size[0])
        on_event(Event(step="text", status="started", summary=width))
        running.pop()
        return result(width)

    c = client(analyze)
    ids = [send(c, png(w)).json()["id"] for w in (21, 22)]
    gate.set()
    first, second = events(c, ids[0]), events(c, ids[1])
    assert first[-1][1]["answer"]["label"] == "21" and second[-1][1]["answer"]["label"] == "22"
    assert max(most) == 1 and second[0][0] == "queued"
    assert events(c, ids[0]) == first  # opening it late replays everything


def test_crash_ends_with_an_error_and_removes_the_file():
    seen = []

    def analyze(path, on_event, offline):
        seen.append(path)
        raise RuntimeError("secret detail")

    c = client(analyze)
    kind, data = events(c, send(c, png()).json()["id"])[-1]
    assert kind == "error" and "secret" not in data["message"]
    for _ in range(100):
        if not seen[0].exists():
            break
        threading.Event().wait(.02)
    assert not seen[0].exists()


def test_status_reports_what_is_needed():
    s = client(missing=lambda s: ["ollama pull d3.1-nano"]).get("/api/status").json()
    assert s["ready"] is False and s["commands"] == ["ollama pull d3.1-nano"]

    def down(settings):
        raise OllamaDown()
    assert "Ollama isn't running" in client(missing=down).get("/api/status").json()["message"]


def test_offline_setting_gives_no_tiles():
    assert client(offline=True).get("/api/status").json()["tile_url"] is None


@pytest.mark.parametrize("path", ["/", "/app.js", "/motion.js", "/style.css", "/vendor/leaflet/leaflet.js"])
def test_page_files_load(path):
    assert client().get(path).status_code == 200


def test_source_files_and_other_hosts_are_refused():
    assert client().get("/server.py").status_code == 404
    assert client().get("/", headers={"host": "evil.example"}).status_code == 400


def test_only_named_network_addresses_are_allowed():
    c = TestClient(create_app(load(), lambda *a, **k: result("x"), lambda s: [], hosts=["10.0.0.12"]))
    assert c.get("/", headers={"host": "10.0.0.12:8321"}).status_code == 200
    assert c.get("/", headers={"host": "evil.example"}).status_code == 400
    assert client().get("/", headers={"host": "10.0.0.12:8321"}).status_code == 400
