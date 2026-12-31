"""Open finished results in a real browser, because the page once crashed halfway through drawing one."""

import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from paraxial.config import load
from paraxial.pipeline import Event
from paraxial.records import Answer, Candidate, Clues, Evidence, Place, Ranked, Result, SceneItem, TextLine
from paraxial.transcript import Note
from paraxial.web.server import create_app
from tests.test_server import png

CHROME = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           shutil.which("google-chrome"), shutil.which("chromium")) if c and Path(c).exists()), None)
pytestmark = pytest.mark.skipif(CHROME is None, reason="needs Chrome")
PIN = re.compile(r'class="[^"]*\bpin\b')


def result(level="street"):
    clue = dict(candidate_id="a", kind="business")
    ranked = [Ranked(candidate=Candidate(id="a", lat=40.758, lon=-73.985, sources={"geoclip": 1, "signs": 1},
                                         place=Place(city="New York City", country="United States")),
                     score=1, share=.9, evidence=[
                         Evidence(**clue, clue="Aerie", group="sign:aerie", value=1, note="On the map nearby"),
                         Evidence(**clue, clue="Yellow Taxi", group="sign:yellow taxi", value=.5, note="Fits"),
                         Evidence(**clue, clue="Traffic keeps left", group="driving", value=-1, note="Drives right")])]
    found = {} if level == "unknown" else dict(lat=40.758, lon=-73.985, radius_km=.5)
    answer = Answer(level=level, label="Near Aerie, New York City", confidence=.9, ranked=ranked, **found)
    lines = [TextLine(text="AERIE", box=(.1, .2, .3, .1), confidence=1)]
    items = [SceneItem(kind="road", name="Yellow Taxi", seen="a taxi", box=(.6, .2, .2, .2))]
    return Result(answer=answer, visual_only=answer, metadata_trust="none", clues=Clues(lines=lines, items=items), triage=None)


@pytest.fixture
def show(tmp_path):
    servers = []

    def open_page(level="street", id=None, **settings):
        # Tiles point at a missing local file, so the test never uses the network.
        settings = load().model_copy(update={"tile_url": "/missing/{z}/{x}/{y}.png", "data_dir": tmp_path / "data", **settings})
        def analyze(path, on_event, offline):
            on_event(Event(step="scene", status="started"))
            on_event(Event(step="scene", status="note", notes=[Note(who="Qwen", said=["Aerie: <i>blue sign</i>"])]))
            on_event(Event(step="scene", status="done", seconds=1, summary="1 details"))
            return result(level)

        app = create_app(settings, analyze, lambda s: [])
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error", timeout_graceful_shutdown=1))
        servers.append(server)
        threading.Thread(target=server.run, daemon=True).start()
        while not server.started:
            time.sleep(.02)
        url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        sent = httpx.post(f"{url}/api/photos", files={"photo": ("a.png", png())}).json()["id"]
        httpx.get(f"{url}/api/photos/{sent}/events")  # wait until it has finished
        id = id or sent
        return subprocess.run([CHROME, "--headless=new", f"--user-data-dir={tmp_path}", "--no-first-run",
                               "--virtual-time-budget=5000", "--dump-dom", f"{url}/#{id}"],
                              capture_output=True, text=True, timeout=40).stdout

    yield open_page
    for server in servers:
        server.should_exit = True


def inside(page, id):
    return re.search(rf'id="{id}"[^>]*>(.*?)</(?:ul|h1|p)>', page, re.S)[1]


def test_street_result_shows_evidence_map_and_signs(show):
    page = show()
    assert "Near Aerie" in inside(page, "place")
    assert "Aerie" in inside(page, "for") and "Traffic keeps left" in inside(page, "against")
    assert "Signs" in inside(page, "for")
    assert PIN.search(page) and page.count('class="sign ') == 2


def test_labels_point_at_the_evidence_in_the_photo(show):
    page = show()
    assert set(re.findall(r'class="tag[^"]*"[^>]*>([^<]+)<', page)) == {"AERIE", "Yellow Taxi"}
    assert len(re.findall(r'<line [^>]*class="pointer', page)) == 2


def test_unknown_place_still_lists_evidence_without_a_pin(show):
    page = show("unknown")
    assert inside(page, "place") == "Location unknown"
    assert "Aerie" in inside(page, "for") and not PIN.search(page)


def test_strength_says_how_often_it_was_right_only_when_calibrated(show, monkeypatch):
    assert "calibrated yet" in inside(show(), "caution")
    tested = result()
    tested.answer.chance, tested.answer.calibrated = .81, True
    monkeypatch.setitem(globals(), "result", lambda level: tested)
    page = show()
    assert inside(page, "caution") == "About 8 in 10 answers like this were right in testing."
    assert "Strong match" in page


def test_results_saved_before_calibration_still_open(show, monkeypatch):
    class Old:
        """What an older version saved: no chance or caution."""
        def __init__(self, new):
            self.answer, self.new = new.answer, new

        def model_dump_json(self):
            data = json.loads(self.new.model_dump_json())
            for part in ("answer", "visual_only"):
                del data[part]["chance"], data[part]["caution"]
            return json.dumps(data)

    monkeypatch.setitem(globals(), "result", lambda level, new=result(): Old(new))
    page = show()
    assert "Near Aerie" in inside(page, "place") and "calibrated yet" in inside(page, "caution")


def test_offline_result_loads_no_map(show):
    page = show(offline=True)
    assert "Aerie" in inside(page, "for") and "leaflet-container" not in page


def test_gallery_shows_finished_results(show):
    page = show(id="gallery")
    assert "1 saved result" in inside(page, "gallery-note")
    assert "Near Aerie, New York City" in page and 'data-state="gallery"' in page


def test_expired_result_says_so(show):
    page = show(id="0" * 32)
    assert "no longer available" in inside(page, "error") and 'data-state="start"' in page


def test_steps_show_what_the_model_said(show):
    steps = show().split('id="steps"')[1].split("</ol>")[0]
    assert "Aerie: &lt;i&gt;blue sign" in steps  # as text, never as HTML
