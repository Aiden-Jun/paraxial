"""Open finished results in a real browser, because the page once crashed halfway through drawing one."""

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
from paraxial.records import Answer, Candidate, Clues, Evidence, Place, Ranked, Result, SceneItem, TextLine
from paraxial.web.server import create_app
from tests.test_server import png

CHROME = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           shutil.which("google-chrome"), shutil.which("chromium")) if c and Path(c).exists()), None)
pytestmark = pytest.mark.skipif(CHROME is None, reason="needs Chrome")
PIN = re.compile(r'class="[^"]*\bpin\b')


def result(level="street"):
    clue = dict(candidate_id="a", kind="business")
    ranked = [Ranked(candidate=Candidate(id="a", lat=40.758, lon=-73.985, sources={"geoclip": 1},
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
        settings = load().model_copy(update={"tile_url": "/missing/{z}/{x}/{y}.png", **settings})
        app = create_app(settings, lambda path, on_event, offline: result(level), lambda s: [])
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error", timeout_graceful_shutdown=1))
        servers.append(server)
        threading.Thread(target=server.run, daemon=True).start()
        while not server.started:
            time.sleep(.02)
        url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        id = id or httpx.post(f"{url}/api/photos", files={"photo": ("a.png", png())}).json()["id"]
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
    assert PIN.search(page) and 'class="sign' in page


def test_labels_point_at_the_evidence_in_the_photo(show):
    page = show()
    assert set(re.findall(r'class="tag[^"]*"[^>]*>([^<]+)<', page)) == {"AERIE", "Yellow Taxi"}
    assert len(re.findall(r'<line [^>]*class="pointer', page)) == 2


def test_unknown_place_still_lists_evidence_without_a_pin(show):
    page = show("unknown")
    assert inside(page, "place") == "Location unknown"
    assert "Aerie" in inside(page, "for") and not PIN.search(page)


def test_offline_result_loads_no_map(show):
    page = show(offline=True)
    assert "Aerie" in inside(page, "for") and "leaflet-container" not in page


def test_expired_result_says_so(show):
    page = show(id="0" * 32)
    assert "no longer available" in inside(page, "error") and 'data-state="start"' in page
