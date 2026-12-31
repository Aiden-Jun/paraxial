"""Run every stage, keep going when one fails, and report progress."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .calibrate import apply, load_table
from .clues.hints import country_hints
from .clues.metadata import open_photo
from .clues.scene import describe, locate
from .clues.text import read_text
from .config import Settings
from .decide import decide, same_claim, metadata_trust, tie_break
from .propose import propose
from .records import Clues, Result, SceneItem, TextLine
from .transcript import Heard, Note
from .triage import triage
from .verify import verify

log = logging.getLogger(__name__)
SOURCES = {"geoclip": "GeoCLIP", "qwen": "Qwen", "signs": "signs", "metadata": "photo metadata"}
PENALTY = 0.8  # confidence multiplier for each step that failed


class Event(BaseModel):
    step: str
    status: Literal["started", "note", "done", "failed"]
    seconds: float | None = None
    summary: str = ""
    lines: list[TextLine] = []  # signs and where they are, sent once they are read
    items: list[SceneItem] = []  # other clues, sent once they are located
    notes: list[Note] = []  # what a model said, sent as soon as it answers


@dataclass
class Services:
    settings: Settings
    vision: Any
    decider: Any
    guesser: Any
    gazetteer: Any
    osm: Any  # None when offline
    read_text: Callable = read_text
    brands: Any = None  # None recognizes only the best-known chains
    calibration: dict | None = None  # None leaves match strength uncalibrated


def build_services(settings: Settings) -> Services:
    from .clients.brands import Brands
    from .clients.gazetteer import Gazetteer
    from .clients.geoclip import GeoGuesser
    from .clients.ollama import Decider, Vision
    from .clients.osm import Osm

    return Services(settings, Vision(settings.vision_model), Decider(settings.decision_model), GeoGuesser(),
                    Gazetteer(settings.data_dir), Osm(settings.overpass_url, settings.data_dir / "osm.sqlite"),
                    brands=Brands(settings.data_dir), calibration=load_table(settings))


def run(path: Path, services: Services, on_event: Callable[[Event], None] = lambda e: None,
        offline: bool | None = None) -> Result:
    s, failed, current = services, [], ""
    osm = None if (s.settings.offline if offline is None else offline) else s.osm

    def tell(who: str, said: list[str]) -> None:
        on_event(Event(step=current, status="note", notes=[Note(who=who, said=said)]))

    def heard(note: Note) -> None:
        on_event(Event(step=current, status="note", notes=[note]))

    vision = Heard(s.vision, f"Qwen ({s.settings.vision_model})", heard)
    decider = Heard(s.decider, f"Decision model ({s.settings.decision_model})", heard)

    def step(name: str, work: Callable[[], Any], say: Callable[[Any], str], fallback: Any) -> Any:
        nonlocal current
        current = name
        on_event(Event(step=name, status="started"))
        start, before = time.monotonic(), len(failed)
        try:
            value = work()
            summary = say(value)
            if len(failed) > before:
                summary += f". Unavailable: {', '.join(failed[before:])}"
            on_event(Event(step=name, status="done", seconds=time.monotonic() - start, summary=summary,
                           lines=value if name == "text" else [],
                           items=value if name == "locate" else []))
            return value
        except Exception as error:
            log.exception("%s failed", name)
            failed.append(name)
            on_event(Event(step=name, status="failed", seconds=time.monotonic() - start, summary=str(error)[:200]))
            return fallback

    current = "metadata"
    on_event(Event(step="metadata", status="started"))
    start = time.monotonic()
    image, metadata = open_photo(path)  # an unreadable photo ends the run
    clues = Clues(metadata=metadata)
    where = "none in the file"
    if metadata.lat is not None:
        where = f"{metadata.lat:.5f}, {metadata.lon:.5f}"
        try:
            where += f", near {s.gazetteer.nearest(metadata.lat, metadata.lon).label()}"
        except Exception:
            log.exception("Naming the GPS location failed")
    tell("Photo metadata", [
        f"Time taken: {metadata.taken_at:%Y-%m-%d %H:%M:%S}" if metadata.taken_at else "Time taken: none in the file",
        f"GPS location: {where}", f"Camera: {metadata.camera or 'none in the file'}"])
    has = [n for n, v in (("time", metadata.taken_at), ("GPS", metadata.lat)) if v is not None]
    on_event(Event(step="metadata", status="done", seconds=time.monotonic() - start,
                   summary=f"Found {' and '.join(has)}" if has else "None found"))

    def read():
        lines = s.read_text(image, download=osm is not None)
        tell("Sign reader", [f"\u201c{l.text}\u201d ({l.confidence:.0%} sure{f', language: {l.language}' if l.language else ''})"
                             for l in lines] or ["No text found"])
        return lines

    clues.lines = step("text", read, lambda v: f"{len(v)} lines of text", [])
    clues.items = step("scene", lambda: describe(image, vision), lambda v: f"{len(v)} details", [])

    clues.items = step("locate", lambda: locate(image, clues.items, vision),
                       lambda v: f"{sum(i.box is not None for i in v)} of {len(v)} marked on the photo", clues.items)

    try:
        hints = country_hints(clues.lines, clues.items, s.brands)
    except Exception:
        log.exception("Reading country hints failed")
        failed.append("signs")
        hints = []

    def ask_triage():
        answer = triage(image, clues, decider)
        if answer is None:
            raise RuntimeError("The decision model gave no usable answer.")
        return answer

    quick = step("triage", ask_triage,
                 lambda t: f"{'Indoors' if t.indoor > 0.5 else 'Outdoors'}, setting: {t.setting}", None)
    def suggest():
        found = propose(image, clues, quick, s.guesser, vision, s.gazetteer, failed, hints)
        if hints:
            tell("Country clues from signs", [f"{h.reason} (from \u201c{h.text}\u201d)" for h in hints])
        tell("All suggestions together", [
            f"{c.place.label()}: {', '.join(f'{SOURCES.get(k, k)} {v:.0%}' for k, v in c.sources.items())}" for c in found]
            or ["No places suggested"])
        return found

    candidates = step("places", suggest,
                      lambda v: f"{len(v)} possible places", [])

    def check():
        fits = None
        if candidates and "geoclip" not in failed:
            try:
                fits = dict(zip([c.id for c in candidates], s.guesser.compare(image, [(c.lat, c.lon) for c in candidates])))
            except Exception:
                log.exception("Comparing the places with the photo failed")
                failed.append("geoclip")
        return verify(candidates, clues, quick, osm, decider, s.gazetteer, failed, hints, fits, s.brands)

    evidence = step("checks", check,
                    lambda v: f"{sum(e.value is not None for e in v)} checks made", [])

    def rank():
        weights, thresholds = s.settings.weights, s.settings.thresholds
        visual = decide(candidates, evidence, weights, thresholds, use_metadata=False)
        # The second look uses the visual ranking, so metadata can't steer it.
        extra = tie_break(visual, image, vision)
        if extra:
            evidence.extend(extra)
            visual = decide(candidates, evidence, weights, thresholds, use_metadata=False)
        answer = decide(candidates, evidence, weights, thresholds, use_metadata=True)
        tell("Ranking, by share of the total score", [f"{r.candidate.place.label()}: {r.share:.0%}" for r in answer.ranked[:10]]
             or ["Nothing to rank"])
        return answer, visual

    ranked = step("ranking", rank, lambda v: v[0].label, None)
    if ranked is None:
        ranked = tuple(decide(candidates, evidence, s.settings.weights, s.settings.thresholds, use_metadata=m)
                       for m in (True, False))
    answer, visual = ranked
    penalty = PENALTY ** len(failed)
    for a in ranked:
        # Testing used runs where every step worked, so the penalty comes after, and lowers the chance in full.
        chance = apply(a.level, a.confidence, s.calibration)
        a.chance = None if chance is None else chance * penalty
        a.few = (s.calibration or {}).get("few", {}).get(a.level)
        a.confidence *= penalty
    # Only answers from the image alone, with the map and every step working, were tested.
    visual.calibrated = visual.chance is not None and osm is not None and not failed
    if same_claim(answer, visual):
        answer.chance, answer.calibrated = visual.chance, visual.calibrated
    return Result(answer=answer, visual_only=visual, clues=clues, triage=quick, failed_steps=failed,
                  metadata_trust=metadata_trust(visual, metadata, candidates, evidence))
