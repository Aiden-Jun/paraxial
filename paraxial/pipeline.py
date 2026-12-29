"""Run every stage, keep going when one fails, and report progress."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .clues.metadata import open_photo
from .clues.scene import describe, locate
from .clues.text import read_text
from .config import Settings
from .decide import decide, metadata_trust, tie_break
from .propose import propose
from .records import Clues, Result, SceneItem, TextLine
from .triage import triage
from .verify import verify

log = logging.getLogger(__name__)
PENALTY = 0.8  # confidence multiplier for each step that failed


class Event(BaseModel):
    step: str
    status: Literal["started", "done", "failed"]
    seconds: float | None = None
    summary: str = ""
    lines: list[TextLine] = []  # signs and where they are, sent once they are read
    items: list[SceneItem] = []  # other clues, sent once they are located


@dataclass
class Services:
    settings: Settings
    vision: Any
    decider: Any
    guesser: Any
    gazetteer: Any
    osm: Any  # None when offline
    read_text: Callable = read_text


def build_services(settings: Settings) -> Services:
    from .clients.gazetteer import Gazetteer
    from .clients.geoclip import GeoGuesser
    from .clients.ollama import Decider, Vision
    from .clients.osm import Osm

    return Services(settings, Vision(settings.vision_model), Decider(settings.decision_model), GeoGuesser(),
                    Gazetteer(settings.data_dir), Osm(settings.overpass_url, settings.data_dir / "osm.sqlite"))


def run(path: Path, services: Services, on_event: Callable[[Event], None] = lambda e: None,
        offline: bool | None = None) -> Result:
    s, failed = services, []
    osm = None if (s.settings.offline if offline is None else offline) else s.osm

    def step(name: str, work: Callable[[], Any], say: Callable[[Any], str], fallback: Any) -> Any:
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

    on_event(Event(step="metadata", status="started"))
    start = time.monotonic()
    image, metadata = open_photo(path)  # an unreadable photo ends the run
    clues = Clues(metadata=metadata)
    has = [n for n, v in (("time", metadata.taken_at), ("GPS", metadata.lat)) if v is not None]
    on_event(Event(step="metadata", status="done", seconds=time.monotonic() - start,
                   summary=f"Found {' and '.join(has)}" if has else "None found"))

    clues.lines = step("text", lambda: s.read_text(image), lambda v: f"{len(v)} lines of text", [])
    clues.items = step("scene", lambda: describe(image, s.vision), lambda v: f"{len(v)} details", [])

    clues.items = step("locate", lambda: locate(image, clues.items, s.vision),
                       lambda v: f"{sum(i.box is not None for i in v)} of {len(v)} marked on the photo", clues.items)

    def ask_triage():
        answer = triage(image, clues, s.decider)
        if answer is None:
            raise RuntimeError("The decision model gave no usable answer.")
        return answer

    quick = step("triage", ask_triage,
                 lambda t: f"{'Indoors' if t.indoor > 0.5 else 'Outdoors'}, setting: {t.setting}", None)
    candidates = step("places", lambda: propose(image, clues, quick, s.guesser, s.vision, s.gazetteer, failed),
                      lambda v: f"{len(v)} possible places", [])
    evidence = step("checks", lambda: verify(candidates, clues, quick, osm, s.decider, s.gazetteer, failed),
                    lambda v: f"{sum(e.value is not None for e in v)} checks made", [])

    def rank():
        weights, thresholds = s.settings.weights, s.settings.thresholds
        visual = decide(candidates, evidence, weights, thresholds, use_metadata=False)
        # The second look uses the visual ranking, so metadata can't steer it.
        extra = tie_break(visual, image, s.vision)
        if extra:
            evidence.extend(extra)
            visual = decide(candidates, evidence, weights, thresholds, use_metadata=False)
        return decide(candidates, evidence, weights, thresholds, use_metadata=True), visual

    ranked = step("ranking", rank, lambda v: v[0].label, None)
    if ranked is None:
        ranked = tuple(decide(candidates, evidence, s.settings.weights, s.settings.thresholds, use_metadata=m)
                       for m in (True, False))
    for answer in ranked:
        answer.confidence *= PENALTY ** len(failed)
    answer, visual = ranked
    return Result(answer=answer, visual_only=visual, clues=clues, triage=quick, failed_steps=failed,
                  metadata_trust=metadata_trust(visual, metadata, candidates, evidence))
