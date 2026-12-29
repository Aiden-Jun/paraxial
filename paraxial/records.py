"""Typed records passed between pipeline stages."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field

Level = Literal["street", "city", "region", "country", "unknown"]
Trust = Literal["none", "consistent", "conflicts", "cant_tell"]


class Metadata(BaseModel):
    taken_at: datetime | None = None
    lat: float | None = None
    lon: float | None = None
    camera: str | None = None


class TextLine(BaseModel):
    text: str
    box: tuple[float, float, float, float]
    confidence: float
    language: str | None = None  # ISO 639-1


class SceneItem(BaseModel):
    kind: Literal["landmark", "business", "road", "building"]
    name: str
    seen: str
    box: tuple[float, float, float, float] | None = None  # like TextLine.box, when it could be located


class Clues(BaseModel):
    metadata: Metadata = Field(default_factory=Metadata)
    lines: list[TextLine] = []
    items: list[SceneItem] = []


class Triage(BaseModel):
    indoor: float
    setting: Literal["urban", "suburban", "rural", "natural", "unknown"]
    driving: Literal["left", "right", "unknown"]
    daylight: Literal["day", "night", "unknown"]
    weather: str
    landmark: float


class Place(BaseModel):
    city: str | None = None
    region: str | None = None
    country: str | None = None
    country_code: str | None = None

    def label(self) -> str:
        parts = [p for p in (self.city, self.region, self.country) if p]
        return ", ".join(dict.fromkeys(parts)) or "Unknown place"


class Candidate(BaseModel):
    id: str
    lat: float
    lon: float
    place: Place
    sources: dict[str, float]  # source name -> strength, 0 to 1


class Evidence(BaseModel):
    candidate_id: str
    clue: str
    group: str  # clues from the same sign or object share a group and count once
    kind: str
    value: float | None  # -1 to 1; None means unknown
    note: str
    lat: float | None = None  # where the matching shop or street is
    lon: float | None = None


class Ranked(BaseModel):
    candidate: Candidate
    score: float
    share: float
    evidence: list[Evidence]


class Answer(BaseModel):
    level: Level
    label: str
    lat: float | None = None
    lon: float | None = None
    radius_km: float | None = None
    confidence: float = 0.0
    calibrated: bool = False
    ranked: list[Ranked] = []

    @computed_field
    @property
    def strength(self) -> Literal["strong", "moderate", "weak"]:
        """Words, because an uncalibrated score is not a chance of being right."""
        return "strong" if self.confidence >= 0.75 else "moderate" if self.confidence >= 0.5 else "weak"


class Result(BaseModel):
    answer: Answer
    visual_only: Answer
    metadata_trust: Trust
    clues: Clues
    triage: Triage | None
    failed_steps: list[str] = []
