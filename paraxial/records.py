"""Typed records passed between pipeline stages."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field

Level = Literal["street", "city", "region", "country", "unknown"]
STRONG, MODERATE = 0.8, 0.5  # chances of being right, once calibrated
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
    chance: float | None = None  # estimated chance of being right, from testing on photos with known locations
    calibrated: bool = False  # the chance was tested on answers made this way
    few: tuple[int, int] | None = None  # right and tested, when too few answers this precise were tested
    ranked: list[Ranked] = []

    @computed_field
    @property
    def strength(self) -> Literal["strong", "moderate", "weak"]:
        """Words, because an uncalibrated score is not a chance of being right."""
        if self.chance is not None:
            return "strong" if self.chance >= STRONG else "moderate" if self.chance >= MODERATE else "weak"
        return "strong" if self.confidence >= 0.75 else "moderate" if self.confidence >= 0.5 else "weak"


    @computed_field
    @property
    def caution(self) -> str:
        """What the strength means, no more exactly than a small test can show."""
        if self.level == "unknown":
            return "There isn't enough evidence to name a place."
        if not self.calibrated or self.chance is None:
            return "Match strength isn't calibrated yet, so don't read it as odds."
        if self.few:
            right, tested = self.few
            return (f"{right} of {tested} {self.level} answers were right in testing, too few to be sure." if tested
                    else f"No {self.level} answers were tested, so don't read the match strength as odds.")
        tenths = round(self.chance * 10)
        share = "More than 9 in 10" if tenths > 9 else "Fewer than 1 in 10" if tenths < 1 else f"About {tenths} in 10"
        return f"{share} answers like this were right in testing."


class Result(BaseModel):
    answer: Answer
    visual_only: Answer
    metadata_trust: Trust
    clues: Clues
    triage: Triage | None
    failed_steps: list[str] = []
