import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vision_model: str
    decision_model: str
    ocr_framework: str = "vision"
    offline: bool = False
    overpass_url: str
    tile_url: str
    data_dir: Path = Path("data")
    weights: dict[str, float]
    thresholds: dict[str, float]


def load(path: Path = ROOT / "config.toml") -> Settings:
    settings = Settings(**tomllib.loads(path.read_text()))
    if not settings.data_dir.is_absolute():
        settings.data_dir = ROOT / settings.data_dir
    return settings
