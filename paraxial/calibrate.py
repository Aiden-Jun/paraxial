"""Turn a match score into an estimated chance of being right, learned from photos with known locations.

The test set is small, so there are few numbers to learn and each is pulled towards "no effect":
one intercept and one slope for everything, plus an offset for each precision with enough photos.
A precision with too few photos borrows the fit for all of them, so it is never called strong.
"""

import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np

from .config import ROOT, Settings
from .records import STRONG

log = logging.getLogger(__name__)
FILE = ROOT / "calibration.json"
MIN_ROWS = 30  # fewer than this can't be calibrated at all
MIN_LEVEL_ROWS = 15  # a precision with fewer uses the fit for all of them
LEVELS = ("street", "city", "region", "country")
LOW, HIGH = 0.02, 0.98  # a small test can't show that anything is surer than this
# How far each number is expected to stray from zero.
SPREAD_INTERCEPT, SPREAD_SLOPE, SPREAD_LEVEL = 2.5, 1.0, 0.75

Row = tuple[str, float, bool]  # level, raw confidence, right


def _logit(p):
    p = np.clip(p, LOW, HIGH)
    return np.log(p / (1 - p))


def _solve(x: np.ndarray, y: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Regularized logistic regression by Newton's method. The penalty keeps it finite."""
    ridge, w = np.diag(1 / spread ** 2), np.zeros(x.shape[1])

    def loss(w):
        z = x @ w
        return np.sum(np.logaddexp(0, z) - y * z) + w @ ridge @ w / 2

    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x.T * (p * (1 - p))) @ x + ridge, x.T @ (p - y) + ridge @ w)
        size = 1.0
        while loss(w - size * step) > loss(w) and size > 1e-6:
            size /= 2
        w = w - size * step
        if np.abs(step).max() < 1e-9:
            break
    return w


def _fit(x: np.ndarray, y: np.ndarray, spread: list[float]) -> np.ndarray:
    """The first column is the score. A higher score must never mean a lower chance."""
    w = _solve(x, y, np.array(spread))
    return w if w[0] >= 0 else np.concatenate([[0.0], _solve(x[:, 1:], y, np.array(spread[1:]))])


def fit(rows: list[Row]) -> dict:
    rows = [r for r in rows if r[0] != "unknown"]
    if len(rows) < MIN_ROWS:
        raise ValueError(f"{len(rows)} answers are too few to calibrate. It takes at least {MIN_ROWS}.")
    levels = [r[0] for r in rows]
    y = np.array([float(r[2]) for r in rows])
    pooled = np.column_stack([_logit(np.array([r[1] for r in rows])), np.ones(len(rows))])
    slope, intercept = _fit(pooled, y, [SPREAD_SLOPE, SPREAD_INTERCEPT])
    table = {"all": {"slope": float(slope), "intercept": float(intercept)}, "levels": {}}
    table["few"] = {l: [sum(r[2] for r in rows if r[0] == l), levels.count(l)]  # right, tested
                    for l in LEVELS if levels.count(l) < MIN_LEVEL_ROWS}
    enough = [l for l in sorted(set(levels)) if levels.count(l) >= MIN_LEVEL_ROWS]
    if enough:
        marks = np.array([[float(l == e) for e in enough] for l in levels])
        w = _fit(np.column_stack([pooled, marks]), y, [SPREAD_SLOPE, SPREAD_INTERCEPT] + [SPREAD_LEVEL] * len(enough))
        table["levels"] = {l: {"slope": float(w[0]), "intercept": float(w[1] + offset)} for l, offset in zip(enough, w[2:])}
    return table


def apply(level: str, confidence: float, table: dict | None) -> float | None:
    """The estimated chance that an answer is right. None when nothing is known."""
    if table is None or level == "unknown":
        return None
    line = table["levels"].get(level, table["all"])
    z = line["slope"] * float(_logit(confidence)) + line["intercept"]
    top = STRONG - 0.01 if level in table.get("few", {}) else HIGH
    return min(top, max(LOW, 1 / (1 + math.exp(-z))))


def setup(settings: Settings) -> str:
    """Identifies the models and numbers behind the scores. Changing any makes a calibration out of date."""
    parts = [settings.vision_model, settings.decision_model, settings.weights, settings.thresholds]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def load_table(settings: Settings, path: Path = FILE) -> dict | None:
    """None, meaning uncalibrated, when there is no file or it doesn't fit these settings."""
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text("utf-8"))
        if saved["setup"] != setup(settings):
            log.warning("Models, weights or thresholds changed since match strength was calibrated, so it isn't used")
            return None
        lines = [saved["table"]["all"], *saved["table"]["levels"].values()]
        if not all(math.isfinite(line["slope"]) and math.isfinite(line["intercept"]) for line in lines):
            raise ValueError("The numbers aren't usable")
        if not all(0 <= right <= n for right, n in saved["table"]["few"].values()):
            raise ValueError("The counts aren't usable")
        return saved["table"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        log.exception("Could not read %s, so match strength is uncalibrated", path.name)
        return None
