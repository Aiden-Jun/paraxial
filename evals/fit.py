"""Measure how often answers are right, and calibrate match strength from that.

usage: python -m evals.fit rows.jsonl [--out calibration.json] [--force]

Each row is one photo with a known location: photo, lat, lon, level, answer_lat, answer_lon, answer_country,
answer_region, raw_confidence, group (its city), and optionally failed_steps. Only answers from the image alone belong here.
"""

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

from paraxial.calibrate import FILE, MIN_LEVEL_ROWS, MIN_ROWS, apply, fit, setup
from paraxial.config import load
from paraxial.geo import distance_km
from paraxial.records import MODERATE, STRONG

LEVELS = ("street", "city", "region", "country")
WITHIN_KM = {"street": 1, "city": 25, "region": 100}
FOLDS, REPEATS, DRAWS = 5, 10, 400


def is_right(row: dict, gazetteer) -> bool:
    level, km = row["level"], math.inf
    if row["answer_lat"] is not None and row["answer_lon"] is not None:
        km = distance_km((row["lat"], row["lon"]), (row["answer_lat"], row["answer_lon"]))
    if level != "country" and km <= WITHIN_KM[level]:
        return True
    if level not in ("region", "country"):
        return False
    true = gazetteer.nearest(row["lat"], row["lon"])
    country = (row["answer_country"] or "").casefold()
    same = country in {(true.country_code or "-").casefold(), (true.country or "-").casefold()}
    return same and (level == "country" or (true.region is not None and row["answer_region"] == true.region))


def wilson(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p, d = right / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    middle = (p + z * z / (2 * n)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def _base_rates(rows) -> dict[str, float]:
    """How often each precision is right, with two pretend answers so none is exactly 0 or 1."""
    overall = (sum(r[2] for r in rows) + 1) / (len(rows) + 2)
    out = dict.fromkeys(LEVELS, overall)
    for level in LEVELS:
        mine = [r[2] for r in rows if r[0] == level]
        if len(mine) >= MIN_LEVEL_ROWS:
            out[level] = (sum(mine) + 2 * overall) / (len(mine) + 2)
    return out


def held_out(rows, groups, rng) -> tuple[np.ndarray, np.ndarray] | None:
    """Predictions for each row from fits that never saw its group: calibrated, and base rate. One line per repeat."""
    names = sorted(set(groups))
    if len(names) < FOLDS:
        return None
    ours, base = np.zeros((REPEATS, len(rows))), np.zeros((REPEATS, len(rows)))
    for n in range(REPEATS):
        fold = {g: i % FOLDS for i, g in enumerate(rng.permutation(names))}
        for k in range(FOLDS):
            train = [r for r, g in zip(rows, groups) if fold[g] != k]
            try:
                table = fit(train)
            except ValueError:
                return None
            rates = _base_rates(train)
            for i, (r, g) in enumerate(zip(rows, groups)):
                if fold[g] == k:
                    ours[n, i], base[n, i] = apply(r[0], r[1], table), rates[r[0]]
    return ours, base


def losses(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per row, averaged over repeats."""
    q = np.clip(p, .001, .999)
    each = {"brier": (p - y) ** 2, "log_loss": -(y * np.log(q) + (1 - y) * np.log(1 - q))}
    return {k: np.atleast_2d(v).mean(0) for k, v in each.items()}


def _draws(groups, rng):
    """Resample whole groups, since photos from one city aren't independent."""
    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    names = sorted(members)
    for _ in range(DRAWS):
        yield [i for g in rng.choice(names, len(names)) for i in members[g]]


def compare(ours: dict, other: dict, groups, rng) -> str:
    """better, worse or unclear, on both measures."""
    picks = list(_draws(groups, rng))
    signs = []
    for k in ours:
        gain = other[k] - ours[k]
        low, high = np.percentile([gain[i].mean() for i in picks], [5, 95])
        signs.append(1 if low > 0 else -1 if high < 0 else 0)
    return "better" if min(signs) >= 0 and max(signs) > 0 else "worse" if max(signs) <= 0 and min(signs) < 0 else "unclear"


def _score_needed(line: dict, chance: float) -> float:
    """The raw score at which a fit reaches this chance. inf means never, 0 means always."""
    ends = [apply("x", c, {"all": line, "levels": {}}) for c in (0.0, 1.0)]
    if ends[1] < chance:
        return math.inf
    if ends[0] >= chance:
        return 0.0
    return 1 / (1 + math.exp(-(math.log(chance / (1 - chance)) - line["intercept"]) / line["slope"]))


def _show(score: float) -> str:
    return "never" if score == math.inf else "always" if score == 0 else f"{score:.2f}"


def _rate(right: list[bool]) -> str:
    low, high = wilson(sum(right), len(right))
    return f"{sum(right):3d} of {len(right):3d} right  {sum(right) / len(right):4.0%}  (95% range {low:.0%} to {high:.0%})" if right else "none"


def _word(p: float, strong: float, moderate: float) -> str:
    return "strong" if p >= strong else "moderate" if p >= moderate else "weak"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="evals.fit")
    parser.add_argument("rows", type=Path)
    parser.add_argument("--out", type=Path, default=FILE)
    parser.add_argument("--force", action="store_true", help="save even if it does no better than the raw score")
    args = parser.parse_args(argv)
    from paraxial.clients.gazetteer import Gazetteer

    settings, rng = load(), np.random.default_rng(0)
    everything = [json.loads(line) for line in args.rows.read_text("utf-8").splitlines() if line.strip()]
    clean = [r for r in everything if not r.get("failed_steps")]
    claims = [r for r in clean if r["level"] != "unknown"]
    print(f"{len(everything)} photos. Left out {len(everything) - len(clean)} where a step failed. "
          f"{len(clean) - len(claims)} said unknown, which claims nothing.")
    gazetteer = Gazetteer(settings.data_dir)
    rows = [(r["level"], float(r["raw_confidence"]), is_right(r, gazetteer)) for r in claims]
    groups = [str(r["group"]) for r in claims]

    print("\nRight at the precision claimed")
    for level in LEVELS:
        print(f"  {level:9}{_rate([r[2] for r in rows if r[0] == level])}")
    print(f"  {'all':9}{_rate([r[2] for r in rows])}")
    print("\nWords in use before calibration")
    for word in ("strong", "moderate", "weak"):
        print(f"  {word:9}{_rate([r[2] for r in rows if _word(r[1], .75, .5) == word])}")

    if len(rows) < MIN_ROWS:
        print(f"\nToo few answers to calibrate: {len(rows)}, and it takes {MIN_ROWS}. Nothing was saved.")
        return 1
    tested = held_out(rows, groups, rng)
    if tested is None:
        print(f"\nToo few places to test on ones the fit hasn't seen (it takes {FOLDS} groups). Nothing was saved.")
        return 1
    ours, base = tested
    y, raw = np.array([float(r[2]) for r in rows]), np.array([r[1] for r in rows])
    score = {"calibrated": losses(ours, y), "raw score": losses(raw, y), "base rate": losses(base, y)}
    print(f"\nOn places the fit hadn't seen ({FOLDS} parts, {REPEATS} shuffles, {len(set(groups))} places). Lower is better")
    for name, loss in score.items():
        print(f"  {name:11} Brier {loss['brier'].mean():.3f}   log loss {loss['log_loss'].mean():.3f}")
    verdicts = {name: compare(score["calibrated"], score[name], groups, rng) for name in ("raw score", "base rate")}
    said = {"better": "Calibration is better than {}.", "worse": "Calibration is WORSE than {}.",
            "unclear": "These photos don't show that calibration beats {}."}
    print("  " + said[verdicts["raw score"]].format("the raw score"))
    print("  " + said[verdicts["base rate"]].format("just using how often each precision is right"))
    if verdicts["base rate"] != "better":
        print("  So the score itself may add little beyond the precision claimed.")

    mean = ours.mean(0)
    print("\nEstimated chance against what happened, on unseen places")
    for low, high in ((0, .5), (.5, .65), (.65, .8), (.8, .9), (.9, 1.01)):
        inside = (mean >= low) & (mean < high)
        if inside.any():
            print(f"  {low:.2f}-{min(high, 1):.2f}  estimated {mean[inside].mean():4.0%}   {_rate([bool(v) for v in y[inside]])}")
    print("\nWords after calibration, on unseen places")
    for word in ("strong", "moderate", "weak"):
        print(f"  {word:9}{_rate([r[2] for r, p in zip(rows, mean) if _word(p, STRONG, MODERATE) == word])}")

    table = fit(rows)
    fits = [fit([rows[i] for i in pick]) for pick in _draws(groups, rng) if len(pick) >= MIN_ROWS]
    print(f"\nRaw score needed for each word (90% range from {len(fits)} resamples)")
    for name in ("all", *table["levels"]):
        line = lambda t: t["all"] if name == "all" else t["levels"].get(name, t["all"])
        for word, chance in (("strong", STRONG), ("moderate", MODERATE)):
            low, high = np.quantile([_score_needed(line(t), chance) for t in fits], [.05, .95], method="nearest")
            print(f"  {name:9}{word:9}{_show(_score_needed(line(table), chance)):>7}  ({_show(low)} to {_show(high)})")

    means = {name: {k: round(float(v.mean()), 4) for k, v in loss.items()} for name, loss in score.items()}
    gains = [means["calibrated"][k] < means["raw score"][k] for k in ("brier", "log_loss")]
    if not all(gains) and not args.force:
        print("\nNot saved, because it does no better than the raw score. Use --force to save it anyway.")
        return 1
    args.out.write_text(json.dumps({
        "date": date.today().isoformat(), "answers": len(rows), "places": len(set(groups)), "setup": setup(settings),
        "right": {l: [sum(r[2] for r in rows if r[0] == l), sum(r[0] == l for r in rows)] for l in LEVELS},
        "held_out": means, "calibrated_versus": verdicts, "table": table}, indent=2) + "\n", "utf-8")
    print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
