import json
import math
import subprocess
import sys

import numpy as np
import pytest

from evals.fit import is_right, main, wilson
from paraxial.calibrate import MIN_LEVEL_ROWS, MIN_ROWS, apply, fit, load_table, setup
from paraxial.config import load
from paraxial.decide import same_claim
from paraxial.records import Answer, Place

SCORES = (.3, .5, .6, .7, .8, .9, .97, 1.0)


def made_up(n, chance, seed=0, level=lambda i: ("street", "city", "country")[i % 3]):
    """Answers whose true chance of being right is known."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        raw = 1 - rng.beta(.6, 3)  # most scores sit near 1
        rows.append((level(i), raw, bool(rng.random() < chance(level(i), raw))))
    return rows


def test_overconfident_scores_come_down_to_the_truth():
    table = fit(made_up(3000, lambda level, raw: .6 * raw))
    assert apply("city", .99, table) == pytest.approx(.59, abs=.06)


def test_a_small_test_lands_near_the_truth():
    truth = {"street": .9, "city": .7, "country": .55}
    errors = [abs(apply(l, .95, fit(made_up(150, lambda level, raw: truth[level], seed))) - p)
              for seed in range(20) for l, p in truth.items()]
    assert np.mean(errors) < .08


@pytest.mark.parametrize("chance", [lambda l, r: r, lambda l, r: 1 - r, lambda l, r: .5])
def test_a_higher_score_never_means_a_lower_chance(chance):
    table = fit(made_up(200, chance))
    for level in ("street", "city", "region", "country"):
        chances = [apply(level, s, table) for s in SCORES]
        assert chances == sorted(chances)


def test_a_rare_level_uses_the_fit_for_all():
    rows = made_up(100, lambda l, r: .8, level=lambda i: "city") + [("region", .9, False)] * (MIN_LEVEL_ROWS - 1)
    table = fit(rows)
    assert "region" not in table["levels"]
    assert apply("region", .9, table) == apply("street", .9, table)
    assert "region" in fit(rows + [("region", .9, False)])["levels"]


def test_too_few_answers_are_refused():
    rows = [("city", 1.0, True)] * (MIN_ROWS - 1) + [("unknown", .2, False)] * 50
    with pytest.raises(ValueError, match="too few"):
        fit(rows)


def test_a_perfect_small_test_is_not_certainty():
    table = fit([("city", 1.0, True)] * MIN_ROWS)
    assert .85 < apply("city", 1.0, table) <= .98
    assert 0 < apply("city", 0.0, table) < 1


def test_nothing_known_gives_nothing():
    assert apply("city", .9, None) is None
    assert apply("unknown", .9, fit([("city", 1.0, True)] * MIN_ROWS)) is None


def save(path, **changes):
    table = fit([("city", 1.0, True)] * MIN_ROWS)
    path.write_text(json.dumps({"setup": setup(load()), "table": table, **changes}))
    return table


def test_a_calibration_is_used_only_with_the_settings_it_was_made_for(tmp_path):
    path, settings = tmp_path / "c.json", load()
    assert load_table(settings, path) is None
    table = save(path)
    assert load_table(settings, path) == table
    assert load_table(settings.model_copy(update={"offline": True}), path) == table
    assert load_table(settings.model_copy(update={"weights": settings.weights | {"business": 9.0}}), path) is None


@pytest.mark.parametrize("text", ["", "{", "[]", '{"setup": 1}'])
def test_a_damaged_calibration_is_ignored(tmp_path, text):
    (tmp_path / "c.json").write_text(text)
    assert load_table(load(), tmp_path / "c.json") is None


@pytest.mark.parametrize("table", [{}, {"all": {"slope": "x", "intercept": 0}, "levels": {}},
                                   {"all": {"slope": math.nan, "intercept": 0}, "levels": {}, "few": {}},
                                   {"all": {"slope": 1, "intercept": 0}, "levels": {}, "few": {"city": [5, 3]}}])
def test_a_damaged_table_is_ignored(tmp_path, table):
    save(tmp_path / "c.json", table=table)
    assert load_table(load(), tmp_path / "c.json") is None


@pytest.mark.parametrize("chance,word,words", [
    (.97, "strong", "More than 9 in 10"), (.81, "strong", "About 8 in 10"), (.79, "moderate", "About 8 in 10"),
    (.5, "moderate", "About 5 in 10"), (.31, "weak", "About 3 in 10"), (.03, "weak", "Fewer than 1 in 10")])
def test_words_follow_the_chance(chance, word, words):
    a = Answer(level="city", label="x", confidence=1.0, chance=chance, calibrated=True)
    assert a.strength == word and a.caution == f"{words} answers like this were right in testing."


def test_without_calibration_words_are_as_before():
    words = [Answer(level="city", label="x", confidence=c).strength for c in (.75, .74, .5, .49)]
    assert words == ["strong", "moderate", "moderate", "weak"]
    assert "isn't calibrated" in Answer(level="city", label="x", confidence=1, chance=.9).caution


def test_same_claim():
    a = dict(level="street", label="Near A, B", lon=0.0)
    assert same_claim(Answer(lat=0, **a), Answer(lat=.005, **a))
    assert not same_claim(Answer(lat=0, **a), Answer(lat=.05, **a))  # another branch of the same shop
    assert not same_claim(Answer(level="city", label="B"), Answer(level="country", label="B"))


class Gaz:
    def nearest(self, lat, lon):
        return Place(city="C", region="R" if lat < 1 else "Q", country="Land", country_code="LA")


@pytest.mark.parametrize("level,lat,country,region,right", [
    ("street", .008, "LA", "R", True), ("street", .01, "LA", "R", False),
    ("city", .2, "LA", "R", True), ("city", .3, "LA", "R", False),
    ("region", 5, "Land", "R", True), ("region", .8, "XX", "Z", True), ("region", 5, "XX", "R", False),
    ("region", 5, "LA", "Z", False), ("country", 40, "la", None, True), ("country", .001, "XX", None, False)])
def test_what_counts_as_right(level, lat, country, region, right):
    row = dict(level=level, lat=0.0, lon=0.0, answer_lat=lat, answer_lon=0.0, answer_country=country, answer_region=region)
    assert is_right(row, Gaz()) is right


def test_wilson_interval():
    low, high = wilson(8, 10)
    assert (round(low, 2), round(high, 2)) == (.49, .94)


def photos(tmp_path, rows, places=30, **extra):
    """Rows for the script. A right answer is on the spot, a wrong one is far away."""
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(dict(
        photo=f"{i}.jpg", lat=45.76, lon=4.84, level=level, answer_lat=45.76 if right else -33.9, answer_lon=4.84 if right else 151.2,
        answer_country="FR" if right else "AU", answer_region=None, raw_confidence=raw, group=f"g{i % places}", **extra))
        for i, (level, raw, right) in enumerate(rows)))
    return path


@pytest.fixture(autouse=True)
def small_gazetteer(monkeypatch):
    monkeypatch.setattr("paraxial.clients.gazetteer.Gazetteer", lambda folder: type("G", (), {
        "nearest": lambda self, lat, lon: Place(country="France", country_code="FR")})())


def test_script_saves_a_calibration_that_helps(tmp_path, capsys):
    path, out = photos(tmp_path, made_up(150, lambda l, r: .6 * r)), tmp_path / "c.json"
    assert main([str(path), "--out", str(out)]) == 0
    said, saved = capsys.readouterr().out, json.loads(out.read_text())
    assert "Calibration is better than the raw score." in said
    assert "don't show that calibration beats just using" in said  # the score barely varies here
    assert saved["answers"] == 150 and saved["held_out"]["calibrated"]["brier"] < saved["held_out"]["raw score"]["brier"]
    assert load_table(load(), out) == saved["table"]


def test_script_says_when_calibration_does_not_help(tmp_path, capsys):
    path, out = photos(tmp_path, [("city", 1.0, True)] * 60), tmp_path / "c.json"
    assert main([str(path), "--out", str(out)]) == 1
    assert "Calibration is WORSE than the raw score." in capsys.readouterr().out and not out.exists()
    assert main([str(path), "--out", str(out), "--force"]) == 0 and out.exists()


@pytest.mark.parametrize("rows,places,extra", [
    ([("city", .9, True)] * 10, 5, {}), ([("city", .9, True)] * 60, 3, {}), ([("city", .9, True)] * 60, 30, {"failed_steps": ["map"]})])
def test_script_refuses_too_little_data(tmp_path, capsys, rows, places, extra):
    out = tmp_path / "c.json"
    assert main([str(photos(tmp_path, rows, places, **extra)), "--out", str(out)]) == 1
    assert "Nothing was saved" in capsys.readouterr().out and not out.exists()


def test_script_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "evals.fit", "--help"], capture_output=True, text=True)
    assert done.returncode == 0


def test_a_precision_with_few_photos_is_never_strong_and_says_so():
    rows = [("country", 1.0, True)] * 40 + [("city", 1.0, i < 3) for i in range(12)]
    table = fit(rows)
    assert table["few"] == {"street": [0, 0], "city": [3, 12], "region": [0, 0]}
    city, country = (Answer(level=l, label="x", chance=apply(l, 1.0, table), calibrated=True, few=table["few"].get(l))
                     for l in ("city", "country"))
    assert city.strength == "moderate" and country.strength == "strong"
    assert city.caution == "3 of 12 city answers were right in testing, too few to be sure."
    assert "No street answers were tested" in Answer(level="street", label="x", chance=.5, calibrated=True, few=(0, 0)).caution
