from types import SimpleNamespace as N

import pytest
from PIL import Image

from paraxial.calibrate import apply
from paraxial.clients.osm import Nearby
from paraxial.clues.metadata import UnreadablePhoto
from paraxial.config import load
from paraxial.pipeline import Services, run
from paraxial.records import Place, TextLine


class Vision:
    def ask(self, prompt, image, schema):
        if "guesses" in schema.model_fields:
            return schema.model_validate({"guesses": [
                {"city": "Jiufen", "region": None, "country": "Taiwan", "reason": "x"}]})
        if "items" in schema.model_fields:
            return schema.model_validate({"items": []})
        return None


def boom(*a, **k):
    raise RuntimeError("down")


def choice(name):
    return N(choice=name, probabilities={name: 1.0})


def decide(state, questions, image=None):
    return {"indoor": N(noul=0), "landmark": N(noul=0), "setting": choice("urban"),
            "driving": choice("unknown"), "daylight": choice("night"), "weather": choice("clear")}


GAZ = N(named=lambda *a, **k: [], find=lambda *a: (25.1, 121.8), languages=lambda c: {"zh"}, drives_left=lambda c: False,
        timezone=lambda *a: "Asia/Taipei",
        nearest=lambda la, lo: Place(city=f"{la:.0f}", country=f"{la:.0f}", country_code=f"{la:.0f}"))


def services(**changes):
    base = dict(settings=load(), vision=Vision(), decider=N(ask=decide), gazetteer=GAZ,
                guesser=N(guess=lambda im: [(25.1, 121.8, 1.0)], compare=lambda im, at: [.5] * len(at)), osm=N(nearby=lambda *a: Nearby()),
                read_text=lambda im, download=True: [TextLine(text="富發牌", box=(0, 0, 1, 1), confidence=1, language="zh")])
    return Services(**{**base, **changes})


@pytest.fixture
def photo(tmp_path):
    def save(gps=None):
        image = Image.new("RGB", (40, 30))
        exif = image.getexif()
        if gps:
            exif.get_ifd(34853).update(gps)
        image.save(tmp_path / "p.jpg", exif=exif)
        return tmp_path / "p.jpg"
    return save


def test_every_step_starts_and_ends(photo):
    events = []
    result = run(photo(), services(), events.append)
    events = [e for e in events if e.status != "note"]
    assert [e.step for e in events[::2]] == ["metadata", "text", "scene", "locate", "triage", "places", "checks", "ranking"]
    assert {e.status for e in events[1::2]} == {"done"} and result.failed_steps == []
    assert result.answer.level == "city"


def test_sign_positions_arrive_when_signs_are_read(photo):
    events = []
    result = run(photo(), services(), events.append)
    assert [(e.step, e.status) for e in events if e.lines] == [("text", "done")]
    assert next(e.lines for e in events if e.lines) == result.clues.lines


def test_map_outage_still_answers_with_less_confidence(photo):
    good = run(photo(), services())
    bad = run(photo(), services(osm=N(nearby=lambda *a: None)))
    assert bad.failed_steps == ["map"] and bad.answer.level == "city"
    assert bad.answer.confidence == pytest.approx(good.answer.confidence * .8)


def test_offline_never_touches_the_map(photo):
    result = run(photo(), services(osm=N(nearby=boom)), offline=True)
    assert result.failed_steps == [] and result.answer.level == "city"


def test_a_failed_comparison_keeps_the_other_evidence(photo):
    result = run(photo(), services(guesser=N(guess=lambda im: [(25.1, 121.8, 1.0)], compare=boom)))
    assert result.failed_steps == ["geoclip"] and result.answer.level == "city"


def test_the_photo_is_compared_with_every_place(photo):
    kinds = [e.kind for e in run(photo(), services()).answer.ranked[0].evidence]
    assert "image" in kinds


TABLE = {"all": {"slope": .5, "intercept": 0.0}, "levels": {"city": {"slope": 1.0, "intercept": -.5}}}


def test_calibrated_only_for_answers_made_the_way_they_were_tested(photo):
    plain, tested = run(photo(), services()), run(photo(), services(calibration=TABLE))
    assert (plain.answer.chance, plain.answer.calibrated) == (None, False)
    assert tested.answer.calibrated and tested.visual_only.calibrated
    assert tested.answer.confidence == plain.answer.confidence  # the raw score stays available
    assert tested.answer.chance == pytest.approx(apply("city", plain.answer.confidence, TABLE))
    assert not run(photo(), services(calibration=TABLE), offline=True).answer.calibrated


def test_a_failed_step_lowers_the_chance_in_full(photo):
    good = run(photo(), services(calibration=TABLE)).answer
    bad = run(photo(), services(calibration=TABLE, osm=N(nearby=lambda *a: None))).answer
    assert bad.chance == pytest.approx(good.chance * .8) and not bad.calibrated


def test_an_answer_gps_changed_is_not_called_calibrated(photo):
    gps = {1: "N", 2: (60.0, 0.0, 0.0), 3: "W", 4: (100.0, 0.0, 0.0)}
    dead = dict(vision=N(ask=boom), guesser=N(guess=boom), calibration=TABLE)
    result = run(photo(gps), services(**dead, gazetteer=N(**{**vars(GAZ), "languages": lambda c: {"zh"}})))
    assert result.visual_only.level == "unknown" and not result.answer.calibrated
    agrees = run(photo(gps), services(calibration=TABLE))
    if agrees.answer.label == agrees.visual_only.label:
        assert agrees.answer.chance == agrees.visual_only.chance


def test_everything_failing_is_unknown(photo):
    dead = services(vision=N(ask=boom), decider=N(ask=boom), guesser=N(guess=boom), read_text=boom)
    assert run(photo(), dead).answer.level == "unknown"


def test_visual_answer_is_the_same_with_gps(photo):
    gps = {1: "N", 2: (60.0, 0.0, 0.0), 3: "W", 4: (100.0, 0.0, 0.0)}
    plain, claimed = run(photo(), services()), run(photo(gps), services())
    assert claimed.visual_only == plain.visual_only
    assert claimed.metadata_trust == "conflicts" and plain.metadata_trust == "none"


def test_unreadable_photo_stops(tmp_path):
    (tmp_path / "x.jpg").write_text("no")
    with pytest.raises(UnreadablePhoto):
        run(tmp_path / "x.jpg", services())


@pytest.mark.parametrize("offline", [True, False])
def test_offline_reads_signs_without_downloading(photo, offline):
    asked = []
    run(photo(), services(read_text=lambda im, download=True: asked.append(download) or []), offline=offline)
    assert asked == [not offline]


def test_shows_what_the_models_said(photo):
    events = []
    run(photo(), services(), events.append)
    notes = [(e.step, n) for e in events if e.status == "note" for n in e.notes]
    assert {"text", "scene", "triage", "places", "ranking"} <= {step for step, _ in notes}
    assert any("富發牌" in line for step, n in notes if step == "text" for line in n.said)
    guess = next(n for step, n in notes if step == "places" and n.who.startswith("Qwen"))
    assert guess.said == ["Jiufen, Taiwan: x"]
    order = [(e.step, e.status) for e in events]
    assert order.index(("scene", "started")) < order.index(("scene", "note")) < order.index(("scene", "done"))


def test_shows_the_metadata_it_read(photo):
    def said(path):
        events = []
        run(path, services(), events.append)
        return [line for e in events if e.step == "metadata" for n in e.notes for line in n.said]
    assert "GPS location: none in the file" in said(photo())
    assert any(line.startswith("GPS location: 25.") and "near" in line
               for line in said(photo({1: "N", 2: (25.0, 6.0, 29.5), 3: "E", 4: (121.0, 50.0, 38.2)})))


def test_decision_answers_are_shown_without_the_questions():
    from paraxial.transcript import _decided
    questions = {"indoor": {"type": "noul", "instructions": "Was this photo taken indoors?"},
                 "c1_0": {"type": "score", "criteria": ["No", "Yes"], "instructions": (
                     "A photo shows: Red bus (a bus (old)). How well does that fit a photo taken in or near Salta, Argentina, "
                     "where traffic keeps right?")}}
    assert _decided(questions, {"indoor": N(noul=.04), "c1_0": N(score=1)}) == ["Indoors: 4%", "Red bus, for Salta, Argentina: Yes"]
