from types import SimpleNamespace as N

import pytest
from PIL import Image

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


GAZ = N(find=lambda *a: (25.1, 121.8), languages=lambda c: {"zh"}, drives_left=lambda c: False,
        timezone=lambda *a: "Asia/Taipei",
        nearest=lambda la, lo: Place(city=f"{la:.0f}", country=f"{la:.0f}", country_code=f"{la:.0f}"))


def services(**changes):
    base = dict(settings=load(), vision=Vision(), decider=N(ask=decide), gazetteer=GAZ,
                guesser=N(guess=lambda im: [(25.1, 121.8, 1.0)]), osm=N(nearby=lambda *a: Nearby()),
                read_text=lambda im: [TextLine(text="富發牌", box=(0, 0, 1, 1), confidence=1, language="zh")])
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
