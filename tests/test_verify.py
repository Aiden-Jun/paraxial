from datetime import datetime
from types import SimpleNamespace as N

import pytest

from paraxial.clients.osm import Named, Nearby
from paraxial.records import Candidate, Clues, Metadata, Place, SceneItem, TextLine, Triage
from paraxial.verify import same_name, verify

TW = Candidate(id="c1", lat=25.1, lon=121.8, sources={"qwen": 1},
               place=Place(city="Jiufen", country="Taiwan", country_code="TW"))
GAZ = N(languages=lambda c: {"zh"} if c == "TW" else {"en"}, drives_left=lambda c: c == "GB",
        timezone=lambda la, lo: "Asia/Taipei")
DECIDER = N(ask=lambda state, q: {k: N(score=4.0) for k in q})


def line(text, language=None):
    return TextLine(text=text, box=(0, 0, 1, 1), confidence=1, language=language)


def scene(driving="unknown", daylight="unknown", indoor=0.0):
    return Triage(indoor=indoor, setting="urban", driving=driving, daylight=daylight, weather="clear", landmark=0)


def osm(*names):
    return N(nearby=lambda la, lo: Nearby(businesses=[Named(name=n, lat=1, lon=2) for n in names]))


def check(clues, triage=None, map_=None, candidate=TW):
    failures = []
    return verify([candidate], clues, triage, map_, DECIDER, GAZ, failures), failures


@pytest.mark.parametrize("a,b,same", [
    ("富發牌古著鞋", "富發牌", True), ("FuFa Shoes", "Fufa shoes", True), ("COFFEE", "Coffee House", False),
    ("Bar", "Barn", False), ("Tony's Pizza Napoletana", "Pizza", False), ("서울 식당", "서울식당", True)])
def test_same_name(a, b, same):
    assert same_name(a, b) is same


def test_distinctive_shop_beats_chain():
    out, _ = check(Clues(lines=[line("FuFa Shoes"), line("Starbucks")]), map_=osm("FuFa Shoes", "Starbucks"))
    values = {e.clue: e.value for e in out}
    assert values["FuFa Shoes"] >= .8 and values["Starbucks"] <= .2


def test_failed_lookup_and_missing_shop_are_unknown():
    clues = Clues(items=[SceneItem(kind="business", name="Cafe Zed", seen="")])
    out, failures = check(clues, map_=N(nearby=lambda la, lo: None))
    assert [e.value for e in out] == [None] and failures == ["map"]
    out, failures = check(clues, map_=osm("Other"))
    assert [e.value for e in out] == [None] and failures == []


def test_offline_is_not_a_failure():
    assert check(Clues(lines=[line("FuFa Shoes")]), map_=None) == ([], [])


def test_same_sign_shares_a_group():
    clues = Clues(lines=[line("FuFa Shoes")], items=[SceneItem(kind="business", name="Fufa Shoes", seen="")])
    out, _ = check(clues, map_=osm("FuFa Shoes"))
    assert len(out) == 2 and len({e.group for e in out}) == 1


def test_language_and_driving_side():
    out, _ = check(Clues(lines=[line("富發牌", "zh")]), scene(driving="left"))
    values = {e.kind: e.value for e in out}
    assert values["language"] > 0 and values["driving"] == -1


def test_sun_uses_local_time_and_skips_indoors():
    clues = Clues(metadata=Metadata(taken_at=datetime(2016, 4, 4, 23, 0)))
    assert check(clues, scene(daylight="day"))[0][0].value == -1
    assert check(clues, scene(daylight="night"))[0][0].value > 0
    assert check(clues, scene(daylight="day", indoor=.9))[0] == []


@pytest.mark.parametrize("score,value", [(0, -1), (1, -.5), (2, 0), (3, .5), (4, 1)])
def test_decision_levels_map_to_values(score, value):
    decider = N(ask=lambda state, q: {k: N(score=float(score)) for k in q})
    clues = Clues(items=[SceneItem(kind="landmark", name="Old Tower", seen="")])
    assert verify([TW], clues, None, None, decider, GAZ, [])[0].value == value


def test_gps_claim_never_takes_a_lookup_from_a_visual_candidate():
    looked = []
    map_ = N(nearby=lambda la, lo: looked.append(la) or Nearby())
    visual = [TW.model_copy(update={"id": f"c{i}", "lat": float(i), "sources": {"geoclip": .1}}) for i in range(6)]
    claim = TW.model_copy(update={"id": "gps", "lat": 60.0, "sources": {"metadata": 1.0}})
    clues = Clues(lines=[line("FuFa Shoes")])
    verify([*visual, claim], clues, None, map_, DECIDER, GAZ, [])
    assert looked == [0, 1, 2, 3, 4, 60]
