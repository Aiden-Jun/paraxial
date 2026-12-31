from datetime import datetime
from types import SimpleNamespace as N

import pytest

from paraxial.clients.brands import Brands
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
    ("Bar", "Barn", False), ("Tony's Pizza Napoletana", "Pizza", False), ("서울 식당", "서울식당", True),
    ("Cafe Muller", "Café Müller", True), ("Levi's", "Levi’s", True), ("Smith & Sons", "Smith and Sons", True),
    ("Brooklym", "Brooklyn", True), ("Aerie", "Aerie Store", True), ("Victoria", "Victoria Road", False),
    ("Kaffee", "Coffee", False), ("がき屋", "かき屋", False),
    ("INE", "CGV Cinema 씨지브이", False), ("CGV", "CGV Cinema 씨지브이", True)])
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


@pytest.mark.parametrize("score,value", [(0, -1), (1, -.5), (2, 0), (2.4, 0), (3, .5), (4, 1)])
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


def values(clues, map_, candidate=TW, brands=None):
    return {e.clue: e.value for e in verify([candidate], clues, None, map_, DECIDER, GAZ, [], brands=brands)}


def test_names_found_everywhere_count_for_little():
    place = TW.model_copy(update={"place": Place(city="New York City", country="United States", country_code="US")})
    got = values(Clues(lines=[line("Starbucks Coffee"), line("New York"), line("High Street"), line("停車場")]),
                 osm("Starbucks", "New York Pizza", "High Street", "大停車場"), place)
    assert got["Starbucks Coffee"] <= .2 and got["New York"] <= .4 and got["High Street"] <= .4
    assert "停車場" not in got


def test_a_shop_with_several_branches_is_not_a_street_match():
    spots = [Named(name="Bank Of Elsewhere", lat=1 + i / 100, lon=2) for i in range(4)]
    assert values(Clues(lines=[line("Bank of Elsewhere")]), N(nearby=lambda la, lo: Nearby(businesses=spots)))["Bank of Elsewhere"] < .8


def test_picks_the_branch_beside_the_other_matches():
    spots = [Named(name="Twin Shop", lat=1.0, lon=2), Named(name="Twin Shop", lat=1.015, lon=2),
             Named(name="Fufa Shoes", lat=1.0151, lon=2)]
    out, _ = check(Clues(lines=[line("Twin Shop"), line("Fufa Shoes")]), map_=N(nearby=lambda la, lo: Nearby(businesses=spots)))
    assert next(e.lat for e in out if e.clue == "Twin Shop") == 1.015


def test_one_odd_sign_does_not_set_the_language():
    place = TW.model_copy(update={"place": Place(country="United States", country_code="US")})
    out, _ = check(Clues(lines=[*[line("Open all night", "en")] * 5, line("Pain au chocolat", "fr")]), candidate=place)
    assert out[0].value > 0
    out, _ = check(Clues(lines=[*[line("Open all night", "en")] * 2, line("富發牌", "zh")]))
    assert out[0].clue == "Signs in language 'zh'" and out[0].value > 0


def test_lookups_skip_places_the_signs_rule_out():
    looked = []
    map_ = N(nearby=lambda la, lo: looked.append(la) or Nearby())
    wrong = [TW.model_copy(update={"id": f"w{i}", "lat": float(i), "sources": {"geoclip": .2},
                                   "place": Place(country="Canada", country_code="CA")}) for i in range(5)]
    right = TW.model_copy(update={"id": "r", "lat": 25.0, "sources": {"geoclip": .15}})
    verify([*wrong, right], Clues(lines=[line("富發牌古著鞋", "zh")]), None, map_, DECIDER, GAZ, [])
    assert looked[0] == 25 and len(looked) == 5


def test_hints_and_image_fit():
    hint = N(codes={"TW"}, text="www.fufa.tw", reason="Web address ends in .tw", strength=1.0)
    us = TW.model_copy(update={"id": "c2", "place": Place(country="United States", country_code="US")})
    nowhere = TW.model_copy(update={"id": "c3", "place": Place()})
    out = verify([TW, us, nowhere], Clues(lines=[line("www.fufa.tw")]), None, None, DECIDER, GAZ, [], [hint], {"c1": .6, "c2": -3})
    hints = {e.candidate_id: e for e in out if e.kind == "hint"}
    assert hints["c1"].value == 1 and hints["c2"].value == pytest.approx(-.7) and "c3" not in hints
    assert hints["c1"].group == "sign:www fufa tw" and hints["c1"].note == hint.reason
    assert {e.candidate_id: (e.value, e.group, e.clue) for e in out if e.kind == "image"} == {
        "c1": (.6, "image", "Overall look"), "c2": (-1, "image", "Overall look")}


def test_brands_and_shop_words_are_weak_for_shops_only():
    brands = N(is_brand=lambda n: n == "Fufa Shoes", is_ordinary=lambda n: n in ("Country Club", "Country Club Road"))
    clues = Clues(lines=[line("Fufa Shoes"), line("Country Club"), line("Country Club Road")])
    map_ = N(nearby=lambda la, lo: Nearby(businesses=[Named(name=n, lat=1, lon=2) for n in ("Fufa Shoes", "Country Club")],
                                          streets=[Named(name="Country Club Road", lat=1, lon=2)]))
    got = values(clues, map_, brands=brands)
    assert got["Fufa Shoes"] <= .2 and got["Country Club"] <= .3 and got["Country Club Road"] == 1
    assert all(v >= .8 for v in values(clues, map_).values())


def test_same_values_with_an_absent_brand_list(tmp_path):
    clues, map_ = Clues(lines=[line("FuFa Shoes"), line("Starbucks")]), osm("FuFa Shoes", "Starbucks")
    assert values(clues, map_, brands=Brands(tmp_path)) == values(clues, map_)


def test_exact_name_beats_a_close_one():
    got = values(Clues(lines=[line("Daeil Gas Station")]), osm("Daesin Gas Station"))
    assert 0 < got["Daeil Gas Station"] < .8
    out, _ = check(Clues(lines=[line("Brooklym Shoes")]), map_=osm("Brooklyn Shoes"))
    assert .8 <= out[0].value < 1
    out, _ = check(Clues(lines=[line("Twin Shoes")]), map_=osm("Twin Shoes Upstairs", "Twin Shoes"))
    assert out[0].value == 1 and out[0].note.startswith("Twin Shoes is")


def test_short_single_word_is_not_a_street_match():
    assert values(Clues(lines=[line("Zed")]), osm("Zed"))["Zed"] < .8


def test_a_hint_can_be_milder_against_other_countries():
    hint = N(codes={"KR"}, text="Olive Young", reason="", strength=.5, against=.2)
    [e] = verify([TW], Clues(), None, None, DECIDER, GAZ, [], [hint])
    assert e.value == pytest.approx(-.1)


def test_the_end_of_a_web_address_is_not_a_shop():
    from paraxial.verify import _useful
    assert not _useful(".com.ar") and not _useful("com.ar") and _useful("Comar") and _useful("norte.com.ar")
