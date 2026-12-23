from types import SimpleNamespace as N

import pytest

from paraxial.config import load
from paraxial.decide import decide, metadata_trust, tie_break
from paraxial.records import Answer, Candidate, Evidence, Metadata, Place

S = load()


def cand(id, lat, lon, country="Taiwan", region="R", **sources):
    return Candidate(id=id, lat=lat, lon=lon, sources=sources,
                     place=Place(city=f"City {id}", region=region, country=country, country_code=country))


def ev(id, kind, value, group="g", **kw):
    return Evidence(candidate_id=id, clue="Clue", group=group, kind=kind, value=value, note="", **kw)


def go(cands, evidence=(), use_metadata=True):
    return decide(list(cands), list(evidence), S.weights, S.thresholds, use_metadata)


def test_same_group_counts_once_and_unknown_counts_nothing():
    c = cand("c1", 0, 0, qwen=1.0)
    one = go([c], [ev("c1", "business", 1.0)])
    many = go([c], [ev("c1", "business", 1.0), ev("c1", "street", 1.0), ev("c1", "business", None, "h")])
    assert one.ranked[0].score == many.ranked[0].score == pytest.approx(4.0)


def test_weak_or_no_evidence_is_unknown():
    assert go([]).level == "unknown"
    spread = [cand(f"c{i}", i * 15, i * 20, f"X{i}", geoclip=.1) for i in range(6)]
    assert go(spread).level == "unknown"


def test_split_cities_fall_back_to_region():
    a = go([cand("c1", 25, 121, qwen=1.0, geoclip=.5), cand("c2", 25.6, 121, qwen=1.0, geoclip=.5)])
    assert (a.level, a.label) == ("region", "R, Taiwan")


def test_street_needs_a_map_match():
    c = cand("c1", 25.1, 121.8, geoclip=1.0, qwen=1.0)
    assert go([c]).level == "city"
    a = go([c], [ev("c1", "business", 1.0, lat=25.11, lon=121.81)])
    assert a.level == "street" and (a.lat, a.lon) == (25.11, 121.81)


def test_visual_answer_ignores_gps_and_its_clock():
    seen = cand("c1", 25, 121, geoclip=1.0, qwen=1.0)
    claim = cand("c2", 60, -100, "Canada", metadata=1.0)
    both = go([seen, claim], [ev("c1", "sun", -1.0)], use_metadata=False)
    assert both == go([seen], use_metadata=False)


def test_shares_leave_room_for_none_of_these():
    a = go([cand("c1", 0, 0, qwen=1.0), cand("c2", 50, 50, "X", qwen=.8)])
    assert 0 < 1 - sum(r.share for r in a.ranked) < 1
    assert a.calibrated is False


def test_tie_break_only_when_close():
    close = go([cand("c1", 0, 0, qwen=1.0), cand("c2", 50, 50, "X", qwen=.95)])
    vision = N(ask=lambda *a: N(better="B", detail="red bus"))
    assert [e.value for e in tie_break(close, None, vision)] == [-.7, .7]
    clear = go([cand("c1", 0, 0, qwen=1.0, geoclip=1.0), cand("c2", 50, 50, "X", qwen=.2)])
    assert tie_break(clear, None, vision) == []


@pytest.mark.parametrize("lat,trust", [(25.1, "consistent"), (26.2, "cant_tell"), (40, "conflicts")])
def test_metadata_trust(lat, trust):
    visual = Answer(level="city", label="x", lat=25, lon=121)
    assert metadata_trust(visual, Metadata(lat=lat, lon=121), [], []) == trust
    assert metadata_trust(visual, Metadata(), [], []) == "none"
