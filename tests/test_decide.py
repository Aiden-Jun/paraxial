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


def test_many_scene_opinions_do_not_beat_a_map_match():
    fits = [ev("c1", "scene", 1.0, f"s{i}") for i in range(8)]
    a = go([cand("c1", 0, 0, qwen=1.0), cand("c2", 50, 50, "X", qwen=1.0)],
           [*fits, ev("c2", "business", 1.0, lat=50, lon=50)])
    assert a.ranked[0].candidate.id == "c2"


def test_separate_map_matches_add_up():
    one = go([cand("c1", 0, 0, qwen=1.0)], [ev("c1", "business", 1.0, "a")])
    two = go([cand("c1", 0, 0, qwen=1.0)], [ev("c1", "business", 1.0, "a"), ev("c1", "business", 1.0, "b")])
    assert two.ranked[0].score == pytest.approx(one.ranked[0].score + S.weights["business"])


def test_places_with_almost_no_support_do_not_drown_the_leader():
    junk = [cand(f"j{i}", -60 + i * 12, i * 30, f"X{i}", geoclip=.02) for i in range(9)]
    assert go([cand("c1", 25, 121, geoclip=.5, qwen=1.0), *junk]).level == "city"


def test_split_cities_in_one_country_name_the_country():
    a = go([cand(f"c{i}", 22 + i * 2, 121, region=f"R{i}", qwen=1 - i / 5, geoclip=.2) for i in range(3)])
    assert (a.level, a.label) == ("country", "Taiwan")


def test_many_poor_guesses_in_one_country_are_not_a_strong_answer():
    # One source listing five cities is one opinion, however well a shared clue fits all of them.
    cands = [cand("tw", 25, 121, geoclip=.3), *[cand(f"cn{i}", 25 + i * 4, 105, "China", f"R{i}", qwen=1 - i / 5) for i in range(5)]]
    assert go(cands, [ev(c.id, "language", .8, "language") for c in cands]).level == "unknown"


def test_a_shared_clue_does_not_make_a_poor_guess_as_good_as_a_strong_one():
    cands = [cand("c1", 0, 0, geoclip=.8), cand("c2", 50, 50, "X", geoclip=.03)]
    shares = [r.share for r in go(cands, [ev(c.id, "landmark", 1.0) for c in cands]).ranked]
    assert shares[0] > 20 * shares[1]


def test_a_clue_that_fits_every_country_adds_no_confidence():
    cands = [cand("c1", 0, 0, qwen=1.0), cand("c2", 50, 50, "X", qwen=.5)]
    plain, shared = go(cands), go(cands, [ev(c.id, "language", .8, "language") for c in cands])
    assert shared.confidence == pytest.approx(plain.confidence)
    assert go(cands, [ev("c1", "language", .8, "language")]).confidence > plain.confidence


def test_places_without_a_country_do_not_crash():
    bare = cand("c1", 0, 0, geoclip=.1).model_copy(update={"place": Place()})
    assert go([bare]).level == "unknown"


def test_a_map_match_rescues_a_poor_guess():
    a = go([cand("c1", 0, 0, qwen=1.0), cand("c2", 50, 50, "X", geoclip=.03)], [ev("c2", "business", 1.0, lat=50, lon=50)])
    assert a.level == "street" and a.ranked[0].candidate.id == "c2"


def test_street_is_not_taken_from_a_place_that_lost():
    best = cand("c1", 25.0, 121.5, geoclip=1.0, qwen=1.0)
    lost = cand("c2", 25.15, 121.5, geoclip=.1)
    a = go([best, lost], [ev("c1", "landmark", 1.0, "tower"), ev("c2", "business", 1.0, "shop", lat=25.15, lon=121.5),
                          ev("c2", "language", -.7, "language"), ev("c2", "driving", -1.0, "driving")])
    assert a.level == "city" and a.lat == 25.0


def test_street_uses_the_match_other_matches_surround():
    a = go([cand("c1", 25, 121, geoclip=1.0)], [
        ev("c1", "business", 1.0, "far", lat=25.017, lon=121),
        *[ev("c1", "business", 1.0, f"near{i}", lat=25 + i / 1000, lon=121) for i in range(3)]])
    assert a.level == "street" and a.lat < 25.01


def test_geoclip_counts_once():
    image = ev("c1", "image", 1.0, "image")
    assert go([cand("c1", 0, 0, geoclip=1.0)], [image]).ranked[0].score == pytest.approx(S.weights["source.geoclip"])
    weak = go([cand("c1", 0, 0, geoclip=.05)], [image]).ranked[0].score
    assert weak == pytest.approx(S.weights["image"]) == go([cand("c1", 0, 0, qwen=0)], [image]).ranked[0].score


def test_poor_image_fit_counts_against():
    c = cand("c1", 0, 0, geoclip=.5)
    assert go([c], [ev("c1", "image", -1.0)]).ranked[0].score < go([c]).ranked[0].score


def test_signs_naming_a_place_have_a_limit():
    hints = [ev("c1", "hint", 1.0, f"s{i}") for i in range(10)]
    assert go([cand("c1", 0, 0, signs=1.0)], hints).ranked[0].score < 2 * S.weights["hint"] + .01


def test_older_config_without_the_new_weights_still_works():
    old = {k: v for k, v in S.weights.items() if k not in ("hint", "image", "source.signs")}
    a = decide([cand("c1", 0, 0, signs=1.0)], [ev("c1", "hint", 1.0), ev("c1", "image", 1.0, "image")], old, S.thresholds, True)
    assert a.ranked[0].score > 0


@pytest.mark.parametrize("lat,trust", [(25.1, "consistent"), (26.2, "cant_tell"), (40, "conflicts")])
def test_metadata_trust(lat, trust):
    visual = Answer(level="city", label="x", lat=25, lon=121)
    assert metadata_trust(visual, Metadata(lat=lat, lon=121), [], []) == trust
    assert metadata_trust(visual, Metadata(), [], []) == "none"
