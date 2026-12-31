from types import SimpleNamespace as N

from PIL import Image

import paraxial.propose as module
from paraxial.propose import propose
from paraxial.records import Clues, Metadata, Place, Triage

IMAGE = Image.new("RGB", (9, 9))


class Gaz:
    spots = {"Near": (25.109, 121.845), "Far": (-33.9, 151.2)}

    def find(self, city, region, country):
        return self.spots.get(city)

    def nearest(self, lat, lon):
        return Place(city=f"{lat:.1f}")


def vision(*cities):
    guesses = [N(city=c, region=None, country="X") for c in cities]
    return N(ask=lambda *a: N(guesses=guesses))


def guesser(*points):
    return N(guess=lambda image: list(points))


def setting(name):
    return Triage(indoor=0, setting=name, driving="unknown", daylight="day", weather="clear", landmark=0)


def run(g, v, clues=Clues(), where="urban"):
    failures = []
    return propose(IMAGE, clues, setting(where), g, v, Gaz(), failures), failures


def test_two_sources_close_together_become_one():
    out, _ = run(guesser((25.108, 121.844, 1.0)), vision("Near"))
    assert len(out) == 1 and set(out[0].sources) == {"geoclip", "qwen"}


def test_ten_km_apart_splits_only_in_cities():
    points = (25.1, 121.8, .6), (25.19, 121.8, .4)
    assert len(run(guesser(*points), vision())[0]) == 2
    assert len(run(guesser(*points), vision(), where="rural")[0]) == 1


def test_at_most_ten_strongest_first():
    out, _ = run(guesser(*[(i * 5, i * 5, i / 100) for i in range(1, 15)]), vision())
    assert len(out) == 10 and out[0].sources["geoclip"] == .14


def test_metadata_is_added_after_the_cut_and_moves_nothing():
    points = [(i * 5, i * 5, i / 100) for i in range(1, 15)]
    far = Clues(metadata=Metadata(lat=60, lon=-100))
    without, _ = run(guesser(*points), vision())
    out, _ = run(guesser(*points), vision(), far)
    assert len(out) == 11 and out[-1].sources == {"metadata": 1}
    near = Clues(metadata=Metadata(lat=70.005, lon=70.005))
    joined, _ = run(guesser(*points), vision(), near)
    assert (joined[0].lat, joined[0].lon) == (without[0].lat, without[0].lon)
    assert set(joined[0].sources) == {"geoclip", "metadata"}


def test_a_failing_source_is_skipped():
    def boom(image):
        raise RuntimeError
    out, failures = run(N(guess=boom), vision("Far"))
    assert len(out) == 1 and failures == ["geoclip"]


def test_nothing_found_is_empty():
    assert run(guesser(), vision("Unknown"))[0] == []


def test_a_place_named_on_a_sign_is_suggested(monkeypatch):
    monkeypatch.setattr(module, "sign_places", lambda *a: [(-33.9, 151.2, .9, "Far")])
    out, failures = run(guesser((25.1, 121.8, 1.0)), vision())
    assert [c.sources for c in out] == [{"geoclip": 1}, {"signs": .9}] and failures == []


def test_a_failing_sign_lookup_is_skipped(monkeypatch):
    def boom(*a):
        raise RuntimeError
    monkeypatch.setattr(module, "sign_places", boom)
    out, failures = run(guesser((25.1, 121.8, 1.0)), vision())
    assert len(out) == 1 and failures == ["signs"]


def test_country_hints_narrow_each_other():
    hint = lambda strength, *codes: N(codes=set(codes), strength=strength)
    assert module._countries([hint(.3, "TW", "HK"), hint(.8, "TW")]) == {"TW"}
    assert module._countries([hint(.3, "CN"), hint(.8, "TW")]) == {"TW"}
    assert module._countries([]) == set()
