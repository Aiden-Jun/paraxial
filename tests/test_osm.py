import httpx
import pytest

from paraxial.clients.osm import Osm


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


SHOP = {"type": "node", "lat": 25.1, "lon": 121.8, "tags": {"shop": "shoes", "name": "富發牌", "name:en": "FuFa"}}
STREET = {"type": "way", "center": {"lat": 25.1, "lon": 121.8}, "tags": {"highway": "path", "name": "Jishan Street"}}
TEMPLE = {"type": "node", "lat": 25.1, "lon": 121.8,
          "tags": {"amenity": "place_of_worship", "religion": "taoist", "name": "Temple"}}


@pytest.fixture
def make(tmp_path):
    def build(*statuses):
        clock, seen, left = Clock(), [], list(statuses)

        def handle(request):
            seen.append((clock.now, request))
            status = left.pop(0) if left else 200
            return httpx.Response(status, json={"elements": [SHOP, STREET, TEMPLE]})

        osm = Osm("https://map.test", tmp_path / "c.sqlite", httpx.MockTransport(handle), clock, clock.sleep)
        return osm, seen, clock
    return build


def test_parses_and_identifies_itself(make):
    osm, seen, _ = make()
    found = osm.nearby(25.1, 121.8)
    assert {b.name for b in found.businesses} == {"富發牌", "FuFa", "Temple"}
    assert found.streets[0].name == "Jishan Street" and found.worship == ["taoist"]
    assert seen[0][1].headers["user-agent"] == "paraxial/0.1"


def test_requests_are_spaced(make):
    osm, seen, _ = make()
    osm.nearby(1, 1), osm.nearby(2, 2)
    assert seen[1][0] - seen[0][0] >= 2


def test_cache_survives_restart(make):
    make()[0].nearby(1, 1)
    osm, seen, _ = make()
    assert osm.nearby(1.0001, 1).streets and not seen


def test_overload_is_retried(make):
    osm, seen, _ = make(502, 429)
    assert osm.nearby(1, 1) is not None and len(seen) == 3


def test_failure_is_none_not_cached_and_pauses(make):
    osm, seen, clock = make(502, 502, 502)
    assert osm.nearby(1, 1) is None and len(seen) == 3
    assert osm.nearby(2, 2) is None and len(seen) == 3
    clock.now += 61
    assert osm.nearby(1, 1) is not None
