import json

import pytest

from paraxial.clients.brands import FILE, Brands, countries, reduce


def shop(name, *include, exclude=(), match=(), **tags):
    return {"displayName": name, "locationSet": {"include": list(include), "exclude": list(exclude)},
            "matchNames": list(match), "tags": {"brand": name, "name": name, **tags}}


NSI = {
    "brands/shop/supermarket": {
        "properties": {"exclude": {"generic": ["^super$"], "named": ["^corner food$"]}},
        "items": [shop("Żabka", "pl", match=["zabka polska"]), shop("Żabka", "cz"), shop("Super", "us"),
                  shop("Corner Food", "fr"), shop("Olive Young", "kr", **{"name:ko": "올리브영"}), shop("Lucy", "bg"),
                  shop("Everywhere Foods", "001", exclude=["us"]), shop("DM", "de"), shop("City Market", "us"),
                  shop("全家", "cn"), shop("全家便利商店", "tw"), shop("777", "us"),
                  *[shop(f"{n} Market", "gb") for n in ("Alpha", "Beta", "City")], *[shop(f"{n} City", "gb") for n in "ABC"]]},
    "operators/amenity/school": {"properties": {}, "items": [shop("Not A Brand", "us")]},
}


@pytest.fixture
def brands(tmp_path):
    (tmp_path / FILE).write_text(json.dumps(reduce(NSI)))
    return Brands(tmp_path)


@pytest.mark.parametrize("text, codes", [
    ("ZABKA", {"PL", "CZ"}), ("Zabka Polska", {"PL"}), ("Olive Young", {"KR"}), ("올리브영", {"KR"}), ("DM", {"DE"}),
    ("全家便利商店", {"TW"}), ("全家", {"CN", "HK", "MO", "TW"}), ("Everywhere Foods", None),
])
def test_finds_whole_names_in_any_script(brands, text, codes):
    found = brands.find(text)
    assert found is not None and found.codes == codes and brands.is_brand(text)


@pytest.mark.parametrize("text", ["Olive", "Zabka shop today", "dm", "Super", "Corner Food", "City Market", "777", "Not A Brand", ""])
def test_ignores_parts_ordinary_words_and_noise(brands, text):
    assert brands.find(text) is None


def test_ordinary_words_come_from_the_names_themselves(brands):
    assert brands.is_ordinary("City Market") and not brands.is_ordinary("Lucy Market")


@pytest.mark.parametrize("where, codes", [
    ({"include": ["us-tx.geojson", "gb-eng", "fx"]}, {"US", "GB", "FR"}), ({"include": ["de", "150"]}, None),
    ({"include": ["cn"], "exclude": ["hk", "mo"]}, {"CN"}), ({"include": [[1.0, 2.0, 30]]}, None), ({}, None),
])
def test_countries(where, codes):
    assert countries(where) == codes


@pytest.mark.parametrize("content", [None, "not json", "[]", "{}"])
def test_works_without_a_usable_file(tmp_path, content):
    if content is not None:
        (tmp_path / FILE).write_text(content)
    brands = Brands(tmp_path)
    assert brands.find("Lucy") is None and not brands.is_brand("Lucy") and not brands.is_ordinary("Lucy")
