import pytest

from paraxial.clients.gazetteer import Gazetteer
from paraxial.geo import distance_km


def row(id, name, alt, lat, lon, kind, cc, admin, pop, tz):
    f = [id, name, name, alt, lat, lon, "P", kind, cc, "", admin, "", "", "", pop, "", "", tz, ""]
    return "\t".join(map(str, f))


def country(cc, name, capital, langs):
    f = [cc, "", "", "", name, capital] + [""] * 9 + [langs]
    return "\t".join(f)


@pytest.fixture
def gaz(tmp_path):
    (tmp_path / "cities500.txt").write_text("\n".join([
        row(1, "Paris", "", 48.85341, 2.3488, "PPLC", "FR", "11", 2138551, "Europe/Paris"),
        row(2, "Paris", "", 33.66094, -95.55551, "PPLA2", "US", "TX", 24782, "America/Chicago"),
        row(3, "Jiufen", "", 25.1097, 121.8452, "PPL", "TW", "04", 900, "Asia/Taipei"),
        row(4, "Taipei", "台北,臺北", 25.04776, 121.53185, "PPLC", "TW", "03", 7871900, "Asia/Taipei"),
        row(5, "Xinyi", "", 25.1080, 121.8440, "PPLX", "TW", "03", 90000, "Asia/Taipei"),
        row(6, "Belleville", "", 48.87, 2.38, "PPL", "FR", "11", 9000, "Europe/Paris"),
    ]))
    (tmp_path / "admin1CodesASCII.txt").write_text(
        "US.TX\tTexas\tTexas\t1\nTW.04\tNew Taipei\tNew Taipei\t2\nTW.03\tTaipei City\tTaipei City\t3\nFR.11\tÎle-de-France\tIle-de-France\t4")
    (tmp_path / "countryInfo.txt").write_text("# comment\n" + "\n".join([
        country("FR", "France", "Paris", "fr-FR,frp"), country("US", "United States", "Washington", "en-US,es-US"),
        country("TW", "Taiwan", "Taipei", "zh-TW,zh,nan"), country("GB", "United Kingdom", "London", "en-GB,cy-GB")]))
    return Gazetteer(tmp_path)


def test_find_uses_country_and_region(gaz):
    assert distance_km(gaz.find("Paris", None, "France"), (48.857, 2.352)) < 10
    assert distance_km(gaz.find("paris", "Texas", "USA"), (33.661, -95.556)) < 10


def test_find_falls_back_and_fails_cleanly(gaz):
    assert gaz.find("台北", None, "Taiwan") == (25.04776, 121.53185)
    assert gaz.find("Nowhereville", None, "France") == (48.85341, 2.3488)
    assert gaz.find("Paris", None, "Taiwan") == (25.04776, 121.53185)
    assert gaz.find("Nowhereville", None, None) is None


def test_nearest_skips_city_sections(gaz):
    place = gaz.nearest(25.1082, 121.8439)
    assert (place.city, place.region, place.country_code) == ("Jiufen", "New Taipei", "TW")


def test_country_facts(gaz):
    assert "zh" in gaz.languages("TW") and gaz.languages("ZZ") == set()
    assert gaz.drives_left("GB") and not gaz.drives_left("TW")
    assert gaz.timezone(25.1, 121.8) == "Asia/Taipei"


def test_districts_take_the_big_city_name(gaz):
    assert gaz.nearest(48.871, 2.381).city == "Paris"


def test_named_lists_every_place_largest_first(gaz):
    assert [(s.country, s.main) for s in gaz.named("PARIS")] == [("FR", True), ("US", True)]
    assert [s.main for s in gaz.named("台北")] == [False] and gaz.named("Nowhereville") == []
    assert gaz.region_codes("texas") == {"US.TX"} and gaz.country_code("UK") == "GB"
