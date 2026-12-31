from types import SimpleNamespace

import pytest

from paraxial.clients.brands import Brands
from paraxial.clients.gazetteer import Gazetteer
from paraxial.clues.hints import country_hints, sign_places
from paraxial.geo import distance_km
from paraxial.records import SceneItem, TextLine
from tests.test_gazetteer import country, row


def lines(*texts):
    return [TextLine(text=t, box=(0, 0, .1, .1), confidence=1) for t in texts]


@pytest.fixture(scope="module")
def gaz(tmp_path_factory):
    folder = tmp_path_factory.mktemp("places")
    places = [
        ("Paris", "", 48.853, 2.349, "FR", "11", 2138551), ("Lyon", "", 45.748, 4.847, "FR", "84", 522250),
        ("Grenoble", "", 45.179, 5.715, "FR", "84", 158552), ("Voiron", "", 45.367, 5.582, "FR", "84", 20442),
        ("London", "", 51.509, -.126, "GB", "ENG", 8961989), ("Bath", "", 51.378, -2.36, "GB", "ENG", 101557),
        ("New York City", "New York", 40.714, -74.006, "US", "NY", 8804190), ("Austin", "", 30.267, -97.743, "US", "TX", 961855),
        ("Springfield", "", 37.215, -93.298, "US", "MO", 170188), ("Springfield", "", 42.101, -72.59, "US", "MA", 154341),
        ("Taipei", "台北,臺北", 25.048, 121.532, "TW", "03", 7871900), ("Jiufen", "九份", 25.11, 121.845, "TW", "04", 3100),
        ("Zhongshan", "中山", 22.52, 113.38, "CN", "30", 3841873), ("Tokyo", "東京,Tokio", 35.69, 139.692, "JP", "40", 9733276),
        ("Kyoto", "京都", 35.021, 135.754, "JP", "22", 1463723),
    ]
    (folder / "cities500.txt").write_text("\n".join(
        row(n, name, alt, lat, lon, "PPL", cc, admin, pop, "UTC")
        for n, (name, alt, lat, lon, cc, admin, pop) in enumerate(places)))
    (folder / "admin1CodesASCII.txt").write_text("US.TX\tTexas\tTexas\t1\nGB.ENG\tEngland\tEngland\t2")
    (folder / "countryInfo.txt").write_text("\n".join([
        country("FR", "France", "Paris", "fr"), country("GB", "United Kingdom", "London", "en"),
        country("US", "United States", "Washington", "en"), country("TW", "Taiwan", "Taipei", "zh")]))
    return Gazetteer(folder)


@pytest.mark.parametrize("text, codes", [
    ("Tel. +886 2 2497 1234", {"TW"}), ("+44 (0)20 7946 0018", {"GB"}), ("0044 20 7946 0018", {"GB"}),
    ("+1 (212) 555-0100", {"US", "CA"}), ("+7 727 250 1234", {"KZ"}),
    ("info @ cafe-luna. fr", {"FR"}), ("WWW.SHOP.COM.TW", {"TW"}), ("bakery.de", {"DE"}), ("example.co.uk", {"GB"}),
    ("NT$120", {"TW"}), ("NT.120", {"TW"}), ("HK$ 45", {"HK"}), ("980円", {"JP"}), ("1 490 Ft", {"HU"}),
    ("〒100-0001", {"JP"}), ("Austin, TX 78701", {"US"}), ("SW1A 1AA", {"GB"}),
])
def test_country_hints(text, codes):
    hint = country_hints(lines(text))[0]
    assert (hint.codes, hint.text) == (codes, text) and 0 < hint.strength <= 1


@pytest.mark.parametrize("text", [
    "+50% off 2000", "10:00 22:00 23:00", "+100 000 000", "+86 000 0000 000", "B1 2ND FLOOR", "500 Ft", "US$5", "$12.99",
    "youtu.be/abc", "bit.ly/x", "cool.io", "St.No 5", "Dr.In Shop", "NT 0800", "SAT. DEC. 14", "ES SQUARE", "3RD LEVEL",
])
def test_no_country_from_noise(text):
    assert country_hints(lines(text)) == []


def test_exchange_office_prices_say_nothing():
    assert country_hints(lines("£1.20", "₩1300", "฿ 36", "€ 1")) == []


@pytest.mark.parametrize("texts, codes", [
    (["富發牌", "五香樓", "藥局"], {"TW", "HK", "MO"}), (["东方饭馆", "中国银行"], {"CN", "SG", "MY"}),
    (["中国銀行", "薬局", "営業中", "楼"], None), (["灣國學ラーメン"], None),  # Japanese
    (["國"], None), (["藥局", "银行", "饭馆"], None),  # too little, or mixed
])
def test_style_of_chinese(texts, codes):
    assert [h.codes for h in country_hints(lines(*texts))] == ([codes] if codes else [])


def test_names_read_by_the_vision_model_count_for_prices_and_script():
    items = [SceneItem(kind="business", name=n, seen="a sign") for n in ("富發牌", "五香樓", "NT$50", "+886 2 2497 1234")]
    assert [h.codes for h in country_hints([], items)] == [{"TW"}, {"TW", "HK", "MO"}]


@pytest.mark.parametrize("text, codes, at", [
    ("12 Main St, Austin, TX 78701", set(), (30.267, -97.743)), ("Austin, Texas", set(), (30.267, -97.743)),
    ("Paris, France", set(), (48.853, 2.349)), ("Welcome to Bath", set(), (51.378, -2.36)),
    ("Gare de Lyon", set(), (45.748, 4.847)), ("台北市中正區忠孝東路", set(), (25.048, 121.532)),
    ("東京都港区", set(), (35.69, 139.692)), ("Lyon", {"FR"}, (45.748, 4.847)), ("九份古鞋憶", {"TW"}, (25.11, 121.845)),
])
def test_places_named_on_signs(gaz, text, codes, at):
    found = sign_places(lines(text), [], gaz, codes)
    assert len(found) == 1 and distance_km(found[0][:2], at) < 1 and found[0][3] == text


@pytest.mark.parametrize("text", [
    "Paris Hair Salon", "L'Oréal Paris", "PARIS", "New York", "BATH", "Fly to Paris from $299", "Welcome to Subway",
    "Tapas, Bar", "東京ラーメン", "中山路", "中山市場", "九份古鞋憶", "小上海", "Burgers, Fries, Shakes",
])
def test_shops_and_adverts_suggest_nothing(gaz, text):
    assert sign_places(lines(text), [], gaz, set()) == []


def test_fashion_label_cities_suggest_nothing(gaz):
    assert sign_places(lines("PARIS", "LONDON", "NEW YORK", "TOKYO"), [], gaz, set()) == []


def test_station_named_like_a_town_abroad_is_ignored(gaz):
    assert sign_places(lines("中山站"), [], gaz, {"TW"}) == []


def test_towns_on_a_direction_sign_support_each_other(gaz):
    found = sign_places(lines("Grenoble 45", "Voiron 12"), [], gaz, set())
    assert {f[3] for f in found} == {"Grenoble 45", "Voiron 12"}
    assert found[0][2] > sign_places(lines("Grenoble"), [], gaz, {"FR"})[0][2]


def test_ambiguous_town_is_weaker(gaz):
    [vague] = sign_places(lines("Welcome to Springfield"), [], gaz, set())
    [clear] = sign_places(lines("Welcome to Austin"), [], gaz, set())
    assert vague[2] < clear[2]


def test_named_landmark_can_suggest_its_town(gaz):
    item = SceneItem(kind="landmark", name="Austin City Hall", seen="a sign")
    assert sign_places([], [item], gaz, set())[0][3] == "Austin City Hall"


class FakeBrands:
    KNOWN = {"Olive Young": {"KR"}, "올리브영": {"KR"}, "Lucy": {"BG"}, "Zara": None, "Spread Out": {f"A{n}" for n in range(12)},
             "Two Lands": {"PL", "CZ"}}

    def find(self, text):
        if text in self.KNOWN:
            return SimpleNamespace(name="Olive Young" if text == "올리브영" else text, codes=self.KNOWN[text])


def test_brand_of_few_countries_is_a_mild_hint():
    [one] = country_hints(lines("Olive Young", "올리브영", "Olive Young"), brands=FakeBrands())
    [two] = country_hints(lines("Two Lands"), brands=FakeBrands())
    assert one.codes == {"KR"} and one.strength > two.strength > 0
    assert one.against < country_hints(lines("+82 2 1234 5678"))[0].against
    assert country_hints(lines("Zara", "Spread Out", "Unknown"), brands=FakeBrands()) == []


def test_one_latin_word_only_backs_up_another_sign():
    assert country_hints(lines("Lucy"), brands=FakeBrands()) == []
    assert country_hints(lines("Lucy", "www.shop.fr"), brands=FakeBrands())[0].codes == {"FR"}
    assert len(country_hints(lines("Lucy", "www.shop.bg"), brands=FakeBrands())) == 2


def test_brands_without_a_list(tmp_path):
    assert country_hints(lines("Olive Young", "+82 2 1234 5678"), brands=Brands(tmp_path)) == country_hints(lines("+82 2 1234 5678"))


def test_the_end_of_a_web_address_alone_names_the_country():
    for text in ("com.ar", ".com.ar"):
        [hint] = country_hints([TextLine(text=text, box=(0, 0, .1, .1), confidence=1)])
        assert hint.codes == {"AR"}
    assert country_hints([TextLine(text="Co.In", box=(0, 0, .1, .1), confidence=1)]) == []
