import threading

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from paraxial.clues import text as reader
from paraxial.clues.text import language_of, read_text

FONTS = ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS
         "arialuni.ttf", "arial.ttf", "msyh.ttc", "msgothic.ttc", "malgun.ttf",  # Windows
         "DejaVuSans.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Linux
         "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"]


def font_for(words: str, size: int):
    for name in FONTS:
        try:
            font = ImageFont.truetype(name, size)
        except OSError:
            continue
        missing = bytes(font.getmask("\uffff"))
        if all(bytes(font.getmask(c)) != missing for c in words if not c.isspace()):
            return font
    pytest.skip(f"no font on this computer has {words}")


def sign(words: str, size: int = 90) -> Image.Image:
    font = font_for(words, size)
    left, top, right, bottom = font.getbbox(words)
    image = Image.new("RGB", (int(right - left) + 160, int(bottom - top) + 160), "white")
    ImageDraw.Draw(image).text((80 - left, 80 - top), words, "black", font)
    return image


def found_in(image: Image.Image) -> str:
    return "".join(line.text for line in read_text(image)).replace(" ", "")


@pytest.mark.parametrize("words", ["富發牌古著鞋", "ラーメン横丁", "Bäckerei Müller", "+48 61 852 10 20", "www.muller.de", "KFC"])
def test_reads_generated_signs(words):
    assert words.replace(" ", "") in found_in(sign(words))


@pytest.mark.parametrize("words", ["서울식당", "РЕСТОРАН", "Продукты 24 часа", "Θεσσαλονίκη", "ΦΑΡΜΑΚΕΙΟ"])
def test_reads_other_scripts(words):
    image = sign(words)
    if not reader._models():
        pytest.skip("the models for other scripts could not be downloaded")
    assert words.replace(" ", "") in found_in(image)


def test_reads_small_text_in_a_large_photo_and_says_where():
    photo = Image.new("RGB", (4000, 3000), "gray")
    photo.paste(sign("Bakery Street", 60), (2900, 300))
    [line] = read_text(photo)
    left, bottom, width, height = line.box
    assert line.text == "Bakery Street"
    assert .72 < left < .77 and .79 < bottom < .87 and .05 < width < .2 and .01 < height < .05


def test_reads_tilted_and_stacked_signs():
    assert "HOTELROMA" in found_in(sign("HOTEL ROMA").rotate(12, expand=True, fillcolor="white"))
    assert "HOTELROMA" in found_in(sign("HOTEL ROMA").rotate(90, expand=True))
    stacked = Image.new("RGB", (300, 700), "white")
    for i, letter in enumerate("台北車站"):
        ImageDraw.Draw(stacked).text((100, 80 + 125 * i), letter, "black", font_for("台北車站", 100))
    assert "台北車站" in found_in(stacked)


def test_blank_image_has_no_text():
    assert read_text(Image.new("RGB", (300, 300), "white")) == []
    assert read_text(Image.new("RGB", (3, 900), "white")) == []


def test_threads_get_the_same_answer():
    image, answers = sign("Bakery Street"), []
    threads = [threading.Thread(target=lambda: answers.append(found_in(image))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert answers == ["BakeryStreet"] * 4


@pytest.fixture
def no_models(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "MODEL_DIR", tmp_path)
    reader._models.cache_clear()
    yield tmp_path
    reader._models.cache_clear()


def test_works_offline_without_the_downloads(no_models, monkeypatch, caplog):
    def get(*args, **kwargs):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(httpx, "get", get)
    assert found_in(sign("PECTO")) == "PECTO"
    assert "could not be downloaded" in caplog.text


def test_refuses_a_changed_model(no_models, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kwargs: httpx.Response(200, content=b"no", request=httpx.Request("GET", url)))
    assert reader._models() == {}
    assert not list(no_models.iterdir())


@pytest.mark.parametrize("raw,script,text", [
    ("ماشلا معطم", "arabic", "مطعم الشام"), ("0142-555 فتاه", "arabic", "هاتف 0142-555"),
    ("BXOД", "cyrillic", "ВХОД"), ("KFC", "cyrillic", "KFC"), ("AΘHNA", "greek", "ΑΘΗΝΑ")])
def test_tidies_what_the_models_return(raw, script, text):
    assert reader._tidy(raw, script) == text


def test_a_word_in_both_alphabets_follows_the_other_signs(monkeypatch):
    signs = {"greek": [("ΚΑΦΕ", .99, "greek"), ("", 0, "greek")], "cyrillic": [("КАФЕ", .95, "cyrillic"), ("Аптека", .98, "cyrillic")]}
    monkeypatch.setattr(reader, "_models", lambda download=True: dict.fromkeys(reader.LETTERS, "file") | {s: s for s in signs})
    monkeypatch.setattr(reader, "_reader", lambda model: model)
    monkeypatch.setattr(reader, "_read", lambda model, views, script: signs.get(model, [("", 0, script)] * 2)[:len(views)])
    views = [[np.zeros((10, 20, 3))], [np.zeros((10, 10, 3))]]
    assert [r[0] for _, r in sorted(reader._other_scripts(views, [("KAΦE", 1, ""), ("Aa", .7, "")]).items())] == ["КАФЕ", "Аптека"]


@pytest.mark.parametrize("text,code", [
    ("富發牌", "zh"), ("ラーメン", "ja"), ("서울식당", "ko"), ("NT150", None), ("OK", None),
    ("Bitte die Fahrräder nicht hier abstellen", "de")])
def test_language(text, code):
    assert language_of(text) == code


def test_offline_never_downloads(no_models, monkeypatch):
    monkeypatch.setattr(reader.httpx, "get", lambda *a, **k: pytest.fail("used the network"))
    assert reader._models(False) == {}
    kept = no_models / reader.MODELS["thai"][0]
    kept.write_bytes(b"x")
    reader._models.cache_clear()
    assert reader._models(False) == {"thai": kept}
