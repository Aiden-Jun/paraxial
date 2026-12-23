import sys

import pytest
from PIL import Image, ImageDraw, ImageFont

from paraxial.clues.text import language_of, read_text


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision")
@pytest.mark.parametrize("words", ["富發牌古著鞋", "ラーメン横丁", "서울식당", "Bäckerei Müller"])
def test_reads_generated_signs(words):
    image = Image.new("RGB", (900, 300), "white")
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 90)
    ImageDraw.Draw(image).text((60, 80), words, "black", font)
    found = "".join(line.text for line in read_text(image))
    assert words.replace(" ", "") in found.replace(" ", "")


def test_blank_image_has_no_text():
    assert read_text(Image.new("RGB", (300, 300), "white")) == []


@pytest.mark.parametrize("text,code", [
    ("富發牌", "zh"), ("ラーメン", "ja"), ("서울식당", "ko"), ("NT150", None), ("OK", None),
    ("Bitte die Fahrräder nicht hier abstellen", "de")])
def test_language(text, code):
    assert language_of(text) == code
