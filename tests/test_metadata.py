from datetime import datetime

import pillow_heif
import pytest
from PIL import Image

from paraxial.clues.metadata import UnreadablePhoto, open_photo


def save(path, gps=None, taken=None, orientation=None, size=(60, 40), **kw):
    image = Image.new("RGB", size, "gray")
    exif = image.getexif()
    if gps:
        exif.get_ifd(34853).update(gps)
    if taken:
        exif.get_ifd(34665)[36867] = taken
    if orientation:
        exif[274] = orientation
    image.save(path, exif=exif, **kw)
    return path


JIUFEN = {1: "N", 2: (25.0, 6.0, 29.5339), 3: "E", 4: (121.0, 50.0, 38.2141)}


def test_reads_gps_and_time(tmp_path):
    _, m = open_photo(save(tmp_path / "a.jpg", JIUFEN, "2016:04:04 19:35:38"))
    assert m.lat == pytest.approx(25.10820, abs=1e-4)
    assert m.lon == pytest.approx(121.84395, abs=1e-4)
    assert m.taken_at == datetime(2016, 4, 4, 19, 35, 38)


def test_west_and_south_are_negative(tmp_path):
    gps = {1: "S", 2: (51.0, 30.0, 0.0), 3: "W", 4: (0.0, 4.0, 28.47)}
    _, m = open_photo(save(tmp_path / "a.jpg", gps))
    assert m.lat == pytest.approx(-51.5) and m.lon == pytest.approx(-0.07458, abs=1e-4)


def test_date_without_gps(tmp_path):
    _, m = open_photo(save(tmp_path / "a.jpg", taken="2020:11:15 12:27:00"))
    assert m.taken_at == datetime(2020, 11, 15, 12, 27) and m.lat is None


def test_no_metadata(tmp_path):
    _, m = open_photo(save(tmp_path / "a.png"))
    assert (m.taken_at, m.lat, m.lon, m.camera) == (None, None, None, None)


@pytest.mark.parametrize("gps", [
    {1: "N", 2: (0.0, 0.0, 0.0), 3: "E", 4: (0.0, 0.0, 0.0)},
    {1: "N", 2: (25.0, 6.0, 29.5)},
    {1: "N", 2: (125.0, 6.0, 29.5), 3: "E", 4: (121.0, 50.0, 38.0)},
    {1: "N", 2: (25.0, 6.0), 3: "E", 4: (121.0, 50.0, 38.0)},
])
def test_unusable_gps_is_none(tmp_path, gps):
    _, m = open_photo(save(tmp_path / "a.jpg", gps))
    assert (m.lat, m.lon) == (None, None)


def test_bad_date_is_none(tmp_path):
    assert open_photo(save(tmp_path / "a.jpg", taken="0000:00:00 00:00:00"))[1].taken_at is None


def test_image_is_rotated_and_stripped(tmp_path):
    image, _ = open_photo(save(tmp_path / "a.jpg", JIUFEN, orientation=6))
    assert image.size == (40, 60)
    assert not dict(image.getexif()) and "exif" not in image.info


def test_heic_opens(tmp_path):
    path = tmp_path / "a.heic"
    pillow_heif.from_pillow(Image.new("RGB", (64, 48), "gray")).save(path)
    assert open_photo(path)[0].size == (64, 48)


def test_corrupt_file_raises_unreadable(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"not a photo")
    with pytest.raises(UnreadablePhoto):
        open_photo(tmp_path / "a.jpg")
