from datetime import datetime
from pathlib import Path

import pillow_heif
from PIL import Image, ImageOps

from ..records import Metadata

pillow_heif.register_heif_opener()

EXIF_IFD, GPS_IFD = 34665, 34853
MODEL, TAKEN, MODIFIED = 272, 36867, 306


class UnreadablePhoto(ValueError):
    pass


def open_photo(path: Path) -> tuple[Image.Image, Metadata]:
    """Return an upright RGB image with no metadata attached, plus the metadata."""
    try:
        with Image.open(path) as original:
            metadata = _read(original)
            upright = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise UnreadablePhoto("This file isn't a photo we can read.") from error
    clean = Image.new("RGB", upright.size)
    clean.paste(upright)
    return clean, metadata


def _read(image: Image.Image) -> Metadata:
    try:
        exif = image.getexif()
        details, gps = exif.get_ifd(EXIF_IFD), exif.get_ifd(GPS_IFD)
    except Exception:  # damaged metadata should not stop a readable photo
        return Metadata()
    lat = _degrees(gps.get(2), gps.get(1), "S", 90)
    lon = _degrees(gps.get(4), gps.get(3), "W", 180)
    if lat is None or lon is None or (lat == 0 and lon == 0):
        lat = lon = None
    camera = str(exif.get(MODEL) or "").strip("\x00 ") or None
    return Metadata(
        taken_at=_time(details.get(TAKEN) or exif.get(MODIFIED)),
        lat=lat, lon=lon, camera=camera,
    )


def _degrees(dms, ref, negative: str, limit: int) -> float | None:
    try:
        d, m, s = (float(v) for v in dms)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    value = d + m / 60 + s / 3600
    if not 0 <= value <= limit:  # also rejects NaN
        return None
    return -value if str(ref).strip("\x00 ").upper() == negative else value


def _time(raw) -> datetime | None:
    try:
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
