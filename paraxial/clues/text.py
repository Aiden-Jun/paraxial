"""Read signs with RapidOCR and work out each line's language."""

import hashlib
import logging
import os
import re
import threading
from collections.abc import Iterable
from functools import cache, lru_cache
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from ..config import ROOT
from ..records import TextLine

log = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.75  # for the main reader, which guesses at scripts it does not know
# For the other readers. Some see letters in patterns, or in scripts nothing here can read, such as Hebrew.
MIN_SCRIPT_CONFIDENCE = {"greek": .75, "thai": .85, "devanagari": .85, "tamil": .85, "telugu": .85, "kannada": .85}
MIN_OTHER = 0.6
SURE = 0.95  # below this, the other scripts are tried too
SIDES = (1200, 2400)  # large signs are found whole at the first size, small ones at the second
TRIED = 12  # lines every script is tried on, before the rest go only to scripts already found
# Scripts that settle the language on their own, checked in order.
SCRIPTS = [
    ("ja", r"[\u3040-\u30ff]"), ("ko", r"[\uac00-\ud7af]"), ("th", r"[\u0e00-\u0e7f]"),
    ("zh", r"[\u4e00-\u9fff]"), ("he", r"[\u0590-\u05ff]"), ("el", r"[\u0370-\u03ff]"),
]

# The main reader (Latin, Chinese, Japanese) comes with RapidOCR. These are downloaded once.
MODEL_DIR = ROOT / "data" / "text"
MODEL_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/{version}/rec/{file}"
MODELS = {  # script: file, SHA-256
    "latin": ("latin_PP-OCRv5_rec_mobile.onnx", "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a"),
    "korean": ("korean_PP-OCRv5_rec_mobile.onnx", "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b"),
    "cyrillic": ("cyrillic_PP-OCRv5_rec_mobile.onnx", "90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711"),
    "greek": ("el_PP-OCRv5_rec_mobile.onnx", "b4368bccd557123c702b7549fee6cd1e94b581337d1c9b65310f109131542b7f"),
    "thai": ("th_PP-OCRv5_rec_mobile.onnx", "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e"),
    "arabic": ("arabic_PP-OCRv5_rec_mobile.onnx", "c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295"),
    "devanagari": ("devanagari_PP-OCRv5_rec_mobile.onnx", "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e"),
    "tamil": ("ta_PP-OCRv5_rec_mobile.onnx", "a42448808b7dea87597336f12438935f40353f1949e8360acd9e06b4da21bfe1"),
    "telugu": ("te_PP-OCRv5_rec_mobile.onnx", "a3690451b50028a09a3316a1274f7c05728151ea3f8fd392696397a7fefcbd92"),
    "kannada": ("ka_PP-OCRv4_rec_mobile.onnx", "9c1e186ea1d13cf6c853e57b42d382c3961fdd6acc2409e0d0dc44defc9f152b"),
}
LETTERS = {
    "korean": r"[\uac00-\ud7af]", "cyrillic": r"[\u0400-\u04ff]", "greek": r"[\u0370-\u03ff]", "thai": r"[\u0e00-\u0e7f]",
    "arabic": r"[\u0620-\u065f\u066e-\u06d3]", "devanagari": r"[\u0900-\u0965]", "tamil": r"[\u0b80-\u0bff]",
    "telugu": r"[\u0c00-\u0c7f]", "kannada": r"[\u0c80-\u0cff]",
}
# Latin letters that the Cyrillic and Greek readers mix into their words.
TWINS = {"cyrillic": str.maketrans("ABCEHKMOPTXYaceopxy", "АВСЕНКМОРТХУасеорху"),
         "greek": str.maketrans("ABEZHIKMNOPTYXov", "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧον")}
# Signs that look the same in Latin, Cyrillic or Greek, such as PECTOPAH.
LOOKALIKE = re.compile(r"[ABCEHIKMNOPTXYZ\W\d_]{3,}")
SHARED = re.compile(r"[АВЕНКМОРТХУФГПΑΒΕΗΚΜΝΟΡΤΥΧΦΓΠ\W\d_]+")
_lock = threading.Lock()  # also keeps two threads from loading the same model


def read_text(image: Image.Image, download: bool = True) -> list[TextLine]:
    """With download off, scripts whose reader isn't on this computer yet are skipped."""
    with _lock:
        found = _recognize(image, download)
    return [TextLine(text=t, confidence=c, box=b, language=language_of(t)) for t, c, b in found]


def _recognize(image: Image.Image, download: bool = True) -> Iterable[tuple[str, float, tuple]]:
    pixels = np.asarray(image.convert("RGB"))[:, :, ::-1]
    height, width = pixels.shape[:2]
    boxes = _find(pixels)
    views = [_views(pixels, box) for box in boxes]
    best = _read(_reader(), views)
    for i, line in (_other_scripts(views, best, download) | _spaced(views, best, download)).items():
        best[i] = line
    out = []
    for box, (text, confidence, script) in zip(boxes, best):
        least = SURE if len(text) == 1 else _least(script)
        if text and confidence >= least:
            (left, top), (right, bottom) = box.min(0) / (width, height), box.max(0) / (width, height)
            out.append((text, confidence, (float(left), float(1 - bottom), float(right - left), float(bottom - top))))
    return out


@cache
def _reader(model: Path | None = None):
    from rapidocr import RapidOCR
    chosen = {"Rec.model_path": str(model)} if model else {}
    return RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Global.use_rec": False,
                            "Global.max_side_len": 10_000, "Det.limit_type": "max", "Det.limit_side_len": 10_000,
                            "Det.thresh": .2, "Det.box_thresh": .35, **chosen})


def _find(pixels: np.ndarray) -> list[np.ndarray]:
    """Corners of each line of text, clockwise from the top left."""
    import cv2
    longest, found = max(pixels.shape[:2]), []
    for scale in sorted({min(side / longest, 2) for side in SIDES}):
        small = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        boxes = _reader()(small).boxes
        fresh = []
        for box in () if boxes is None else np.asarray(boxes, np.float32) / scale:
            same = [i for i, f in enumerate(found) if _shared(box, f) > .3]
            if not same:
                fresh.append(box)
            elif len(same) == 1 and cv2.contourArea(box) > .7 * cv2.contourArea(found[same[0]]):
                found[same[0]] = box  # the same line, outlined more exactly
        found += fresh
    return sorted(found, key=lambda b: (b[:, 1].min(), b[:, 0].min()))


def _shared(box: np.ndarray, other: np.ndarray) -> float:
    """How much of the smaller box lies in the other."""
    import cv2
    return cv2.intersectConvexConvex(box, other)[0] / max(1, min(cv2.contourArea(box), cv2.contourArea(other)))


def _views(pixels: np.ndarray, box: np.ndarray) -> list[np.ndarray]:
    """The line cut out and straightened. A tall one may be turned either way, or stacked letters."""
    import cv2
    w, h = (max(1, round(float(max(np.linalg.norm(box[a] - box[b]), np.linalg.norm(box[c] - box[d])))))
            for a, b, c, d in ((0, 1, 3, 2), (0, 3, 1, 2)))
    corners = np.array([(0, 0), (w, 0), (w, h), (0, h)], np.float32)
    line = cv2.warpPerspective(pixels, cv2.getPerspectiveTransform(box, corners), (w, h),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if h < 1.5 * w:
        return [line]
    letters = [cv2.resize(part, (w, w)) for part in np.array_split(line, round(h / w))]
    return [np.hstack(letters), np.rot90(line), np.rot90(line, -1)]


def _read(reader, views: list[list[np.ndarray]], script: str = "") -> list[tuple[str, float, str]]:
    """The most confident reading of each line."""
    flat = [np.ascontiguousarray(v) for line in views for v in line]
    result = reader.recognize_txt(flat) if flat else None
    readings = iter(zip(result.txts, result.scores) if flat else ())
    out = []
    for line in views:
        texts = [(" ".join(t.split()), float(c)) for t, c in (next(readings) for _ in line)]
        text, confidence = max(texts, key=lambda r: r[1] if len(r[0]) > 1 or len(line) == 1 else 0)
        out.append((_tidy(text, script), confidence if text else 0, script))
    return out


def _tidy(text: str, script: str) -> str:
    if script == "arabic":  # read left to right, except for numbers and Latin words
        return re.sub(r"[\dA-Za-z]+(?:[.,:/-][\dA-Za-z]+)*", lambda m: m[0][::-1], text[::-1])
    if text == "ΣΤΟΠ":  # Greek road signs say STOP, so this is the Cyrillic one
        return "СТОП"
    if script in TWINS:
        return " ".join(w.translate(TWINS[script]) if re.search(LETTERS[script], w) else w for w in text.split())
    return text


def _length(line: list[np.ndarray]) -> float:
    """How many square letters fit in the line. The main reader leaves out letters it does not know."""
    height, width = line[0].shape[:2]
    return width / height


def _other_scripts(views: list, main: list[tuple[str, float, str]], download: bool = True) -> dict[int, tuple[str, float, str]]:
    """Better readings, by line, for lines the main reader was unsure of."""
    unsure = [i for i, (text, confidence, _) in enumerate(main)
              if confidence < SURE or len(text) < max(2, .8 * _length(views[i]))
              or LOOKALIKE.fullmatch(text) or re.search(LETTERS["greek"], text)]
    unsure.sort(key=lambda i: -max(v.size for v in views[i]))
    if not unsure:
        return {}
    found: dict[int, list] = {}
    for script in (s for s in LETTERS if s in _models(download)):
        for lines in (unsure[:TRIED], unsure[TRIED:]):
            good = [(i, r) for i, r in zip(lines, _read(_reader(_models(download)[script]), [views[i] for i in lines], script))
                    if _in_script(r) and (script in TWINS or r[1] * len(r[0]) > main[i][1] * len(main[i][0]))]
            for i, reading in good:
                found.setdefault(i, []).append(reading)
            if not good:
                break
    # A sign such as KAФE fits both Cyrillic and Greek, so it is left alone unless other signs decide.
    telling = [r for readings in found.values() for r in readings
               if r[2] in TWINS and not any(SHARED.fullmatch(other[0]) for other in readings)]
    weight = {script: sum(r[1] for r in telling if r[2] == script) for script in TWINS}
    out = {}
    for i, readings in found.items():
        if any(weight.values()) or main[i][1] >= MIN_CONFIDENCE:
            readings = [r for r in readings if r[2] not in TWINS or weight[r[2]] == max(weight.values()) > 0]
        if readings:
            out[i] = max(readings, key=lambda r: r[1])
    return out


def _least(script: str) -> float:
    return MIN_SCRIPT_CONFIDENCE.get(script, MIN_OTHER) if script else MIN_CONFIDENCE


def _in_script(reading: tuple[str, float, str]) -> bool:
    text, confidence, script = reading
    own = len(re.findall(LETTERS[script], text))
    least = max(_least(script), .9 if script == "greek" and own < 5 else .65 if own < 5 else 0)
    return confidence >= least and own >= 2 and own >= .6 * sum(not c.isspace() and not c.isdigit() for c in text)


def _spaced(views: list, main: list[tuple[str, float, str]], download: bool = True) -> dict[int, tuple[str, float, str]]:
    """The same text with better spacing, from the Latin reader. The main one runs words together."""
    lines = [i for i, (text, confidence, _) in enumerate(main)
             if confidence >= MIN_CONFIDENCE and len(text) >= 7 and re.search("[A-Za-z]{2}", text)]
    if not lines or "latin" not in _models(download):
        return {}
    spaced = _read(_reader(_models(download)["latin"]), [views[i] for i in lines])
    return {i: (text, main[i][1], "") for i, (text, _, _) in zip(lines, spaced)
            if text.count(" ") > main[i][0].count(" ") and text.replace(" ", "") == main[i][0].replace(" ", "")}


@cache
def _models(download: bool = True) -> dict[str, Path]:
    """The readers for other scripts, downloaded the first time a sign needs one."""
    if not download:
        return {script: MODEL_DIR / file for script, (file, _) in MODELS.items() if (MODEL_DIR / file).exists()}
    try:
        return {script: _download(file, digest) for script, (file, digest) in MODELS.items()}
    except (httpx.HTTPError, OSError) as error:
        log.warning("Only Latin, Chinese and Japanese signs will be read until paraxial is restarted with a network "
                    "connection, because the models for other scripts could not be downloaded: %s", error)
        return {}


def _download(file: str, digest: str) -> Path:
    path = MODEL_DIR / file
    if path.exists():
        return path
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    log.warning("Downloading %s to %s", file, MODEL_DIR)
    url = MODEL_URL.format(version=re.search(r"PP-OCRv\d", file)[0], file=file)
    data = httpx.get(url, follow_redirects=True, timeout=20).raise_for_status().content
    if hashlib.sha256(data).hexdigest() != digest:
        raise OSError(f"{file} did not match its checksum")
    part = path.with_suffix(f".{os.getpid()}.part")
    part.write_bytes(data)
    part.replace(path)
    return path


@lru_cache(maxsize=1)
def _detector():
    from lingua import LanguageDetectorBuilder
    return LanguageDetectorBuilder.from_all_languages().build()


def language_of(text: str) -> str | None:
    """None unless there is enough text to be fairly sure."""
    for code, pattern in SCRIPTS:
        if len(re.findall(pattern, text)) >= 2:
            return code
    if sum(c.isalpha() for c in text) < 12 or len(text.split()) < 2:
        return None
    best = _detector().compute_language_confidence_values(text)[0]
    return best.language.iso_code_639_1.name.lower() if best.value >= 0.7 else None
