"""Read signs with Apple Vision and work out each line's language."""

import io
import re
from collections.abc import Iterable
from functools import lru_cache

from PIL import Image

from ..records import TextLine

MIN_CONFIDENCE = 0.3
# Scripts that settle the language on their own, checked in order.
SCRIPTS = [
    ("ja", r"[\u3040-\u30ff]"), ("ko", r"[\uac00-\ud7af]"), ("th", r"[\u0e00-\u0e7f]"),
    ("zh", r"[\u4e00-\u9fff]"), ("he", r"[\u0590-\u05ff]"), ("el", r"[\u0370-\u03ff]"),
]


def read_text(image: Image.Image) -> list[TextLine]:
    return [TextLine(text=t, confidence=c, box=b, language=language_of(t))
            for t, c, b in _recognize(image) if c >= MIN_CONFIDENCE and t.strip()]


def _recognize(image: Image.Image) -> Iterable[tuple[str, float, tuple]]:
    import objc
    import Vision
    from Foundation import NSData

    out = io.BytesIO()
    image.save(out, "PNG")
    png = out.getvalue()
    with objc.autorelease_pool():
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setAutomaticallyDetectsLanguage_(True)
        request.setUsesLanguageCorrection_(True)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
            NSData.dataWithBytes_length_(png, len(png)), None)
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Apple Vision could not read the photo: {error}")
        found = []
        for item in request.results() or []:
            best = item.topCandidates_(1)[0]
            box = item.boundingBox()
            found.append((str(best.string()), float(best.confidence()),
                          (box.origin.x, box.origin.y, box.size.width, box.size.height)))
    return found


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
