"""GeoCLIP: how well places fit a photo, straight from the pixels."""

import hashlib
import math

from PIL import Image

REPO = "VicenteVivanco/geoclip-geolocation"
BATCH = 20_000  # gallery places embedded at once
FULL = 8.0  # log-likelihood ratio that counts as a clear fit or misfit
RINGS_KM = (2.5, 5.0)  # a candidate is often a city's center, not the exact spot


def _load():
    import torch
    from geoclip import GeoCLIP

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:  # use the local copy so a normal run needs no network
        return GeoCLIP.from_pretrained(REPO, device=device, local_files_only=True)
    except OSError:
        return GeoCLIP.from_pretrained(REPO, device=device)


def _views(image: Image.Image) -> list[Image.Image]:
    """Squares from the middle and both ends. CLIP sees only a square, so the middle alone
    loses the sides of a wide photo. Never mirrored: that would reverse signs and traffic."""
    image = image.convert("RGB")
    (w, h), side = image.size, min(image.size)
    corners = dict.fromkeys([((w - side) // 2, (h - side) // 2), (0, 0), (w - side, h - side)])
    return [image.crop((x, y, x + side, y + side)) for x, y in corners]


def _around(lat: float, lon: float) -> list[tuple[float, float]]:
    """The point itself and eight more on each ring around it."""
    wide = 111.2 * max(math.cos(math.radians(lat)), .01)
    turns = [math.pi * n / 4 for n in range(8)]
    ring = [(max(-90., min(90., lat + km * math.sin(t) / 111.2)), (lon + km * math.cos(t) / wide + 180) % 360 - 180)
            for km in RINGS_KM for t in turns]
    return [(lat, lon), *ring]


class GeoGuesser:
    def __init__(self, load=_load):
        self._load, self._model = load, None
        self._places = None  # gallery embeddings, one row per known place
        self._last = None  # (photo key, photo embedding, its gallery logits)

    def guess(self, image: Image.Image, k: int = 50) -> list[tuple[float, float, float]]:
        """The k best-fitting places in the gallery. Strengths sum to 1."""
        _, logits = self._photo(image)
        best = logits.topk(min(k, len(logits)))
        points = self._model.gps_gallery[best.indices].tolist()
        return [(lat, lon, s) for (lat, lon), s in zip(points, best.values.softmax(0).tolist())]

    def compare(self, image: Image.Image, points: list[tuple[float, float]]) -> list[float]:
        """How well the best spot within 5 km of each point fits, -1 to 1.

        0 means the photo is as likely there as at a random gallery place, which is also what
        every point gets when the photo says nothing.
        """
        if not points:
            return []
        import torch

        photo, logits = self._photo(image)
        spots = torch.tensor([_around(*p) for p in points], dtype=torch.float32, device=photo.device)
        with torch.no_grad():
            scores = self._scale() * (self._embed(spots.flatten(0, 1)) @ photo)
        best = scores.view(len(points), -1).amax(1)
        average = logits.logsumexp(0).item() - math.log(len(logits))
        return [math.tanh((s - average) / FULL) for s in best.tolist()]

    def _scale(self):
        return self._model.logit_scale.exp()

    def _embed(self, places):
        from torch.nn.functional import normalize
        return normalize(self._model.location_encoder(places), dim=1)

    def _photo(self, image: Image.Image):
        """The photo's embedding and its fit with every gallery place, kept for the next call."""
        import torch
        from torch.nn.functional import normalize

        key = hashlib.sha256(repr((image.mode, image.size)).encode() + image.tobytes()).digest()
        if self._last and self._last[0] == key:
            return self._last[1:]
        if self._model is None:
            self._model = self._load()
        model = self._model
        with torch.no_grad():
            if self._places is None:
                self._places = torch.cat([self._embed(p) for p in model.gps_gallery.split(BATCH)])
            pixels = model.image_encoder.preprocess_image(_views(image)).to(self._places.device)
            views = normalize(model.image_encoder(pixels), dim=1)
            photo = normalize(views.mean(0), dim=0)
            self._last = key, photo, self._scale() * (self._places @ photo)
        return self._last[1:]
