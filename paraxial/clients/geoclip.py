"""GeoCLIP: coordinate guesses straight from the pixels."""

import tempfile
from pathlib import Path

from PIL import Image

REPO = "VicenteVivanco/geoclip-geolocation"


def _load():
    import torch
    from geoclip import GeoCLIP

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:  # use the local copy so a normal run needs no network
        return GeoCLIP.from_pretrained(REPO, device=device, local_files_only=True)
    except OSError:
        return GeoCLIP.from_pretrained(REPO, device=device)


class GeoGuesser:
    def __init__(self, load=_load):
        self._load, self._model = load, None

    def guess(self, image: Image.Image, k: int = 50) -> list[tuple[float, float, float]]:
        if self._model is None:
            self._model = self._load()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.png"
            image.save(path)
            points, scores = self._model.predict(str(path), top_k=k)
        points, scores = points.tolist(), scores.tolist()
        total = sum(scores) or 1.0
        return [(lat, lon, s / total) for (lat, lon), s in zip(points, scores)]
