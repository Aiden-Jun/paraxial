"""Finished results, kept on this Mac so they can be opened again later."""

import io
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from ..records import Result

log = logging.getLogger(__name__)
THUMB = 480


class Gallery:
    """Each result is three files: its details, its photo and a small copy of the photo."""

    def __init__(self, folder: Path):
        self.folder, self.lock = folder, threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, dict] = {}
        for path in folder.glob("*.json"):
            try:
                self.items[path.stem] = json.loads(path.read_text("utf-8"))["item"]
            except (OSError, ValueError, KeyError, TypeError):
                log.exception("Skipped a gallery entry that can't be read: %s", path.name)

    def add(self, id: str, name: str, photo: bytes, events: list[tuple[str, str]], result: Result) -> None:
        a = result.answer
        item = {"id": id, "name": name, "saved": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "level": a.level, "label": a.label, "strength": a.strength}
        small, out = Image.open(io.BytesIO(photo)), io.BytesIO()
        small.thumbnail((THUMB, THUMB))
        small.save(out, "JPEG", quality=80)
        with self.lock:
            self._file(id, ".jpg").write_bytes(photo)
            self._file(id, ".thumb.jpg").write_bytes(out.getvalue())
            # Last, and in one move, so a half-saved result never shows up.
            part = self._file(id, ".part")
            part.write_text(json.dumps({"item": item, "events": events}), "utf-8")
            part.replace(self._file(id, ".json"))
            self.items[id] = item

    def newest_first(self) -> list[dict]:
        with self.lock:
            return sorted(self.items.values(), key=lambda i: i["saved"], reverse=True)

    def events(self, id: str) -> list[tuple[str, str]]:
        return [(kind, data) for kind, data in json.loads(self._file(id, ".json").read_text("utf-8"))["events"]]

    def photo(self, id: str, small: bool = False) -> bytes:
        return self._file(id, ".thumb.jpg" if small else ".jpg").read_bytes()

    def remove(self, id: str) -> bool:
        with self.lock:
            if self.items.pop(id, None) is None:
                return False
            for ending in (".json", ".jpg", ".thumb.jpg"):
                self._file(id, ending).unlink(missing_ok=True)
            return True

    def _file(self, id: str, ending: str) -> Path:
        return self.folder / f"{id}{ending}"
