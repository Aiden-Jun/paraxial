"""Shop brands and the countries they trade in, from the Name Suggestion Index (BSD-3-Clause).

Run `python -m paraxial.clients.brands` once to download it. Without it, brands are not recognized.
"""

import hashlib
import json
import logging
import re
from collections import Counter
from functools import cached_property
from pathlib import Path

import httpx
from pydantic import BaseModel

from ..verify import GENERIC, is_cjk, plain

log = logging.getLogger(__name__)
VERSION = "9.0.20261121"
URL = f"https://cdn.jsdelivr.net/npm/name-suggestion-index@{VERSION}/dist/json/nsi.min.json"
SHA256 = "3ee52cb76f1058cd47198310f098bc20c08af1ca765d1de599d0da0139235c32"
FILE = "brands.json"
NAME = re.compile(r"(?:name|brand|(?:short|alt|official)_name)(?::[a-zA-Z-]+)?")
AREAS = {"northern cyprus": "CY", "sba": "CY", "crimea": "UA", "mainland china": "CN", "fx": "FR", "khm": "KH",
         "eth": "ET", "q35": "DK", "aldi-sued.geojson": "DE", "konsum-dresden.geojson": "DE", "konsum-leipzig.geojson": "DE"}
# A word that isn't the first in this many brand names, such as "market", says little about any of them.
ORDINARY = 3


class Brand(BaseModel):
    name: str
    codes: set[str] | None  # countries it trades in; None when worldwide or unknown
    names: set[str]


def key(name: str) -> str:
    """The form in which names are compared."""
    return plain(name).replace(" ", "") if is_cjk(name) else plain(name)


class Brands:
    def __init__(self, folder: Path):
        self.path = folder / FILE

    @cached_property
    def _data(self) -> tuple[list, dict[str, list[int]], set[str], set[str]]:
        try:
            saved = json.loads(self.path.read_text("utf-8"))
            rows, words, short = saved["brands"], set(saved["words"]), set(saved["short"])
            index: dict[str, list[int]] = {}
            for n, (_, _, keys) in enumerate(rows):
                for k in keys:
                    index.setdefault(k, []).append(n)
            return rows, index, words, short
        except FileNotFoundError:
            log.info("No brand list at %s", self.path)
        except (OSError, ValueError, KeyError, TypeError):
            log.exception("The brand list could not be read")
        return [], {}, set(), set()

    def find(self, text: str) -> Brand | None:
        """The brand whose whole name this is. Ordinary words, and short names in other capitals, don't count."""
        k = key(text)
        every, index, _, short = self._data
        rows = [every[n] for n in index.get(k, [])]
        if not rows or self.is_ordinary(text):
            return None
        if len(k) < 4 and not is_cjk(k) and text.strip() not in short:
            return None
        if is_cjk(k):  # "全家便利商店" in Taiwan is still a "全家"
            rows += [every[n] for other, ns in index.items() if other != k and other.startswith(k) for n in ns]
        codes = None if any(c is None for _, c, _ in rows) else {c for _, codes, _ in rows for c in codes}
        same = [r for r in rows if key(r[0]) == k] or rows
        return Brand(name=max(same, key=lambda r: 999 if r[1] is None else len(r[1]))[0], codes=codes, names={name for _, _, keys in rows for name in keys})

    def is_brand(self, name: str) -> bool:
        return key(name) in self._data[1]

    def is_ordinary(self, name: str) -> bool:
        """Made only of words that many shops have in their names."""
        return set(plain(name).split()) <= GENERIC | self._data[2]


def download(folder: Path) -> Path:
    """Fetch the pinned release and keep the parts used here."""
    reply = httpx.get(URL, timeout=120, follow_redirects=True)
    reply.raise_for_status()
    if hashlib.sha256(reply.content).hexdigest() != SHA256:
        raise RuntimeError("The brand list is not the expected version.")
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"{FILE}.part"
    part.write_text(json.dumps(reduce(reply.json()["nsi"]), ensure_ascii=False, separators=(",", ":")), "utf-8")
    return part.replace(folder / FILE)


def reduce(nsi: dict) -> dict:
    """Rows of name, countries and compared names, merged across kinds of shop, plus short names and ordinary words."""
    groups = {path: group for path, group in nsi.items() if path.startswith("brands/")}
    generic = _patterns(p for g in groups.values() for p in g["properties"].get("exclude", {}).get("generic", []))
    rows: dict[tuple, set[str]] = {}
    short = set()  # in their usual capitals
    for group in groups.values():
        named = _patterns(group["properties"].get("exclude", {}).get("named", []))
        for item in group["items"]:
            tags = item["tags"]
            names = {n for tag, value in tags.items() if NAME.fullmatch(tag) for n in value.split(";")}
            names.add(item["displayName"])
            keys = {key(n) for n in names if not any(p.search(n.strip()) for p in (*generic, *named))}
            short |= {n for n in names if len(key(n)) < 4 and key(n) in keys and not is_cjk(n)}
            keys |= {key(n) for n in item.get("matchNames", []) if not any(p.search(n) for p in (*generic, *named))}
            keys = {k for k in keys if sum(c.isalpha() for c in k) >= 2}
            if keys:
                codes = countries(item["locationSet"])
                name = tags.get("name:en") or tags.get("brand:en") or tags.get("name") or item["displayName"]
                rows.setdefault((name, codes and tuple(sorted(codes))), set()).update(keys)
    words = Counter(w for name in {plain(name) for name, _ in rows} for w in set(name.split()[1:]))
    return {"version": VERSION, "short": sorted(short), "words": sorted(w for w, n in words.items() if n >= ORDINARY),
            "brands": [[name, codes, sorted(keys)] for (name, codes), keys in rows.items()]}


def _patterns(sources) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in dict.fromkeys(sources)]


def countries(where: dict) -> set[str] | None:
    """None for the world, a continent, or an area that can't be tied to a country."""
    codes: set[str] = set()
    for area in where.get("include", ["001"]):
        code = _country(area)
        if code is None:
            return None
        codes |= {"CN", "HK", "MO"} if area == "cn" else {code}
    return codes - {a.upper() for a in where.get("exclude", []) if isinstance(a, str)} or None


def _country(area) -> str | None:
    if not isinstance(area, str):
        return None  # a circle on the map
    if area in AREAS:
        return AREAS[area]
    match = re.fullmatch(r"([a-z]{2})(?:-.+)?", area)  # "us-tx.geojson" and "gb-eng" are parts of a country
    return match[1].upper() if match else None


if __name__ == "__main__":
    from ..config import load

    print("Saved", download(load().data_dir))
