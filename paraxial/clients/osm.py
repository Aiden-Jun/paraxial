"""Shops, streets and places of worship near a point, from OpenStreetMap.

Only coordinates are sent. Clue text and photos are not.
"""

import json
import sqlite3
import threading
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

USER_AGENT = "paraxial/0.1"
GAP_SECONDS = 2.0
RETRY_AFTER = (2.0, 6.0)
PAUSE_AFTER_FAILURE = 60.0
KEEP_SECONDS = 30 * 24 * 3600
LIMIT = 6000


class Named(BaseModel):
    name: str
    lat: float
    lon: float


class Nearby(BaseModel):
    streets: list[Named] = []
    businesses: list[Named] = []
    worship: list[str] = []  # religions present


class Osm:
    def __init__(self, url: str, cache: Path, transport=None,
                 clock=time.monotonic, sleep=time.sleep):
        self.url, self.clock, self.sleep = url, clock, sleep
        self.http = httpx.Client(transport=transport, timeout=30,
                                 headers={"User-Agent": USER_AGENT})
        self.lock = threading.Lock()
        self.last, self.paused_until = -1e9, -1e9
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS nearby (key TEXT PRIMARY KEY, saved REAL, body TEXT)")

    def nearby(self, lat: float, lon: float, radius_m: int = 2000) -> Nearby | None:
        """None means the lookup failed. Empty lists mean nothing is mapped there."""
        lat, lon = round(lat, 3), round(lon, 3)
        key = f"{lat:.3f},{lon:.3f},{radius_m}"
        with self.lock:
            row = self.db.execute("SELECT saved, body FROM nearby WHERE key = ?", (key,)).fetchone()
            if row and time.time() - row[0] < KEEP_SECONDS:
                return Nearby.model_validate_json(row[1])
            found = self._fetch(lat, lon, radius_m)
            if found is not None:
                self.db.execute("REPLACE INTO nearby VALUES (?, ?, ?)",
                                (key, time.time(), found.model_dump_json()))
                self.db.commit()
            return found

    def _fetch(self, lat: float, lon: float, radius_m: int) -> Nearby | None:
        if self.clock() < self.paused_until:
            return None  # the service just failed, so don't keep the user waiting
        around = f"(around:{radius_m},{lat},{lon})"
        kinds = "shop", "amenity", "tourism", "office", "historic", "leisure"
        query = (f"[out:json][timeout:25];(way{around}[highway][name];"
                 + "".join(f"nwr{around}[{k}][name];" for k in kinds)
                 + f");out tags center {LIMIT};")
        for wait in (*RETRY_AFTER, None):
            pause = self.last + GAP_SECONDS - self.clock()
            if pause > 0:
                self.sleep(pause)
            self.last = self.clock()
            try:
                reply = self.http.post(self.url, data={"data": query})
                reply.raise_for_status()
                body = reply.json()
                if "remark" in body and not body.get("elements"):
                    raise ValueError(body["remark"])  # Overpass reports timeouts this way
                return _parse(body["elements"])
            except (httpx.HTTPError, json.JSONDecodeError, KeyError, ValueError):
                if wait is not None:
                    self.sleep(wait)
        self.paused_until = self.clock() + PAUSE_AFTER_FAILURE
        return None


def _parse(elements: list[dict]) -> Nearby:
    out, religions = Nearby(), set()
    for element in elements:
        tags = element.get("tags", {})
        at = element.get("center", element)
        if "lat" not in at or "lon" not in at:
            continue
        if tags.get("amenity") == "place_of_worship" and tags.get("religion"):
            religions.add(tags["religion"])
        target = out.streets if "highway" in tags else out.businesses
        for name in {tags[k] for k in ("name", "name:en", "brand") if tags.get(k)}:
            target.append(Named(name=name, lat=at["lat"], lon=at["lon"]))
    out.worship = sorted(religions)
    return out
