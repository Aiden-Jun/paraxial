"""Offline place names, from GeoNames (CC BY 4.0)."""

import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..records import Place

LEFT = set("""AG AI AU BB BD BM BN BS BT BW CC CK CX CY DM FJ FK GB GD GG GY HK ID IE IM IN JE JM
JP KE KI KN KY LC LK LS MO MS MT MU MV MW MY MZ NA NF NP NR NU NZ PG PK PN SB SC SG SH SR SZ TC TH
TK TL TO TT TV TZ UG VC VG VI WS ZA ZM ZW""".split())
ALIASES = {
    "usa": "US", "us": "US", "united states of america": "US", "america": "US", "uk": "GB",
    "great britain": "GB", "england": "GB", "scotland": "GB", "wales": "GB",
    "northern ireland": "GB", "uae": "AE", "czech republic": "CZ", "turkey": "TR",
    "holland": "NL", "korea": "KR", "republic of korea": "KR", "burma": "MM",
}
SECTIONS = {"PPLX", "PPLH", "PPLQ", "PPLW"}  # parts of cities, and abandoned places
ALTERNATE_NAMES_FROM = 15000  # population; keeps memory use down
BIG_CITY, BIG_CITY_KM = 1_000_000, 10
EAST_ASIAN = re.compile("[\u3040-\u9fff\uac00-\ud7af]")  # these names are kept for places of any size


class Spot(NamedTuple):
    lat: float
    lon: float
    country: str
    region: str  # such as US.TX
    population: int
    main: bool  # its usual name, rather than another spelling or language


def plain(name: str) -> str:
    """Lower case without accents."""
    return "".join(c for c in unicodedata.normalize("NFKD", name.casefold()) if not unicodedata.combining(c))


class Gazetteer:
    def __init__(self, folder: Path):
        self.countries: dict[str, tuple[str, str, set[str]]] = {}
        self.codes = dict(ALIASES)
        for line in (folder / "countryInfo.txt").read_text("utf-8").splitlines():
            if line and not line.startswith("#"):
                f = line.split("\t")
                languages = {c.split("-")[0] for c in f[15].split(",") if c}
                self.countries[f[0]] = (f[4], f[5], languages)
                self.codes[f[4].casefold()] = f[0]
                self.codes[f[0].casefold()] = f[0]
        self.regions, self.region_keys = {}, {}
        for line in (folder / "admin1CodesASCII.txt").read_text("utf-8").splitlines():
            key, name, ascii_name, _ = line.split("\t")
            self.regions[key] = name
            for n in (name, ascii_name):
                self.region_keys.setdefault(n.casefold(), set()).add(key)
        self.names, self.where, self.population, self.zones = [], [], [], []
        self.by_name: dict[str, list[int]] = {}
        coordinates = []
        with (folder / "cities500.txt").open(encoding="utf-8") as rows:
            for line in rows:
                f = line.rstrip("\n").split("\t")
                if f[7] in SECTIONS:
                    continue
                i, population = len(self.names), int(f[14] or 0)
                self.names.append(f[1])
                self.where.append((f[8], f"{f[8]}.{f[10]}"))
                self.population.append(population)
                self.zones.append(f[17])
                coordinates.append((float(f[4]), float(f[5])))
                keys = {f[1].casefold(), f[2].casefold()}
                if population >= ALTERNATE_NAMES_FROM:
                    keys |= {a.casefold() for a in f[3].split(",") if a}
                elif EAST_ASIAN.search(f[3]):
                    keys |= {a for a in f[3].split(",") if EAST_ASIAN.search(a)}
                for key in keys:
                    self.by_name.setdefault(key, []).append(i)
        self.coordinates = np.array(coordinates)
        la, lo = np.radians(self.coordinates).T
        self.xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)

    def _nearest(self, lat: float, lon: float) -> int:
        la, lo = np.radians([lat, lon])
        here = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        return int(np.argmax(self.xyz @ here))

    def _big_city(self, lat: float, lon: float) -> int:
        """The nearest place, or the million-plus city it is part of."""
        i = self._nearest(lat, lon)
        around = np.nonzero(self.xyz @ self.xyz[i] > np.cos(BIG_CITY_KM / 6371))[0]
        big = [int(j) for j in around if self.population[j] >= BIG_CITY
               and self.where[j][0] == self.where[i][0]]
        return max(big, key=lambda j: self.population[j], default=i)

    def nearest(self, lat: float, lon: float) -> Place:
        i = self._big_city(lat, lon)
        code, region = self.where[i]
        return Place(city=self.names[i], region=self.regions.get(region),
                     country=self.countries.get(code, (None,))[0], country_code=code)

    def timezone(self, lat: float, lon: float) -> str:
        return self.zones[self._nearest(lat, lon)]

    def find(self, city: str | None, region: str | None,
             country: str | None) -> tuple[float, float] | None:
        """Best match, falling back from city to region to capital."""
        code = self.codes.get((country or "").strip().casefold())
        regions = self.region_keys.get((region or "").strip().casefold(), set())
        if code:
            regions = {r for r in regions if r.startswith(f"{code}.")}
        matches = [i for i in self.by_name.get((city or "").strip().casefold(), [])
                   if not code or self.where[i][0] == code]
        matches = [i for i in matches if self.where[i][1] in regions] or matches
        if not matches and regions:
            matches = [i for i, w in enumerate(self.where) if w[1] in regions]
        if not matches and code:
            capital = self.countries[code][1].casefold()
            matches = [i for i in self.by_name.get(capital, []) if self.where[i][0] == code]
        if not matches:
            return None
        lat, lon = self.coordinates[max(matches, key=lambda i: self.population[i])]
        return float(lat), float(lon)

    def named(self, name: str) -> list[Spot]:
        """Every place with this name, largest first."""
        key = name.strip().casefold()
        spots = [Spot(*map(float, self.coordinates[i]), *self.where[i], self.population[i],
                      plain(self.names[i]) == plain(key)) for i in self.by_name.get(key, [])]
        return sorted(spots, key=lambda s: -s.population)

    def region_codes(self, name: str) -> set[str]:
        """Regions with this name, such as {"US.TX"} for Texas."""
        return self.region_keys.get(name.strip().casefold(), set())

    def country_code(self, name: str) -> str | None:
        return self.codes.get(name.strip().casefold())

    def languages(self, country_code: str | None) -> set[str]:
        return self.countries.get(country_code or "", ("", "", set()))[2]

    def drives_left(self, country_code: str) -> bool:
        return country_code in LEFT
