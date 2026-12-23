# Paraxial Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a photo into a location with calibrated confidence and visible evidence, using models on this Mac.

**Architecture:** Clue collectors (metadata, OCR, vision model) feed a decision-model triage. GeoCLIP, Qwen and map search propose candidates, maps and the decision model check them, and plain code scores and ranks them. Every stage exchanges typed records, so stages can be tested with recorded responses.

**Tech Stack:** Python 3.12, uv, FastAPI, Pydantic, Ollama, GeoCLIP (PyTorch), ocrmac, RapidFuzz, lingua, Leaflet, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-paraxial-redesign-design.md`

## Changes after approval (override the tasks below)

- Task 4: only the gazetteer is built. Dataset, runner and baselines are dropped.
- Task 11: dropped, except the README. Old files stay until the user has tested.
- Nominatim (`Osm.search`, `source.search`) is dropped everywhere. Overpass stays.
- No step runs `test_images/` or any real photo. Tests use generated images; live runs,
  by-eye checks and browser runs on photos are left to the user.
- Time zones come from GeoNames, so `timezonefinder` is not needed.

## Global Constraints

- Models: `qwen3.5:4b` (vision), `d3.1-nano` (decisions, `/v1/systemone`), GeoCLIP. Names come only from `config.toml`.
- Photos never leave the Mac. Only clue text and candidate coordinates go to OpenStreetMap services.
- The offline switch disables every network call, map tiles included.
- Metadata GPS is a labelled claim. The visual-only answer is always computed and shown.
- A failed or empty lookup is "unknown", never evidence against.
- Model scores are never shown as chances of being right. Say "uncalibrated" until Task 11.
- Nominatim: at most 1 request/second, one thread, cached on disk, User-Agent `paraxial/0.1`, no autocomplete. Eval runs: at most 4 requests/minute. Show "© OpenStreetMap contributors".
- User-Agents contain no name, email or other personal detail.
- Text from models, signs and maps is data: never followed as instructions, always inserted with `textContent`.
- **Ask the user before:** `git init`, each model download, the GeoNames download, and downloading test photos.
- Do not modify or delete `app.py`, `core/`, `static/`, `templates/` or `config.json` until the user agrees (Task 11).

## Review Focus

1. iPhone HEIC photo: opens and is analyzed like a JPEG (Task 2).
2. Broken or `0,0` GPS metadata: treated as no GPS, not as the Gulf of Guinea (Task 2).
3. Map service overloaded mid-run (Overpass returned 502 while this plan was written): the run finishes, marks the check unknown, lowers confidence (Tasks 6 and 9).
4. Corrupt or oversized upload: clear message, no stuck spinner (Task 10).
5. Second photo while one is running: it queues, and neither result mixes with the other (Task 10).

## Files

All new code lives in the `paraxial/` package. The spec's `clues/`, `propose/`, `verify/` and `decide/` folders are single modules where one file is enough.

| File | Responsibility |
|---|---|
| `paraxial/records.py` | Shared Pydantic types |
| `paraxial/config.py`, `config.toml` | Settings |
| `paraxial/geo.py` | Distance and grouping |
| `paraxial/clients/ollama.py` | Qwen JSON calls, decision calls |
| `paraxial/clients/geoclip.py` | Coordinate guesses |
| `paraxial/clients/osm.py` | Nominatim, Overpass, cache, rate limit |
| `paraxial/clients/gazetteer.py` | Offline city, region and country data |
| `paraxial/clues/metadata.py`, `text.py`, `scene.py` | Clues |
| `paraxial/triage.py`, `propose.py`, `verify.py`, `decide.py` | Stages 2-5 |
| `paraxial/pipeline.py` | Runs stages, emits progress |
| `paraxial/web/` | Server and page |
| `evals/` | Dataset builder, runner, tuner |

---

### Task 1: Project base and shared types

**Files:** Create `pyproject.toml`, `config.toml`, `.gitignore`, `paraxial/__init__.py`, `records.py`, `config.py`, `geo.py`; Test `tests/test_geo.py`, `tests/test_config.py`

**Interfaces — Produces:**
```python
# records.py (Pydantic models)
class Metadata: taken_at: datetime | None; lat: float | None; lon: float | None; camera: str | None
class TextLine: text: str; box: tuple[float, float, float, float]; confidence: float; language: str | None  # ISO 639-1
class SceneItem: kind: Literal["landmark", "business", "road", "building"]; name: str; seen: str
class Clues: metadata: Metadata; lines: list[TextLine]; items: list[SceneItem]
class Triage: indoor: float; setting: Literal["urban","suburban","rural","natural","unknown"]; driving: Literal["left","right","unknown"]; daylight: Literal["day","night","unknown"]; weather: str; landmark: float
class Place: city: str | None; region: str | None; country: str | None; country_code: str | None
class Candidate: id: str; lat: float; lon: float; place: Place; sources: dict[str, float]  # source -> strength 0..1
class Evidence: candidate_id: str; clue: str; group: str; kind: str; value: float | None; note: str  # value -1..1, None = unknown
class Ranked: candidate: Candidate; score: float; share: float; evidence: list[Evidence]
class Answer: level: Literal["street","city","region","country","unknown"]; label: str; lat: float | None; lon: float | None; radius_km: float | None; confidence: float; calibrated: bool; ranked: list[Ranked]
class Result: answer: Answer; visual_only: Answer; metadata_trust: Literal["none","consistent","conflicts","cant_tell"]; clues: Clues; triage: Triage | None; failed_steps: list[str]
# geo.py
def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float
def group(points: list[tuple[float, float, float]], radius_km: float) -> list[tuple[float, float, float]]  # lat, lon, weight
# config.py
def load(path: Path = Path("config.toml")) -> Settings
```

- [ ] **Step 1:** With the user's OK, run `git init`. `.gitignore`: `.venv/`, `__pycache__/`, `.DS_Store`, `.idea/`, `data/`, `evals/photos/`, `evals/runs/`. Commit the existing project first as `chore: snapshot original version`.
- [ ] **Step 2:** `pyproject.toml` with `requires-python = ">=3.12,<3.13"`, runtime dependencies `fastapi uvicorn python-multipart pydantic httpx "ollama>=0.6.5" pillow pillow-heif ocrmac lingua-language-detector rapidfuzz astral timezonefinder`, a `geo` extra with `geoclip`, and dev dependency `pytest`. Prefix every `uv` command in this plan with `UV_PROJECT_ENVIRONMENT=.venv-new` so the old app's `.venv` survives; add `.venv-new/` to `.gitignore`.
- [ ] **Step 3:** `config.toml`: `vision_model="qwen3.5:4b"`, `decision_model="d3.1-nano"`, `ocr_framework="vision"`, `offline=false`, `nominatim_url`, `overpass_url`, `tile_url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"`, and `[weights]`, `[thresholds]` from Task 8.
- [ ] **Step 4: Failing tests**
```python
def test_distance_across_date_line():
    assert distance_km((0, 179.9), (0, -179.9)) == pytest.approx(22.2, abs=0.2)
def test_group_merges_near_points_and_sums_weight():
    out = group([(25.108, 121.844, .5), (25.109, 121.845, .3), (51.5, -0.07, .2)], 2)
    assert [round(p[2], 2) for p in out] == [.8, .2]
def test_group_center_across_date_line():
    assert abs(group([(0, 179.99, .5), (0, -179.99, .5)], 25)[0][1]) > 179
def test_unknown_config_key_is_rejected(tmp_path): ...  # "vison_model" raises an error naming that key
```
- [ ] **Step 5:** Run `uv run pytest -v`; expect import failures. Implement: haversine; greedy grouping, heaviest first, centers averaged as 3D unit vectors. Rerun; expect PASS.
- [ ] **Step 6:** Commit `feat: project base and shared types`.

### Task 2: Metadata clues

**Files:** Create `paraxial/clues/metadata.py`; Test `tests/test_metadata.py`

**Interfaces — Produces:** `open_photo(path: Path) -> tuple[Image.Image, Metadata]` (upright RGB image carrying no EXIF); `class UnreadablePhoto(ValueError)`.

- [ ] **Step 1: Failing tests** against the existing `test_images/`:
```python
def test_reads_gps_and_time():
    _, m = open_photo(Path("test_images/taiwan-jiufen.jpg"))
    assert (m.lat, m.lon) == (pytest.approx(25.10820, abs=1e-4), pytest.approx(121.84395, abs=1e-4))
    assert m.taken_at == datetime(2016, 4, 4, 19, 35, 38)
def test_west_is_negative():
    assert open_photo(Path("test_images/locationmetadata.jpg"))[1].lon == pytest.approx(-0.07458, abs=1e-4)
def test_date_without_gps(): ...      # exiftest.jpg: taken_at 2020-11-15 12:27:00, lat is None
def test_no_metadata(): ...           # test.jpg: every field None
def test_zero_zero_gps_is_none(tmp_path): ...
def test_malformed_gps_is_none(tmp_path): ...  # zero denominator, and missing longitude
def test_image_is_rotated_and_stripped(tmp_path): ...  # orientation 6: size swaps, image.getexif() is empty
def test_heic_opens(tmp_path): ...    # write with pillow_heif, open, same size
def test_corrupt_file_raises_unreadable(tmp_path): ...
```
- [ ] **Step 2:** Run, expect FAIL. Implement with Pillow only, no model calls; register the HEIF opener at import. Run, expect PASS. Commit `feat: metadata clues`.

### Task 3: Model clients

**Files:** Create `paraxial/clients/ollama.py`, `paraxial/clients/geoclip.py`; Test `tests/test_ollama_client.py`, `tests/test_geoclip_client.py`, `tests/live/test_models.py`

**Interfaces — Produces:**
```python
class Vision:   def ask(self, prompt: str, image: Image.Image | None, schema: type[T]) -> T | None
class Decider:  def ask(self, state: dict, questions: dict[str, dict], image: Image.Image | None = None) -> dict[str, Any] | None
class GeoGuesser: def guess(self, image: Image.Image, k: int = 50) -> list[tuple[float, float, float]]
def missing_models(settings) -> list[str]   # the exact "ollama pull ..." commands needed
class OllamaDown(RuntimeError)
```

- [ ] **Step 1: Failing tests** with a fake `ollama.Client`: invalid JSON is retried once, then `ask` returns `None`; valid JSON on the retry is returned; `think=False`, `temperature=0` and the schema are sent; `Decider` sends images as PNG bytes and splits more than 64 questions into several calls; a refused connection raises `OllamaDown`; `missing_models` returns `["ollama pull d3.1-nano"]` when only Qwen is present; GeoCLIP scores returned by `guess` sum to 1.
- [ ] **Step 2:** Implement. Downscale to 1280 px on the long side for Qwen and the decision model. Use `client.systemone(model=, state=, questions=, images=)`. Load GeoCLIP once, lazily, on `mps` with CPU fallback, via `GeoCLIP.from_pretrained("VicenteVivanco/geoclip-geolocation")`; its `predict` takes a file path, so write the stripped image to a temporary file and delete it. Run tests, expect PASS.
- [ ] **Step 3:** With the user's OK, download the models: `ollama pull qwen3.5:4b`, `ollama pull d3.1-nano`, and the GeoCLIP weights. Check `df -h` first; stop if under 11 GB is free.
- [ ] **Step 4:** Live tests, marked `live` and skipped by default: on `test.jpg`, `Decider` gives indoor < 0.5; on `locationmetadata.jpg`, `Vision` returns valid JSON; `GeoGuesser` returns 50 points. Run `uv run pytest -m live -v`. Record memory use with all three loaded; if macOS reports memory pressure, set `keep_alive=0` for Qwen before scoring starts.
- [ ] **Step 5:** Commit `feat: local model clients`.

### Task 4: Test set, runner and baselines

Comes before the pipeline so that every later stage is measured.

**Files:** Create `evals/build_dataset.py`, `evals/run.py`, `evals/metrics.py`, `paraxial/clients/gazetteer.py`; Test `tests/test_metrics.py`, `tests/test_gazetteer.py`

**Interfaces — Produces:**
```python
# gazetteer.py
class Gazetteer:
    def nearest(self, lat, lon) -> Place
    def find(self, city: str | None, region: str | None, country: str | None) -> tuple[float, float] | None
    def languages(self, country_code: str) -> set[str]
    def drives_left(self, country_code: str) -> bool
# metrics.py
def summarize(rows: list[Row]) -> Summary   # within_1, within_25, within_200, within_750, median_km, seconds_median, answered
```
`evals/truth.csv`: `id,lat,lon,split,source_url,license`. Photos: `evals/photos/<id>.jpg`.

- [ ] **Step 1: Failing tests:** a missing prediction counts as a miss at every distance and as 20,015 km in the median; `find("Paris", None, "France")` is within 10 km of (48.857, 2.352); `find("Paris", "Texas", "United States")` is within 10 km of (33.661, -95.556); `nearest(25.1082, 121.8439).country_code == "TW"`; `drives_left("GB")` is true and `drives_left("TW")` is false; `"zh" in languages("TW")`.
- [ ] **Step 2:** With the user's OK, download GeoNames `cities500.zip` (14 MB), `admin1CodesASCII.txt` and `countryInfo.txt` to `data/` (CC BY, credited on the page). Implement; resolve duplicate names by population. Store the left-driving country codes as a constant set. Tests use a small checked-in extract. Expect PASS.
- [ ] **Step 3:** `build_dataset.py --count 200`: choose GeoNames cities, at most 5 per country, then query Wikimedia Commons `geosearch` within 5 km. Keep JPEGs at least 1000 px wide, uploaded after 2026-03-01, one per city and uploader; back off and retry on the "too busy" error, which occurs in practice. `--own <folder>` adds the user's geotagged photos. Random IDs, EXIF removed, split 100 `tune` and 100 `final`. **Ask the user before running it.**
- [ ] **Step 4:** The user skims a contact sheet and drops maps, scans and close-ups. Top up to 200.
- [ ] **Step 5:** `evals/run.py --system geoclip|qwen|full --split tune|final`. It writes `evals/runs/<timestamp>.jsonl` and prints the summary table. `--split final` needs `--yes-final`, so it is not used while tuning. The `qwen` baseline asks for city, region and country and geocodes with `Gazetteer.find`.
- [ ] **Step 6:** Run both baselines on `tune`; save the table to `evals/RESULTS.md`. Commit `feat: test set and baselines`.

### Task 5: Text, scene and triage

**Files:** Create `paraxial/clues/text.py`, `paraxial/clues/scene.py`, `paraxial/triage.py`; Test `tests/test_text.py`, `tests/test_scene.py`, `tests/test_triage.py`

**Interfaces — Produces:** `read_text(image, framework: str) -> list[TextLine]`; `describe(image, vision: Vision) -> list[SceneItem]`; `triage(image, clues: Clues, decider: Decider) -> Triage | None`

- [ ] **Step 1: Failing tests**
```python
def test_reads_chinese_sign():   # real OCR, macOS only
    joined = "".join(l.text for l in read_text(jiufen, "vision"))
    assert "古著鞋" in joined
def test_short_or_numeric_lines_have_no_language(): ...  # "NT150", "OK" -> None
def test_describe_makes_three_calls_and_drops_duplicates(): ...
def test_failed_call_keeps_the_others(): ...
def test_low_confidence_becomes_unknown(): ...  # driving probabilities .40/.35/.25 -> "unknown"
def test_triage_returns_none_when_model_fails(): ...
```
- [ ] **Step 2:** Implement `read_text` with `language_preference` covering every language Vision supports. If the sign test fails, set `ocr_framework="livetext"` with `unit="line"`; LiveText always reports confidence 1.0, so note that in `config.toml`.
- [ ] **Step 3:** Implement `describe`: three calls (landmarks; business names; road and building details), each returning at most 8 items with what was seen. Implement `triage` as one request with every spec question; a choice needs probability of at least 0.5, otherwise "unknown". Expect PASS.
- [ ] **Step 4:** Run on the four `test_images` and read the output by eye. Commit `feat: visual clues and triage`.

### Task 6: OpenStreetMap client

**Files:** Create `paraxial/clients/osm.py`; Test `tests/test_osm.py`

**Interfaces — Produces:**
```python
class Nearby: streets: list[str]; businesses: list[str]; worship: list[str]
class Osm:
    def search(self, text: str, country_code: str | None = None) -> list[tuple[float, float, str]] | None
    def nearby(self, lat: float, lon: float, radius_m: int = 2000) -> Nearby | None
```
`None` means the lookup failed or is disabled. An empty list means it ran and found nothing.

- [ ] **Step 1: Failing tests** using `httpx.MockTransport` and a fake clock: two Nominatim searches are at least 1.0 s apart, and 15 s in `eval_mode`; two Overpass requests are at least 2 s apart; a repeated query is served from cache after restart; 502 and 429 are retried after 2 s and 6 s, then return `None`; failures are not cached; offline mode sends zero requests; the User-Agent is exactly `paraxial/0.1`; quotes and backslashes in clue text cannot alter an Overpass query.
- [ ] **Step 2:** Implement with one lock and a SQLite cache in `data/osm.sqlite` (30 days). `nearby` rounds coordinates to 3 decimals for cache hits. The first `tune` run with map searches can take about 2 hours at the eval rate; repeats use the cache. Expect PASS. Commit `feat: map lookups`.

### Task 7: Propose places

**Files:** Create `paraxial/propose.py`; Test `tests/test_propose.py`

**Interfaces — Produces:** `propose(image, clues, triage, guesser, vision, osm, gazetteer) -> list[Candidate]`

- [ ] **Step 1: Failing tests:** two sources 1 km apart in an urban photo become one candidate with both sources; 10 km apart stay separate when urban and merge when rural; at most 10 returned, strongest first; fewer than 5 is accepted; metadata GPS appears as source `metadata` with strength 1, is added after the cut to 10, and never moves a merged candidate's center; at most 5 map searches per photo; no text and no landmarks means no map searches; a source that raises is skipped.
- [ ] **Step 2:** Implement. GeoCLIP: 50 guesses grouped at 25 km, strength = summed score. Qwen: up to 5 places with strengths 1, .8, .6, .4, .2, located by `Gazetteer.find`. Map search order: landmarks, then multi-word business names, then street-like lines; strength 1 divided by the number of results. Merge radius is 2 km when `setting == "urban"`, else 25 km. Labels come from `Gazetteer.nearest`. Expect PASS.
- [ ] **Step 3:** Measure on `tune` how often the true place is within 25 km of any candidate, and add it to `RESULTS.md`. This is the ceiling for later stages; if it is not above GeoCLIP alone, fix proposals before continuing. Commit `feat: candidate places`.

### Task 8: Check and decide

**Files:** Create `paraxial/verify.py`, `paraxial/decide.py`; Test `tests/test_verify.py`, `tests/test_decide.py`

**Interfaces — Produces:**
```python
def verify(candidates, clues, triage, osm, decider, gazetteer) -> list[Evidence]
def decide(candidates, evidence, weights, thresholds, use_metadata: bool) -> Answer
def tie_break(answer, image, vision) -> list[Evidence]
def metadata_trust(visual_only: Answer, metadata: Metadata, evidence: list[Evidence]) -> str
```

- [ ] **Step 1: Failing tests for `verify`:** `富發牌` matches the same name nearby; "Starbucks" yields value ≤ 0.2 and "FuFa Shoes" ≥ 0.8 on an exact match; `nearby` returning `None` gives value `None`; a business absent from the map gives `None`, not a negative; driving on the wrong side gives a negative; clues from the same text line share a `group`; decision levels 0-4 map to -1, -0.5, 0, 0.5, 1.
- [ ] **Step 2:** Implement. Call `nearby` for the 5 strongest candidates only. RapidFuzz `token_set_ratio` ≥ 88 after Unicode NFKC and case folding; for names under 4 characters require an exact match. Chain stores are a constant list. Sun position uses `astral` and `timezonefinder`, and is skipped indoors or with no time. The decision model rates only scene details and landmarks, on five levels from "contradicts" to "strongly supports", with the clue and map facts as text.
- [ ] **Step 3: Failing tests for `decide`:** evidence sharing a group counts once, using the largest absolute value; `None` contributes 0; with no useful evidence the level is `unknown`; two candidates in one region but different cities give `region`; `use_metadata=False` ignores the `metadata` source and drops candidates that have no other source; shares including "none of these" sum to 1; the result has `calibrated=False` when no calibration file exists.
- [ ] **Step 4:** Implement this scoring exactly:
```python
score = sum(weights[f"source.{s}"] * strength for s, strength in c.sources.items()) \
      + sum(weights[kind] * value for kind, value in strongest_per_group(evidence_for(c)))
shares = softmax([*scores, 0.0])      # the final 0.0 is "none of these"
# level = finest of street, city, region, country whose agreeing candidates' summed
# share reaches its threshold; "street" also needs a business or street match on the map
```
  Starting weights: `source.geoclip 2.0`, `source.qwen 1.0`, `source.search 1.5`, `source.metadata 1.5`, `business 3.0`, `street 2.5`, `landmark 2.5`, `language 1.0`, `driving 1.5`, `sun 0.5`, `scene 0.7`. Thresholds: street `.6`, city `.6`, region `.6`, country `.5`. Radius: street 1 km, city 10 km, region 100 km; country has a label and no radius circle.
- [ ] **Step 5:** `tie_break` runs once, only when the top two shares differ by less than 0.15. Qwen is asked which visible detail separates the two places; its answer becomes one `scene` evidence item per candidate. `metadata_trust`: `none` without GPS; `consistent` within 50 km of a city-level-or-finer visual answer; `conflicts` beyond 200 km from one; otherwise `cant_tell`. Expect PASS. Commit `feat: check and rank candidates`.

### Task 9: Pipeline

**Files:** Create `paraxial/pipeline.py`, `paraxial/__main__.py`; Test `tests/test_pipeline.py`

**Interfaces — Produces:** `run(path: Path, services: Services, on_event: Callable[[Event], None]) -> Result`; `Event(step: str, status: Literal["started","done","failed","skipped"], seconds: float | None, summary: str)`; `uv run python -m paraxial photo.jpg [--offline] [--json]`

- [ ] **Step 1: Failing tests** with fake services: all steps emit `started` then one ending event; OpenStreetMap failing completely still yields a `Result` with `verify` in `failed_steps`; each failed step multiplies confidence by 0.8; every model failing gives `unknown`; `visual_only` is identical with and without GPS metadata; no temporary files remain after success or an exception.
- [ ] **Step 2:** Implement. Expect PASS. Run the command on the four `test_images`, confirming `visual_only` is near London, Jiufen and New York; `exiftest.jpg` has no known answer.
- [ ] **Step 3:** Run `evals/run.py --system full --split tune`; record results against the baselines. Commit `feat: end-to-end pipeline`.

### Task 10: Interface

**Files:** Create `paraxial/web/server.py`, `paraxial/web/index.html`, `app.js`, `style.css`, `logos/` (copied from `static/logos/`), `vendor/leaflet/`; Test `tests/test_server.py`

**Interfaces — Produces:** `POST /api/photos` (file, `offline` flag) → `{id}`; `GET /api/photos/{id}/events` (server-sent events, ending with `result` or `error`); `GET /api/status` → `{ready, commands, offline}`. Start with `uv run python -m paraxial.web`, on `127.0.0.1` only.

- [ ] **Step 1: Failing tests:** a text file named `.jpg` returns 400 "This file isn't a photo we can read."; over 40 MB returns 413; two uploads run one after another and each event stream carries only its own result; a pipeline crash ends the stream with `error`; an event stream opened late replays earlier events; a missing model returns its pull command from `/api/status`; offline mode serves a page with no tile URL.
- [ ] **Step 2:** Implement the server with a single worker queue; keep the last 20 results in memory. Expect PASS.
- [ ] **Step 3:** Build the page from the spec's sketch: photo beside map; answer, level and confidence; metadata claim with its trust and the visual-only answer; evidence for and against; clickable runners-up; steps with timings; an offline toggle that also removes the map tiles. Show OpenStreetMap and GeoNames credits. Do not set a Referrer-Policy, since the tile rules need the Referer header.
- [ ] **Step 4:** Check in the browser at desktop and 375 px: each test image, a corrupt file, offline mode, and Ollama stopped (ask the user before stopping it). Commit `feat: new interface`.

### Task 11: Tune, prune, final score

**Files:** Create `evals/tune.py`, `evals/ablate.py`, and `paraxial/calibration.json` (written by `tune.py`); Modify `config.toml`, `README.md`; Test `tests/test_tune.py`

- [ ] **Step 1: Failing tests:** tuning on synthetic runs where only `business` is informative raises its weight relative to `scene`; calibration maps higher shares to equal or higher confidence; tuning refuses rows from the `final` split.
- [ ] **Step 2:** Implement `tune.py` on saved candidates and evidence, with no model calls: coordinate search minimizing log loss of the correct candidate (within 25 km, or "none of these"), penalized for moving from the starting weights. `source.metadata` stays hand-set, because test photos have no metadata. Check with 5-fold cross-validation. Fit calibration as a two-parameter logistic curve per level.
- [ ] **Step 3:** `ablate.py`: rerun scoring without each source and evidence kind, reporting the change with a bootstrap 95% range. Remove a part only if dropping it does not hurt; list unclear cases as unclear.
- [ ] **Step 4:** Compare `d3.1-nano` with `pplx-decider-flash` on `tune`. It is a 5.6 GB download: ask first and check disk space. Keep d3.1-nano unless the gain exceeds the noise.
- [ ] **Step 5:** Run once on `final`, for the full system and both baselines. Record everything in `RESULTS.md`, including any result where the full system loses.
- [ ] **Step 6:** Rewrite `README.md`: what it does, setup, privacy, measured accuracy. Show the user the results and ask whether to remove the old files. Commit `feat: tuned weights and final results`.
