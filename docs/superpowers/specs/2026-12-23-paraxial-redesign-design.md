# Paraxial redesign

Status: approved 2026-12-23. Nothing is built and no models are downloaded.

## Changes after approval (2026-12-23, override the sections below)

- **You do the testing.** No test photo set, benchmark, tuning, ablation or decision-model
  comparison. Weights stay hand-set and confidence stays labelled "uncalibrated".
- **No Nominatim.** Place names are located offline with GeoNames. Signs are checked
  against OpenStreetMap only around candidates, through Overpass. A shop name can
  confirm or rank a candidate but cannot propose one by itself.
- Automated checks use made-up inputs only.

## Intent

Drop in a photo, get where it was taken, using models that run on this Mac
(M4, 16 GB). Full rewrite, aimed at the most accurate result the hardware allows.

**Decided by you**
- Rewrite everything.
- Combine decision models with local models.
- Vision model: Qwen3.5 4B.
- From `planning.txt`: metadata is noted but is never the final answer; make 5-10
  candidates; check them within 2 km (street level) or by city; rank them.

**Assumed, please correct**
- Everyday travel and street photos, more than landscapes or exact house addresses.
- One user, on this Mac, one photo at a time.
- Looking up clue text on OpenStreetMap is acceptable, as `planning.txt` implies.

## Goals

- Right place at the most precise level the evidence supports.
- Say how sure it is, and be less precise when evidence is weak.
- Show the evidence for and against each candidate.
- Prove improvements on a test set.

## Non-goals

Accounts, hosting, batch or video input, training our own models.

## Anti-goals

- A confident street address with no evidence behind it.
- Metadata GPS silently deciding the answer.
- The photo leaving the Mac.

## Models

| Job | Model | Download |
|---|---|---|
| See and describe | `qwen3.5:4b` (Ollama) | 3.3-4.0 GB |
| Decide | `d3.1-nano` (Ollama, `/v1/systemone`) | 2.6 GB |
| Guess coordinates | GeoCLIP (PyTorch) | about 1.7 GB |
| Read text | Apple Vision, via `ocrmac` | none |
| Identify language | `lingua`, already used | small |

About 9 GB with libraries. It fits in the 14 GB free now, leaving roughly 5 GB.

What choosing 4B over 9B changes:
- It is likely to know fewer places and reason less well. So Qwen describes what is
  visible, and code and the decision model do the judging. Its own place guesses are
  one source among three, never the final word.
- One narrow question per call, with a JSON schema. No long multi-part prompts.
- It frees memory. `pplx-decider-flash` (5.6 GB) becomes testable as the decision
  model. Its publisher reports a better image score (72.5 vs 60.1 for d3.1-nano, each
  publisher's own figure). Start with d3.1-nano; switch only if our test set says so.

Model names live in one config file, so swapping needs no code change.

## Approaches

1. **Evidence pipeline (chosen).** Separate models collect clues and propose places,
   maps verify, code combines scores. More parts, but each is testable, and it suits
   a small vision model.
2. **One vision model as an agent with map tools.** Less code, but a 4B model would
   have to plan many steps reliably. Hard to debug and to measure.
3. **GeoCLIP alone.** Fast and simple, but about 35% within 25 km on a standard
   benchmark, and it ignores signs, the strongest clue in street photos.

You were shown approach 1 and replied by changing only the vision model. I have taken
that as choosing it.

## Pipeline

### 1. Clues
- **Metadata (code):** date, time, GPS, camera. Missing values are null, not -1.
  Rotate the image upright, then use a metadata-free copy everywhere else.
- **Text (Apple Vision):** each line with its box and confidence; language per line.
- **Scene (Qwen):** separate short calls for landmarks, business names, and road and
  building details. Every item says what was seen.

### 2. Triage (decision model, one request, image attached)
Indoor or outdoor; urban, suburban, rural or natural; driving side (left, right,
can't tell); day or night; weather; whether a distinctive landmark is visible.
"Can't tell" is always an option. Results choose which later steps run: for example,
indoor photos skip driving side, and no readable text skips sign searches.

### 3. Propose places
- GeoCLIP: top 50 coordinates, grouped by distance.
- Qwen: up to 5 places as country, region, city, with a reason; geocoded by code.
- Map search: business names, street names and landmarks from the clues.
- Metadata GPS: added as a candidate, labelled as a claim.

Candidates within 2 km (urban) or 25 km (otherwise) merge, keeping every source.
Keep the best 10. If there are fewer than 5, continue with what exists.

### 4. Check each candidate
- **Code:** nearby street names, businesses and places of worship from OpenStreetMap
  within 2 km, fuzzy-matched to the clues; country language and driving side; sun up
  or down there at the metadata time, when a time exists.
- **Decision model:** rates how well each clue fits, from "contradicts" to "strongly
  supports", given the clue and the map facts as text.
- A failed or empty lookup counts as unknown, never as evidence against. OpenStreetMap
  is incomplete.

### 5. Decide (code)
Each clue adds or subtracts a weighted amount to a candidate's score. Weights start
hand-set and are then fitted on the tuning photos. A distinctive business match counts
for much more than a shared language; chain stores count for little. Clues derived from
the same sign count once.

If the top two are close, Qwen gets one extra look at the photo with a question that
separates them, then scores are recomputed once. There is no open-ended loop.

### 6. Answer
Precision is street, city, region, country or unknown: the finest level where the
combined score of agreeing candidates passes that level's threshold. Model scores are
not treated as chances of being right; displayed confidence is calibrated on the tuning
photos, and is labelled "uncalibrated" until then.

**Metadata trust:** compare claimed GPS and time with the visual evidence and report
"consistent", "conflicts" or "can't tell". The answer from visual evidence alone is
always shown too, so metadata influence is visible.

## Interface

Keep the name and logo.

```
+--------------------+-----------------------------------+
| photo              | map: pin, radius, runners-up      |
|                    |                                   |
+--------------------+-----------------------------------+
| Jiufen, Taiwan     city level   confidence: high       |
| Metadata: none                                         |
+--------------------------------------------------------+
| Evidence for            | Evidence against             |
| Runners-up: 2, 3, 4 (click to compare)                 |
| Steps, with live progress and timings                  |
+--------------------------------------------------------+
```

(Example content, not a real result.) Steps stream in as they finish. Text from
models, signs and maps is escaped before display.

## Structure

- Python 3.12 managed by `uv`, FastAPI, plain HTML/CSS/JS with Leaflet for the map.
- `clues/`, `propose/`, `verify/`, `decide/`: one job each, exchanging typed records.
- `clients/`: the only code that talks to Ollama, GeoCLIP or OpenStreetMap.
- `web/`: the interface. `evals/`: test runner and reports.
- Old files stay until the new version beats them on the test set, then get removed
  after you agree.

## Privacy and network

- Photos stay on the Mac and temporary copies are deleted after each run.
- Sent to OpenStreetMap services: clue text and candidate coordinates. Map tiles
  reveal the area viewed.
- An offline switch disables all of it. Results then rely on GeoCLIP, Qwen and
  language, with no map tiles.
- Lookups follow the services' limits (at most one Nominatim request per second), are
  cached, and use a generic app name with no personal details.

## When things fail

- Ollama not running or a model missing: say so before starting, with the command.
- One step fails: mark it, continue with the rest, lower the confidence.
- Invalid model output: retry once, then treat as unknown.
- Nothing usable: answer "unknown".

## Measuring it

- About 200 photos with known locations: your own geotagged ones, if you want to use
  them, plus openly licensed Wikimedia Commons photos. Prefer recent ones, which are
  less likely to be in training data. Downloading them needs your OK.
- 100 for tuning, 100 untouched for the final score. Locations are stripped before
  the pipeline sees them.
- Report: share within 1, 25, 200, 750 km; median error; how often stated confidence
  is right; time per photo.
- Compare against GeoCLIP alone and Qwen alone, then remove each part in turn. A part
  that does not help gets cut. With 100 photos, small differences are noise.
- Ordinary tests cover parsing, merging, scoring and failure handling, using recorded
  model and map responses.

## Build order

1. Test set, runner, and the two baselines.
2. Clues and triage.
3. Proposals and merging.
4. Map checks and scoring.
5. Tuning, ablations, and the decision-model comparison.
6. Interface.

## Left to the builder

Prompt wording, starting weights, exact thresholds, file names, visual styling.
