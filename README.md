<div align="center">

# paraxial

**Find where a photo was taken, using models that run on your Mac.**

![Platform: macOS](https://img.shields.io/badge/platform-macOS-lightgrey)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

[Install](#install) · [Usage](#usage) · [Configuration](#configuration) · [Security](#security) · [Development](#development)

<img src="docs/screenshot.jpg" alt="A photo of Times Square with its clues labeled, beside a map and the evidence for the answer" width="900">

</div>

Paraxial reads the signs, landmarks and road details in a photo and uses them to suggest places it could be. It then checks each place against OpenStreetMap and names the best match, or says the location is unknown.

- Reads signs with RapidOCR and detects their language. It covers Latin, Chinese, Japanese, Korean, Cyrillic, Greek, Arabic, Thai and several Indian scripts.
- Suggests places with GeoCLIP, a local vision model, place names on signs and the photo's GPS data.
- Narrows down the country from prices, phone codes, web addresses, postcodes, shop brands and scripts on signs.
- Matches shop and street names within 2 km of each suggested place.
- Points to the evidence for and against each place in the photo.
- Compares the photo's GPS location with what the image shows.

## Install

You need a Mac with [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download) installed.

```sh
git clone https://github.com/Aiden-Jun/paraxial.git && cd paraxial && uv sync
```

1. Open Ollama, then download the two models (about 6.6 GB):

   ```sh
   ollama pull qwen3.5:4b && ollama pull d3.1-nano
   ```

2. Download the [GeoNames](https://www.geonames.org/) place data (about 14 MB):

   ```sh
   curl -L --create-dirs --output-dir data --remote-name-all \
     "https://download.geonames.org/export/dump/{cities500.zip,admin1CodesASCII.txt,countryInfo.txt}" \
     && unzip data/cities500.zip -d data
   ```

3. Start the web app and open <http://127.0.0.1:8321>:

   ```sh
   uv run python -m paraxial.web
   ```

The first photo also downloads GeoCLIP (about 1.6 GB), even in offline mode. The first sign that needs them downloads models for more scripts (85 MB) to `data/text`, but not in offline mode.

To recognize shop brands, run `uv run python -m paraxial.clients.brands` once. It downloads the [Name Suggestion Index](https://github.com/osmlab/name-suggestion-index) (12 MB, BSD-3-Clause).

## Usage

Run these from the project folder with Ollama open.

| Command | Description |
| --- | --- |
| `uv run python -m paraxial.web` | Start the web app for this Mac only. |
| `uv run python -m paraxial.web --lan` | Let other devices on your network use the web app. |
| `uv run python -m paraxial photo.jpg` | Print the location of one photo. |
| `uv run python -m paraxial photo.jpg --offline` | Skip OpenStreetMap lookups. |
| `uv run python -m paraxial photo.jpg --json` | Print the full result, including evidence, as JSON. |

The web app accepts JPG, PNG, WebP and HEIC photos up to 40 MB and analyzes one at a time. Finished results are saved to a gallery, which you can open from the top bar. Stopping the app ends any analysis in progress.

Match strength (strong, moderate or weak) is calibrated on 81 answers to Wikimedia Commons photos, 41 of them right. Treat it as a rough guide:

- Answers were right for 1 of 4 streets, 3 of 12 cities, 12 of 17 regions and 25 of 48 countries.
- Too few street and city answers were tested, so they are never called strong. The app shows their own result instead.
- On places it had not seen, strong answers were right 4 of 4 times, moderate 18 of 30 and weak 19 of 47. The street and city limit was chosen after seeing these photos, so expect somewhat worse.
- Changing the models, weights or thresholds turns the calibration off until you measure again with `evals/fit.py`.

## Configuration

Edit `config.toml`, then restart paraxial.

| Setting | Default | Description |
| --- | --- | --- |
| `vision_model` | `qwen3.5:4b` | Ollama model that describes the photo and suggests places. |
| `decision_model` | `d3.1-nano` | Ollama model that rates how well clues fit each place. |
| `offline` | `false` | Skip map lookups and map tiles for every photo. |
| `overpass_url` | `https://overpass-api.de/api/interpreter` | Service used to look up shops and streets. |
| `tile_url` | `https://tile.openstreetmap.org/{z}/{x}/{y}.png` | Source of the web app's map images. |
| `data_dir` | `data` | Folder for place data and saved map lookups. |
| `[weights]` | `0.5` to `3.0` | How much each kind of evidence counts. |
| `[thresholds]` | `0.6`, or `0.5` for `country` | Agreement needed to name a street, city, region or country. |

## Security

> [!WARNING]
> `--lan` has no password or encryption. Anyone on your network can use the app, see and delete everything in the gallery, and photos sent from other devices can be intercepted. Use it only on a network you trust.

- Use offline mode for sensitive photos. Otherwise, OpenStreetMap services receive the coordinates of suggested places, including any GPS location in the photo rounded to about 100 m.
- The gallery keeps a copy of each photo, up to 1600 pixels, with its result in `data/gallery`. Delete results in the app, or delete that folder while paraxial is stopped.
- Delete `data/osm.sqlite` while paraxial is stopped to clear saved lookups. It records the coordinates that were checked.
- Keep the default Ollama address. If `OLLAMA_HOST` points to another computer, photos are sent there.

## Development

| Command | Description |
| --- | --- |
| `uv sync` | Install the app and development dependencies. |
| `uv run pytest` | Run the tests. Browser tests are skipped if Chrome is not installed. |
