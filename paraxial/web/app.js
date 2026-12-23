"use strict";
// Text from models, signs and maps is only ever inserted as text, never as HTML.
const $ = (id) => document.getElementById(id);
const STEPS = {
  metadata: "Read metadata", text: "Read signs", scene: "Describe the scene", triage: "Sort the scene",
  places: "Suggest places", checks: "Check each place", ranking: "Rank places",
};
const PRECISION = {
  street: "Street level", city: "City level", region: "Region level", country: "Country level",
  unknown: "There isn't enough evidence to name a place",
};
const TRUST = {
  none: "None in this photo", consistent: "Agrees with the image", conflicts: "Conflicts with the image",
  cant_tell: "Can't be confirmed from the image",
};
const PARTS = { map: "map lookup", geoclip: "GeoCLIP", guesses: "Qwen's place guesses", "clue ratings": "clue ratings" };

let map = null, layers = null, tileUrl = null, stream = null, clock = null, result = null;

function make(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

async function checkSetup() {
  try {
    const status = await (await fetch("/api/status")).json();
    tileUrl = status.tile_url;
    if (status.offline) { $("offline").checked = true; $("offline").disabled = true; }
    $("setup").hidden = status.ready;
    if (status.ready) return;
    $("setup-title").textContent = status.message ? "Paraxial can't reach its models" : "Some models still need downloading";
    $("setup-text").textContent = status.message || "Run this in Terminal, then reload the page:";
    $("setup-commands").textContent = status.commands.join("\n");
    $("setup-commands").hidden = !status.commands.length;
  } catch {
    showError("Paraxial's server isn't responding. Start it again, then reload this page.");
  }
}

function reset() {
  stream?.close();
  clearInterval(clock);
  result = null;
  for (const id of ["error", "answer", "details", "again", "gaps"]) $(id).hidden = true;
  if (map) { map.remove(); map = null; }
  $("map-note").hidden = false;
  $("map-note").textContent = "The map appears when a location is found.";
  $("steps").replaceChildren(...Object.entries(STEPS).map(([id, name]) => {
    const row = make("li");
    row.id = `step-${id}`;
    row.dataset.state = "waiting";
    row.append(make("b", name), make("span", "Waiting"), make("time", ""));
    return row;
  }));
}

async function start(file) {
  if (!file) return;
  reset();
  $("drop").hidden = true;
  const body = new FormData();
  body.append("photo", file);
  body.append("offline", $("offline").checked);
  let id;
  try {
    const reply = await fetch("/api/photos", { method: "POST", body });
    const data = await reply.json();
    if (!reply.ok) throw new Error(typeof data.detail === "string" ? data.detail : "This photo couldn't be added.");
    id = data.id;
  } catch (error) {
    $("drop").hidden = false;
    $("work").hidden = true;
    showError(error instanceof TypeError ? "Paraxial's server isn't responding. Start it again, then retry." : error.message);
    return;
  }
  $("photo").src = `/api/photos/${id}/image`;
  $("work").hidden = false;
  follow(id);
}

function follow(id) {
  let ended = false;
  stream = new EventSource(`/api/photos/${id}/events`);
  const finish = () => { ended = true; stream.close(); clearInterval(clock); $("again").hidden = false; };
  stream.addEventListener("queued", () => {
    $("step-metadata").children[1].textContent = "Waiting for the previous photo to finish";
  });
  stream.addEventListener("progress", (e) => showStep(JSON.parse(e.data)));
  stream.addEventListener("result", (e) => { finish(); showResult(JSON.parse(e.data)); });
  stream.addEventListener("error", (e) => {
    if (e.data) { finish(); showError(JSON.parse(e.data).message); }
    else if (!ended && stream.readyState === EventSource.CLOSED) {
      finish();
      showError("The connection to paraxial was lost. Start the server again, then retry.");
    }
  });
}

function showStep({ step, status, seconds, summary }) {
  const row = $(`step-${step}`);
  if (!row) return;
  const [, text, time] = row.children;
  clearInterval(clock);
  if (status === "started") {
    const began = Date.now();
    row.dataset.state = "working";
    text.textContent = "Working…";
    clock = setInterval(() => { time.textContent = `${Math.floor((Date.now() - began) / 1000)} s`; }, 1000);
    return;
  }
  row.dataset.state = status;
  text.textContent = summary;
  time.textContent = `${seconds.toFixed(1)} s`;
}

function describe(answer) {
  if (answer.level === "unknown") return `${PRECISION.unknown}.`;
  return `${PRECISION[answer.level]}, ${answer.strength} match. Match strength isn't calibrated yet, so don't read it as odds.`;
}

function showResult(data) {
  result = data;
  const { answer, visual_only: visual } = data;
  $("place").textContent = answer.level === "unknown" ? "Location unknown" : answer.label;
  $("precision").textContent = describe(answer);
  $("visual").textContent = visual.level === "unknown" ? "Unknown" : `${visual.label} (${PRECISION[visual.level].toLowerCase()})`;
  $("metadata").textContent = TRUST[data.metadata_trust];
  if (data.failed_steps.length) {
    const names = data.failed_steps.map((s) => PARTS[s] || (STEPS[s] || s).toLowerCase());
    $("gaps").textContent = `Some parts didn't work, so this result is weaker: ${names.join(", ")}.`;
    $("gaps").hidden = false;
  }
  $("answer").hidden = false;
  $("places").replaceChildren(...answer.ranked.map((r, i) => {
    const button = make("button", `${i + 1}. ${label(r.candidate)}`);
    button.type = "button";
    button.addEventListener("click", () => select(i));
    return button;
  }));
  $("details").hidden = !answer.ranked.length;
  drawMap(answer);
  if (answer.ranked.length) select(0, false);
}

function label({ place }) {
  return [...new Set([place.city, place.region, place.country].filter(Boolean))].join(", ") || "Unknown place";
}

function select(index, move = true) {
  const { candidate, evidence } = result.answer.ranked[index];
  [...$("places").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === index)));
  const fill = (id, items, empty) => $(id).replaceChildren(...(items.length ? items.map((e) => {
    const row = make("li", e.clue);
    row.append(make("small", e.note));
    return row;
  }) : [make("li", empty)]));
  const known = evidence.filter((e) => e.value !== null);
  const strongest = (a, b) => Math.abs(b.value) - Math.abs(a.value);
  const names = { geoclip: "GeoCLIP", qwen: "Qwen", metadata: "Photo metadata" };
  const sources = Object.keys(candidate.sources).map((s) => ({ clue: names[s] || s, note: "Suggested this place" }));
  fill("for", [...sources, ...known.filter((e) => e.value > 0.1).sort(strongest)], "Nothing found");
  fill("against", known.filter((e) => e.value < -0.1).sort(strongest), "Nothing found");
  fill("unknown", evidence.filter((e) => e.value === null), "Everything was checked");
  if (map && move) map.setView([candidate.lat, candidate.lon], 11);
}

function drawMap(answer) {
  if ($("offline").checked || !tileUrl) {
    $("map-note").textContent = answer.lat === null ? "No map in offline mode."
      : `No map in offline mode. Coordinates: ${answer.lat.toFixed(4)}, ${answer.lon.toFixed(4)}`;
    return;
  }
  if (!answer.ranked.length) { $("map-note").textContent = "No places to show."; return; }
  $("map-note").hidden = true;
  map = L.map("map");
  L.tileLayer(tileUrl, { maxZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' }).addTo(map);
  layers = L.featureGroup().addTo(map);
  answer.ranked.forEach((r, i) => {
    L.circleMarker([r.candidate.lat, r.candidate.lon], { radius: 6, color: "#111", weight: 2, fillColor: "#fff", fillOpacity: 1 })
      .bindTooltip(make("span", `${i + 1}. ${label(r.candidate)}`)).addTo(layers);
  });
  if (answer.lat === null) { map.fitBounds(layers.getBounds(), { padding: [30, 30], maxZoom: 6 }); return; }
  const at = [answer.lat, answer.lon];
  if (answer.level === "country") { map.setView(at, 4); return; }
  L.marker(at, { alt: answer.label }).addTo(map);
  const area = L.circle(at, { radius: answer.radius_km * 1000, color: "#111", weight: 1, fillOpacity: 0.08 }).addTo(map);
  map.fitBounds(area.getBounds());
}

$("file").addEventListener("change", (e) => { start(e.target.files[0]); e.target.value = ""; });
$("again").addEventListener("click", () => { reset(); $("work").hidden = true; $("drop").hidden = false; $("file").focus(); });
for (const name of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(name, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", name === "dragover");
    if (name === "drop" && !$("drop").hidden) start(e.dataTransfer.files[0]);
  });
}
checkSetup();
