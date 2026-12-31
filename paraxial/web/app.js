"use strict";
// Text from models, signs and maps is only ever inserted as text, never as HTML.
const $ = (id) => document.getElementById(id);
const STEPS = {
  metadata: ["Read metadata", "Reading the photo's metadata"], text: ["Read signs", "Reading the signs"],
  scene: ["Describe the scene", "Looking at the scene"], locate: ["Find each clue", "Marking the clues on the photo"], triage: ["Sort the scene", "Working out the setting"],
  places: ["Suggest places", "Thinking of places it could be"], checks: ["Check each place", "Checking each place"],
  ranking: ["Rank places", "Choosing the best match"],
};
const PRECISION = { street: "Street level", city: "City level", region: "Region level", country: "Country level" };
const TRUST = {
  none: "The photo's metadata has no location.", consistent: "The location in the photo's metadata agrees with the image.",
  conflicts: "The location in the photo's metadata conflicts with the image.",
  cant_tell: "The image can't confirm the location in the photo's metadata.",
};
const PARTS = { map: "map lookup", geoclip: "GeoCLIP", guesses: "Qwen's place guesses", "clue ratings": "clue ratings", signs: "places named on signs" };
const SOURCES = { geoclip: "GeoCLIP", qwen: "Qwen", metadata: "Photo metadata", signs: "Signs" };

const bigGlobe = new Globe($("big-globe")), globe = new Globe($("globe"));
const MAX_TAGS = 8; // labels shown at once; the rest appear when pointed at
let map = null, tileUrl = null, stream = null, result = null, signs = [], used = [], pinned = null, mapTimer = 0, visit = 0;

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

function setState(state) {
  document.body.dataset.state = state;
  $("offline").disabled = state !== "start" || $("offline").dataset.always === "true";
  if (state === "start") bigGlobe.spin(); else bigGlobe.stop();
}

async function checkSetup() {
  try {
    const status = await (await fetch("/api/status")).json();
    tileUrl = status.tile_url;
    if (status.offline) { $("offline").checked = $("offline").disabled = true; $("offline").dataset.always = "true"; }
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
  visit++;
  stream?.close();
  map?.remove();
  globe.stop();
  clearTimeout(mapTimer);
  $("how").hidden = false;
  stream = map = result = pinned = null;
  signs = [];
  used = [];
  $("signs").replaceChildren();
  $("signs").classList.remove("busy");
  join(null);
  $("where").classList.remove("mapped");
  $("filename").textContent = "";
  $("error").hidden = $("gaps").hidden = true;
  $("status").textContent = "Adding your photo";
  $("steps").replaceChildren(...Object.entries(STEPS).map(([id, [name]]) => {
    const row = make("li");
    row.id = `step-${id}`;
    row.append(make("b", name), make("span", ""), make("time", ""));
    return row;
  }));
}

function backToStart(message) {
  reset();
  history.replaceState(null, "", location.pathname + location.search);
  setState("start");
  if (message) showError(message);
}

async function start(file) {
  if (!file || document.body.dataset.state === "working") return;
  reset();
  setState("working");
  globe.spin();
  $("filename").textContent = file.name;
  const here = visit;
  const body = new FormData();
  body.append("photo", file);
  body.append("offline", $("offline").checked);
  try {
    const reply = await fetch("/api/photos", { method: "POST", body });
    const data = await reply.json();
    if (here !== visit) return; // they went elsewhere; the result will be in the gallery
    if (!reply.ok) throw new Error(typeof data.detail === "string" ? data.detail : "This photo couldn't be added.");
    history.replaceState({ name: file.name }, "", `#${data.id}`);
    follow(data.id);
  } catch (error) {
    if (here === visit) backToStart(error instanceof TypeError ? "Paraxial's server isn't responding. Start it again, then retry." : error.message);
  }
}

const names = {}; // file names of saved results

async function showGallery() {
  reset();
  setState("gallery");
  const here = visit;
  $("saved").replaceChildren();
  $("gallery-note").textContent = "Loading";
  try {
    const reply = await fetch("/api/gallery");
    if (!reply.ok) throw new Error();
    const items = await reply.json();
    if (here !== visit) return;
    $("saved").replaceChildren(...items.map(card));
    countSaved();
    $("gallery-title").focus({ preventScroll: true });
  } catch {
    if (here === visit) $("gallery-note").textContent = "The gallery couldn't be loaded. Check that paraxial is running, then reload this page.";
  }
}

function countSaved() {
  const n = $("saved").children.length;
  $("gallery-note").textContent = n ? `${n} saved ${n === 1 ? "result" : "results"}, newest first` : "Nothing saved yet. Every finished result is kept here.";
}

function card({ id, name, saved, level, label: place, strength }) {
  const unknown = level === "unknown", title = unknown ? "Location unknown" : place;
  const row = make("li"), link = make("a"), image = make("img"), labels = make("p"), foot = make("p", undefined, "foot"), remove = make("button", "Delete");
  link.href = `#${id}`;
  names[id] = name;
  image.src = `/api/photos/${id}/image?small=true`;
  image.alt = "";
  image.loading = "lazy";
  labels.append(make("span", unknown ? "No match" : `${strength[0].toUpperCase()}${strength.slice(1)} match`, "label"));
  if (!unknown) labels.append(" ", make("span", PRECISION[level], "label"));
  link.append(image, make("b", title), labels, make("p", name, "file"));
  remove.type = "button";
  remove.setAttribute("aria-label", `Delete ${title}, ${name}`);
  remove.addEventListener("click", async () => {
    if (!confirm(`Delete this result and its saved photo?\n\n${title}\n${name}\n\nThis can't be undone.`)) return;
    try {
      const reply = await fetch(`/api/photos/${id}`, { method: "DELETE" });
      if (!reply.ok && reply.status !== 404) throw new Error(); // 404: already deleted
      row.remove();
      countSaved();
      $("gallery-title").focus({ preventScroll: true });
    } catch {
      $("gallery-note").textContent = "This result couldn't be deleted. Check that paraxial is running, then try again.";
    }
  });
  foot.append(make("span", new Date(saved).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })), remove);
  row.append(link, foot);
  return row;
}

function follow(id) {
  let ended = false;
  const photo = $("photo");
  photo.hidden = true; // until it has loaded, so there's no broken image
  photo.onload = () => {
    $("frame").style.setProperty("--ratio", photo.naturalWidth / photo.naturalHeight);
    photo.hidden = false;
  };
  photo.src = `/api/photos/${id}/image`;
  stream = new EventSource(`/api/photos/${id}/events`);
  const finish = () => { ended = true; stream.close(); };
  stream.addEventListener("queued", () => { $("status").textContent = "Waiting for the previous photo to finish"; });
  stream.addEventListener("progress", (e) => showStep(JSON.parse(e.data)));
  stream.addEventListener("result", (e) => { finish(); showResult(JSON.parse(e.data)); });
  stream.addEventListener("error", (e) => {
    if (e.data) { finish(); backToStart(JSON.parse(e.data).message); }
    else if (!ended && stream.readyState === EventSource.CLOSED) {
      backToStart("This result is no longer available. Add the photo again.");
    }
  });
}

function showStep({ step, status, seconds, summary, lines, items, notes = [] }) {
  const row = $(`step-${step}`), [, text, time] = row.children;
  if (status === "note") { for (const note of notes) addNote(row, note); return; }
  if (status === "started") { $("status").textContent = STEPS[step][1]; row.className = "running"; return; }
  text.textContent = status === "failed" ? `Didn't work, so it's carrying on without this. ${summary}` : summary;
  time.textContent = `${seconds.toFixed(1)} s`;
  row.className = status === "failed" ? "finished failed" : "finished";
  if (lines.length || items.length) showSigns(lines, items);
}

// What a model said. Older saved results have none.
function addNote(row, { who, said }) {
  if (who === "Also in the file, but not used") return; // in a few results saved on Dec 30 2026
  let talk = row.querySelector(".talk");
  if (!talk) {
    talk = make("details", undefined, "talk");
    talk.open = true;
    talk.append(make("summary", row.id === "step-metadata" ? "What was read" : "What was said"));
    row.append(talk);
  }
  const note = make("div", undefined, "note"), list = make("ul");
  list.append(...said.map((line) => make("li", line)));
  note.append(make("b", who));
  note.append(list);
  talk.append(note);
}

// The same tidying as norm() in verify.py, so evidence finds the sign it came from.
const tidy = (text) => text.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}&'-]+/gu, " ").trim();

function showSigns(lines, items) {
  const mark = (text, group, language, [x, y, w, h]) => ({ text, group, language, x, y: 1 - y - h, w, h });
  const shown = signs.length;
  if (!shown) $("signs").replaceChildren();
  signs.push(...lines.map((l) => mark(l.text, `sign:${tidy(l.text)}`, l.language, l.box)),
    ...items.filter((i) => i.box).map((i) => mark(i.name, `item:${i.name}`, null, i.box)));
  $("signs").append(...signs.slice(shown).map((s, i) => {
    const node = make("div", undefined, "sign");
    for (const [side, value] of [["left", s.x], ["top", s.y], ["width", s.w], ["height", s.h]]) node.style[side] = `${value * 100}%`;
    node.style.animationDelay = `${i * 60}ms`;
    return node;
  }));
}

// Outline some clues strongly and label them. Evidence for the chosen place keeps its labels.
function light(indexes, tagged = indexes) {
  [...$("signs").querySelectorAll(".sign")].forEach((node, i) => {
    node.classList.toggle("on", indexes.includes(i));
    node.classList.toggle("used", used.some((u) => u.index === i));
    node.classList.toggle("no", used.some((u) => u.index === i && u.against));
  });
  $("signs").classList.toggle("busy", Boolean(result) && indexes.length > 0);
  drawTags([...new Set([...used.slice(0, MAX_TAGS).map((u) => u.index), ...tagged])], indexes);
}

function drawTags(indexes, on) {
  const { clientWidth: W, clientHeight: H } = $("frame"), box = $("signs");
  for (const old of box.querySelectorAll(".tag, svg")) old.remove();
  if (!W) return;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  box.append(svg);
  const targets = indexes.map((i) => ({ x: signs[i].x * W, y: signs[i].y * H, w: signs[i].w * W, h: signs[i].h * H }));
  const placed = [];
  const overlap = (a, b, gap = 6) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) + gap)
    * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) + gap);
  indexes.forEach((index, n) => {
    const t = targets[n], against = used.some((u) => u.index === index && u.against);
    const tag = make("span", signs[index].text, `tag${against ? " no" : ""}${on.includes(index) ? " on" : ""}`);
    box.append(tag);
    const w = tag.offsetWidth, h = tag.offsetHeight, middle = [t.x + t.w / 2, t.y + t.h / 2];
    // Try spots around the clue, nearest first, and keep the one that covers least.
    let best = null;
    for (const away of [14, 32, 60]) {
      for (const [dx, dy] of [[0, -1], [1, -1], [-1, -1], [0, 1], [1, 1], [-1, 1], [1, 0], [-1, 0]]) {
        const spot = { w, h, x: middle[0] - w / 2 + dx * (t.w / 2 + w / 2 + away), y: middle[1] - h / 2 + dy * (t.h / 2 + h / 2 + away) };
        spot.x = clamp(spot.x, 4, Math.max(4, W - w - 4));
        spot.y = clamp(spot.y, 4, Math.max(4, H - h - 4));
        const cost = placed.reduce((sum, p) => sum + overlap(spot, p) * 20, 0) + targets.reduce((sum, p) => sum + Math.min(overlap(spot, p, 0), w * h) * 3, 0) + away * 4;
        if (!best || cost < best.cost) best = { ...spot, cost };
      }
    }
    placed.push(best);
    tag.style.left = `${best.x}px`;
    tag.style.top = `${best.y}px`;
    // From the label's edge to the nearest edge of the clue.
    const from = [clamp(middle[0], best.x, best.x + w), clamp(middle[1], best.y, best.y + h)];
    const to = [clamp(from[0], t.x, t.x + t.w), clamp(from[1], t.y, t.y + t.h)];
    for (const name of ["halo", "pointer"]) {
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      Object.entries({ x1: from[0], y1: from[1], x2: to[0], y2: to[1], class: `${name}${against ? " no" : ""}${on.includes(index) ? " on" : ""}` }).forEach(([k, v]) => line.setAttribute(k, v));
      svg.append(line);
    }
  });
}

// Draw a line from a clue in the panel to its place in the photo.
function join(row, index) {
  $("link").classList.remove("shown");
  if (!row) return;
  const a = row.getBoundingClientRect(), b = $("signs").querySelectorAll(".sign")[index].getBoundingClientRect();
  const panel = $("panel").getBoundingClientRect(), top = $("tabs").getBoundingClientRect().bottom, y = a.top + a.height / 2;
  if (y < top || y > panel.bottom) return;
  const ends = [[a.left, y], [b.right, b.top + b.height / 2]], [path, ...dots] = $("link").children;
  path.setAttribute("d", `M${ends.join("L")}`);
  ends.forEach(([cx, cy], i) => { dots[i].setAttribute("cx", cx); dots[i].setAttribute("cy", cy); });
  $("link").classList.toggle("no", used.some((u) => u.index === index && u.against));
  $("link").classList.add("shown");
}

function pointAt(clue) {
  if (!clue) { light([]); join(null); return; }
  // "Signs in English" can cover many signs, so outline them without labels.
  light(clue.found, clue.found.length > 2 ? [] : clue.found);
  join(clue.body, clue.found[0]);
}

function showResult(data) {
  result = data;
  const { answer, visual_only: visual } = data, unknown = answer.level === "unknown";
  signs = [];
  showSigns(data.clues.lines, data.clues.items);
  setState("done");
  $("strength").textContent = unknown ? "No match" : `${answer.strength[0].toUpperCase()}${answer.strength.slice(1)} match`;
  $("place").textContent = unknown ? "Location unknown" : answer.label;
  $("precision").textContent = unknown ? "" : PRECISION[answer.level];
  $("caution").textContent = answer.caution // results saved by older versions don't have it
    || (unknown ? "There isn't enough evidence to name a place." : "Match strength isn't calibrated yet, so don't read it as odds.");
  const alone = unknown && visual.level === "unknown" ? "" : visual.level === "unknown" ? "The image alone isn't enough to name a place."
    : visual.label === answer.label ? "" : `The image alone points to ${visual.label}.`;
  $("sources").textContent = `${alone} ${TRUST[data.metadata_trust]}`.trim();
  if (data.failed_steps.length) {
    const names = data.failed_steps.map((s) => PARTS[s] || (STEPS[s]?.[0] || s).toLowerCase());
    $("gaps").textContent = `Some parts didn't work, so this result is weaker: ${names.join(", ")}.`;
    $("gaps").hidden = false;
  }
  $("places").replaceChildren(...answer.ranked.map((r, i) => {
    const button = make("button", label(r.candidate));
    button.type = "button";
    button.addEventListener("click", () => { select(i); openTab("evidence", true); });
    return button;
  }));
  $("tab-others").hidden = answer.ranked.length < 2;
  $("tab-evidence").hidden = !answer.ranked.length;
  openTab(answer.ranked.length ? "evidence" : "how");
  if (answer.ranked.length) select(0, false);
  $("panel").scrollTop = 0;
  $("place").focus({ preventScroll: true });
  showWhere(answer);
}

function openTab(id, focus) {
  for (const tab of $("tabs").children) {
    const open = tab.id === `tab-${id}`;
    tab.setAttribute("aria-selected", String(open));
    tab.tabIndex = open ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !open;
    if (open && focus) tab.focus();
  }
  join(pinned?.body, pinned?.found[0]);
}

function label({ place }) {
  return [...new Set([place.city, place.region, place.country].filter(Boolean))].join(", ") || "Unknown place";
}

function describe({ clue }) {
  const code = /^Signs in language '(\w+)'$/.exec(clue)?.[1];
  return code ? `Signs in ${new Intl.DisplayNames(["en"], { type: "language" }).of(code)}` : clue;
}

function signsFor({ group, clue }) {
  const code = /^Signs in language '(\w+)'$/.exec(clue)?.[1];
  const where = (test) => signs.flatMap((s, i) => (test(s) ? [i] : []));
  if (code) return where((s) => s.language === code);
  const read = where((s) => s.group === group);
  return read.length ? read : where((s) => s.group === `item:${clue}`);
}

function clueRow(evidence) {
  const row = make("li"), found = signsFor(evidence), body = make(found.length ? "button" : "div");
  body.append(make("b", describe(evidence)), make("small", evidence.note));
  if (found.length) {
    const clue = { body, found };
    body.type = "button";
    body.setAttribute("aria-pressed", "false");
    for (const name of ["pointerenter", "focus"]) body.addEventListener(name, () => pointAt(clue));
    for (const name of ["pointerleave", "blur"]) body.addEventListener(name, () => pointAt(pinned));
    body.addEventListener("click", () => {
      pinned?.body.setAttribute("aria-pressed", "false");
      pinned = pinned?.body === body ? null : clue;
      body.setAttribute("aria-pressed", String(Boolean(pinned)));
      pointAt(clue);
      if (pinned && matchMedia("(max-width: 860px)").matches) $("frame").scrollIntoView({ block: "center", behavior: still.matches ? "auto" : "smooth" });
    });
  }
  row.append(body);
  return row;
}

function select(index, move = true) {
  const { candidate, evidence } = result.answer.ranked[index];
  pinned = null;
  [...$("places").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === index)));
  const fill = (id, items) => $(id).replaceChildren(...(items.length ? items.map(clueRow) : [clueRow({ clue: "Nothing found", note: "" })]));
  const known = evidence.filter((e) => e.value !== null), unknown = evidence.filter((e) => e.value === null);
  const strongest = (a, b) => Math.abs(b.value) - Math.abs(a.value);
  const sources = Object.keys(candidate.sources).map((s) => ({ clue: SOURCES[s] || s, note: "Suggested this place" }));
  fill("for", [...known.filter((e) => e.value > .1).sort(strongest), ...sources]);
  fill("against", known.filter((e) => e.value < -.1).sort(strongest));
  fill("unknown", unknown);
  $("unchecked").hidden = !unknown.length;
  used = [];
  for (const e of [...known].filter((k) => Math.abs(k.value) > .1).sort(strongest)) {
    const found = signsFor(e);
    if (e.kind === "language" || !found.length || used.some((u) => u.index === found[0])) continue;
    used.push({ index: found[0], against: e.value < 0 });
  }
  pointAt(null);
  if (!move) return;
  const at = [candidate.lat, candidate.lon];
  if (map) map.flyTo(at, 11, { duration: 1.2, animate: !still.matches }); else globe.show(globe.points, at);
}

// The globe turns to the answer, then gives way to the map. Offline, the globe stays.
function showWhere(answer) {
  const found = answer.lat !== null, first = answer.ranked[0]?.candidate;
  const points = answer.ranked.map(({ candidate: { lat, lon } }) => ({ lat, lon }));
  if (found) points.push({ lat: answer.lat, lon: answer.lon, main: true });
  globe.show(points, found ? [answer.lat, answer.lon] : first && [first.lat, first.lon]);
  if ($("offline").checked || !tileUrl || !first) return;
  try {
    drawMap(answer, found);
    mapTimer = setTimeout(() => $("where").classList.add("mapped"), still.matches ? 0 : 1500);
  } catch (error) {
    console.error("The map couldn't be drawn", error); // the globe stays in its place
    map?.remove();
    map = null;
  }
}

function drawMap(answer, found) {
  map = L.map("map");
  map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
  // Leaflet can't add or measure shapes until the map has a position, so set that first.
  if (!found) map.fitBounds(L.latLngBounds(answer.ranked.map((r) => [r.candidate.lat, r.candidate.lon])), { padding: [30, 30], maxZoom: 6 });
  else if (answer.level === "country" || !answer.radius_km) map.setView([answer.lat, answer.lon], 4);
  else map.fitBounds(L.latLng(answer.lat, answer.lon).toBounds(answer.radius_km * 2000));
  L.tileLayer(tileUrl, { maxZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' }).addTo(map);
  const blue = MARK;
  for (const { candidate } of answer.ranked) {
    L.circleMarker([candidate.lat, candidate.lon], { radius: 6, color: blue, weight: 2.5, fillColor: "#1c2127", fillOpacity: 1 })
      .bindTooltip(make("span", label(candidate))).addTo(map);
  }
  if (!found) return;
  if (answer.radius_km && answer.level !== "country") {
    L.circle([answer.lat, answer.lon], { radius: answer.radius_km * 1000, color: blue, weight: 2, fillOpacity: .08, interactive: false }).addTo(map);
  }
  L.marker([answer.lat, answer.lon], { alt: answer.label, icon: L.divIcon({ className: "pin", iconSize: [16, 16] }) }).addTo(map);
}

for (const tab of $("tabs").children) tab.addEventListener("click", () => openTab(tab.getAttribute("aria-controls")));
$("tabs").addEventListener("keydown", (e) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], tabs = [...$("tabs").children].filter((t) => !t.hidden);
  if (!step) return;
  e.preventDefault();
  openTab(tabs.at((tabs.indexOf(e.target) + step) % tabs.length).getAttribute("aria-controls"), true);
});
new ResizeObserver(() => { if (result) pointAt(pinned); }).observe($("frame"));
$("panel").addEventListener("scroll", () => join(pinned?.body, pinned?.found[0]));
$("file").addEventListener("change", (e) => { start(e.target.files[0]); e.target.value = ""; });
$("again").addEventListener("click", () => { backToStart(); $("file").focus(); });
$("offline").checked = localStorage.getItem("offline") === "true";
$("offline").addEventListener("change", (e) => localStorage.setItem("offline", e.target.checked));
for (const name of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(name, (e) => {
    e.preventDefault();
    document.body.classList.toggle("over", name === "dragover");
    if (name === "drop") start(e.dataTransfer.files[0]);
  });
}

// The address says what to show: a result, the gallery, or the start.
async function route() {
  const id = /^#([0-9a-f]{32})$/.exec(location.hash)?.[1];
  if (location.hash === "#gallery") { showGallery(); return; }
  reset();
  setState(id ? "working" : "start");
  if (!id) return;
  globe.spin();
  if (names[id]) history.replaceState({ name: names[id] }, ""); // so a reload keeps it
  $("filename").textContent = history.state?.name || "";
  $("status").textContent = "Opening the result";
  const here = visit;
  await ready;
  if (here === visit) follow(id);
}
const ready = checkSetup();
addEventListener("hashchange", route);
route();
