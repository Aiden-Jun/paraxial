const STEPS = [
    { id: "exif",         label: "EXIF Extraction" },
    { id: "landmark",     label: "Landmark Recognition" },
    { id: "store",        label: "Store Recognition" },
    { id: "architecture", label: "Architecture Recognition" },
    { id: "text",         label: "Text Detection" },
    { id: "weather",      label: "Weather and Time" },
    { id: "candidates",   label: "Candidate Generation" },
];

const cards = document.getElementById("cards");
const resultsContainer = document.getElementById("results-container");
const fileInput = document.getElementById("file-input");
const uploadContainer = document.getElementById("upload-container");
const uploadBox = document.getElementById("upload-box");
const preview = document.getElementById("preview");
const previewWrapper = document.getElementById("preview-wrapper");
const timers = {};
const intervals = {};
const finalElapsed = {};

function fmtTime(ms) {
    const s = Math.floor(ms / 1000);
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return m > 0 ? `${m}m ${sec}s` : `${sec}s`;
}

function createCards() {
    resultsContainer.style.display = "flex";
    cards.innerHTML = "";
    for (const step of STEPS) {
        const card = document.createElement("div");
        card.className = "step-card";
        card.id = "card-" + step.id;
        card.innerHTML = `
            <div class="step-icon" id="icon-${step.id}">
                <div class="spinner" style="display:none"></div>
            </div>
            <div class="step-body">
                <div class="step-label">${step.label} <span class="timer" id="timer-${step.id}"></span></div>
                <div class="step-msg" id="msg-${step.id}">Waiting…</div>
                <div class="step-detail" id="detail-${step.id}"></div>
            </div>
        `;
        cards.appendChild(card);
    }
}

function setStatus(stepId, status, message, data) {
    const icon = document.getElementById("icon-" + stepId);
    const msg = document.getElementById("msg-" + stepId);
    const detail = document.getElementById("detail-" + stepId);
    const timerEl = document.getElementById("timer-" + stepId);
    const isProcessing = status === "processing";
    const isDone = status === "done";

    msg.textContent = message;

    if (isProcessing) {
        let spinner = icon.querySelector(".spinner");
        if (!spinner) {
            icon.innerHTML = `<div class="spinner"></div>`;
            spinner = icon.querySelector(".spinner");
        }
        spinner.style.display = "block";
        if (!timers[stepId]) {
            timers[stepId] = Date.now();
            intervals[stepId] = setInterval(() => {
                const elapsed = Date.now() - timers[stepId];
                timerEl.textContent = fmtTime(elapsed);
            }, 100);
        }
    } else if (isDone) {
        clearInterval(intervals[stepId]);
        const elapsed = finalElapsed[stepId] ?? (Date.now() - (timers[stepId] || Date.now()));
        finalElapsed[stepId] = elapsed;
        timerEl.textContent = fmtTime(elapsed);
        icon.innerHTML = `<span class="check">&#10003;</span>`;
        if (data) {
            let text = "";
            for (const [key, val] of Object.entries(data)) {
                if (key === "Candidates" && Array.isArray(val)) {
                    text += val.map((c, i) => `
                        <div class="candidate-card">
                            <div class="candidate-num">#${i + 1}</div>
                            <div><strong>Location:</strong> ${c.location}</div>
                            <div><strong>Type:</strong> ${c.type}</div>
                            <div><strong>Reasoning:</strong> ${c.reasoning}</div>
                        </div>
                    `).join("");
                } else if (Array.isArray(val) && val.length > 0) {
                    const tags = val.map(v => `<span class="tag">${v}</span>`).join(" ");
                    text += `<div class="mb-1">${tags}</div>`;
                } else if (key === "Confidence" && val != null) {
                    const pct = Math.round(Number(val) * 100);
                    text += `<div class="mb-1 d-flex align-items-center gap-2">
                        <svg width="36" height="36" viewBox="0 0 36 36">
                            <circle cx="18" cy="18" r="15.9" fill="none" stroke="#e0e0e0" stroke-width="2.5"/>
                            <circle cx="18" cy="18" r="15.9" fill="none" stroke="#000" stroke-width="2.5"
                                    stroke-dasharray="100" stroke-dashoffset="${100 - pct}"
                                    transform="rotate(-90 18 18)"/>
                            <text x="18" y="20" text-anchor="middle" font-size="6" fill="#000" font-weight="bold">${pct}%</text>
                        </svg>
                        <strong>Confidence:</strong> ${pct}%
                    </div>`;
                } else if (!Array.isArray(val)) {
                    text += `<strong>${key}:</strong> ${val}<br>`;
                }
            }
            if (text) detail.innerHTML = text;
        }
    }
}

fileInput.addEventListener("change", async () => {
    const file = fileInput.files[0];
    if (!file) return;

    preview.src = URL.createObjectURL(file);
    uploadContainer.classList.add("has-preview");
    uploadBox.hidden = true;
    previewWrapper.hidden = false;

    createCards();

    const form = new FormData();
    form.append("image", file);

    try {
        const res = await fetch("/analyze", { method: "POST", body: form });
        if (!res.ok) return;
        const { session_id } = await res.json();
        const poll = setInterval(async () => {
            try {
                const r = await fetch("/status/" + session_id);
                if (!r.ok) return;
                const state = await r.json();
                for (const done of state.completed) {
                    setStatus(done.step, "done", done.message, done.data || null);
                }
                if (state.current) {
                    setStatus(state.current.step, "processing", state.current.message, null);
                }
                if (state.status === "done" || state.status === "error") {
                    clearInterval(poll);
                }
            } catch (_) {}
        }, 400);
    } catch (err) {
        console.error(err);
    }
});
