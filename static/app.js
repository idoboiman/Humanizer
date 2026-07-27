const sourceEl = document.getElementById("source");
const runBtn = document.getElementById("run");
const exitBtn = document.getElementById("exitBest");
const copyBtn = document.getElementById("copy");
const resultEl = document.getElementById("result");
const statusEl = document.getElementById("status");
const timerEl = document.getElementById("timer");
const breakdownEl = document.getElementById("breakdown");
const sentencesEl = document.getElementById("sentences");
const scoresEl = document.getElementById("scores");
const livePanelEl = document.getElementById("livePanel");
const liveScoresEl = document.getElementById("liveScores");
const bestScoresEl = document.getElementById("bestScores");
const liveRoundEl = document.getElementById("liveRound");
const numOptionsEl = document.getElementById("numOptions");
const targetScoreEl = document.getElementById("targetScore");
const maxRoundsEl = document.getElementById("maxRounds");
const seedEl = document.getElementById("seed");
const noEmDashesEl = document.getElementById("noEmDashes");
const deviceBadge = document.getElementById("deviceBadge");

const SAMPLE = `The city woke slowly under a gray sky. Markets opened with the smell of bread and wet stone. People walked with purpose, carrying bags and quiet conversations. By noon the rain had stopped, and light returned to the streets.`;

sourceEl.value = SAMPLE;

let timerStart = 0;
let timerHandle = null;
let activeJobId = null;
let exiting = false;

function pct(v) {
  return `${Math.round((Number(v) || 0) * 100)}%`;
}

function formatElapsed(ms) {
  const total = Math.max(0, ms);
  const mins = Math.floor(total / 60000);
  const secs = Math.floor((total % 60000) / 1000);
  const tenths = Math.floor((total % 1000) / 100);
  return `${mins}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function startStopwatch() {
  stopStopwatch();
  timerStart = performance.now();
  timerEl.hidden = false;
  timerEl.textContent = "0:00.0";
  timerHandle = setInterval(() => {
    timerEl.textContent = formatElapsed(performance.now() - timerStart);
  }, 100);
}

function stopStopwatch() {
  if (timerHandle) {
    clearInterval(timerHandle);
    timerHandle = null;
  }
  if (timerStart) {
    timerEl.textContent = formatElapsed(performance.now() - timerStart);
  }
}

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const dets = (data.detectors || []).map((d) => d.name || d.id).join(" + ");
    deviceBadge.textContent = dets
      ? `device: ${data.device} · ${dets}`
      : `device: ${data.device}`;
  } catch {
    deviceBadge.textContent = "device: offline";
  }
}

function setBusy(busy, message = "") {
  runBtn.disabled = busy;
  exitBtn.hidden = !busy;
  exitBtn.disabled = !busy || !activeJobId;
  statusEl.classList.toggle("busy", busy);
  statusEl.classList.remove("error");
  statusEl.textContent = message;
}

function detectorNames(data) {
  return Object.fromEntries((data.detectors || []).map((d) => [d.id, d.name || d.id]));
}

function renderScoreRows(container, scores, names) {
  const keys = Object.keys(scores || {});
  container.innerHTML = keys
    .map((k) => {
      const label = names[k] || k;
      return `<div class="live-score-row"><span>${label}</span><strong>${pct(scores[k])}</strong></div>`;
    })
    .join("");
}

function renderLiveProgress(data) {
  livePanelEl.hidden = false;
  const names = detectorNames(data);
  renderScoreRows(liveScoresEl, data.scores || {}, names);
  renderScoreRows(bestScoresEl, data.best_scores || data.scores || {}, names);
  const round = data.round ?? 0;
  const maxRounds = data.max_rounds ?? 0;
  liveRoundEl.textContent = `Round ${round} / ${maxRounds}`;
}

function renderScores(data) {
  const initial = data.initial_scores || {};
  const final = data.final_scores || data.best_scores || {};
  const names = detectorNames(data);
  const keys = Object.keys(final);
  scoresEl.hidden = keys.length === 0;
  scoresEl.innerHTML = keys
    .map((k) => {
      const label = names[k] || k;
      const from = initial[k] != null ? `${pct(initial[k])} → ` : "";
      return `<div class="score-row"><span>${label}</span><span>${from}<strong>${pct(final[k])}</strong></span></div>`;
    })
    .join("");
  const badge = document.createElement("div");
  const stopped = data.stopped_early;
  badge.className = "score-badge " + (data.passed ? "ok" : "warn");
  if (stopped) {
    badge.textContent = `Stopped early with best scores (target ≤ ${pct(data.target_ai_score)})`;
  } else if (data.passed) {
    badge.textContent = `Passed target ≤ ${pct(data.target_ai_score)} in ${data.rounds_run} round(s)`;
  } else {
    badge.textContent = `Best effort after ${data.rounds_run} round(s) (target ≤ ${pct(data.target_ai_score)})`;
  }
  scoresEl.appendChild(badge);

  renderScoreRows(bestScoresEl, data.best_scores || final, names);
  livePanelEl.hidden = false;
}

function renderBreakdown(sentences) {
  sentencesEl.innerHTML = "";
  (sentences || []).forEach((item, index) => {
    const card = document.createElement("article");
    card.className = "sent";

    const meta = document.createElement("div");
    meta.className = "sent-meta";
    meta.innerHTML = `<span>Sentence ${index + 1}</span><span>${item.candidates_tried || 0} candidates · updated ${item.rounds_updated || 0}×</span>`;

    const original = document.createElement("p");
    original.className = "original";
    original.textContent = item.original;

    const chosen = document.createElement("p");
    chosen.className = "opt picked";
    chosen.textContent = item.chosen;

    card.append(meta, original, chosen);

    if (item.top_options && item.top_options.length) {
      const options = document.createElement("div");
      options.className = "options";
      item.top_options.slice(0, 3).forEach((opt) => {
        const p = document.createElement("p");
        p.className = "opt";
        const risk = opt.risk != null ? ` (risk ${pct(opt.risk)})` : "";
        p.textContent = `${opt.text}${risk}`;
        options.appendChild(p);
      });
      card.appendChild(options);
    }

    sentencesEl.appendChild(card);
  });
  breakdownEl.hidden = !sentences || sentences.length === 0;
}

function setResultText(text) {
  if (!text) return;
  resultEl.textContent = text;
  resultEl.classList.remove("empty");
  copyBtn.disabled = false;
}

function buildPayload() {
  let target = Number(targetScoreEl.value);
  if (!Number.isFinite(target) || target <= 0) target = 0.15;
  // Allow 15 for "15%" as well as 0.15
  if (target > 1) target = target / 100;
  target = Math.min(Math.max(target, 0.01), 1);

  let numOptions = Number(numOptionsEl.value);
  if (!Number.isFinite(numOptions)) numOptions = 8;
  numOptions = Math.min(Math.max(Math.round(numOptions), 2), 16);

  let maxRounds = Number(maxRoundsEl.value);
  if (!Number.isFinite(maxRounds) || maxRounds < 1) maxRounds = 50;
  maxRounds = Math.min(Math.max(Math.round(maxRounds), 1), 100);

  const payload = {
    text: sourceEl.value.trim(),
    num_options: numOptions,
    no_em_dashes: noEmDashesEl.checked,
    target_ai_score: target,
    max_rounds: maxRounds,
  };
  const seedRaw = seedEl.value.trim();
  if (seedRaw !== "") {
    const seed = Number(seedRaw);
    if (Number.isFinite(seed)) payload.seed = Math.trunc(seed);
  }
  return payload;
}

function formatApiError(err) {
  if (!err || err.detail == null) return "Request failed";
  const detail = err.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === "string") return item;
        const loc = (item.loc || []).filter((p) => p !== "body").join(".");
        return loc ? `${loc}: ${item.msg}` : item.msg || JSON.stringify(item);
      })
      .join("; ");
  }
  return String(detail);
}

async function readNdjsonStream(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      onEvent(JSON.parse(trimmed));
    }
  }

  const leftover = buffer.trim();
  if (leftover) onEvent(JSON.parse(leftover));
}

async function humanize() {
  const text = sourceEl.value.trim();
  if (!text) {
    statusEl.classList.add("error");
    statusEl.textContent = "Paste some text first.";
    return;
  }

  activeJobId = null;
  exiting = false;
  startStopwatch();
  setBusy(true, "Starting…");
  copyBtn.disabled = true;
  livePanelEl.hidden = false;
  liveScoresEl.innerHTML = "";
  bestScoresEl.innerHTML = "";
  liveRoundEl.textContent = `Round 0 / ${Number(maxRoundsEl.value) || 50}`;
  scoresEl.hidden = true;
  scoresEl.innerHTML = "";

  let finalData = null;

  try {
    const res = await fetch("/api/humanize/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload()),
    });

    if (!res.ok) {
      let detail = "Request failed";
      try {
        detail = formatApiError(await res.json());
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }

    await readNdjsonStream(res, (event) => {
      if (event.type === "job") {
        activeJobId = event.job_id;
        exitBtn.disabled = false;
        setBusy(true, exiting ? "Stopping with best score…" : "Humanizing…");
        return;
      }

      if (event.type === "error") {
        throw new Error(event.detail || "Humanize failed");
      }

      if (event.type === "progress") {
        renderLiveProgress(event);
        if (event.best_result) setResultText(event.best_result);
        const roundLabel =
          event.round === 0
            ? "Scored initial text"
            : `Round ${event.round}/${event.max_rounds}`;
        setBusy(
          true,
          exiting
            ? "Stopping with best score…"
            : `${roundLabel} · live detection updating`
        );
        return;
      }

      if (event.type === "final") {
        finalData = event;
      }
    });

    if (!finalData) throw new Error("Stream ended without a result");

    setResultText(finalData.result);
    renderScores(finalData);
    renderLiveProgress({
      ...finalData,
      scores: finalData.final_scores,
      round: finalData.rounds_run,
      max_rounds: Number(maxRoundsEl.value) || 50,
    });
    renderBreakdown(finalData.sentences || []);
    deviceBadge.textContent = `device: ${finalData.device}`;

    stopStopwatch();
    activeJobId = null;
    setBusy(
      false,
      finalData.stopped_early
        ? "Stopped: using best score so far."
        : finalData.passed
          ? "Done: detector under target."
          : "Done: best effort (detector still above target)."
    );
  } catch (err) {
    stopStopwatch();
    timerEl.hidden = false;
    activeJobId = null;
    exiting = false;
    setBusy(false, "");
    statusEl.classList.add("error");
    statusEl.textContent = err.message || String(err);
  }
}

async function exitWithBest() {
  if (!activeJobId || exiting) return;
  exiting = true;
  exitBtn.disabled = true;
  statusEl.textContent = "Stopping with best score…";
  try {
    await fetch(`/api/humanize/cancel/${activeJobId}`, { method: "POST" });
  } catch {
    /* stream will still finish or error */
  }
}

copyBtn.addEventListener("click", async () => {
  const text = resultEl.textContent || "";
  if (!text || resultEl.classList.contains("empty")) return;
  await navigator.clipboard.writeText(text);
  statusEl.textContent = "Copied to clipboard.";
});

runBtn.addEventListener("click", humanize);
exitBtn.addEventListener("click", exitWithBest);
refreshHealth();
