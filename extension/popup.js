// popup.js - improved UI with dark mode, spinner & mini SVG chart (no external libs)

// elements
const analyzeBtn = document.getElementById("analyzeBtn");
const sampleBtn = document.getElementById("sampleBtn");
const reviewInput = document.getElementById("reviewInput");
const resultCard = document.getElementById("resultCard");
const resultBox = document.getElementById("resultBox");
const genuineCountEl = document.getElementById("genuineCount");
const fakeCountEl = document.getElementById("fakeCount");
const miniChart = document.getElementById("miniChart");
const lastUpdated = document.getElementById("lastUpdated");
const clearBtn = document.getElementById("clearBtn");
const darkToggle = document.getElementById("darkToggle");

// session statistics
let sessionCounts = {genuine: 0, fake: 0};

// load dark preference
if (localStorage.getItem("auth_dark") === "1") {
  document.body.classList.add("dark");
  darkToggle.checked = true;
}

// sample reviews for quick testing
const SAMPLES = [
  "This jacket fits perfectly and the material feels premium. Very happy with this purchase.",
  "Stopped working after 2 days. Extremely disappointed, will return.",
  "Nice product, shipping was fast and the color is exactly as shown."
];

sampleBtn.addEventListener("click", () => {
  reviewInput.value = SAMPLES[Math.floor(Math.random() * SAMPLES.length)];
});

// toggle dark mode
darkToggle.addEventListener("change", (e) => {
  const on = e.target.checked;
  if (on) {
    document.body.classList.add("dark");
    localStorage.setItem("auth_dark", "1");
  } else {
    document.body.classList.remove("dark");
    localStorage.setItem("auth_dark", "0");
  }
});

// draw simple SVG bar chart (fake vs genuine)
function drawMiniChart(fake, genuine) {
  const total = Math.max(1, fake + genuine);
  const fw = Math.round((fake / total) * 180);
  const gw = Math.round((genuine / total) * 180);

  // clear
  miniChart.innerHTML = "";

  // background bars
  const bgRect1 = `<rect x="10" y="10" width="180" height="12" rx="6" fill="#f1f5f9" />`;
  miniChart.insertAdjacentHTML("beforeend", bgRect1);

  // genuine segment (green) on left
  const gWidth = Math.max(2, gw);
  const gRect = `<rect x="10" y="10" width="${gWidth}" height="12" rx="6" fill="#10b981" opacity="0.95" />`;
  miniChart.insertAdjacentHTML("beforeend", gRect);

  // fake segment (red) to the right (positioned after green)
  const fX = 10 + gWidth;
  const fWidth = Math.max(2, fw);
  const fRect = `<rect x="${fX}" y="10" width="${fWidth}" height="12" rx="6" fill="#ef4444" opacity="0.95" />`;
  miniChart.insertAdjacentHTML("beforeend", fRect);

  // labels
  miniChart.insertAdjacentHTML("beforeend", `<text x="10" y="44" font-size="10" fill="#6b7280">Genuine: ${genuine}</text>`);
  miniChart.insertAdjacentHTML("beforeend", `<text x="120" y="44" font-size="10" fill="#6b7280">Fake: ${fake}</text>`);
}

// utility to show spinner inside result box
function showSpinner() {
  resultBox.innerHTML = `<div style="width:100%;display:flex;align-items:center;justify-content:center;padding:18px"><div class="spinner" role="progressbar" aria-label="Analyzing"></div></div>`;
  resultCard.setAttribute("aria-hidden", "false");
}

// update counts UI
function updateCountsUI() {
  genuineCountEl.textContent = sessionCounts.genuine;
  fakeCountEl.textContent = sessionCounts.fake;
  drawMiniChart(sessionCounts.fake, sessionCounts.genuine);
}

// safe fetch wrapper
async function analyzeText(text) {
  try {
    const res = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text})
    });
    if (!res.ok) {
      const txt = await res.text();
      console.error("AuthenCheck API error:", res.status, txt);
      return {error: `API ${res.status}`};
    }
    const data = await res.json();
    console.log("AuthenCheck response:", data);
    return data;
  } catch (err) {
    console.error("Fetch error:", err);
    return {error: err.message || "Network error"};
  }
}

// main handler
analyzeBtn.addEventListener("click", async () => {
  const text = reviewInput.value.trim();
  if (!text) {
    resultBox.innerHTML = `<div class="result-label label-fake">⚠️ Please paste a review to analyze.</div>`;
    resultCard.setAttribute("aria-hidden", "false");
    return;
  }

  showSpinner();
  const start = Date.now();
  const res = await analyzeText(text);

  if (res.error) {
    resultBox.innerHTML = `<div class="result-label label-fake">❗ ${res.error}</div>`;
    lastUpdated.textContent = `Last: error`;
    return;
  }

  // Normalize prediction (support "fake"/"genuine" strings or numeric encodings)
  let pred = null;
  if (typeof res.prediction === "string") pred = res.prediction.toLowerCase();
  else if (typeof res.prediction === "number") pred = (res.prediction === 1 ? "fake" : "genuine");
  else if (res.prediction && res.prediction.label) pred = String(res.prediction.label).toLowerCase();

  // confidence/trust fallback
  const trust = (typeof res.trust_score !== "undefined") ? res.trust_score : Math.round((res.confidence || 0) * 100);

  // update UI and session counts
  if (pred === "fake") {
    resultBox.innerHTML = `<div class="result-label label-fake">❌ Fake · Trust ${trust}%<div class="small-muted">Model confidence: ${trust}%</div></div>`;
    sessionCounts.fake += 1;
  } else if (pred === "genuine") {
    resultBox.innerHTML = `<div class="result-label label-genuine">✅ Genuine · Trust ${trust}%<div class="small-muted">Model confidence: ${trust}%</div></div>`;
    sessionCounts.genuine += 1;
  } else {
    resultBox.innerHTML = `<div class="result-label">⚠️ Unknown result<div class="small-muted">Response: ${JSON.stringify(res).slice(0,120)}</div></div>`;
  }

  lastUpdated.textContent = `Last: ${new Date().toLocaleTimeString()}`;
  updateCountsUI();

  const elapsed = Date.now() - start;
  console.log("analysis took", elapsed, "ms");
});

// clear session counts
clearBtn.addEventListener("click", () => {
  sessionCounts = {genuine: 0, fake: 0};
  resultBox.innerHTML = `<div class="empty-state">No analysis yet</div>`;
  lastUpdated.textContent = `Last: —`;
  updateCountsUI();
});

// initial render
drawMiniChart(0,0);
updateCountsUI();
