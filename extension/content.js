// extension/content.js
// AuthenCheck content script - improved & resilient version
// - Extracts reviews from page (JSON-LD preferred, else DOM selectors)
// - Sends reviews to backend /predict endpoint (batched, limited concurrency)
// - Adds a small widget & per-review badge
// DEV: adjust BACKEND_URL for your environment.

console.log("AuthenCheck content script loaded");

const BACKEND_URL = "http://localhost:8000/predict"; // <-- change if needed
const MAX_CONCURRENT_REQUESTS = 4; // avoid flooding backend
const REQUEST_TIMEOUT_MS = 10000;   // per-request timeout

/* ---------------------------
   Utility helpers
   --------------------------- */
function sleep(ms) {
  return new Promise(res => setTimeout(res, ms));
}

// Promise-based fetch with timeout
async function fetchWithTimeout(url, opts = {}, timeout = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeout);
  opts.signal = controller.signal;
  try {
    const res = await fetch(url, opts);
    clearTimeout(id);
    return res;
  } catch (err) {
    clearTimeout(id);
    throw err;
  }
}

// Simple concurrency-limited runner for an array of async tasks (pool)
async function runWithPool(items, handler, poolSize = MAX_CONCURRENT_REQUESTS) {
  const results = new Array(items.length);
  let idx = 0;

  async function worker() {
    while (true) {
      let i;
      // get next index
      if (idx < items.length) {
        i = idx++;
      } else {
        break;
      }
      try {
        results[i] = await handler(items[i], i);
      } catch (err) {
        results[i] = null;
      }
    }
  }

  const workers = Array.from({ length: Math.min(poolSize, items.length) }, () => worker());
  await Promise.all(workers);
  return results;
}

/* ---------------------------
   Extraction: JSON-LD (preferred) and DOM fallbacks
   --------------------------- */
function extractFromJSONLD() {
  const scripts = Array.from(document.querySelectorAll('script[type="application/ld+json"]'));
  const reviews = [];
  for (const s of scripts) {
    try {
      const data = JSON.parse(s.innerText);
      const arr = Array.isArray(data) ? data : [data];
      for (const obj of arr) {
        const reviewNodes = obj.review || obj.reviews;
        if (!reviewNodes) continue;
        const list = Array.isArray(reviewNodes) ? reviewNodes : [reviewNodes];
        for (const r of list) {
          const text = r.reviewBody || r.description || r.review || r.comment;
          if (text && text.trim().length > 5) {
            reviews.push({ text: text.trim(), source: "json-ld" });
          }
        }
      }
    } catch (e) {
      // ignore bad JSON
    }
  }
  return reviews;
}

function getReviewBlocks() {
  const selectors = [
    "div[data-hook='review']",       // common Amazon
    "div.review",                    // fallback
    "div.a-section.review",          // another common
    ".review-text",                  // generic
    "div[data-test-target='reviews']"
  ];
  for (const sel of selectors) {
    const nodes = Array.from(document.querySelectorAll(sel));
    if (nodes.length > 0) return nodes;
  }
  return [];
}

function extractFromDOM() {
  const blocks = getReviewBlocks();
  const results = [];
  for (const block of blocks) {
    // try several selectors inside the block
    const el =
      block.querySelector("span[data-hook='review-body']") ||
      block.querySelector("span.review-text-content") ||
      block.querySelector("div[data-hook='review-collapsed'] span") ||
      block.querySelector("div.reviewText") ||
      block.querySelector("p") ||
      block;
    const t = el ? el.innerText.trim() : "";
    if (t && t.length > 10) {
      results.push({ text: t, blockElement: block, source: "dom" });
    }
  }
  return results;
}

/* ---------------------------
   UI: widget and badges
   --------------------------- */
function createWidget() {
  if (document.getElementById("authencheck-widget")) return;

  const widget = document.createElement("div");
  widget.id = "authencheck-widget";
  Object.assign(widget.style, {
    position: "fixed",
    right: "20px",
    top: "120px",
    zIndex: 999999,
    padding: "12px 14px",
    background: "#ffffff",
    border: "1px solid #ddd",
    borderRadius: "10px",
    boxShadow: "0 6px 18px rgba(0,0,0,0.08)",
    fontFamily: "Arial, sans-serif",
    fontSize: "13px",
    color: "#222"
  });
  widget.innerHTML = `
    <div style="font-weight:700;margin-bottom:6px">AuthenCheck</div>
    <div id="authen-status" style="color:#666;font-size:12px">Waiting to analyze...</div>
    <div id="authen-summary" style="margin-top:8px;color:#444;font-size:13px"></div>
  `;
  document.body.appendChild(widget);
}

function updateWidget(status, summary) {
  const s = document.getElementById("authen-status");
  const sm = document.getElementById("authen-summary");
  if (s) s.innerText = status;
  if (sm) sm.innerText = summary || "";
}

function attachBadgeToBlock(block, prediction, trust_score) {
  try {
    const badge = document.createElement("div");
    badge.className = "authen-badge";
    badge.style.padding = "6px 8px";
    badge.style.marginTop = "6px";
    badge.style.display = "inline-block";
    badge.style.borderRadius = "6px";
    badge.style.fontSize = "12px";
    badge.style.fontWeight = "600";
    badge.style.boxShadow = "0 2px 6px rgba(0,0,0,0.08)";
    if (prediction === "fake") {
      badge.style.background = "#fff0f0";
      badge.style.color = "#a00000";
      badge.innerText = `✖ Fake · Trust ${trust_score}%`;
    } else {
      badge.style.background = "#f0fff4";
      badge.style.color = "#0a7a00";
      badge.innerText = `✔ Genuine · Trust ${trust_score}%`;
    }

    // attempt to append near the review meta; fallback to append at end of block
    const meta = block.querySelector(".a-profile, .reviewer, .review-date, .review-meta") || block;
    meta.appendChild(badge);
  } catch (err) {
    console.error("AuthenCheck: failed to attach badge", err);
  }
}

/* ---------------------------
   Core: analyze flow
   --------------------------- */
async function analyzeReviewText(text) {
  if (!navigator.onLine) return null;
  try {
    const res = await fetchWithTimeout(BACKEND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    if (!res.ok) {
      console.warn("AuthenCheck: backend returned", res.status);
      return null;
    }
    const data = await res.json();
    // expect { prediction, confidence, trust_score, ... }
    return data;
  } catch (err) {
    console.error("AuthenCheck fetch error:", err);
    return null;
  }
}

async function annotateReviews() {
  createWidget();
  updateWidget("Analyzing reviews...", "");

  // prefer JSON-LD extraction (structured). If none, use DOM blocks.
  let items = extractFromJSONLD();
  let domExtras = [];
  if (items.length === 0) {
    domExtras = extractFromDOM();
    // domExtras: {text, blockElement, source}
    items = domExtras.map(x => ({ text: x.text }));
  }

  if (items.length === 0) {
    updateWidget("No reviews found on this page.", "");
    return;
  }

  // Map texts and save block references for DOM
  const texts = items.map(i => i.text);
  const blockRefs = domExtras.length ? domExtras.map(x => x.blockElement) : [];

  // Run predictions with concurrency limit
  const results = await runWithPool(texts, async (t, i) => {
    // small random delay to avoid bursts
    await sleep(Math.random() * 300);
    const r = await analyzeReviewText(t);
    return r; // may be null
  }, MAX_CONCURRENT_REQUESTS);

  // count and annotate
  let fake = 0, genuine = 0;
  for (let i = 0; i < results.length; ++i) {
    const r = results[i];
    if (!r) continue;
    const pred = r.prediction;
    const score = r.trust_score ?? Math.round((r.confidence ?? 0) * 100);
    if (pred === "fake") fake++; else genuine++;
    // attach badge only if we have a DOM block for this index
    if (blockRefs[i]) attachBadgeToBlock(blockRefs[i], pred, score);
  }

  updateWidget("Analysis complete", `Fake: ${fake} • Genuine: ${genuine}`);
}

/* ---------------------------
   Kick off after load & on SPA navigation
   --------------------------- */
function scheduleAnnotate(delay = 1200) {
  // debounce: run once after delay
  setTimeout(() => {
    annotateReviews().catch(err => console.error("AuthenCheck annotate error:", err));
  }, delay);
}

window.addEventListener("load", () => scheduleAnnotate(1500));

// also listen to pushState/popState for SPA navigation on many e-commerce sites
(function() {
  const pushState = history.pushState;
  history.pushState = function() {
    pushState.apply(this, arguments);
    scheduleAnnotate(900);
  };
  window.addEventListener("popstate", () => scheduleAnnotate(900));
})();
