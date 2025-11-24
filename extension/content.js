console.log("AuthenCheck content script loaded 🔍");

/* ---------------------------------------------------
   1️⃣ Extract review TEXT + corresponding DOM element
---------------------------------------------------- */
function getReviewBlocks() {
    const selectors = [
        "div[data-hook='review']",
        "div.review",
        "div.a-section.review"
    ];

    for (let selector of selectors) {
        const blocks = [...document.querySelectorAll(selector)];
        if (blocks.length > 0) return blocks;
    }

    console.warn("❌ No review blocks found");
    return [];
}

function extractReviewsWithElements() {
    const blocks = getReviewBlocks();
    const results = [];

    blocks.forEach(block => {
        const textEl =
            block.querySelector("span[data-hook='review-body']") ||
            block.querySelector("span.review-text-content span") ||
            block.querySelector("div[data-hook='review-collapsed'] span");

        if (textEl) {
            const text = textEl.innerText.trim();
            if (text.length > 2) {
                results.push({ text, block });
            }
        }
    });

    return results;
}

/* ---------------------------------------------------
   2️⃣ SEND to backend
---------------------------------------------------- */
async function analyzeReview(text) {
    try {
        const res = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });

        if (!res.ok) return null;
        return await res.json();

    } catch (err) {
        console.error("Fetch error:", err);
        return null;
    }
}

/* ---------------------------------------------------
   3️⃣ WIDGET
---------------------------------------------------- */
function createWidget() {
    if (document.getElementById("authencheck-widget")) return;

    const widget = document.createElement("div");
    widget.id = "authencheck-widget";
    widget.style = `
        position: fixed;
        top: 120px;
        right: 20px;
        z-index: 99999;
        padding: 15px 20px;
        background: #fff;
        border: 2px solid #4CAF50;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        font-size: 15px;
        font-weight: bold;
        color: #333;
    `;

    widget.innerHTML = `
        <div style="font-size:18px; margin-bottom:8px;">💬 AuthenCheck</div>
        <span id="authen-status">Analyzing reviews...</span><br>
        <span id="authen-summary" style="color:#777; font-size:13px;"></span>
    `;

    document.body.appendChild(widget);
}

function updateWidget(fake, genuine) {
    document.getElementById("authen-status").innerText =
        "Analysis complete ✔";
    document.getElementById("authen-summary").innerText =
        `Fake: ${fake} | Genuine: ${genuine}`;
}

/* ---------------------------------------------------
   4️⃣ MAIN LOGIC
---------------------------------------------------- */
async function annotateReviews() {
    createWidget();

    const pairs = extractReviewsWithElements();
    if (pairs.length === 0) return;

    let fakeCount = 0;
    let genuineCount = 0;

    // Send in parallel
    const results = await Promise.all(
        pairs.map(p => analyzeReview(p.text))
    );

    results.forEach((result, i) => {
        if (!result) return;

        const block = pairs[i].block;

        const badge = document.createElement("div");
        badge.style = `
            padding: 6px 8px;
            margin-top: 8px;
            border-radius: 6px;
            font-size: 13px;
            font-weight: bold;
            display: inline-block;
        `;

        if (result.prediction === "fake") {
            fakeCount++;
            badge.style.background = "#ffcccc";
            badge.style.color = "#990000";
            badge.innerText = `❌ Fake • Trust: ${result.trust_score}`;
        } else {
            genuineCount++;
            badge.style.background = "#ccffcc";
            badge.style.color = "#006600";
            badge.innerText = `✅ Genuine • Trust: ${result.trust_score}`;
        }

        block.appendChild(badge);
    });

    updateWidget(fakeCount, genuineCount);
}

/* ---------------------------------------------------
   5️⃣ Start after load
---------------------------------------------------- */
window.addEventListener("load", () => {
    setTimeout(annotateReviews, 2500);
});
