// Extract all reviews from the Amazon page
console.log("AuthenCheck: content script loaded!");

function extractReviews() {
    let reviewElements = [];

    // 1️⃣ Old format (still exists sometimes)
    reviewElements = [...document.querySelectorAll("span[data-hook='review-body']")];
    if (reviewElements.length > 0) {
        return reviewElements.map(el => el.innerText.trim());
    }

    // 2️⃣ New Amazon format
    reviewElements = [...document.querySelectorAll("span.review-text-content span")];
    if (reviewElements.length > 0) {
        return reviewElements.map(el => el.innerText.trim());
    }

    // 3️⃣ Backup selector — catches most cases
    reviewElements = [...document.querySelectorAll("[data-hook='review'] span")];
    if (reviewElements.length > 0) {
        return reviewElements.map(el => el.innerText.trim());
    }

    console.log("⚠ No reviews found on page.");
    return [];
}

// Add colored badges below each review
async function annotateReviews() {
    createWidget();   // SHOW WIDGET AUTOMATICALLY

    const reviewElements = document.querySelectorAll("span[data-hook='review-body']");
    const reviews = extractReviews();

    let fakeCount = 0;
    let genuineCount = 0;

    for (let i = 0; i < reviews.length; i++) {
        const result = await analyzeReview(reviews[i]);
        if (!result) continue;

        if (result.prediction === "fake") fakeCount++;
        else genuineCount++;

        let badge = document.createElement("div");
        badge.style.padding = "5px 8px";
        badge.style.marginTop = "8px";
        badge.style.borderRadius = "6px";
        badge.style.fontSize = "13px";
        badge.style.fontWeight = "bold";
        badge.style.display = "inline-block";

        if (result.prediction === "fake") {
            badge.style.backgroundColor = "#ffcccc";
            badge.style.color = "#990000";
            badge.innerText = `❌ Fake Review • Trust: ${result.trust_score}`;
        } else {
            badge.style.backgroundColor = "#ccffcc";
            badge.style.color = "#006600";
            badge.innerText = `✅ Genuine • Trust: ${result.trust_score}`;
        }

        reviewElements[i].appendChild(badge);

        // UPDATE WIDGET
        updateWidget(fakeCount, genuineCount);
    }
}

// ---- Floating Widget ---- //
function createWidget() {
    let box = document.createElement("div");
    box.id = "authencheck-widget";

    box.style.position = "fixed";
    box.style.top = "100px";
    box.style.right = "20px";
    box.style.width = "260px";
    box.style.background = "white";
    box.style.border = "2px solid #4CAF50";
    box.style.borderRadius = "10px";
    box.style.padding = "15px";
    box.style.zIndex = "999999";
    box.style.boxShadow = "0px 4px 12px rgba(0,0,0,0.2)";
    box.style.fontFamily = "Arial, sans-serif";

    box.innerHTML = `
        <h3 style="margin-top:0; color:#4CAF50;">AuthenCheck</h3>
        <div id="auth-summary">Analyzing reviews...</div>
    `;

    document.body.appendChild(box);
}

function updateWidget(fake, genuine) {
    const summary = document.getElementById("auth-summary");

    if (!summary) return;

    summary.innerHTML = `
        <p><b>Fake Reviews:</b> ${fake}</p>
        <p><b>Genuine Reviews:</b> ${genuine}</p>
        <p><b>Total:</b> ${fake + genuine}</p>
    `;
}

window.addEventListener("load", () => {
    setTimeout(() => {
        const extracted = extractReviews();
        console.log("Extracted reviews:", extracted);

        annotateReviews();
    }, 2500);
});

