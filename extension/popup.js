document.getElementById("analyzeBtn").addEventListener("click", () => {
    const text = document.getElementById("reviewInput").value;

    fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("result").innerHTML = `
            <p><strong>Prediction:</strong> ${data.prediction}</p>
            <p><strong>Confidence:</strong> ${data.confidence}</p>
            <p><strong>Trust Score:</strong> ${data.trust_score}</p>
        `;
    });
});
