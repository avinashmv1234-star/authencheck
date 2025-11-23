import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from model.infer_distilbert import AuthenCheckModel
import scraper.amazon_scraper as amazon_scraper

app = FastAPI(title="AuthenCheck API", version="1.0")

# Allow all origins for testing (change in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
model = AuthenCheckModel()


# -----------------------------
# Data Classes
# -----------------------------
class ReviewInput(BaseModel):
    text: str

class URLInput(BaseModel):
    url: str


# -----------------------------
# Predict Endpoint
# -----------------------------
@app.post("/predict")
def predict_review(input_data: ReviewInput):
    result = model.predict(input_data.text)
    return {
        "review": input_data.text,
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "trust_score": result["trust_score"]
    }


# -----------------------------
# Analyze URL Endpoint
# -----------------------------
@app.post("/analyze-url")
def analyze_url(input_data: URLInput):
    reviews = amazon_scraper.scrape_reviews(input_data.url)

    results = []
    for r in reviews:
        analysis = model.predict(r)
        results.append({
            "review": r,
            "prediction": analysis["prediction"],
            "confidence": analysis["confidence"],
            "trust_score": analysis["trust_score"]
        })

    return {
        "url": input_data.url,
        "total_reviews": len(results),
        "results": results
    }


@app.get("/")
def home():
    return {"message": "AuthenCheck API is running."}
