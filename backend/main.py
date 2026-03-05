# backend/main.py
import logging
import os
import sys
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from fastapi.middleware.cors import CORSMiddleware

# If your project root is one level above backend, this can help imports.
# Adjust / remove if you use a proper package structure / pip install -e .
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Try to import your model wrapper and scraper. If those modules raise,
# the server will still come up but inference endpoints will return 503.
try:
    from model.infer_distilbert import AuthenCheckModel
except Exception as exc:  # pragma: no cover - defensive import
    AuthenCheckModel = None
    logging.getLogger(__name__).warning("Could not import AuthenCheckModel: %s", exc)

try:
    import scraper.amazon_scraper as amazon_scraper
except Exception as exc:  # pragma: no cover - defensive import
    amazon_scraper = None
    logging.getLogger(__name__).warning("Could not import amazon_scraper: %s", exc)


# FastAPI app
app = FastAPI(title="AuthenCheck API", version="1.0.0")

# CORS: during development allow all origins; in production set specific origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # change to ["https://yourfrontend.example"] in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Initialize logger
logger = logging.getLogger("authencheck")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# --- Model: load once on startup (if available) ---
model = None
if AuthenCheckModel is not None:
    try:
        model = AuthenCheckModel()  # ensure this loads weights / pipeline inside the class
        logger.info("AuthenCheckModel loaded successfully.")
    except Exception as exc:
        logger.exception("Failed to instantiate AuthenCheckModel: %s", exc)
        model = None
else:
    logger.warning("AuthenCheckModel class not available; inference endpoints will be unavailable.")


# -------------------------
# Pydantic request models
# -------------------------
class ReviewInput(BaseModel):
    text: str
    reviewer_id: Optional[str] = None
    rating: Optional[int] = None
    metadata: Optional[dict] = None


class URLInput(BaseModel):
    url: HttpUrl


# -------------------------
# Helper to call model safely
# -------------------------
def _safe_predict_single(text: str) -> dict:
    """
    Returns a dict with keys: prediction, confidence, trust_score
    Raise HTTPException(503) if model is unavailable.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Many wrappers accept str or list[str]. Try both patterns.
        out = model.predict(text)  # prefer model.predict to accept str
    except TypeError:
        # fallback: model expects list of texts
        out = model.predict([text])[0]

    # Normalize response: ensure dict with expected keys
    if isinstance(out, dict):
        # ensure keys exist
        result = {
            "prediction": out.get("prediction"),
            "confidence": out.get("confidence", None),
            "trust_score": out.get("trust_score", None),
        }
    else:
        # attempt to coerce tuple/list like (pred, conf, trust)
        try:
            pred, conf, trust = out
            result = {"prediction": pred, "confidence": conf, "trust_score": trust}
        except Exception:
            # unknown format: return raw
            result = {"raw": out}

    return result


# -------------------------
# Endpoints
# -------------------------
@app.post("/predict")
def predict_review(input_data: ReviewInput):
    """
    Predict a single review's authenticity.
    Returns: { review: text, prediction, confidence, trust_score }
    """
    try:
        analysis = _safe_predict_single(input_data.text)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed")

    return {
        "review": input_data.text,
        "prediction": analysis.get("prediction"),
        "confidence": analysis.get("confidence"),
        "trust_score": analysis.get("trust_score"),
    }


@app.post("/analyze-url")
def analyze_url(input_data: URLInput):
    """
    Scrape reviews from a product URL and analyze them.
    Returns: { url, total_reviews, results: [ { review, prediction, confidence, trust_score } ] }
    """
    if amazon_scraper is None:
        raise HTTPException(status_code=503, detail="Scraper not available on server")

    try:
        reviews: List[str] = amazon_scraper.scrape_reviews(input_data.url)
    except Exception as exc:
        logger.exception("Scraping failed for %s: %s", input_data.url, exc)
        raise HTTPException(status_code=500, detail="Failed to scrape reviews from URL")

    if not reviews:
        return {"url": input_data.url, "total_reviews": 0, "results": []}

    results = []
    for r in reviews:
        try:
            analysis = _safe_predict_single(r)
            results.append({
                "review": r,
                "prediction": analysis.get("prediction"),
                "confidence": analysis.get("confidence"),
                "trust_score": analysis.get("trust_score"),
            })
        except HTTPException:
            # Model not loaded: short-circuit and return 503
            raise
        except Exception as exc:
            logger.exception("Failed to analyze one review: %s", exc)
            # append error info for that review instead of crashing the whole job
            results.append({"review": r, "error": "analysis_failed"})

    return {"url": input_data.url, "total_reviews": len(results), "results": results}


@app.get("/")
def home():
    return {"message": "AuthenCheck API is running. Visit /docs for API UI."}


@app.get("/health")
def health():
    return {"status": "ok"}
