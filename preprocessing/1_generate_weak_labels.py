#!/usr/bin/env python3
"""
Generate weak labels from raw amazon_reviews.json (one JSON object per line).
Outputs a CSV with columns: reviewText, rating, helpful, label, cleaned_text
Label: 1 = fake (suspicious), 0 = genuine, -1 = unknown/ambiguous
"""

import json
import argparse
import os
import re
from typing import Any, Dict, List, Tuple

import pandas as pd
from tqdm import tqdm

# ----------------------
# Parameters you can tune
# ----------------------
SHORT_REVIEW_TOKENS = 30         # review shorter than this -> "short"
LONG_REVIEW_TOKENS = 60          # review longer than this -> "long"
LOW_HELPFUL_RATIO = 0.1          # helpful ratio considered "low"
HIGH_HELPFUL_RATIO = 0.5         # helpful ratio considered "high"
EXTREME_RATINGS = {1, 5}         # extreme ratings often suspicious
MODERATE_RATINGS = {2, 3, 4}     # moderate ratings often genuine

# phrase patterns (case-insensitive). Use word boundaries where sensible.
PHRASE_PATTERNS = [
    r"\bbest product ever\b",
    r"\bhighly recommend\b",
    r"\bworst experience\b",
    r"\bterrible\b",
    r"\bawful\b",
    r"\bfake\b",
    r"\bexcellent product\b",
    r"\bworks like a charm\b",
    r"\bmust buy\b",
    r"\bbuy this\b",
]

# compile once
PHRASE_REGEX = [re.compile(p, flags=re.IGNORECASE) for p in PHRASE_PATTERNS]


# ----------------------
# Utility functions
# ----------------------
def load_json_lines(path: str, limit: int = None) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except Exception:
                # skip malformed lines
                continue
    return data


def token_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def parse_helpful(helpful_field: Any) -> Tuple[int, int]:
    """
    Amazon 'helpful' sometimes appears as [numHelpfulVotes, totalVotes]
    This function returns (num, den). If not found, returns (0, 0).
    """
    if not helpful_field:
        return 0, 0
    # if it's a list/tuple like [2, 3]
    if isinstance(helpful_field, (list, tuple)) and len(helpful_field) >= 2:
        try:
            num = int(helpful_field[0])
            den = int(helpful_field[1])
            return max(0, num), max(0, den)
        except Exception:
            return 0, 0
    # if it's a string like "2, 3" or "2"
    try:
        s = str(helpful_field).strip()
        parts = re.findall(r"\d+", s)
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
        if len(parts) == 1:
            return int(parts[0]), int(parts[0])
    except Exception:
        pass
    return 0, 0


def helpful_ratio(helpful_field: Any) -> float:
    num, den = parse_helpful(helpful_field)
    if den == 0:
        return 0.0
    return float(num) / float(den)


def clean_text(text: str) -> str:
    if not text:
        return ""
    # minimal cleaning: collapse whitespace, remove weird control chars
    t = re.sub(r"\s+", " ", text).strip()
    return t


# ----------------------
# Heuristic labeling
# ----------------------
def generate_label(review: Dict[str, Any]) -> int:
    """
    Returns:
      1 => fake / suspicious
      0 => genuine
     -1 => unknown / ambiguous
    """

    text = review.get("reviewText") or review.get("review_body") or ""
    text = clean_text(text)
    rating = review.get("overall") or review.get("rating") or review.get("stars") or None
    try:
        rating = int(float(rating)) if rating is not None else None
    except Exception:
        rating = None

    num_helpful, den_helpful = parse_helpful(review.get("helpful", None))
    ratio = helpful_ratio(review.get("helpful", None))

    # signals
    short_review = token_count(text) < SHORT_REVIEW_TOKENS
    long_review = token_count(text) > LONG_REVIEW_TOKENS
    extreme_rating = rating in EXTREME_RATINGS if rating is not None else False
    moderate_rating = rating in MODERATE_RATINGS if rating is not None else False
    low_helpful = (den_helpful > 0 and ratio < LOW_HELPFUL_RATIO) or (den_helpful == 0 and short_review)
    high_helpful = den_helpful > 0 and ratio > HIGH_HELPFUL_RATIO

    # phrase matches
    pattern_matches = any(r.search(text) for r in PHRASE_REGEX)

    # Heuristic rules
    # VERY STRONG fake signal
    if short_review and extreme_rating and low_helpful:
        return 1

    # Moderate fake signals
    if pattern_matches and (short_review or extreme_rating):
        return 1

    # Genuine
    if long_review and moderate_rating and high_helpful:
        return 0

    # Fallback: unknown / ambiguous
    return -1


# ----------------------
# Main
# ----------------------
def main(input_file: str, output_file: str, limit: int = None, keep_unknown: bool = False):
    print(f"Loading JSON lines from {input_file} (limit={limit})")
    rows = load_json_lines(input_file, limit=limit)
    print(f"Loaded {len(rows)} raw reviews")

    out = []
    for r in tqdm(rows, desc="Processing"):
        label = generate_label(r)
        review_text = r.get("reviewText") or r.get("review_body") or ""
        rating = r.get("overall") or r.get("rating") or ""
        helpful = r.get("helpful") or ""
        cleaned = clean_text(review_text)
        out.append({
            "reviewText": review_text,
            "rating": rating,
            "helpful": helpful,
            "label": label,
            "cleaned_text": cleaned
        })

    df = pd.DataFrame(out)
    if not keep_unknown:
        df = df[df["label"] != -1].reset_index(drop=True)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"Saved {len(df)} labeled rows to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate weak labels from raw amazon jsonlines")
    parser.add_argument("--input", type=str, default="dataset/raw/amazon_reviews.json", help="Input JSONL file")
    parser.add_argument("--output", type=str, default="dataset/processed/weak_labels.csv", help="Output CSV file")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of lines to process (for dev)")
    parser.add_argument("--keep-unknown", action="store_true", help="Keep unknown labeled rows (-1) in output")
    args = parser.parse_args()

    main(args.input, args.output, limit=args.limit, keep_unknown=args.keep_unknown)
