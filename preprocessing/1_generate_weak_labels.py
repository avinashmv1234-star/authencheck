import json
import pandas as pd
from tqdm import tqdm
import re
import os

INPUT_FILE = "../dataset/raw/amazon_reviews.json"
OUTPUT_FILE = "../dataset/processed/weak_labels.csv"

def load_json_lines(path, limit=None):
    data = []
    with open(path, 'r') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            data.append(json.loads(line))
    return data

def text_length(text):
    return len(text.split())

def helpful_ratio(helpful):
    num, den = helpful
    return 0 if den == 0 else num / den

def generate_label(review):
    rating = review.get("overall", 0)
    text = review.get("reviewText", "")
    helpful = review.get("helpful", [0,0])
    reviewerID = review.get("reviewerID", "")
    
    # Heuristic signals
    short_review = text_length(text) < 30
    long_review = text_length(text) > 60
    extreme_rating = rating in [1, 5]
    moderate_rating = rating in [2, 3, 4]
    low_helpful = helpful_ratio(helpful) < 0.1
    high_helpful = helpful_ratio(helpful) > 0.5
    
    # VERY STRONG Fake signals
    phrase_patterns = [
        r"best product ever",
        r"highly recommend",
        r"worst experience",
        r"terrible", r"awful",
        r"amazing product",
        r"excellent product",
    ]
    pattern_matches = any(re.search(p, text.lower()) for p in phrase_patterns)

    # Fake label rules
    if (short_review and extreme_rating and low_helpful) or pattern_matches:
        return 1  # fake

    # Genuine label rules
    if long_review and moderate_rating and high_helpful:
        return 0  # genuine

    # Default: let model learn ambiguous cases
    return -1  # unknown (optional)

def main():
    print("Loading JSON lines...")
    rows = load_json_lines(INPUT_FILE, limit=None)
    
    print("Processing reviews...")
    data = []
    
    for r in tqdm(rows):
        label = generate_label(r)
        data.append({
            "reviewText": r.get("reviewText", ""),
            "rating": r.get("overall", ""),
            "helpful": str(r.get("helpful", "")),
            "label": label
        })

    df = pd.DataFrame(data)

    # KEEP only fake(1) and genuine(0), drop unknown
    df = df[df["label"] != -1]

    print("Saving labeled dataset...")
    os.makedirs("../dataset/processed", exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Weak labels saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
