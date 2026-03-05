#!/usr/bin/env python3
"""
2_clean_text.py

Cleans review text for NLP:
- lowercases
- removes urls, html tags, control chars
- normalizes unicode (optional if unidecode is installed)
- removes excessive punctuation while preserving contractions/apostrophes
- collapses whitespace

Writes `cleaned_text` column to output CSV (keeps other columns).
"""

import re
import argparse
import pandas as pd
from tqdm import tqdm

# Optional unicode normalizer
try:
    from unidecode import unidecode
    _HAS_UNIDECODE = True
except Exception:
    _HAS_UNIDECODE = False

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_RE = re.compile(r"<.*?>")
CONTROL_RE = re.compile(r"[\r\n\t]+")
# remove characters other than letters, numbers, basic punctuation, and apostrophe
# we allow: letters, numbers, space, . , ? ! : ; ' " - () []
NON_ALLOWED_RE = re.compile(r"[^0-9A-Za-z\s\.\,\?\!\:\;\'\"\-\(\)\[\]]+")
MULTI_SPACE_RE = re.compile(r"\s{2,}")
MULTI_PUNCT_RE = re.compile(r"([!?.,:;\"'\-])\1{1,}")  # repeated punctuation

def clean_text(text: str, normalize_unicode: bool = True) -> str:
    if not isinstance(text, str):
        return ""

    # optional unicode normalization
    if normalize_unicode and _HAS_UNIDECODE:
        text = unidecode(text)

    # lowercase
    text = text.lower()

    # remove urls
    text = URL_RE.sub(" ", text)

    # remove html tags
    text = HTML_TAG_RE.sub(" ", text)

    # remove control characters (newlines/tabs)
    text = CONTROL_RE.sub(" ", text)

    # remove other non-allowed characters (emojis, rare symbols)
    text = NON_ALLOWED_RE.sub(" ", text)

    # collapse repeated punctuation to a single instance (e.g. "!!!" -> "!")
    text = MULTI_PUNCT_RE.sub(r"\1", text)

    # collapse whitespace
    text = MULTI_SPACE_RE.sub(" ", text).strip()

    return text

def main(input_file: str, output_file: str, column: str = "reviewText", normalize_unicode: bool = True):
    print(f"[clean_text] Loading: {input_file}")
    df = pd.read_csv(input_file, encoding="utf-8", dtype={column: "object"})

    if column not in df.columns:
        raise ValueError(f"Input file does not contain column '{column}'. Found columns: {list(df.columns)}")

    cleaned_col = "cleaned_text"
    # apply cleaning with progress bar
    texts = df[column].fillna("").astype(str)
    cleaned = []
    for t in tqdm(texts, desc="Cleaning texts"):
        cleaned.append(clean_text(t, normalize_unicode=normalize_unicode))

    df[cleaned_col] = cleaned

    # save to CSV (preserve other columns)
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"[clean_text] Saved cleaned dataset to: {output_file}")
    print(f"[clean_text] Added column: '{cleaned_col}' (original kept)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean review text for AuthenCheck")
    parser.add_argument("--input", type=str, default="dataset/processed/weak_labels.csv", help="Input CSV path")
    parser.add_argument("--output", type=str, default="dataset/processed/cleaned_reviews.csv", help="Output CSV path")
    parser.add_argument("--column", type=str, default="reviewText", help="Name of text column to clean")
    parser.add_argument("--no-normalize", action="store_true", help="Disable unicode normalization (unidecode)")
    args = parser.parse_args()

    main(args.input, args.output, column=args.column, normalize_unicode=not args.no_normalize)
