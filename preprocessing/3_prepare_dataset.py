#!/usr/bin/env python3
"""
3_prepare_dataset.py

Reads cleaned CSV (with 'cleaned_text' and 'label'), splits into train/test,
and writes train.csv and test.csv.

Usage:
    python preprocessing/3_prepare_dataset.py \
      --input dataset/processed/cleaned_reviews.csv \
      --train dataset/processed/train.csv \
      --test dataset/processed/test.csv \
      --test-size 0.2 --seed 42 --no-stratify
"""

import argparse
import os
import sys
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split


def ensure_columns(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")


def safe_stratify_split(df, test_size=0.2, random_state=42):
    """
    Attempt stratified split; if it fails (e.g., only one class or too few samples),
    fall back to a regular shuffle split and warn the user.
    """
    labels = df["label"]
    counter = Counter(labels)
    # need at least 2 classes and at least 2 samples in each class to stratify
    can_stratify = len(counter) >= 2 and all(v >= 2 for v in counter.values())

    if not can_stratify:
        print("[warn] Cannot stratify (not enough classes or samples). Doing non-stratified split.")
        return train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True)

    try:
        return train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True, stratify=labels)
    except Exception as e:
        print("[warn] Stratified split failed:", str(e))
        print("[warn] Falling back to non-stratified split.")
        return train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True)


def main(args):
    print(f"[prepare_dataset] Loading: {args.input}")
    df = pd.read_csv(args.input, encoding="utf-8")

    # Validate required columns
    ensure_columns(df, ["cleaned_text", "label"])

    # Shuffle first (helps with any ordering artifacts)
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    print("[prepare_dataset] Dataset size:", len(df))
    print("[prepare_dataset] Label distribution (overall):")
    print(df["label"].value_counts().to_dict())

    # Split
    if args.no_stratify:
        train_df, test_df = train_test_split(df, test_size=args.test_size, random_state=args.seed, shuffle=True)
    else:
        train_df, test_df = safe_stratify_split(df, test_size=args.test_size, random_state=args.seed)

    print("[prepare_dataset] Train size:", len(train_df))
    print("[prepare_dataset] Test size:", len(test_df))
    print("[prepare_dataset] Train label distribution:")
    print(train_df["label"].value_counts().to_dict())
    print("[prepare_dataset] Test label distribution:")
    print(test_df["label"].value_counts().to_dict())

    # Save
    os.makedirs(os.path.dirname(args.train), exist_ok=True)
    os.makedirs(os.path.dirname(args.test), exist_ok=True)

    train_df.to_csv(args.train, index=False, encoding="utf-8")
    test_df.to_csv(args.test, index=False, encoding="utf-8")

    print(f"[prepare_dataset] Saved train -> {args.train}")
    print(f"[prepare_dataset] Saved test  -> {args.test}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare train/test CSVs from cleaned reviews")
    parser.add_argument("--input", type=str, default="dataset/processed/cleaned_reviews.csv", help="Input cleaned CSV")
    parser.add_argument("--train", type=str, default="dataset/processed/train.csv", help="Output train CSV")
    parser.add_argument("--test", type=str, default="dataset/processed/test.csv", help="Output test CSV")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction for test set (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-stratify", action="store_true", help="Disable stratified split even if possible")
    args = parser.parse_args()

    main(args)
