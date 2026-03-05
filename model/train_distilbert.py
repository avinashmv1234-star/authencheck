#!/usr/bin/env python3
"""
Train DistilBERT for binary classification (fake vs genuine).
Saves model/tokenizer to MODEL_DIR in HuggingFace format (so infer_distilbert.py can load it).
"""

import os
import random
import argparse
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)
from torch.optim import AdamW


from sklearn.metrics import accuracy_score, f1_score, classification_report


# --------------------------
# Reproducibility
# --------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------
# Dataset
# --------------------------
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer: DistilBertTokenizerFast, max_len: int = 256):
        self.texts = texts.to_list() if isinstance(texts, pd.Series) else list(texts)
        self.labels = labels.to_list() if isinstance(labels, pd.Series) else list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        # encoded['input_ids'] has shape (1, max_len). Squeeze to (max_len,)
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.long),
        }


# --------------------------
# Collate (default works since tensors are same shape)
# --------------------------
def collate_fn(batch):
    # default stacking is fine because each sample has same length
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# --------------------------
# Train / Eval functions
# --------------------------
def train_epoch(model, dataloader, optimizer, device, clip_grad_norm: Optional[float] = None):
    model.train()
    losses = []
    for batch in tqdm(dataloader, desc="Train batches", leave=False):
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        losses.append(loss.item())

        loss.backward()

        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

        optimizer.step()

    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    true_labels = []
    pred_labels = []
    probs_collect = []

    for batch in tqdm(dataloader, desc="Eval batches", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # shape (batch, num_labels)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        true_labels.extend(labels.cpu().numpy().tolist())
        pred_labels.extend(preds.cpu().numpy().tolist())
        probs_collect.extend(probs.cpu().numpy().tolist())

    acc = accuracy_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels, average="binary", pos_label=1)  # pos_label depends on encoding
    report = classification_report(true_labels, pred_labels)
    return {"accuracy": acc, "f1": f1, "report": report, "preds": pred_labels, "trues": true_labels, "probs": probs_collect}


# --------------------------
# Main training script
# --------------------------
def main(args):
    set_seed(args.seed)

    # load data
    print("[*] Loading data...")
    train_df = pd.read_csv(args.train_file)
    test_df = pd.read_csv(args.test_file)

    # Expect columns: cleaned_text, label
    if "cleaned_text" not in train_df.columns:
        raise ValueError("train CSV must contain 'cleaned_text' column")
    if "label" not in train_df.columns:
        raise ValueError("train CSV must contain 'label' column")

    tokenizer = DistilBertTokenizerFast.from_pretrained(args.pretrained_model)

    train_dataset = ReviewDataset(train_df["cleaned_text"], train_df["label"], tokenizer, max_len=args.max_len)
    test_dataset = ReviewDataset(test_df["cleaned_text"], test_df["label"], tokenizer, max_len=args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"
    print(f"[*] Using device: {device}")

    model = DistilBertForSequenceClassification.from_pretrained(args.pretrained_model, num_labels=2)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr)

    best_f1 = -1.0
    os.makedirs(args.model_dir, exist_ok=True)

    for epoch in range(args.epochs):
        print(f"\n=== Epoch {epoch+1}/{args.epochs} ===")
        train_loss = train_epoch(model, train_loader, optimizer, device, clip_grad_norm=args.clip_grad_norm)
        print(f"[Epoch {epoch+1}] train_loss = {train_loss:.4f}")

        metrics = evaluate(model, test_loader, device)
        print(f"[Epoch {epoch+1}] val_acc = {metrics['accuracy']:.4f}  val_f1 = {metrics['f1']:.4f}")
        print("Classification report:\n", metrics["report"])

        # save best
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            print(f"[+] New best F1: {best_f1:.4f} — saving model to {args.model_dir}")
            model.save_pretrained(args.model_dir)
            tokenizer.save_pretrained(args.model_dir)

    print("\n[*] Training finished.")
    print(f"Best F1: {best_f1:.4f}")
    print(f"Model saved to: {args.model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DistilBERT classifier for AuthenCheck")
    parser.add_argument("--train-file", type=str, default="dataset/processed/train.csv", help="Path to train CSV")
    parser.add_argument("--test-file", type=str, default="dataset/processed/test.csv", help="Path to test CSV")
    parser.add_argument("--pretrained-model", type=str, default="distilbert-base-uncased", help="HF model id or local folder")
    parser.add_argument("--model-dir", type=str, default="model/saved_model", help="Where to save the trained model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU even if CUDA is available")
    parser.add_argument("--clip-grad-norm", type=float, default=1.0, help="Gradient clipping norm (0 to disable)")
    args = parser.parse_args()

    # Normalize clip grad (disable if <= 0)
    if args.clip_grad_norm <= 0:
        args.clip_grad_norm = None

    main(args)
