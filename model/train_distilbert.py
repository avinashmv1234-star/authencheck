import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm
import os

TRAIN_FILE = "../dataset/processed/train.csv"
TEST_FILE  = "../dataset/processed/test.csv"
MODEL_DIR  = "../model/saved_model/"

BATCH_SIZE = 16
EPOCHS = 3
MAX_LEN = 256
LR = 2e-5


# -----------------------------
# Dataset Class for BERT
# -----------------------------
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts.to_list()
        self.labels = labels.to_list()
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
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].flatten(),
            "attention_mask": encoded["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# -----------------------------
# Load Data
# -----------------------------
print("Loading data...")
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

train_dataset = ReviewDataset(train_df["cleaned_text"], train_df["label"], tokenizer, MAX_LEN)
test_dataset  = ReviewDataset(test_df["cleaned_text"],  test_df["label"],  tokenizer, MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE)


# -----------------------------
# Load DistilBERT Model
# -----------------------------
print("Loading DistilBERT...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)
model.to(device)

optimizer = AdamW(model.parameters(), lr=LR)


# -----------------------------
# Training Loop
# -----------------------------
print("Starting training...")
model.train()

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    for batch in tqdm(train_loader):

        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

    print(f"Epoch {epoch+1} completed. Loss: {loss.item():.4f}")


# -----------------------------
# Evaluation
# -----------------------------
print("\nEvaluating model...")
model.eval()

true_labels = []
pred_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=mask
        )

        logits = outputs.logits
        preds = torch.argmax(logits, axis=1)

        true_labels.extend(labels.cpu().numpy())
        pred_labels.extend(preds.cpu().numpy())

acc = accuracy_score(true_labels, pred_labels)
f1 = f1_score(true_labels, pred_labels)

print("\n=== Classification Report ===")
print(classification_report(true_labels, pred_labels))

print(f"Accuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")


# -----------------------------
# Save Model + Tokenizer
# -----------------------------
print("\nSaving model...")

os.makedirs(MODEL_DIR, exist_ok=True)
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

print(f"Model saved to: {MODEL_DIR}")
