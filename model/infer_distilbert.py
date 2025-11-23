import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class AuthenCheckModel:

    def __init__(self):
        print("Loading tokenizer and model...")

        # Correct absolute path
        model_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "saved_model")
        )
        print("Resolved model path:", model_path)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

        # Auto-detects safetensors (no keyword needed)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)

        # Device setup
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded on: {self.device}")

    def predict(self, text):

        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = F.softmax(outputs.logits, dim=1)

        fake_prob = probs[0][1].item()
        genuine_prob = probs[0][0].item()

        prediction = "fake" if fake_prob > genuine_prob else "genuine"
        confidence = max(fake_prob, genuine_prob)

        if prediction == "genuine":
            trust_score = int(confidence * 100)
        else:
            trust_score = int((1 - confidence) * 100)

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "trust_score": trust_score
        }


if __name__ == "__main__":
    model = AuthenCheckModel()
    print(model.predict("This is a test"))
