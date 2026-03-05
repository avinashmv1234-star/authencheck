import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class AuthenCheckModel:

    def __init__(self):
        print("\n[AuthenCheckModel] Initializing model...")

        # -----------------------------
        # Resolve correct absolute model path
        # -----------------------------
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(base_dir, "saved_model")

        print(f"[AuthenCheckModel] Loading from: {model_path}")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model directory not found: {model_path}\n"
                "Ensure your saved_model/ folder exists inside model/"
            )

        # -----------------------------
        # Load tokenizer & model
        # -----------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)

        # -----------------------------
        # Select Device (GPU if available)
        # -----------------------------
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

        print(f"[AuthenCheckModel] Model loaded on {self.device}")

    # ----------------------------------------------------
    # Predict function: Supports both str and list[str]
    # ----------------------------------------------------
    def predict(self, text):
        """
        Predict authenticity for a string or list of strings.
        Returns dict (single) or list of dicts (batch).
        """

        # Normalize input to list
        is_single = False
        if isinstance(text, str):
            text = [text]
            is_single = True

        # --------------- Tokenize ---------------
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt"
        )

        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        # --------------- Inference ---------------
        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = F.softmax(outputs.logits, dim=1)

        # probs shape = (batch, 2)
        # Class 0 = genuine, Class 1 = fake
        results = []
        for i, row in enumerate(probs):
            fake_prob = row[1].item()
            genuine_prob = row[0].item()

            prediction = "fake" if fake_prob > genuine_prob else "genuine"
            confidence = max(fake_prob, genuine_prob)

            if prediction == "fake":
                trust_score = int((1 - confidence) * 100)   # Lower trust score for fake
            else:
                trust_score = int(confidence * 100)

            results.append({
                "prediction": prediction,
                "confidence": round(confidence, 4),
                "trust_score": trust_score,
                "text": text[i]
            })

        # For single input, return dict instead of list
        return results[0] if is_single else results


# ----------------------------------------------------
# Debug run
# ----------------------------------------------------
if __name__ == "__main__":
    model = AuthenCheckModel()
    print(model.predict("This is amazing and works very well!"))
