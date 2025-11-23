import re
import pandas as pd

INPUT_FILE = "../dataset/processed/weak_labels.csv"
OUTPUT_FILE = "../dataset/processed/cleaned_reviews.csv"

def clean_text(text):

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove non-alphanumeric characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

def main():
    print("Loading dataset...")
    df = pd.read_csv(INPUT_FILE)

    print("Cleaning text...")
    df["cleaned_text"] = df["reviewText"].apply(clean_text)

    print("Saving cleaned dataset...")
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Cleaned data saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
