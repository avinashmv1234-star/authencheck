import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_FILE = "../dataset/processed/cleaned_reviews.csv"
TRAIN_FILE = "../dataset/processed/train.csv"
TEST_FILE = "../dataset/processed/test.csv"

def main():

    print("Loading cleaned dataset...")
    df = pd.read_csv(INPUT_FILE)

    print("Splitting into train/test...")
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    print(f"Train size: {len(train_df)}")
    print(f"Test size:  {len(test_df)}")

    print("Saving...")
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print("Dataset split complete.")

if __name__ == "__main__":
    main()
