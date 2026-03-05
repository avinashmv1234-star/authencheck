import os
import json
import gzip
import argparse


def stream_jsonl_gz(path):
    """Yield one JSON object per line from a .json.gz file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def preprocess(input_folder, out_json_path, out_csv_path, limit=None, sample=None):
    input_file = None

    # find .json.gz file
    for f in os.listdir(input_folder):
        if f.endswith(".json.gz"):
            input_file = os.path.join(input_folder, f)
            break

    if not input_file:
        raise FileNotFoundError("No .json.gz file found in input folder!")

    print(f"[+] Reading from {input_file}")

    data = []
    count = 0

    for row in stream_jsonl_gz(input_file):
        review = {
            "reviewerID": row.get("reviewerID", ""),
            "reviewText": row.get("reviewText", ""),
            "rating": row.get("overall", ""),
            "helpful": str(row.get("helpful", "")),
        }
        data.append(review)
        count += 1

        if limit and count >= limit:
            break

    print(f"[+] Collected {len(data)} reviews")

    # Write JSONL
    with gzip.open(out_json_path, "wt", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    print(f"[+] Saved JSONL to: {out_json_path}")

    # Write CSV
    import pandas as pd
    df = pd.DataFrame(data)

    if sample:
        df = df.sample(sample, random_state=42)

    df.to_csv(out_csv_path, index=False)
    print(f"[+] Saved CSV to: {out_csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--out-csv", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None)

    args = parser.parse_args()

    preprocess(args.input, args.out_json, args.out_csv, args.limit, args.sample)
