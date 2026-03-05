import gzip, shutil, os
inp = r"dataset/raw/combined_clothing.jsonl.gz"
out = r"dataset/raw/combined_clothing.json"

if not os.path.exists(inp):
    print("ERROR: input file not found:", inp)
else:
    print("Decompressing", inp, "->", out)
    with gzip.open(inp,'rb') as f_in, open(out,'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)
    print("Done")
