import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "metadata.csv")

df = pd.read_csv(file_path)

# ---- Ensure required columns exist ----
required_cols = ["gender", "age", "accent", "filename", "text"]
print("Columns:", df.columns)

# ---- Create full audio path ----
df["path"] = df["filename"].apply(lambda x: os.path.join(os.path.join(BASE_DIR, "data", "cv-valid-test"), x))

# ---- Rename text column (optional standardization)
df = df.rename(columns={"text": "sentence"})

# ---- Keep only useful columns
df = df[["path", "sentence", "gender", "age", "accent"]]

# ---- Save as TSV (consistent with pipeline)
df.to_csv(os.path.join(BASE_DIR, "data", "metadata.tsv"), sep="\t", index=False)

print("metadata.tsv created")