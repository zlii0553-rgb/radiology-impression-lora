"""
Step 1: prepare the IU X-ray (Open-i) reports for Findings -> Impression generation.

Run in a Kaggle notebook (Settings: Internet ON; GPU not needed for this step).
Either add the Kaggle dataset "chest-xrays-indiana-university" (it contains
indiana_reports.csv), or leave it out and the script falls back to the
Hugging Face copy "ykumards/open-i" (about 2 GB because it also holds images).

Output: /kaggle/working/data/{train,val,test}.jsonl and a printed summary.
Paste the printed summary back to Claude before moving to Step 2.
"""
import glob
import json
import os
import random
import re

import pandas as pd

SEED = 42
OUT_DIR = "/kaggle/working/data" if os.path.isdir("/kaggle/working") else "data"

# ---------------------------------------------------------------- 1. load
csv_hits = glob.glob("/kaggle/input/**/indiana_reports.csv", recursive=True)
if csv_hits:
    df = pd.read_csv(csv_hits[0])
    source = csv_hits[0]
else:
    from datasets import load_dataset

    ds = load_dataset("ykumards/open-i", split="train")
    keep = ["uid", "findings", "impression", "MeSH", "Problems"]
    ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    df = ds.to_pandas()
    source = "huggingface: ykumards/open-i"

print(f"Source: {source}")
print(f"Raw reports: {len(df)}")


# ---------------------------------------------------------------- 2. clean
def clean(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["findings"] = df["findings"].map(clean)
df["impression"] = df["impression"].map(clean)

has_both = (df["findings"].str.split().str.len() >= 3) & (df["impression"].str.len() > 0)
print(f"Dropped (missing findings or impression): {(~has_both).sum()}")
df = df[has_both].copy()

before = len(df)
df = df.drop_duplicates(subset=["findings", "impression"])
print(f"Dropped exact duplicate (findings, impression) pairs: {before - len(df)}")

# "XXXX" is the de-identification token left by the original anonymisation.
xxxx_share = df["findings"].str.contains("XXXX").mean()
print(f"Reports whose findings contain the de-id token XXXX: {xxxx_share:.1%}")

# ---------------------------------------------------------------- 3. normal vs abnormal (heuristic)
NORMAL_START = re.compile(
    r"^(no acute|normal chest|negative chest|no active|no evidence of acute|"
    r"no radiographic evidence of acute|no acute cardiopulmonary|unremarkable)"
)


def is_normal(impression):
    t = re.sub(r"[^a-z ]", " ", impression.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return bool(NORMAL_START.match(t)) and len(t.split()) <= 8


df["is_normal"] = df["impression"].map(is_normal)
print(f"Impressions labelled NORMAL by the heuristic: {df['is_normal'].mean():.1%}")

# ---------------------------------------------------------------- 4. leakage-free split
# Identical findings text must never appear in both train and test,
# so we split by groups of normalised findings, not by row.
df["group"] = df["findings"].str.lower().str.replace(r"[^a-z ]", "", regex=True)
groups = sorted(df["group"].unique())
random.Random(SEED).shuffle(groups)
n = len(groups)
split_of = {}
for i, g in enumerate(groups):
    split_of[g] = "train" if i < 0.8 * n else ("val" if i < 0.9 * n else "test")
df["split"] = df["group"].map(split_of)
print(f"Distinct findings texts: {n} (reports sharing a findings text: {len(df) - n})")

# ---------------------------------------------------------------- 5. summary stats
for name in ["train", "val", "test"]:
    part = df[df["split"] == name]
    print(
        f"{name:5s}: {len(part):5d} reports | normal {part['is_normal'].mean():.1%} | "
        f"findings {part['findings'].str.split().str.len().median():.0f} words (median) | "
        f"impression {part['impression'].str.split().str.len().median():.0f} words (median)"
    )

top = df[df["split"] == "train"]["impression"].value_counts().head(10)
print("\nTop 10 most frequent impressions in TRAIN:")
for text, count in top.items():
    print(f"  {count:4d}  {text}")

test = df[df["split"] == "test"]
if len(test):
    print(
        f"\nShare of TEST impressions identical to the single most common train impression: "
        f"{(test['impression'] == top.index[0]).mean():.1%}"
    )

# ---------------------------------------------------------------- 6. eyeball check of the heuristic
print("\n20 random impressions with the heuristic label (check these by eye):")
for _, r in df.sample(20, random_state=SEED).iterrows():
    print(f"  [{'NORMAL' if r['is_normal'] else 'ABNORM'}] {r['impression'][:110]}")

# ---------------------------------------------------------------- 7. save
os.makedirs(OUT_DIR, exist_ok=True)
for name in ["train", "val", "test"]:
    part = df[df["split"] == name]
    with open(os.path.join(OUT_DIR, f"{name}.jsonl"), "w") as f:
        for _, r in part.iterrows():
            f.write(json.dumps({
                "uid": int(r["uid"]),
                "findings": r["findings"],
                "impression": r["impression"],
                "is_normal": bool(r["is_normal"]),
            }) + "\n")
print(f"\nSaved to {OUT_DIR}/")
