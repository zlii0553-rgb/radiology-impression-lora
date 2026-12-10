"""
Shared evaluation code, reused by Step 2 (baselines), Step 3 (LoRA) and Step 4 (analysis).

Metrics, reported overall and separately for reports whose reference impression is
normal vs abnormal:
  - ROUGE-L F1 (word overlap with the radiologist's impression)
  - BERTScore F1, rescaled (meaning overlap)
  - says_normal: share of predictions that read as a "normal" impression.
    On ref-ABNORMAL reports this is the MISS RATE: the model called a sick patient normal.
"""
import json
import os
import re

import numpy as np
import pandas as pd

NORMAL_START = re.compile(
    r"^(no acute|normal chest|negative chest|no active|no evidence of acute|"
    r"no radiographic evidence of acute|no acute cardiopulmonary|unremarkable|no significant)"
)


def is_normal(impression):
    """Same heuristic as Step 1: a short impression that only states 'nothing acute'."""
    t = re.sub(r"[^a-z ]", " ", str(impression).lower())
    t = re.sub(r"\s+", " ", t).strip()
    return bool(NORMAL_START.match(t)) and len(t.split()) <= 8


def load_split(name, data_dir="/kaggle/working/data"):
    with open(os.path.join(data_dir, f"{name}.jsonl")) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def evaluate(preds, refs_df, system, use_bertscore=True, out_dir="/kaggle/working/outputs"):
    """Score predictions against refs_df['impression']; save per-example rows; return a summary table."""
    from rouge_score import rouge_scorer

    # strip a leading "IMPRESSION:" label that prompted models like to add
    preds = [re.sub(r"^\s*impression\s*:\s*", "", str(p), flags=re.I).strip() for p in preds]
    refs = refs_df["impression"].tolist()

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = [scorer.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)]

    if use_bertscore:
        from bert_score import score as bert_score

        _, _, f1 = bert_score(preds, refs, lang="en", rescale_with_baseline=True, verbose=False)
        bs = f1.numpy()
    else:
        bs = np.full(len(preds), np.nan)

    df = refs_df.copy()
    df["is_normal"] = [is_normal(r) for r in refs]  # same rule for references and predictions
    df["pred"] = preds
    df["rougeL"] = rouge_l
    df["bertscore"] = bs
    df["pred_normal"] = [is_normal(p) for p in preds]

    rows = []
    for stratum, mask in [
        ("all", np.ones(len(df), dtype=bool)),
        ("ref normal", df["is_normal"].values),
        ("ref abnormal", ~df["is_normal"].values),
    ]:
        part = df[mask]
        rows.append({
            "system": system,
            "stratum": stratum,
            "n": len(part),
            "ROUGE-L": round(part["rougeL"].mean(), 3),
            "BERTScore": round(part["bertscore"].mean(), 3),
            "says_normal": round(part["pred_normal"].mean(), 3),
        })

    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"preds_{system}.csv"), index=False)
    return pd.DataFrame(rows)
