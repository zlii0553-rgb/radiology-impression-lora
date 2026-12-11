"""
Step 5: re-score every system with the sentence-level normal rule (v2) and run the significance tests.

Reads the per-example prediction files written by Steps 2-3 (preds_*.csv). ROUGE-L and BERTScore
are already stored per example, so no GPU, model or BERTScore download is needed.

Usage:  python 05_rescore.py <folder with preds_*.csv> [<output folder>]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normal_rule import is_normal, is_normal_v1  # noqa: E402

PRED_DIR = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/outputs"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else PRED_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# Reports whose impression cannot be inferred from the findings text (found during manual review);
# excluded for every system:
#   202  findings are only "AP and lateral view of the chest." (no observations)
#   2168 impression reports dextroscoliosis, which the findings never mention
EXCLUDE = {202, 2168}
SEED, N_BOOT = 42, 10_000

preds = {}
for path in sorted(glob.glob(os.path.join(PRED_DIR, "preds_*.csv"))):
    name = os.path.basename(path)[len("preds_"):-len(".csv")]
    df = pd.read_csv(path)
    df["pred"] = df["pred"].fillna("").astype(str)
    df = df[~df["uid"].isin(EXCLUDE)].sort_values("uid").reset_index(drop=True)
    preds[name] = df
names = sorted(preds)
ref = preds[names[0]][["uid", "impression"]]
for n in names:
    assert (preds[n]["uid"].values == ref["uid"].values).all(), f"{n}: different test reports"

ref_normal = {"v1": ref["impression"].map(is_normal_v1).values, "v2": ref["impression"].map(is_normal).values}
print(f"Systems: {names}")
print(f"Test reports: {len(ref)} (excluded uid {sorted(EXCLUDE)})")
print(f"Reference impressions labelled normal: v1 {ref_normal['v1'].sum()}, v2 {ref_normal['v2'].sum()}")

# ---------------------------------------------------------------- tables
rows, summary = [], []
for rule, rule_fn in [("v1", is_normal_v1), ("v2", is_normal)]:
    rn = ref_normal[rule]
    for n in names:
        d = preds[n]
        pn = d["pred"].map(rule_fn).values
        for stratum, mask in [("all", np.ones(len(d), bool)), ("ref normal", rn), ("ref abnormal", ~rn)]:
            rows.append({
                "rule": rule, "system": n, "stratum": stratum, "n": int(mask.sum()),
                "ROUGE-L": round(d["rougeL"][mask].mean(), 3),
                "BERTScore": round(d["bertscore"][mask].mean(), 3),
                "says_normal": round(pn[mask].mean(), 3),
            })
        summary.append({
            "rule": rule, "system": n,
            "ROUGE-L": round(d["rougeL"].mean(), 3),
            "BERTScore": round(d["bertscore"].mean(), 3),
            "miss rate (abnormal called normal)": round(pn[~rn].mean(), 3),
            "false alarm rate (normal called abnormal)": round((~pn[rn]).mean(), 3),
        })

table = pd.DataFrame(rows)
summ = pd.DataFrame(summary)
table.to_csv(os.path.join(OUT_DIR, "results_rescored_strata.csv"), index=False)
summ.to_csv(os.path.join(OUT_DIR, "results_rescored_summary.csv"), index=False)
pd.set_option("display.width", 200)
print("\n=== Summary, rule v2 (final) ===")
print(summ[summ.rule == "v2"].drop(columns="rule").to_string(index=False))
print("\n=== Summary, rule v1 (before the fix, for comparison) ===")
print(summ[summ.rule == "v1"].drop(columns="rule").to_string(index=False))

# ---------------------------------------------------------------- paired bootstrap, rule v2
lora = [n for n in names if n.startswith("E_")]
if lora:
    e_name = lora[0]
    rn = ref_normal["v2"]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ref), size=(N_BOOT, len(ref)))

    def boot(a, b, mask):
        a, b = np.asarray(a, float), np.asarray(b, float)
        diffs = np.array([a[i][mask[i]].mean() - b[i][mask[i]].mean() for i in idx])
        point = a[mask].mean() - b[mask].mean()
        return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), diffs

    tests = []
    for other in [n for n in names if n != e_name and n[0] in "BD"]:
        e, o = preds[e_name], preds[other]
        e_pn, o_pn = e["pred"].map(is_normal).values, o["pred"].map(is_normal).values
        for label, a, b, mask, better in [
            ("ROUGE-L, all", e["rougeL"], o["rougeL"], np.ones(len(e), bool), "higher"),
            ("ROUGE-L, abnormal", e["rougeL"], o["rougeL"], ~rn, "higher"),
            ("miss rate, abnormal", e_pn, o_pn, ~rn, "lower"),
            ("false alarm rate, normal", ~e_pn, ~o_pn, rn, "lower"),
        ]:
            point, lo, hi, diffs = boot(a, b, mask)
            p = (diffs <= 0).mean() if better == "higher" else (diffs >= 0).mean()
            tests.append({"E vs": other, "metric": label, "E minus other": round(point, 3),
                          "95% CI": f"[{lo:.3f}, {hi:.3f}]", "better if": better,
                          "p (E not better)": round(p, 4)})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT_DIR, "bootstrap_tests_v2.csv"), index=False)
    print("\n=== Paired bootstrap, rule v2, 10,000 resamples ===")
    print(tests.to_string(index=False))
else:
    print("\n(no preds_E_*.csv yet: bootstrap tests skipped)")
