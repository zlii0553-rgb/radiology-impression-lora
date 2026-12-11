"""
Step 4: is the LoRA gain real, and what does it miss?

  1. Paired bootstrap (10,000 resamples of the 255 test reports) for
     LoRA (E) vs retrieval (B) and vs few-shot (D):
       - difference in mean ROUGE-L (all reports, abnormal reports)
       - difference in miss rate on abnormal reports
  2. How often each system copies the de-identification token "XXXX".
  3. Exports every abnormal report that LoRA called normal, with a keyword-based
     suggestion, for MANUAL labelling:  significant / minor / reference_issue.

"""
import os
import re

import numpy as np
import pandas as pd

OUT_DIR = "/kaggle/working/outputs" if os.path.isdir("/kaggle/working") else "outputs"
SEED = 42
N_BOOT = 10_000

systems = {
    "B": "B_retrieval",
    "D": "D_fewshot_qwen3_1.7b",
    "E": "E_lora_qwen3_1.7b",
}
preds = {k: pd.read_csv(os.path.join(OUT_DIR, f"preds_{v}.csv")) for k, v in systems.items()}
for k, df in preds.items():
    assert len(df) == len(preds["E"]), "prediction files must cover the same test reports"
    assert (df["impression"].values == preds["E"]["impression"].values).all(), "row order differs"

abnormal = ~preds["E"]["is_normal"].values.astype(bool)
rng = np.random.default_rng(SEED)
n = len(abnormal)
boot_idx = rng.integers(0, n, size=(N_BOOT, n))  # same resamples for every comparison (paired)


def paired_ci(a, b, mask=None):
    """Mean of (a - b) over the test set, with a 95% bootstrap CI and a one-sided p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if mask is None:
        mask = np.ones(len(a), dtype=bool)
    diffs = []
    for idx in boot_idx:
        m = mask[idx]
        if m.sum() == 0:
            continue
        diffs.append(a[idx][m].mean() - b[idx][m].mean())
    diffs = np.array(diffs)
    point = a[mask].mean() - b[mask].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_not_better = (diffs <= 0).mean()
    return point, lo, hi, p_not_better


rows = []
for other in ["B", "D"]:
    e, o = preds["E"], preds[other]
    for label, metric, mask, higher_is_better in [
        ("ROUGE-L, all reports", "rougeL", None, True),
        ("ROUGE-L, abnormal reports", "rougeL", abnormal, True),
        ("miss rate, abnormal reports", "pred_normal", abnormal, False),
    ]:
        a, b = e[metric].astype(float), o[metric].astype(float)
        if not higher_is_better:  # for miss rate, "better" means lower, so flip the sign
            a, b = -a, -b
        point, lo, hi, p = paired_ci(a, b, mask)
        sign = 1 if higher_is_better else -1
        rows.append({
            "comparison": f"E (LoRA) vs {other} ({systems[other]})",
            "metric": label,
            "E minus other": round(sign * point, 3),
            "95% CI": f"[{round(sign * (lo if sign > 0 else hi), 3)}, {round(sign * (hi if sign > 0 else lo), 3)}]",
            "p (E not better)": round(p, 4),
        })

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT_DIR, "bootstrap_tests.csv"), index=False)
pd.set_option("display.width", 180)
print("=== Paired bootstrap, 10,000 resamples (CI excludes 0 => difference unlikely to be chance) ===")
print(table.to_string(index=False))
print("Note: for ROUGE-L a positive 'E minus other' favours LoRA; for miss rate a NEGATIVE value favours LoRA.")

# ---------------------------------------------------------------- 2. de-identification token
print("\n=== Outputs containing the de-id token 'XXXX' ===")
print(f"references: {preds['E']['impression'].str.contains('XXXX').mean():.1%}")
for k, df in preds.items():
    print(f"{systems[k]:22s}: {df['pred'].astype(str).str.contains('XXXX').mean():.1%}")

# ---------------------------------------------------------------- 3. misses to label by hand
SIGNIFICANT = r"pneumonia|consolidation|effusion|pneumothorax|edema|nodule|mass|fracture|cardiomegaly|enlarged|opacit|infiltrate|atelectasis|emphysema|copd|hernia|catheter|tube|line"
MINOR = r"low lung volume|degenerative|spondylosis|granuloma|scar|stable|chronic|calcifi|osteophyte|tortuous|unchanged|old"


def suggest(ref):
    t = ref.lower()
    if re.search(SIGNIFICANT, t):
        return "significant?"
    if re.search(MINOR, t):
        return "minor?"
    return "?"


misses = preds["E"][abnormal & preds["E"]["pred_normal"].astype(bool)].copy()
misses["suggestion"] = misses["impression"].map(suggest)
misses["label"] = ""  # fill in by hand: significant / minor / reference_issue
cols = ["uid", "findings", "impression", "pred", "suggestion", "label"]
misses[cols].to_csv(os.path.join(OUT_DIR, "lora_misses_to_label.csv"), index=False)

# Excel copy for labelling: fixed column widths, wrapped text, and a dropdown in the 'label' column
xlsx_path = os.path.join(OUT_DIR, "lora_misses_to_label.xlsx")
try:
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        misses[cols].to_excel(writer, index=False, sheet_name="misses")
        ws = writer.sheets["misses"]
        widths = {"A": 8, "B": 70, "C": 40, "D": 40, "E": 14, "F": 18}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "A2"
        dv = DataValidation(type="list", formula1='"significant,minor,reference_issue"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"F2:F{len(misses) + 1}")
    print(f"Also saved {xlsx_path} (open this one in Excel)")
except ImportError:
    print("openpyxl not installed: only the CSV was written")

# ---------------------------------------------------------------- 4. the other two error types
e = preds["E"]
false_alarms = e[~abnormal & ~e["pred_normal"].astype(bool)].copy()       # doctor: normal, model: abnormal
both_abnormal = e[abnormal & ~e["pred_normal"].astype(bool)]               # both abnormal: is the content right?
content_sample = both_abnormal.sample(min(20, len(both_abnormal)), random_state=SEED).copy()
false_alarms["type"] = "false_alarm"
content_sample["type"] = "content_check"
other = pd.concat([false_alarms, content_sample])[["uid", "type", "findings", "impression", "pred"]]
other["label"] = ""  # false_alarm rows: label_error / real_false_alarm ; content_check rows: correct / partial / wrong_finding / hallucination
other_path = os.path.join(OUT_DIR, "lora_other_errors_to_label.xlsx")
try:
    with pd.ExcelWriter(other_path, engine="openpyxl") as writer:
        other.to_excel(writer, index=False, sheet_name="other")
        ws = writer.sheets["other"]
        for col, w in {"A": 8, "B": 14, "C": 70, "D": 40, "E": 40, "F": 18}.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
    print(f"Saved {other_path}: {len(false_alarms)} false alarms + {len(content_sample)} both-abnormal pairs to check")
except (ImportError, NameError):
    other.to_csv(other_path.replace(".xlsx", ".csv"), index=False)

print(f"\n=== LoRA called {len(misses)} of {abnormal.sum()} abnormal reports normal ===")
print("keyword suggestion counts (to be checked by hand):")
print(misses["suggestion"].value_counts().to_string())
print(f"\nSaved {OUT_DIR}/lora_misses_to_label.csv  ->  download it, fill the 'label' column, send it back.")
