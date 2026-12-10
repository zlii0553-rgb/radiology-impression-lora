"""
Step 2: baselines on the TEST split, before any fine-tuning.

  A. constant  : always output the most common train impression
  B. retrieval : copy the impression of the most similar train report (TF-IDF on findings)
  C. zero-shot : Qwen3-1.7B with an instruction, no examples
  D. few-shot  : Qwen3-1.7B with 3 fixed train examples in the prompt

"""
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

# eval_utils must already be defined (cell 3) or importable
try:
    evaluate, load_split  # noqa: B018
except NameError:
    from eval_utils import evaluate, load_split

OUT_DIR = "/kaggle/working/outputs"
MODEL_NAME = "Qwen/Qwen3-1.7B"
os.makedirs(OUT_DIR, exist_ok=True)

train = load_split("train")
test = load_split("test")
results = []

# A. ------------------------ constant ---------------------------------------- 
most_common = train["impression"].value_counts().index[0]
results.append(evaluate([most_common] * len(test), test, "A_constant"))

# B. ------------------------retrieval----------------------------------------
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train["findings"])
sim = vec.transform(test["findings"]) @ vec.transform(train["findings"]).T
nearest = np.asarray(sim.argmax(axis=1)).ravel()
results.append(evaluate(train["impression"].iloc[nearest].tolist(), test, "B_retrieval"))

# C/D. -------------------- Qwen3 prompting -------------------------------------------- 
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda").eval()

SYSTEM = "You are an experienced radiologist."
INSTRUCTION = (
    "Write the IMPRESSION section of this chest X-ray report from the FINDINGS below. "
    "Be as concise as a radiologist would be. Output only the impression text.\n\nFINDINGS: "
)


def few_shot_examples(k_normal=1, k_abnormal=2, seed=0):
    normal = train[train["is_normal"]].sample(k_normal, random_state=seed)
    abnormal = train[~train["is_normal"]].sample(k_abnormal, random_state=seed)
    msgs = []
    for _, r in pd.concat([normal, abnormal]).iterrows():
        msgs.append({"role": "user", "content": INSTRUCTION + r["findings"]})
        msgs.append({"role": "assistant", "content": r["impression"]})
    return msgs


def build_prompt(findings, shots):
    msgs = [{"role": "system", "content": SYSTEM}] + shots
    msgs.append({"role": "user", "content": INSTRUCTION + findings})
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.no_grad()
def generate(findings_list, shots, batch_size=16, max_new_tokens=64):
    outputs = []
    for i in range(0, len(findings_list), batch_size):
        prompts = [build_prompt(f, shots) for f in findings_list[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
        )
        for g in gen[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(g, skip_special_tokens=True)
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            outputs.append(text)
        print(f"  generated {min(i + batch_size, len(findings_list))}/{len(findings_list)}", end="\r")
    print()
    return outputs


findings = test["findings"].tolist()
results.append(evaluate(generate(findings, shots=[]), test, "C_zeroshot_qwen3_1.7b"))
results.append(evaluate(generate(findings, shots=few_shot_examples()), test, "D_fewshot_qwen3_1.7b"))

# ----------------------- report --------------------------------------- 
table = pd.concat(results, ignore_index=True)
table.to_csv(os.path.join(OUT_DIR, "results_baselines.csv"), index=False)
pd.set_option("display.width", 160)
print("\n=== RESULTS (test split) ===")
print(table.to_string(index=False))

print("\n=== 4 test examples (2 abnormal, 2 normal) ===")
systems = ["A_constant", "B_retrieval", "C_zeroshot_qwen3_1.7b", "D_fewshot_qwen3_1.7b"]
preds = {s: pd.read_csv(os.path.join(OUT_DIR, f"preds_{s}.csv")) for s in systems}
picks = list(test[~test["is_normal"]].index[:2]) + list(test[test["is_normal"]].index[:2])
for i in picks:
    print("-" * 100)
    print("FINDINGS :", test.loc[i, "findings"][:300])
    print("REFERENCE:", test.loc[i, "impression"])
    for s in systems[1:]:
        print(f"{s:22s}:", str(preds[s].loc[i, "pred"])[:200])
