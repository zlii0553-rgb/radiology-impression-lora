"""
Step 3: LoRA fine-tuning of Qwen3-1.7B for Findings -> Impression, then evaluation on TEST.

"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # use one T4; must be set before torch touches the GPU
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # less memory fragmentation

import math
import re

import pandas as pd
import torch

# Kaggle preinstalls torchao 0.10, which recent peft rejects with an ImportError.
# This project does not quantise, so tell peft that torchao is not available.
import peft.import_utils as _peft_import_utils

_peft_import_utils.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _peft_lora_torchao

    _peft_lora_torchao.is_torchao_available = lambda: False
except ImportError:
    pass

from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

try:
    evaluate, load_split  # noqa: B018
except NameError:
    from eval_utils import evaluate, load_split

SEED = 42
MODEL_NAME = "Qwen/Qwen3-1.7B"
OUT_DIR = "/kaggle/working/outputs"
ADAPTER_DIR = "/kaggle/working/lora_qwen3_1.7b"
MAX_LEN = 512
torch.manual_seed(SEED)

train_df, val_df, test_df = load_split("train"), load_split("val"), load_split("test")

# ---------------------------GPU check------------------------------------- 
free_gb, total_gb = (x / 1024**3 for x in torch.cuda.mem_get_info())
print(f"GPU memory free before loading: {free_gb:.1f} / {total_gb:.1f} GB")
if free_gb < 12:
    raise RuntimeError(
        "The GPU is already in use (probably a model from an earlier run). "
        "Use Run -> Restart & clear cell outputs, run eval_utils.py, then this cell again."
    )

# -----------------------model + LoRA----------------------------------------- 
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda")
model.config.use_cache = False
# recompute activations in the backward pass instead of storing them: slower, much less memory
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# ------------------------data: same prompt as zero-shot baseline C----------------------------------
SYSTEM = "You are an experienced radiologist."
INSTRUCTION = (
    "Write the IMPRESSION section of this chest X-ray report from the FINDINGS below. "
    "Be as concise as a radiologist would be. Output only the impression text.\n\nFINDINGS: "
)
END = "<|im_end|>"


def build_prompt(findings):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTION + findings}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(df):
    """Prompt tokens get label -100, so loss is computed only on the impression."""
    rows, skipped = [], 0
    for _, r in df.iterrows():
        p = tok(build_prompt(r["findings"]), add_special_tokens=False)["input_ids"]
        t = tok(r["impression"] + END, add_special_tokens=False)["input_ids"]
        if len(p) + len(t) > MAX_LEN:
            skipped += 1
            continue
        rows.append({"input_ids": p + t, "labels": [-100] * len(p) + t})
    print(f"encoded {len(rows)} examples, skipped {skipped} longer than {MAX_LEN} tokens")
    return rows


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        "attention_mask": torch.tensor(
            [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        ),
    }


train_ds, val_ds = encode(train_df), encode(val_df)

# ------------------------- train -------------------------------------
import inspect

BATCH, ACCUM, EPOCHS = 4, 4, 3  # effective batch 16, same as before
steps_per_epoch = math.ceil(len(train_ds) / (BATCH * ACCUM))
warmup_steps = max(1, int(0.05 * steps_per_epoch * EPOCHS))  # 5% warm-up, as an explicit step count

arg_values = dict(
    output_dir="/kaggle/working/checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=ACCUM,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=warmup_steps,
    weight_decay=0.0,
    fp16=True,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    remove_unused_columns=False,
    report_to="none",
    seed=SEED,
)
# transformers renames or drops TrainingArguments between versions; skip (and report) any it does not accept
accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
dropped = [k for k in arg_values if k not in accepted]
if dropped:
    print("TrainingArguments: this transformers version does not accept", dropped, "- skipped")
args = TrainingArguments(**{k: v for k, v in arg_values.items() if k in accepted})
print(f"steps per epoch {steps_per_epoch}, warm-up steps {warmup_steps}")
torch.cuda.reset_peak_memory_stats()
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate)
trainer.train()

print("\n=== loss per epoch ===")
for rec in trainer.state.log_history:
    if "eval_loss" in rec:
        print(f"epoch {rec['epoch']:.0f}: val loss {rec['eval_loss']:.4f} (perplexity {math.exp(rec['eval_loss']):.2f})")

print(f"peak GPU memory during training: {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")
model.save_pretrained(ADAPTER_DIR)
tok.save_pretrained(ADAPTER_DIR)

# ----------------------- generate on TEST -------------------------------------
model.eval()
model.config.use_cache = True
tok.padding_side = "left"


@torch.no_grad()
def generate(findings_list, batch_size=16, max_new_tokens=64):
    outputs = []
    for i in range(0, len(findings_list), batch_size):
        enc = tok([build_prompt(f) for f in findings_list[i:i + batch_size]], return_tensors="pt", padding=True).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for g in gen[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(g, skip_special_tokens=True)
            outputs.append(re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip())
    return outputs


lora_preds = generate(test_df["findings"].tolist())

# -------------------------- score everything with the SAME (updated) rules ---------------------------------
results = []
for name in ["A_constant", "B_retrieval", "C_zeroshot_qwen3_1.7b", "D_fewshot_qwen3_1.7b"]:
    path = os.path.join(OUT_DIR, f"preds_{name}.csv")
    if os.path.exists(path):
        results.append(evaluate(pd.read_csv(path)["pred"].fillna("").tolist(), test_df, name))
results.append(evaluate(lora_preds, test_df, "E_lora_qwen3_1.7b"))

table = pd.concat(results, ignore_index=True)
table.to_csv(os.path.join(OUT_DIR, "results_all.csv"), index=False)
pd.set_option("display.width", 160)
print("\n=== RESULTS (test split, all systems re-scored with the same rules) ===")
print(table.to_string(index=False))

print("\n=== same 4 test examples as Step 2 ===")
picks = list(test_df[~test_df["is_normal"]].index[:2]) + list(test_df[test_df["is_normal"]].index[:2])
for i in picks:
    print("-" * 100)
    print("FINDINGS :", test_df.loc[i, "findings"][:300])
    print("REFERENCE:", test_df.loc[i, "impression"])
    print("LoRA     :", lora_preds[i])
