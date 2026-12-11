# Radiology impression generation with LoRA: what the scores hide

LoRA fine-tuning of **Qwen3-1.7B** to write the *Impression* of a chest X-ray report from its *Findings*, on the public IU X-ray (Open-i) reports. Most of the work is in the evaluation. Four baselines, a sentence-level normal/abnormal rule checked against manual review, paired bootstrap tests and a hand-labelled error analysis show where fine-tuning actually helps.

**Main result.** On overall ROUGE-L, the fine-tuned model is not significantly better than copying the impression of the most similar training report. Its gain is on **abnormal** reports: it calls 26% of them normal, against 56% for retrieval, and it still flags only 6% of normal reports as abnormal. Of the abnormal reports it misses, most are minor findings; **7.3% (9/123) are clinically significant misses**.

## Results

Test split, 253 reports. All systems are scored by the same final rule (v2, below).

| System | ROUGE-L | BERTScore | Miss rate (abnormal called normal) | False alarm rate (normal called abnormal) |
| --- | --- | --- | --- | --- |
| A. Constant (most common train impression) | 0.392 | 0.441 | 100% | 0% |
| B. Retrieval (TF-IDF nearest train report) | 0.521 | 0.556 | 56.1% | 9.2% |
| C. Qwen3-1.7B zero-shot | 0.195 | 0.237 | 6.5% | 60.0% |
| D. Qwen3-1.7B few-shot (3 examples) | 0.304 | 0.360 | 18.7% | 42.3% |
| **E. Qwen3-1.7B + LoRA** | **0.545** | **0.575** | 26.0% | **6.2%** |

Paired bootstrap, 10,000 resamples of the test reports (E minus the other system, 95% CI):

| Comparison | Metric | Difference | 95% CI | Significant |
| --- | --- | --- | --- | --- |
| E vs B | ROUGE-L, all reports | +0.024 | [−0.016, +0.064] | no |
| E vs B | ROUGE-L, abnormal reports | +0.092 | [+0.036, +0.147] | yes |
| E vs B | Miss rate | −30.1 pts | [−41.3, −19.0] | yes |
| E vs B | False alarm rate | −3.1 pts | [−9.2, +3.0] | no |
| E vs D | ROUGE-L, all reports | +0.241 | [+0.199, +0.283] | yes |
| E vs D | Miss rate | +7.3 pts | [−1.9, +16.8] | no |
| E vs D | False alarm rate | −36.2 pts | [−44.5, −27.6] | yes |

Prompted models miss fewer abnormal reports only because they call many normal reports abnormal. LoRA is the only system with both rates low.

## Findings

1. **A constant answer scores well on ROUGE.** Always writing "No acute cardiopulmonary abnormality." reaches ROUGE-L 0.72 on normal reports. Overlap metrics need to be split by normal/abnormal and paired with a miss rate.
2. **The first evaluation rule was biased, not just noisy.** Version 1 counted an impression as normal if it started with a "nothing acute" phrase and had at most 8 words. Manual review of the 54 reports it flagged as LoRA misses found 23 references that were in fact normal ("Negative for acute...", "No evidence of active disease", several negations in a row), 1 prediction that did name the finding, and 1 unusable input. Version 1 also understated the retrieval baseline's miss rate (about 40% instead of 56%), because retrieval copies normal phrasings that version 1 did not recognise.
3. **Fine-tuning collapses uncertainty to "normal".** Three of the nine significant misses are hedged impressions ("atelectasis versus early infiltrate"), which the model reports as no acute disease. The others are incidental skeletal findings (2), changes that need a prior study (2), possible pulmonary hypertension (1) and adenopathy (1).
4. **No hallucinated abnormality in the false alarms.** All 8 reports that LoRA called abnormal against a normal reference describe something the findings do contain, such as stable cardiomegaly, hyperinflation or a catheter. The radiologist did not include it in the impression.
5. **The model learned the de-identification token.** 11.9% of LoRA outputs contain "XXXX", copied from the 16.2% of reference impressions that have it.

## Data

- IU X-ray reports (Hugging Face `ykumards/open-i`, CC BY-NC-ND). 3,851 reports → 520 without findings or impression removed → 699 exact duplicate (findings, impression) pairs removed → 2,632 reports.
- **Leakage-free split.** Reports are grouped by normalised findings text (2,539 groups), and groups are split 80/10/10 with seed 42: 2,110 train, 267 val, 255 test. Identical findings text never appears in two splits.
- Two test reports are excluded for every system after manual review, because their impression cannot be inferred from the findings text: uid 202 (findings contain no observations) and uid 2168 (impression reports a finding the findings never mention).

## Method

- **Model.** Qwen3-1.7B, prompted as a radiologist with thinking disabled. Baselines C and D and the LoRA model use the same instruction.
- **LoRA.** Rank 16, alpha 32, dropout 0.05, on all seven attention and MLP projections: 17.4M trainable parameters (1.00%).
- **Training.** Loss on impression tokens only, with the prompt masked. Learning rate 2e-4, cosine schedule with 19 warm-up steps, 3 epochs, effective batch 16 (4 × 4 accumulation). fp32 weights with fp16 autocast and gradient checkpointing.
- **Checkpoint.** Validation loss was 1.213, 1.123 and 1.158 after epochs 1 to 3. It rose in epoch 3 while training loss kept falling, so the epoch-2 checkpoint is used.
- **Hardware.** One Kaggle T4 (16 GB): peak memory 13.0 GB, about 21 minutes of training.
- **Reproducibility.** Two independent training runs gave validation losses within 0.001 of each other and ROUGE-L of 0.542 and 0.543.

## Evaluation

- **Overlap metrics.** ROUGE-L F1 (stemmed) and BERTScore F1 (roberta-large, rescaled).
- **Normal/abnormal rule v2** (`normal_rule.py`). An impression is normal only if every sentence is a negation ("No...", "Negative for...", "Without...") or an explicitly normal statement ("Clear lungs", "Stable appearance of the chest"). The same function labels references and predictions.
  - It agrees with the manual decision on all 54 reviewed reports.
  - Of the 15 changed labels on reports nobody reviewed, all were checked and are correct.
- **Manual review.** One annotator, with written guidelines:
  - Misses are labelled *significant* (would prompt action or follow-up), *minor* (stable, chronic, technical), *label error* or *reference issue*.
  - False alarms are checked against the findings text.
  - A random 20 of the reports where both the reference and LoRA say abnormal are labelled correct, partial, wrong finding or hallucination. Results: 10 correct, 7 partial, 2 wrong finding, 1 hallucination.
- **Significance.** Paired bootstrap over test reports (`05_rescore.py`). Rates from the manual review carry 95% Wilson intervals: significant miss rate 7.3% [3.9%, 13.3%].
- The keyword hints in the labelling sheets ignore negation ("No acute infiltrate" was flagged as significant), which is why every row was labelled by hand.

## Limitations

- **Text only.** The model never sees the image. Impressions that depend on the image or on a prior study cannot be learned from the findings text.
- **Labels and annotation.** Normal/abnormal labels come from a rule plus one non-expert annotator. No radiologist has checked the labels.
- **Data.** Small single-source dataset (about 2,100 training reports) and one training seed. The content check uses only 20 reports.

## Next steps

Image-conditioned (multimodal) generation; training that keeps hedged findings, such as oversampling uncertain impressions; negation-aware labelling (e.g. NegEx) or clinical metrics such as CheXbert labels; review by a radiologist.

## Reproduce

Kaggle notebook, Accelerator **GPU T4 x2** (one GPU is used), Internet on.

| Cell | Content | Time |
| --- | --- | --- |
| 1 | `!pip install -q rouge_score bert_score peft` | 1 min |
| 2 | `01_prepare_data.py` | 2 min |
| 3 | `eval_utils.py` | seconds |
| 4 | `02_baselines.py` | 10–20 min |
| (restart the kernel, then re-run cell 3) | | |
| 5 | `03_train_lora.py` | 25–30 min |

Then download `outputs/preds_*.csv` and run `python 05_rescore.py <folder with preds_*.csv>` on any machine (CPU only). Steps 2–3 print tables using the first rule. The final numbers come from `05_rescore.py`.

Environment notes:
- Kaggle's preinstalled torchao conflicts with recent peft; `03_train_lora.py` tells peft that torchao is unavailable.
- Recent transformers versions dropped `warmup_ratio`, so warm-up is given in steps.
- Labelling sheets are exchanged as `.xlsx`: one impression contains a semicolon and was split across columns when a CSV was opened in Excel with a semicolon locale.

## Files

| File | Purpose |
| --- | --- |
| `01_prepare_data.py` | Cleaning, de-duplication, grouped split |
| `eval_utils.py` | ROUGE-L, BERTScore, per-stratum tables |
| `02_baselines.py` | Baselines A–D |
| `03_train_lora.py` | LoRA training and test generation |
| `04_analysis.py` | First-rule bootstrap and the labelling export used for the manual review |
| `normal_rule.py` | Sentence-level normal/abnormal rule (v2) and the original rule (v1) |
| `05_rescore.py` | Final scoring of all systems with rule v2, paired bootstrap |
| `annotations/run1_rule_review.csv` | Manual review of the 54 reports flagged by rule v1 (uid, label, reason) |
| `annotations/run2_labels.csv` | Manual labels for the final LoRA run (misses, false alarms, content check) |

The annotation files hold uid and labels only. Report text is not redistributed, in line with the dataset licence.
