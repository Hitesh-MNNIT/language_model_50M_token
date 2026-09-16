# Phase 3 — Finetuning, Reasoning, and Attention Analysis

**Language Models and Agents — Monsoon 2026**  
**Branch:** `phase-3` | **Deadline:** 16 Sep 2026

This document covers Phase 3 only: supervised finetuning (SFT) on synthetic reasoning datasets, evaluation across three held-out test splits, and pre- vs post-finetuning attention analysis for both models.

**Consolidated report (all three phases):** [`report/final_report.pdf`](report/final_report.pdf)  
**Phase 3 detailed report:** [`report/assignment_report_phase-3.md`](report/assignment_report_phase-3.md)

---

## Overview

| | Model H (Hindi) | Model L (Bhojpuri) |
|-|----------------|-------------------|
| Pretrained from | `checkpoints/model_h/ckpt_step_0240000.pt` | `checkpoints/model_l/ckpt_step_0240000.pt` |
| Finetuned checkpoint | `checkpoints/model_h_ft/ft_step_0004000.pt` | `checkpoints/model_l_ft/ft_step_0004000.pt` |
| FT accuracy — test\_seen | 98.7% | **99.5%** |
| FT accuracy — unseen\_ent | 78.0% | **90.0%** |
| FT accuracy — unseen\_wording | 13.7% | **35.5%** |
| PPL change after FT | +185% (46.08 → 131.51) | +37% (40.64 → 55.51) |
| Colab notebook | `phase3_hindi_colab.ipynb` | `phase3_bhojpuri_colab.ipynb` |

---

## Phase 3 Scripts

All scripts live in `scripts/`. All require a GPU (run on Google Colab T4).

| Script | Purpose | Usage |
|--------|---------|-------|
| `scripts/generate_reasoning_hindi.py` | Generate Hindi reasoning dataset (SF0–SF3, all splits) | `python scripts/generate_reasoning_hindi.py` |
| `scripts/generate_reasoning_bhojpuri.py` | Generate Bhojpuri reasoning dataset | `python scripts/generate_reasoning_bhojpuri.py` |
| `scripts/finetune.py` | SFT training loop (masked cross-entropy, cosine LR, checkpointing) | `python scripts/finetune.py configs/finetune_h.yaml` |
| `scripts/evaluate_reasoning.py` | Exact-match accuracy on 3 test splits + PPL before/after FT | see [Evaluation](#step-4--evaluate) below |
| `scripts/attention_compare.py` | Pre- vs post-FT attention heatmaps, entropy CSV, distance CSV | see [Attention Analysis](#step-5--attention-analysis) below |

---

## Configs

| Config | Model | Key values |
|--------|-------|-----------|
| `configs/finetune_h.yaml` | Model H (Hindi) | lr=5e-6, batch=16, max\_steps=4000, warmup=100, sep token id 745 |
| `configs/finetune_l.yaml` | Model L (Bhojpuri) | lr=5e-6, batch=16, max\_steps=4000, warmup=100 |
| `configs/model_h.yaml` | Model H architecture | vocab=32K, d\_model=384, n\_layers=7, n\_heads=6 |
| `configs/model_l.yaml` | Model L architecture | vocab=16K, d\_model=384, n\_layers=10, n\_heads=6 |

Both finetune configs expect Drive paths. When running on Colab, paths like `/content/drive/MyDrive/lma-project/...` are used automatically. For local runs, edit the `pretrained_ckpt`, `tokenizer_path`, and data paths in the yaml to point to your local paths.

---

## Reasoning Dataset

Datasets are already generated and committed at:

```
hindi/data/reasoning/
  train.jsonl           — 15,000 examples (SF0–SF2, train entities)
  val.jsonl             — 300 examples
  test_seen.jsonl       — 300 examples (SF0–SF2, seen entities)
  test_unseen_ent.jsonl — 300 examples (SF0–SF2, held-out test entities)
  test_unseen_wording.jsonl — 300 examples (SF3 only — held-out surface form)

bhojpuri/data/reasoning/
  train.jsonl           — 15,000 examples
  val.jsonl             — 200 examples
  test_seen.jsonl       — 200 examples
  test_unseen_ent.jsonl — 200 examples
  test_unseen_wording.jsonl — 200 examples
```

Each `.jsonl` line is a JSON object: `{"input": "...", "output": "..."}`.

To regenerate from scratch (overwrites existing files):

```bash
python scripts/generate_reasoning_hindi.py
python scripts/generate_reasoning_bhojpuri.py
```

### Dataset design

Three template types, four surface forms (SF0–SF3) each:

| Template | Type | Example (transliterated) |
|----------|------|--------------------------|
| T1 | Pairwise comparison | `ram ki umra 45 saal, shyam ki umra 72 saal. kaun badaa?` → `shyam` |
| T2 | Chain comparison | `ram > shyam > mohan. sabse kam kaun?` → `mohan` |
| T3 | Multihop yes/no | `naashpaatii > kaala > gharii. kya naashpaatii > gharii?` → `haan` |

SF0–SF2 vary phrasing only. SF3 is a held-out surface form excluded from all training and validation — its accuracy measures wording generalisation. Entity pools are fully disjoint between train (80 entities) and test\_unseen\_ent (20 entities).

**Known limitation:** SF3 accidentally changed the answer format for T3 questions from a single entity to two entities (`X aur Y`). This inflates the unseen-wording gap beyond what pure phrasing variation would produce. The model was never trained on this two-entity output format.

---

## Running Phase 3 on Google Colab

### Prerequisites

- Pretrained checkpoints for both models already on Drive (from Phase 2):
  - `checkpoints/model_h/ckpt_step_0240000.pt`
  - `checkpoints/model_l/ckpt_step_0240000.pt`
- Tokenizer files on Drive:
  - `hindi/tokenizer/sp_bpe/tokenizer_hindi.model`
  - `bhojpuri/tokenizer/sp_bpe/tokenizer_bhojpuri.model`
- Reasoning datasets uploaded or regenerated (see above)

---

### Step 1 — Open the Colab notebook

| Model | Notebook | Open in Colab |
|-------|----------|---------------|
| Model H (Hindi) | `phase3_hindi_colab.ipynb` | [Open](https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj) |
| Model L (Bhojpuri) | `phase3_bhojpuri_colab.ipynb` | [Open](https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z) |

Set runtime: `Runtime → Change runtime type → T4 GPU → Save`

Mount Drive in the first cell:

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir('/content/drive/MyDrive/lma-project')
```

---

### Step 2 — Generate reasoning dataset (if not already present)

```python
%run scripts/generate_reasoning_hindi.py    # for Model H notebook
# or
%run scripts/generate_reasoning_bhojpuri.py  # for Model L notebook
```

Writes `{hindi,bhojpuri}/data/reasoning/{train,val,test_seen,test_unseen_ent,test_unseen_wording}.jsonl`.

---

### Step 3 — Finetune

```bash
!python scripts/finetune.py configs/finetune_h.yaml   # Model H
!python scripts/finetune.py configs/finetune_l.yaml   # Model L
```

What this does:
- Loads pretrained checkpoint from `pretrained_ckpt` in the config
- Formats each example as `[BOS] input | output [EOS]`
- Masks input tokens (`ignore_index=-100`) — gradient flows only from output tokens
- Applies correct label shift: `inputs = full_ids[:-1]`, `labels = labels[1:]`
- Trains for 4,000 steps with AdamW, lr=5e-6, cosine schedule + 100-step warmup
- Saves checkpoint every 500 steps to `checkpoints/model_{h,l}_ft/`
- Logs train loss, val loss, and current LR every 50/200 steps

Both models converge by step ~1,000 (val\_loss < 0.2).

**Resume after Colab disconnect:** re-run the cell — `finetune.py` detects the latest checkpoint in `checkpoint_dir` and resumes automatically.

---

### Step 4 — Evaluate

```python
import subprocess
subprocess.run([
    'python', 'scripts/evaluate_reasoning.py',
    '--config', 'configs/finetune_h.yaml',           # or finetune_l.yaml
    '--pre_ckpt', 'checkpoints/model_h/ckpt_step_0240000.pt',
    '--ft_ckpt',  'checkpoints/model_h_ft/ft_step_0004000.pt',
    '--pretrain_val', 'hindi/data/processed/val.txt',
], check=True)
```

Outputs:
- Summary table printed to stdout (PPL pre/post FT, exact-match on all 3 test splits)
- `checkpoints/model_h_ft/eval_results.json` — machine-readable results

Expected results:

| Split | Model H | Model L |
|-------|---------|---------|
| test\_seen | 98.7% | 99.5% |
| test\_unseen\_ent | 78.0% | 90.0% |
| test\_unseen\_wording | 13.7% | 35.5% |

Pretrained (pre-FT) models score **0%** on all splits — they generate news-style text instead of short answers.

---

### Step 5 — Attention Analysis

```bash
!python scripts/attention_compare.py \
    --config configs/finetune_h.yaml \
    --pre_ckpt checkpoints/model_h/ckpt_step_0240000.pt \
    --ft_ckpt  checkpoints/model_h_ft/ft_step_0004000.pt \
    --output_dir report/attention/hindi/ \
    --input_text "ram ka vajan 45 kilo, shyam ka vajan 72 kilo. kaun adhik?" \
    --output_text "shyam"
```

For Bhojpuri:

```bash
!python scripts/attention_compare.py \
    --config configs/finetune_l.yaml \
    --pre_ckpt checkpoints/model_l/ckpt_step_0240000.pt \
    --ft_ckpt  checkpoints/model_l_ft/ft_step_0004000.pt \
    --output_dir report/attention/bhojpuri/ \
    --input_text "ramu ke umira 72 saal ba. shyamu ke umira 45 saal ba. kekar umira jaada ba?" \
    --output_text "ramu"
```

Outputs per model:

```
report/attention/{hindi,bhojpuri}/
  attn_layer_00.png … attn_layer_NN.png   — one per layer, all heads × 2 cols (pre / FT)
  attention_entropy.csv                   — Shannon entropy per layer/head
  attention_distance.csv                  — mean attention distance per layer
```

These files are already committed for both models — see [`report/attention/hindi/`](report/attention/hindi/) and [`report/attention/bhojpuri/`](report/attention/bhojpuri/).

---

## Report Outputs

All report artifacts from Phase 3 live under `report/`:

| File | Description |
|------|-------------|
| `report/final_report.pdf` | **Consolidated Phase 1+2+3 report (8 pages)** — submit this |
| `report/final_report.tex` | LaTeX source for the consolidated report |
| `report/assignment_report_phase-3.md` | Phase 3 detailed markdown report (full tables, analysis) |
| `report/attention/hindi/attn_layer_*.png` | Pre- vs post-FT attention heatmaps, Model H (7 layers) |
| `report/attention/hindi/attention_entropy.csv` | Shannon entropy per layer/head, Model H |
| `report/attention/hindi/attention_distance.csv` | Mean attention distance per layer, Model H |
| `report/attention/bhojpuri/attn_layer_*.png` | Pre- vs post-FT attention heatmaps, Model L (10 layers) |
| `report/attention/bhojpuri/attention_entropy.csv` | Shannon entropy per layer/head, Model L |
| `report/attention/bhojpuri/attention_distance.csv` | Mean attention distance per layer, Model L |

---

## Key Phase 3 Results

### Finetuning convergence (Model H)

| Step | Train loss | Val loss | LR |
|------|-----------|---------|-----|
| 200 | 1.273 | 0.795 | 4.99e-6 |
| 600 | 0.304 | 0.384 | 4.82e-6 |
| 1000 | 0.215 | 0.193 | 4.43e-6 |
| 1800 | 0.005 | 0.088 | 3.20e-6 |
| 4000 | 0.025 | 0.073 | 5.00e-7 |

### Attention entropy change (Model H, key heads)

| Head | Pre-FT entropy | Post-FT entropy | Δ | Interpretation |
|------|---------------|----------------|---|----------------|
| L02H5 | 1.661 | 1.233 | −0.428 | Sharpened → entity extraction |
| L04H1 | 0.345 | 0.779 | +0.434 | Diffused → context distribution over chain |
| L00H0 | 2.122 | 2.132 | +0.010 | Unchanged — early layer preserved |

### Attention distance change (Model H)

| Layer | Pre-FT | Post-FT | Δ |
|-------|--------|--------|---|
| L00 | 5.49 | 5.45 | −0.04 |
| L02 | 4.73 | 4.42 | −0.32 |
| L04 | 7.34 | 6.26 | −1.09 |
| L05 | 7.58 | 6.89 | −0.68 |
| L06 | 7.37 | 7.06 | −0.31 |

All layers shift more local after SFT — consistent with training on short 22-token prompts vs pretraining on 256-token sequences.

---

## Google Drive Links

| Artifact | Location on Drive |
|----------|------------------|
| Shared folder (all Phase 3 artifacts) | [LMA Project Drive](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing) |
| Model H pretrained (240K) | `checkpoints/model_h/ckpt_step_0240000.pt` (~287 MB) |
| Model L pretrained (240K) | `checkpoints/model_l/ckpt_step_0240000.pt` (~283 MB) |
| Model H finetuned (4K steps) | `checkpoints/model_h_ft/ft_step_0004000.pt` (~287 MB) |
| Model L finetuned (4K steps) | `checkpoints/model_l_ft/ft_step_0004000.pt` (~283 MB) |
| Hindi eval results | `checkpoints/model_h_ft/eval_results.json` |
| Bhojpuri eval results | `checkpoints/model_l_ft/eval_results.json` |

---

## Known Limitations

- **Bhojpuri manual data (2.57%)** falls below the 20% assignment requirement — genuine scarcity of native Bhojpuri digital text online; 74% of tokens are Hindi→Bhojpuri MT translations.
- **SF3 answer-format bug:** SF3 changed not just the question phrasing but also the T3 answer format (single entity → `X aur Y`). This format never appears in SF0–SF2 training, so the unseen-wording accuracy gap is partly a dataset design bug, not just a phrasing generalisation problem.
- **Close-value failures:** 4 test\_seen failures for Model H all involve pairs with values ≤3 apart (57 vs 54, 77 vs 80). The model does surface pattern matching, not true magnitude comparison.
- **Bhojpuri sp\_unigram tokenizer** training was incomplete — only metaspace and sp\_bpe were used for Phase 2/3.

---

## File Checklist (Phase 3 deliverables)

- [x] `scripts/generate_reasoning_hindi.py`
- [x] `scripts/generate_reasoning_bhojpuri.py`
- [x] `scripts/finetune.py`
- [x] `scripts/evaluate_reasoning.py`
- [x] `scripts/attention_compare.py`
- [x] `configs/finetune_h.yaml`
- [x] `configs/finetune_l.yaml`
- [x] `hindi/data/reasoning/` — 5 split files
- [x] `bhojpuri/data/reasoning/` — 5 split files
- [x] `report/attention/hindi/` — 7 heatmap PNGs + 2 CSVs
- [x] `report/attention/bhojpuri/` — 10 heatmap PNGs + 2 CSVs
- [x] `report/assignment_report_phase-3.md`
- [x] `report/final_report.pdf` — consolidated 8-page report
- [x] `phase3_hindi_colab.ipynb`
- [x] `phase3_bhojpuri_colab.ipynb`
