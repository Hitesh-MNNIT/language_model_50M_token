# Phase 3 — Finetuning, Reasoning, and Attention Analysis

**Language Models and Agents — Monsoon 2026**  
**Branch:** `phase-3` | **Deadline:** 16 Sep 2026  
**Author:** Hitesh Kumar (hitesh.k@research.iiit.ac.in)

---

## Reports

| Document | Path | Description |
|----------|------|-------------|
| **Final report (PDF)** | [`report/final_report.pdf`](report/final_report.pdf) | Consolidated Phase 1+2+3 report, 8 pages — **submit this** |
| Final report (LaTeX source) | [`report/final_report.tex`](report/final_report.tex) | Source for the PDF |
| Phase 3 detailed report | [`report/assignment_report_phase-3.md`](report/assignment_report_phase-3.md) | Full tables, all qualitative examples, attention analysis |
| All-phase reference | [`README_allphase.md`](README_allphase.md) | Phase 1+2+3 results, Drive links, repo structure |

---

## Results at a Glance

| | Model H (Hindi) | Model L (Bhojpuri) |
|-|----------------|-------------------|
| Pretrained from | `ckpt_step_0240000.pt` | `ckpt_step_0240000.pt` |
| Finetuned checkpoint | `ft_step_0004000.pt` | `ft_step_0004000.pt` |
| FT acc — test\_seen | 98.7% | **99.5%** |
| FT acc — unseen\_ent | 78.0% | **90.0%** |
| FT acc — unseen\_wording | 13.7% | **35.5%** |
| PPL before FT | 46.08 | 40.64 |
| PPL after FT | 131.51 (+185%) | 55.51 (+37%) |

---

## Deliverable 1 — Reasoning Data + Generation Scripts

### Generated dataset files (committed)

```
hindi/data/reasoning/
  train.jsonl               15,000 examples  (SF0-SF2, train entity pool)
  val.jsonl                    300 examples
  test_seen.jsonl              300 examples  (SF0-SF2, seen entities)
  test_unseen_ent.jsonl        300 examples  (SF0-SF2, held-out test entities)
  test_unseen_wording.jsonl    300 examples  (SF3 only -- held-out surface form)

bhojpuri/data/reasoning/
  train.jsonl               15,000 examples
  val.jsonl                    200 examples
  test_seen.jsonl              200 examples
  test_unseen_ent.jsonl        200 examples
  test_unseen_wording.jsonl    200 examples
```

Each line: `{"input": "...", "output": "..."}` in Devanagari script.

### Generation scripts

| Script | Language | Command |
|--------|----------|---------|
| `scripts/generate_reasoning_hindi.py` | Hindi | `python scripts/generate_reasoning_hindi.py` |
| `scripts/generate_reasoning_bhojpuri.py` | Bhojpuri | `python scripts/generate_reasoning_bhojpuri.py` |

No GPU needed, seed=42. Running overwrites existing files.

### Finetune + evaluation configs

| Config | Purpose |
|--------|---------|
| `configs/finetune_h.yaml` | Model H SFT -- lr=5e-6, batch=16, steps=4000, warmup=100 |
| `configs/finetune_l.yaml` | Model L SFT -- same hyperparameters |
| `configs/model_h.yaml` | Model H arch (vocab=32K, layers=7, d_model=384, heads=6) |
| `configs/model_l.yaml` | Model L arch (vocab=16K, layers=10, d_model=384, heads=6) |

### Template design

Three template classes, four surface forms each (SF0-SF3). SF3 held out for wording generalisation.

| Class | Type | Example (transliterated) | Answer |
|-------|------|--------------------------|--------|
| T1 | Pairwise comparison | `ram ki umra 72 saal, shyam 45 saal. kaun badaa?` | `ram` |
| T2 | Chain comparison | `ram > shyam > mohan. sabse kam kaun?` | `mohan` |
| T3 | Multihop yes/no | `naashpaatii > kaala > gharii. kya naashpaatii > gharii?` | `haan` |

Entity pools: 80 train / 20 test -- fully disjoint. SF3 excluded from all train+val splits.

---

## Deliverable 2 -- Finetuned Checkpoints via Google Drive

| Artifact | Drive link | Size |
|----------|-----------|------|
| Shared Drive folder | [LMA Project Drive](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing) | -- |
| Model H pretrained (240K steps) | `checkpoints/model_h/ckpt_step_0240000.pt` | ~287 MB |
| Model L pretrained (240K steps) | `checkpoints/model_l/ckpt_step_0240000.pt` | ~283 MB |
| **Model H finetuned (4K steps)** | [ft_step_0004000.pt](https://drive.google.com/file/d/12abBjDHagxjT7dMLfTqyqBDtX1q0YfWQ/view?usp=drive_link) | ~287 MB |
| **Model L finetuned (4K steps)** | [ft_step_0004000.pt](https://drive.google.com/file/d/1Iknv7lWidT8On9wEpt0RDm9J_bHmbOxC/view?usp=drive_link) | ~283 MB |
| Hindi eval results JSON | `checkpoints/model_h_ft/eval_results.json` on Drive | -- |
| Bhojpuri eval results JSON | `checkpoints/model_l_ft/eval_results.json` on Drive | -- |

Each checkpoint contains: `model_state_dict`, `optimizer_state_dict`, `step`, `config`.

### Colab notebooks (GPU required -- Google Colab free T4)

| Model | Notebook | Open in Colab |
|-------|----------|---------------|
| Model H (Hindi) | `phase3_hindi_colab.ipynb` | [Open](https://colab.research.google.com/drive/1HdFhQsFszEJFf5GQ2xAKvd9967k9Znxm#scrollTo=t61GRkTQ3lJQ) |
| Model L (Bhojpuri) | `phase3_bhojpuri_colab.ipynb` | [Open](https://colab.research.google.com/drive/1GJZ-_2RMAkvWqDB8ipYsRo6GPNyBgkRg#scrollTo=e5cb73a1) |

---

## Deliverable 3 -- Finetuning Logs, Metrics, and Qualitative Examples

### Finetuning convergence -- Model H (Hindi)

| Step | Train loss | Val loss | LR |
|------|-----------|---------|-----|
| 200 | 1.273 | 0.795 | 4.99e-6 |
| 600 | 0.304 | 0.384 | 4.82e-6 |
| 1000 | 0.215 | 0.193 | 4.43e-6 |
| 1800 | 0.005 | 0.088 | 3.20e-6 |
| 2200 | 0.007 | 0.065 | 2.48e-6 |
| 4000 | 0.025 | 0.073 | 5.00e-7 |

Both models converged by step ~1000 (val\_loss < 0.2). Full logs: `eval_results.json` on Drive.

### Accuracy metrics

| Split | What it tests | Model H | Model L |
|-------|--------------|---------|---------|
| test\_seen | Seen entities + seen wording | 98.7% | **99.5%** |
| test\_unseen\_ent | Held-out entities, seen wording | 78.0% | **90.0%** |
| test\_unseen\_wording (SF3) | Seen entities, held-out surface form | 13.7% | **35.5%** |
| Pretrained (all splits) | -- | 0.0% | 0.0% |

### PPL before / after finetuning

| Model | Pre-FT PPL | Post-FT PPL | Change |
|-------|-----------|------------|--------|
| Model H (Hindi) | 46.08 | 131.51 | +185% |
| Model L (Bhojpuri) | 40.64 | 55.51 | +37% |

### Qualitative examples

**Pretrained failures** (generates news loops, not answers):

| Input (transliterated) | Gold | Prediction |
|------------------------|------|-----------|
| `kaala ki gati 16 km/h, riya 66 km/h. kaun badaa?` | riya | `2x = 16 kimi/h \| 2x = 16...` (loop) |
| `ram ka vajan > kursii > aam. kaun kam?` | aam | `ram ka vajan kursii se adhik hai...` (repeat) |

**Finetuned successes -- test\_seen (98.7%)**:

| Input (transliterated) | Gold | Prediction |
|------------------------|------|-----------|
| `kaala ki gati 16... riya 66... kaun badaa?` | riya | **riya** |
| `ram > kursii > aam. kaun kam?` | aam | **aam** |
| `naashpaatii > kaala > gharii. kya naashpaatii > gharii?` | haan | **haan** |

**Finetuned failures -- test\_seen (1.3%, close-value pairs)**:

| Input (transliterated) | Gold | Prediction | Margin |
|------------------------|------|-----------|--------|
| `vikash 77 ru, giitaa 80 ru. kaun adhik?` | giitaa | vikash | 3 |
| `ramesh 57 saal, suresh 54 saal. kaun aage?` | ramesh | suresh | 3 |

**Finetuned failures -- test\_unseen\_wording SF3 (answer-format mismatch)**:

| Input (transliterated) | Gold | Prediction | Failure |
|------------------------|------|-----------|---------|
| `bakrii > papiitaa > safed. sabse badaa aur chotaa?` | bakrii aur safed | bakrii | Only first entity |
| `giitaa > shyam > niitaa. sabse badaa aur chotaa?` | giitaa aur niitaa | giitaa | Only first entity |

---

## Deliverable 4 -- Pretrain vs Finetune Attention Comparison

### Attention entropy change -- Model H (key heads)

| Head | Pre-FT | Post-FT | Delta | Interpretation |
|------|--------|--------|-------|----------------|
| L02H5 | 1.661 | 1.233 | -0.428 | Sharpened -> entity extraction |
| L04H1 | 0.345 | 0.779 | +0.434 | Diffused -> distributes context over chain |
| L00H0 | 2.122 | 2.132 | +0.010 | Unchanged -- early layer preserved |
| L01H5 | 1.849 | 1.722 | -0.128 | Mild sharpening |
| L03H0 | 0.068 | 0.255 | +0.187 | Sharp pretrain head diffuses post-FT |

Full CSV: [`report/attention/hindi/attention_entropy.csv`](report/attention/hindi/attention_entropy.csv)  
Bhojpuri: [`report/attention/bhojpuri/attention_entropy.csv`](report/attention/bhojpuri/attention_entropy.csv)

### Attention distance change -- Model H (all layers shift more local)

| Layer | Pre-FT | Post-FT | Delta |
|-------|--------|--------|-------|
| L00 | 5.49 | 5.45 | -0.04 |
| L02 | 4.73 | 4.42 | -0.32 |
| L04 | 7.34 | 6.26 | -1.09 |
| L05 | 7.58 | 6.89 | -0.68 |
| L06 | 7.37 | 7.06 | -0.31 |

Full CSV: [`report/attention/hindi/attention_distance.csv`](report/attention/hindi/attention_distance.csv)  
Bhojpuri: [`report/attention/bhojpuri/attention_distance.csv`](report/attention/bhojpuri/attention_distance.csv)

### Pretrain entropy + distance heatmaps

Model H entropy (7 layers x 6 heads, 240K steps -- darker = sharper):  
![Model H entropy](report/phase2_attn_entropy_h_240k.png)

Model L entropy (10 layers x 6 heads):  
![Model L entropy](report/phase2_attn_entropy_l.png)

Model H mean attention distance (local->global gradient with depth):  
![Model H distance](report/phase2_attn_distance_h_240k.png)

Model L mean attention distance:  
![Model L distance](report/phase2_attn_distance_l.png)

### Pre vs post-FT heatmaps -- Model H (7 layers, left=pre, right=FT)

**L00** -- early layer, broad context, barely changes after FT  
![H L00](report/attention/hindi/attn_layer_00.png)

**L01**  
![H L01](report/attention/hindi/attn_layer_01.png)

**L02** -- H5 sharpens most (-0.43 nats)  
![H L02](report/attention/hindi/attn_layer_02.png)

**L03** -- H0 was sharp (0.07), diffuses post-FT  
![H L03](report/attention/hindi/attn_layer_03.png)

**L04** -- H1 diffuses most (+0.43), largest distance drop (-1.09)  
![H L04](report/attention/hindi/attn_layer_04.png)

**L05** -- distance narrows -0.68  
![H L05](report/attention/hindi/attn_layer_05.png)

**L06** -- final layer  
![H L06](report/attention/hindi/attn_layer_06.png)

### Pre vs post-FT heatmaps -- Model L (10 layers, left=pre, right=FT)

**L00** -- early layer, preserved  
![L L00](report/attention/bhojpuri/attn_layer_00.png)

**L01**  
![L L01](report/attention/bhojpuri/attn_layer_01.png)

**L02**  
![L L02](report/attention/bhojpuri/attn_layer_02.png)

**L03**  
![L L03](report/attention/bhojpuri/attn_layer_03.png)

**L04** -- mid-depth, sharpens locally post-FT  
![L L04](report/attention/bhojpuri/attn_layer_04.png)

**L05** -- H1 was sharpest pretrained head (entropy 0.060)  
![L L05](report/attention/bhojpuri/attn_layer_05.png)

**L06**  
![L L06](report/attention/bhojpuri/attn_layer_06.png)

**L07**  
![L L07](report/attention/bhojpuri/attn_layer_07.png)

**L08**  
![L L08](report/attention/bhojpuri/attn_layer_08.png)

**L09** -- final layer, long-range lookup  
![L L09](report/attention/bhojpuri/attn_layer_09.png)

---

## Deliverable 5 -- Final Comparison Tables and Error Analysis

### Cross-phase comparison

| Metric | Model H (Hindi) | Model L (Bhojpuri) |
|--------|----------------|-------------------|
| Parameters | 24.83M | 23.99M |
| Train tokens | ~645M | ~488M |
| Pretrain PPL (240K) | 25.87 | 31.69 |
| Pretrain BPB | 0.3653 | 0.4305 |
| Distinct-2 (temp=1.0) | 0.904 | 0.858 |
| FT acc -- test\_seen | 98.7% | **99.5%** |
| FT acc -- unseen\_ent | 78.0% | **90.0%** |
| FT acc -- unseen\_wording | 13.7% | **35.5%** |
| Generalisation gap (seen->ent) | 20.7 pp | **9.5 pp** |
| Generalisation gap (seen->wrd) | 85.0 pp | **64.0 pp** |

Model H is better at raw language modelling. Model L generalises better on all three reasoning splits despite weaker pretraining -- smaller vocab keeps reasoning keywords as single tokens, less surface-form variation in Bhojpuri, smoother FT adaptation.

### Error analysis

| Error type | Model | Rate | Root cause |
|-----------|-------|------|-----------|
| Close-value reversal | H | 1.3% (test\_seen) | Values differ by <=3; surface pattern matching, not magnitude reasoning |
| SF3 answer-format mismatch | H+L | 86% / 65% (unseen\_wording) | SF3 accidentally changed answer from single entity to `X aur Y` -- format never in training |
| Off-target token for new entity | H | ~5% (unseen\_ent) | New entity names tokenise differently, disrupting attention over comparison keywords |
| Hindi leakage in Bhojpuri output | L | Qualitative | 74% MT training data causes Hindi sentence patterns to appear occasionally |

---

## Deliverable 6 -- Complete Final Report and Reproducibility Instructions

### Report files

| File | Description |
|------|-------------|
| [`report/final_report.pdf`](report/final_report.pdf) | **Consolidated 8-page PDF -- submit this** |
| [`report/final_report.tex`](report/final_report.tex) | LaTeX source |
| [`report/assignment_report_phase-3.md`](report/assignment_report_phase-3.md) | Phase 3 detailed markdown report with all tables, CSVs, heatmaps |
| [`README_allphase.md`](README_allphase.md) | Phase 1+2+3 combined results and Drive links |

### Prerequisites

- Google account with Drive access
- Pretrained checkpoints on Drive (Phase 2 output):
  - `checkpoints/model_h/ckpt_step_0240000.pt`
  - `checkpoints/model_l/ckpt_step_0240000.pt`
- Tokenizer files on Drive:
  - `hindi/tokenizer/sp_bpe/tokenizer_hindi.model`
  - `bhojpuri/tokenizer/sp_bpe/tokenizer_bhojpuri.model`

All available in the [shared Drive folder](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing).

---

### Step 1 -- Generate reasoning datasets (local, no GPU)

```bash
python scripts/generate_reasoning_hindi.py
python scripts/generate_reasoning_bhojpuri.py
```

Writes 5 `.jsonl` files under `hindi/data/reasoning/` and `bhojpuri/data/reasoning/`. Skip if already present.

---

### Step 2 -- Upload project to Google Drive

Upload the entire `lma-project/` folder to `MyDrive/lma-project/`.

---

### Step 3 -- Open Colab notebook and set runtime

| Model | Notebook | Link |
|-------|----------|------|
| Model H | `phase3_hindi_colab.ipynb` | [Open in Colab](https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj) |
| Model L | `phase3_bhojpuri_colab.ipynb` | [Open in Colab](https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z) |

`Runtime -> Change runtime type -> T4 GPU -> Save`

---

### Step 4 -- Mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir('/content/drive/MyDrive/lma-project')
```

---

### Step 5 -- Run finetuning

```bash
!python scripts/finetune.py configs/finetune_h.yaml   # Model H
!python scripts/finetune.py configs/finetune_l.yaml   # Model L
```

- Loads `ckpt_step_0240000.pt`; formats examples as `[BOS] input | output [EOS]`; masks input tokens
- Trains 4,000 steps, saves every 500 steps to `checkpoints/model_{h,l}_ft/`
- Auto-resumes from latest checkpoint on reconnect

---

### Step 6 -- Evaluate

```python
import subprocess
subprocess.run([
    'python', 'scripts/evaluate_reasoning.py',
    '--config',       'configs/finetune_h.yaml',
    '--pre_ckpt',     'checkpoints/model_h/ckpt_step_0240000.pt',
    '--ft_ckpt',      'checkpoints/model_h_ft/ft_step_0004000.pt',
    '--pretrain_val', 'hindi/data/processed/val.txt',
], check=True)
# Repeat with finetune_l.yaml + model_l paths for Bhojpuri
```

Outputs: accuracy table to stdout + `checkpoints/model_h_ft/eval_results.json`.

---

### Step 7 -- Attention analysis

```bash
!python scripts/attention_compare.py \
    --config     configs/finetune_h.yaml \
    --pre_ckpt   checkpoints/model_h/ckpt_step_0240000.pt \
    --ft_ckpt    checkpoints/model_h_ft/ft_step_0004000.pt \
    --output_dir report/attention/hindi/

!python scripts/attention_compare.py \
    --config     configs/finetune_l.yaml \
    --pre_ckpt   checkpoints/model_l/ckpt_step_0240000.pt \
    --ft_ckpt    checkpoints/model_l_ft/ft_step_0004000.pt \
    --output_dir report/attention/bhojpuri/
```

Outputs per language: `attn_layer_NN.png` for each layer, `attention_entropy.csv`, `attention_distance.csv`.  
Already committed -- only re-run to regenerate with a different probe prompt.

---

### Troubleshooting

| Error | Fix |
|-------|-----|
| `FileNotFoundError: ckpt_step_0240000.pt` | Download pretrained checkpoint from Drive (Step 2) |
| `FileNotFoundError: tokenizer_hindi.model` | Upload tokenizer from Drive (Step 2) |
| `CUDA out of memory` | Reduce `batch_size` in yaml from 16 to 8 |
| Session disconnects mid-FT | Re-run Step 5 -- `finetune.py` auto-resumes from latest checkpoint |
| Devanagari shows as boxes in heatmaps | Run font-setup cell first (installs Noto Devanagari) |

---

## File Checklist

| File | Deliverable | Status |
|------|------------|--------|
| `scripts/generate_reasoning_hindi.py` | 1 | [x] |
| `scripts/generate_reasoning_bhojpuri.py` | 1 | [x] |
| `scripts/finetune.py` | 1 | [x] |
| `scripts/evaluate_reasoning.py` | 1 | [x] |
| `scripts/attention_compare.py` | 4 | [x] |
| `configs/finetune_h.yaml` | 1 | [x] |
| `configs/finetune_l.yaml` | 1 | [x] |
| `hindi/data/reasoning/` (5 files) | 1 | [x] |
| `bhojpuri/data/reasoning/` (5 files) | 1 | [x] |
| `checkpoints/model_h_ft/ft_step_0004000.pt` on Drive | 2 | [x] |
| `checkpoints/model_l_ft/ft_step_0004000.pt` on Drive | 2 | [x] |
| `checkpoints/model_h_ft/eval_results.json` on Drive | 3 | [x] |
| `checkpoints/model_l_ft/eval_results.json` on Drive | 3 | [x] |
| `report/attention/hindi/` (7 PNGs + 2 CSVs) | 4 | [x] |
| `report/attention/bhojpuri/` (10 PNGs + 2 CSVs) | 4 | [x] |
| `report/assignment_report_phase-3.md` | 3, 4, 5 | [x] |
| `report/final_report.pdf` | 6 | [x] |
| `phase3_hindi_colab.ipynb` | 6 | [x] |
| `phase3_bhojpuri_colab.ipynb` | 6 | [x] |
