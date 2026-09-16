# LMA Individual Project — Monolingual Transformer LMs

**Language Models and Agents — Monsoon 2026**  
**Author:** Hitesh Kumar (hitesh.k@research.iiit.ac.in)

Building and Analyzing Monolingual Transformer LMs in Two Indian Languages.

| Model | Language | Script | Vocab | Tier |
|-------|----------|--------|-------|------|
| Model H | Hindi | Devanagari | 32,000 | Higher-resource |
| Model L | Bhojpuri | Devanagari | 16,000 | Lower-resource |

---

## Reports

| Phase | Report | Format | Description |
|-------|--------|--------|-------------|
| All phases | [`report/final_report.pdf`](report/final_report.pdf) | PDF | **Consolidated 8-page report — submit this** |
| All phases | [`report/final_report.tex`](report/final_report.tex) | LaTeX | Source for the PDF |
| Phase 1 | [`report/assignment_report_v3.md`](report/assignment_report_v3.md) | Markdown | Data pipeline, tokenizer comparison, corpus stats |
| Phase 1 (earlier drafts) | [`report/assignment_report_v2.md`](report/assignment_report_v2.md) · [`report/assignment_report.md`](report/assignment_report.md) | Markdown | Prior Phase 1 drafts |
| Phase 2 | [`report/assignment_report_phase-2.md`](report/assignment_report_phase-2.md) | Markdown | Architecture, training curves, generation quality, attention heatmaps |
| Phase 3 | [`report/assignment_report_phase-3.md`](report/assignment_report_phase-3.md) | Markdown | SFT results, reasoning accuracy, attention analysis, qualitative examples |
| Phase 2 (supplementary) | [`report/phase2_cpu_report.md`](report/phase2_cpu_report.md) · [`report/phase2_qa.md`](report/phase2_qa.md) · [`report/phase2_qa_2.md`](report/phase2_qa_2.md) | Markdown | CPU profiling, Q&A notes |
| Phase 3 (detail) | [`report/in_detail.md`](report/in_detail.md) | Markdown | Extended Phase 3 detail notes |

---

## All-Phase Summary

| Metric | Model H (Hindi) | Model L (Bhojpuri) |
|--------|----------------|-------------------|
| Parameters | 24.83M | 23.99M |
| Train tokens | ~645M | ~488M |
| Pretrain PPL (240K steps) | 25.87 | 31.69 |
| Pretrain BPB | 0.3653 | 0.4305 |
| Distinct-2 (temp=1.0) | 0.904 | 0.858 |
| FT acc — test\_seen | 98.7% | **99.5%** |
| FT acc — unseen\_ent | 78.0% | **90.0%** |
| FT acc — unseen\_wording | 13.7% | **35.5%** |
| Generalisation gap (seen→ent) | 20.7 pp | **9.5 pp** |
| Generalisation gap (seen→wrd) | 85.0 pp | **64.0 pp** |

Key finding: Model H is better at raw language modelling; Model L generalises better on all reasoning splits despite weaker pretraining metrics.

---

## Phase 1 Results (Data + Tokenizer)

### Corpus

| Language | Clean Docs | Tokens (est.) | Manual% | train.txt | val/test |
|----------|-----------|---------------|---------|-----------|---------|
| Hindi | 2,724,733 | 645M | 24.61% ✓ | 5.57 GB | 56.4 / 56.8 MB |
| Bhojpuri | 3,447,374 | 488M | 2.57% | 4.20 GB | 40.3 / 40.8 MB |

**Hindi sources (52 files):** 18 auto-downloaded (FineWeb-Edu 5.1GB, C4-Hindi 2.15GB, Sangraha 2.15GB, Hindi Wikipedia 0.63GB, IITB corpus, simple stories, UPSC material, …) + 34 manual (WikiSource 203.6M chars, Hindi Wikipedia manual dump 116.5M, fiction/stories 73.8M, government docs 71.2M, KavitaKosh poetry, court judgments, newspaper articles).

**Bhojpuri sources (180 files):** 13 auto-downloaded (bhojpuri\_saillab 181K docs, bhojpuri\_corpus\_satyam 358K, Bhojpuri Wikipedia 45K, BHLTR monolingual, Glot500, MADLAD, FineWeb-2) + 167 manual (rural women's speech corpus 76K docs, behavioral text 67K, Anjoria literary portal, Jogira, BhojpuriSangam, Sirijan, community sites) + 1 synthetic file (Hindi→Bhojpuri MT, 2.67M docs).

Bhojpuri token composition: manual 2.57% · downloaded 24.08% · synthetic (Hindi→Bhojpuri MT) **74.05%**.  
Split: 98 / 1 / 1 train / val / test — MD5 hash-based, seed 42.

### Tokenizers (4 algorithms per language)

| Language | Algorithm | Fertility | Vocab Used | Vocab Util | Status |
|----------|-----------|-----------|-----------|------------|--------|
| Hindi | bytelevel | 1.615 | 6,433 / 32K | 20.1% | ✓ |
| Hindi | metaspace | 4.367 | 16,748 / 32K | 52.3% | ✓ |
| Hindi | sp\_bpe | 4.091 | 17,253 / 32K | 53.9% | ✓ |
| Hindi | sp\_unigram | 4.117 | 17,025 / 32K | 53.2% | ✓ |
| Bhojpuri | bytelevel | 1.600 | 6,498 / 16K | 40.6% | ✓ |
| Bhojpuri | metaspace | 3.947 | 12,502 / 16K | 78.1% | ✓ |
| Bhojpuri | sp\_bpe | 3.901 | 13,838 / 16K | 86.5% | ✓ |
| Bhojpuri | sp\_unigram | — | — | — | pending retrain |

UNK rate: 0.000% for all trained tokenizers. **Selected for Phase 2: metaspace** (highest fertility + entropy ratio, 2.7× higher than bytelevel for Devanagari).

See [`report/assignment_report_v3.md`](report/assignment_report_v3.md) for full analysis.

---

## Phase 2 Results (Model + Training + Eval)

### Architecture

| Component | Model H (Hindi) | Model L (Bhojpuri) |
|-----------|----------------|-------------------|
| Layers | 7 | 10 |
| Vocab size | 32,000 | 16,000 |
| d\_model | 384 | 384 |
| n\_heads | 6 | 6 |
| d\_ff | 1,536 | 1,536 |
| Seq len | 256 | 256 |
| **Total params** | **24.83M** | **23.99M** |

Decoder-only GPT-style, pre-LayerNorm, GELU activations, learned positional embeddings, weight-tied lm\_head. Model L gets 3 more layers because its 16K vocab saves 6.2M parameters vs Model H's 32K vocab.

### Training

| Setting | Model H | Model L |
|---------|---------|---------|
| Steps | 240,000 | 240,000 |
| Epochs | ~3.6 | ~4.5 |
| Tokens seen | ~1.97B | ~1.97B |
| Final val loss | 3.2529 | 3.4561 |
| Final PPL | 25.87 | 31.69 |
| Final BPB | 0.3653 | 0.4305 |
| Hardware | Tesla T4 (Colab) | Tesla T4 (Colab) |

AdamW (β₁=0.9, β₂=0.95), peak LR 3e-4, cosine schedule with 2K warmup, gradient clip 1.0, batch 32 × seq 256. Training split across two 120K-step Colab sessions — LR-restart spike visible at step ~130K in both loss curves.

### Generation Quality (240K steps)

| Metric | Temp 0.5 | Temp 1.0 | Temp 1.5 |
|--------|---------|---------|---------|
| H Distinct-2 | 0.351 | 0.904 | 0.998 |
| H Rep-4gram | 0.248 | 0.004 | 0.000 |
| L Distinct-2 | 0.490 | 0.858 | 0.987 |
| L Rep-4gram | 0.134 | 0.010 | 0.001 |

Optimal temperature: **1.0** for both models.

### Colab Notebooks

| Model | Notebook | Open in Colab |
|-------|----------|---------------|
| Model H (Hindi) | `phase2_hindi_colab.ipynb` | [Open](https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj) |
| Model L (Bhojpuri) | `phase2_bhojpuri_colab.ipynb` | [Open](https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z) |

See [`report/assignment_report_phase-2.md`](report/assignment_report_phase-2.md) for full analysis.

---

## Phase 3 Results (Finetuning + Reasoning + Attention)

### Reasoning Dataset

Synthetic datasets generated independently per language. Three template types (T1: pairwise, T2: chain, T3: multihop yes/no), four surface forms each (SF0–SF3). SF3 held out as unseen-wording test split.

| Split | Hindi | Bhojpuri |
|-------|-------|---------|
| Train | 15,000 | 15,000 |
| Val | 300 | 200 |
| test\_seen (SF0–SF2, seen entities) | 300 | 200 |
| test\_unseen\_ent (SF0–SF2, held-out entities) | 300 | 200 |
| test\_unseen\_wording (SF3) | 300 | 200 |
| Train entity pool | 80 | 80 |
| Test entity pool | 20 (disjoint) | 20 (disjoint) |

### Finetuning Protocol

SFT from 240K pretrained checkpoints. Format: `[BOS] input | output [EOS]` (separator token id 745). Loss masked to output tokens only (`ignore_index=-100`). Label shift applied correctly: `inputs = full_ids[:-1]`, `labels = labels[1:]`.

| Parameter | Value |
|-----------|-------|
| Learning rate | 5e-6 (cosine, 100 warmup steps) |
| Max steps | 4,000 |
| Batch size | 16 |
| Convergence | ~step 1,000 (val\_loss < 0.2) |

### Evaluation Results

**PPL on pretraining val.txt before/after finetuning:**

| Model | Pre-FT PPL | Post-FT PPL | Δ% |
|-------|-----------|------------|-----|
| Model H | 46.08 | 131.51 | +185% |
| Model L | 40.64 | 55.51 | +37% |

PPL increase is expected — both models adapt to structured reasoning format, away from natural running text.

**Exact-match accuracy (finetuned):**

| Split | Model H | Model L |
|-------|---------|---------|
| test\_seen | 98.7% | **99.5%** |
| test\_unseen\_ent | 78.0% | **90.0%** |
| test\_unseen\_wording | 13.7% | **35.5%** |

Pretrained models: 0% on all splits (generate news loops, no short answer).

**Error analysis:**
- test\_seen failures (1.3% for H): all on close-value pairs (57 vs 54, 77 vs 80) — surface pattern matching, not true magnitude comparison
- test\_unseen\_wording failures (86.3% for H): SF3 accidentally changed answer format from single entity to two entities (`X aur Y`), which never appeared in SF0–SF2 training — dataset design bug

### Attention Analysis (Post-Finetuning)

After finetuning on T1 probe (22-token prompt), all layers attend more locally. Key changes in Model H:

| Head | Entropy Pre | Entropy FT | Δ | Interpretation |
|------|------------|-----------|---|----------------|
| L02H5 | 1.661 | 1.233 | −0.428 | Sharpened → entity extraction |
| L04H1 | 0.345 | 0.779 | +0.434 | Diffused → context distribution |
| L00H0 | 2.122 | 2.132 | +0.010 | Unchanged (early layer preserved) |

Mean attention distance decreases in all layers (L04: −1.09 tokens, L05: −0.68 tokens) — consistent with short structured inputs (T=22) vs pretrain sequences (T=256).

### Colab Notebooks

| Model | Notebook | Open in Colab |
|-------|----------|---------------|
| Model H (Hindi) | `phase3_hindi_colab.ipynb` | [Open](https://colab.research.google.com/drive/1HdFhQsFszEJFf5GQ2xAKvd9967k9Znxm#scrollTo=t61GRkTQ3lJQ) |
| Model L (Bhojpuri) | `phase3_bhojpuri_colab.ipynb` | [Open](https://colab.research.google.com/drive/1GJZ-_2RMAkvWqDB8ipYsRo6GPNyBgkRg#scrollTo=e5cb73a1) |

See [`report/assignment_report_phase-3.md`](report/assignment_report_phase-3.md) for full analysis.

---

## Running Phase 2 on Google Colab

Phase 2 training requires a GPU. The notebooks are designed for Google Colab free tier (Tesla T4).

### Prerequisites

- Google account with Google Drive access
- Phase 1 tokenizer files already on your Drive (see [Google Drive Links](#google-drive-links))

---

### Step A — Open the Colab notebook

Open the notebook for your target language:

- **Hindi (Model H):** [https://colab.research.google.com/drive/1HdFhQsFszEJFf5GQ2xAKvd9967k9Znxm](https://colab.research.google.com/drive/1HdFhQsFszEJFf5GQ2xAKvd9967k9Znxm#scrollTo=t61GRkTQ3lJQ)
- **Bhojpuri (Model L):** [https://colab.research.google.com/drive/1GJZ-_2RMAkvWqDB8ipYsRo6GPNyBgkRg](https://colab.research.google.com/drive/1GJZ-_2RMAkvWqDB8ipYsRo6GPNyBgkRg#scrollTo=e5cb73a1)

---

### Step B — Set the runtime to GPU

`Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save`

---

### Step C — Mount Google Drive

Run the first cell (or any cell that calls `drive.mount`):

```python
from google.colab import drive
drive.mount('/content/drive')
```

Authorize when the browser popup appears. All checkpoints will be saved to `MyDrive/lma-project/checkpoints/`.

---

### Step D — Upload tokenizer files (first run only)

The notebook expects tokenizer files at a path inside your Drive. Upload them once:

```
MyDrive/lma-project/
  hindi/tokenizer/sp_bpe/tokenizer_hindi.model      ← for Model H
  bhojpuri/tokenizer/sp_bpe/tokenizer_bhojpuri.model ← for Model L
```

Download tokenizer files from the [Google Drive shared folder](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing) and copy them into the paths above.

---

### Step E — Upload processed training data

Upload the preprocessed splits to Drive (large files — do this once):

```
MyDrive/lma-project/
  hindi/data/processed/train.txt    (5.57 GB)
  hindi/data/processed/val.txt
  bhojpuri/data/processed/train.txt (4.2 GB)
  bhojpuri/data/processed/val.txt
```

These are available in the [shared Google Drive folder](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing).

---

### Step F — Run all cells top-to-bottom

Use `Runtime → Run all` or `Shift+Enter` through each cell. The notebook will:

1. Install dependencies (`pip install tokenizers sentencepiece`)
2. Define the model (`CausalSelfAttention`, `TransformerBlock`, `DecoderLM`)
3. Build the dataset and dataloader
4. Train with AdamW + cosine LR schedule, saving a checkpoint every 5,000 steps to Drive
5. Plot training + validation loss curves
6. Run intrinsic evaluation (val loss, PPL, BPB)
7. Generate text samples at temperatures 0, 0.5, 0.8, 1.0, 1.5
8. Compute attention entropy and mean attention distance heatmaps

---

### Step G — Resume from a checkpoint

If the Colab session disconnects (free tier times out after ~4–12 hours), resume training:

1. Re-open the notebook and re-run cells A–E
2. In the training config cell, set `RESUME_FROM` to the last saved checkpoint path:

```python
RESUME_FROM = "/content/drive/MyDrive/lma-project/checkpoints/model_h/ckpt_step_0120000.pt"
# or for Bhojpuri:
RESUME_FROM = "/content/drive/MyDrive/lma-project/checkpoints/model_l/ckpt_step_0120000.pt"
```

3. Run the training cell — it will load weights, optimizer state, and step counter, then continue.

> **Note:** Resuming resets the cosine LR schedule with a short warmup, causing a brief val loss spike (~1–2K steps) before the loss continues downward. This is expected behaviour and was observed in both final runs.

---

### Checkpoints

| Checkpoint | Path on Drive | Size |
|-----------|---------------|------|
| Model H 120K | `checkpoints/model_h/ckpt_step_0120000.pt` | ~287 MB |
| Model H 240K | `checkpoints/model_h/ckpt_step_0240000.pt` | ~287 MB |
| Model L 120K | `checkpoints/model_l/ckpt_step_0120000.pt` | ~283 MB |
| Model L 240K | `checkpoints/model_l/ckpt_step_0240000.pt` | ~283 MB |
| Model H FT 4K | `checkpoints/model_h_ft/ft_step_0004000.pt` | ~287 MB |
| Model L FT 4K | `checkpoints/model_l_ft/ft_step_0004000.pt` | ~283 MB |

Each `.pt` file contains `model_state_dict`, `optimizer_state_dict`, `step`, and `config`.

---

## Quick Start — Running the Notebook

### Requirements

- Python 3.10+ (3.10.x recommended to match vendored packages)
- No internet required — all packages are vendored in `pylibs/`
- Data files must be downloaded separately (see [Google Drive Links](#google-drive-links))

---

### Step 1 — Clone the repository

**Linux / macOS:**
```bash
git clone <repo-url> lma-project
cd lma-project
```

**Windows (Command Prompt or PowerShell):**
```bat
git clone <repo-url> lma-project
cd lma-project
```

---

### Step 2 — Set the PYTHONPATH to vendored packages

All dependencies are in the `pylibs/` folder (one level above `lma-project/`). Set `PYTHONPATH` so Python finds them without `pip install`.

**Linux / macOS (bash/zsh):**
```bash
export PYTHONPATH="/absolute/path/to/pylibs:$PYTHONPATH"
# Example:
export PYTHONPATH="/local/mnt/workspace/khitesh/MS/pylibs:$PYTHONPATH"
```

**Windows (Command Prompt):**
```bat
set PYTHONPATH=C:\path\to\pylibs;%PYTHONPATH%
REM Example:
set PYTHONPATH=C:\Users\yourname\MS\pylibs;%PYTHONPATH%
```

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "C:\path\to\pylibs;" + $env:PYTHONPATH
# Example:
$env:PYTHONPATH = "C:\Users\yourname\MS\pylibs;" + $env:PYTHONPATH
```

> **Tip (Windows):** To avoid setting this every session, add it to System Environment Variables:  
> Control Panel → System → Advanced → Environment Variables → New → `PYTHONPATH` = `C:\path\to\pylibs`

**Alternative — install via pip (if pylibs is not available):**

If you don't have the `pylibs/` folder, install packages directly with pip:

```bash
pip install -r requirements.txt
```

This installs the same pinned versions used in development. A virtual environment is recommended:

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt):**
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

### Step 3 — Download data from Google Drive

Download the data archives from the links below and extract them into the correct folders:

```
lma-project/
  hindi/data/
    raw/          ← hindi raw corpora (18 files)
    processed/    ← train.txt (5.57 GB), val.txt, test.txt
  bhojpuri/data/
    raw/          ← bhojpuri raw corpora (13 files)
    manual/       ← hand-collected bhojpuri text (167 files)
    synth/        ← synth_hindi_to_bhojpuri.txt (3.1 GB)
    processed/    ← train.txt (4.2 GB), val.txt, test.txt
  hindi/tokenizer/
    bytelevel/    ← tokenizer_hindi.json
    metaspace/    ← tokenizer_hindi.json
    sp_bpe/       ← tokenizer_hindi.model
    sp_unigram/   ← tokenizer_hindi.model
  bhojpuri/tokenizer/
    bytelevel/    ← tokenizer_bhojpuri.json
    metaspace/    ← tokenizer_bhojpuri.json
    sp_bpe/       ← tokenizer_bhojpuri.model
```

*(See [Google Drive Links](#google-drive-links) below)*

---

### Step 4 — Launch JupyterLab

**Linux / macOS:**
```bash
# From inside lma-project/
python3 -m jupyter lab phase1_pipeline.ipynb
```

**Windows (Command Prompt):**
```bat
python -m jupyter lab phase1_pipeline.ipynb
```

**Windows (PowerShell):**
```powershell
python -m jupyter lab phase1_pipeline.ipynb
```

This opens JupyterLab in your browser at `http://localhost:8888`. Run cells top-to-bottom (`Shift+Enter`).

---

### Step 5 — (Optional) Re-run preprocessing and tokenizer from scratch

If you want to regenerate processed data from raw files:

**Linux / macOS:**
```bash
cd lma-project

# Hindi preprocessing (reads from hindi/data/raw/ and hindi/data/manual/)
python3 hindi/data/process.py

# Bhojpuri preprocessing (reads from bhojpuri/data/raw/, manual/, synth/)
python3 bhojpuri/data/process.py

# Train all 4 tokenizers — each skips automatically if output already exists
python3 scripts/train_tokenizer.py --language hindi   --mode bytelevel
python3 scripts/train_tokenizer.py --language hindi   --mode metaspace
python3 scripts/train_tokenizer.py --language hindi   --mode sp_bpe
python3 scripts/train_tokenizer.py --language hindi   --mode sp_unigram
python3 scripts/train_tokenizer.py --language bhojpuri --mode bytelevel
python3 scripts/train_tokenizer.py --language bhojpuri --mode metaspace
python3 scripts/train_tokenizer.py --language bhojpuri --mode sp_bpe
python3 scripts/train_tokenizer.py --language bhojpuri --mode sp_unigram
```

**Windows:**
```bat
cd lma-project

python hindi\data\process.py
python bhojpuri\data\process.py

python scripts\train_tokenizer.py --language hindi   --mode bytelevel
python scripts\train_tokenizer.py --language hindi   --mode metaspace
python scripts\train_tokenizer.py --language hindi   --mode sp_bpe
python scripts\train_tokenizer.py --language hindi   --mode sp_unigram
python scripts\train_tokenizer.py --language bhojpuri --mode bytelevel
python scripts\train_tokenizer.py --language bhojpuri --mode metaspace
python scripts\train_tokenizer.py --language bhojpuri --mode sp_bpe
python scripts\train_tokenizer.py --language bhojpuri --mode sp_unigram
```

> **Note:** Preprocessing takes 30–60 minutes per language (15 parallel workers). Each tokenizer takes 10–30 minutes. All 8 tokenizers can also be trained in one pass via the Phase 1 notebook (cells 15–16 for Hindi, cells 16–17 for Bhojpuri) — the notebook skips any tokenizer whose output file already exists.

---

### Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'tokenizers'` | `PYTHONPATH` not set — redo Step 2 |
| `ModuleNotFoundError: No module named 'sentencepiece'` | `PYTHONPATH` not set — sentencepiece is in `pylibs/` |
| `ModuleNotFoundError: No module named 'torch'` | PyTorch is NOT in pylibs — Phase 2/3 training runs on Google Colab (free GPU). Phase 1 notebook does not need PyTorch. |
| `FileNotFoundError: train.txt` | Download processed splits from Google Drive (Step 3) or run preprocessing (Step 5) |
| `FileNotFoundError: tokenizer_hindi.model` | sp_bpe / sp_unigram tokenizer not trained yet — run Step 5 or download from Drive |
| `jupyter: command not found` | Use `python3 -m jupyter` (not bare `jupyter`) |
| Port 8888 in use (Windows) | `python -m jupyter lab --port 8889 phase1_pipeline.ipynb` |
| Notebook shows garbled Devanagari | Open in JupyterLab (not classic Notebook); ensure browser uses UTF-8 |

---

## Repository Structure

```
lma-project/
  README.md                      # this file — setup + all-phase results + reproduction steps
  phase1_pipeline.ipynb          # Phase 1 main notebook
  phase2_hindi_colab.ipynb       # Phase 2 training — Model H (run on Colab)
  phase2_bhojpuri_colab.ipynb    # Phase 2 training — Model L (run on Colab)
  phase3_hindi_colab.ipynb       # Phase 3 finetuning + attention — Model H (run on Colab)
  phase3_bhojpuri_colab.ipynb    # Phase 3 finetuning + attention — Model L (run on Colab)
  check_tokens.py                # quick token count verification
  configs/
    model_h.yaml                 # Model H architecture + training config
    model_l.yaml                 # Model L architecture + training config
    finetune_h.yaml              # Model H finetuning config
    finetune_l.yaml              # Model L finetuning config
  scripts/
    preprocess.py                # shared preprocessing (NFC, script filter, dedup, split)
    train_tokenizer.py           # BPE/Unigram tokenizer training
    model.py                     # CausalSelfAttention, TransformerBlock, DecoderLM
    train.py                     # pretraining loop (AdamW + cosine LR, checkpointing)
    finetune.py                  # SFT loop (masked cross-entropy, label shift)
    evaluate_reasoning.py        # exact-match accuracy on reasoning splits
    attention_compare.py         # pre- vs post-FT attention entropy + distance
    generate_reasoning_h.py      # Hindi reasoning dataset generation (SF0–SF3)
    generate_reasoning_l.py      # Bhojpuri reasoning dataset generation (SF0–SF3)
    hindi_to_bhojpuri.py         # rule-based Hindi→Bhojpuri synthetic translation
  hindi/
    data/
      raw/                       # downloaded Hindi corpora (gitignored — download from Drive)
      manual/                    # hand-collected Hindi text (gitignored)
      processed/                 # train.txt (5.57 GB), val.txt, test.txt (gitignored)
        corpus_stats_v5.json     # preprocessing stats (committed)
      process.py                 # Hindi preprocessing script
    tokenizer/
      metaspace/                 # tokenizer_hindi.json  ← used in Phase 2/3
      sp_bpe/                    # tokenizer_hindi.model
      bytelevel/                 # tokenizer_hindi.json
      sp_unigram/                # tokenizer_hindi.model
    reasoning/                   # generated reasoning dataset (SF0–SF3, all splits)
  bhojpuri/
    data/
      raw/                       # downloaded Bhojpuri corpora (gitignored)
      manual/                    # hand-collected Bhojpuri text (gitignored)
      synth/                     # synth_hindi_to_bhojpuri.txt, 3.1 GB (gitignored)
      processed/                 # train.txt (4.2 GB), val.txt, test.txt (gitignored)
        corpus_stats.json        # preprocessing stats (committed)
      process.py                 # Bhojpuri preprocessing script
    tokenizer/
      metaspace/                 # tokenizer_bhojpuri.json  ← used in Phase 2/3
      sp_bpe/                    # tokenizer_bhojpuri.model
      bytelevel/                 # tokenizer_bhojpuri.json
    reasoning/                   # generated reasoning dataset (SF0–SF3, all splits)
  report/
    final_report.pdf             # consolidated Phase 1+2+3 report (8 pages)
    final_report.tex             # LaTeX source
    assignment_report_v3.md      # Phase 1 detailed report
    assignment_report_phase-2.md # Phase 2 detailed report
    assignment_report_phase-3.md # Phase 3 detailed report
    *.png                        # plots and visualizations
    attention/
      hindi/                     # pre- vs post-FT attention heatmaps (Model H)
      bhojpuri/                  # pre- vs post-FT attention heatmaps (Model L)
pylibs/                          # vendored Python packages (no pip install needed)
```

---

## Google Drive Links

**Shared folder (all artifacts):** [LMA Project Drive](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing)

**Phase 1 — Data & Tokenizers**

| Artifact | Location on Drive | Size |
|----------|------------------|------|
| Hindi processed splits | `hindi/data/processed/` | train 5.57 GB / val 56 MB / test 57 MB |
| Bhojpuri processed splits | `bhojpuri/data/processed/` | train 4.2 GB / val 40 MB / test 41 MB |
| Bhojpuri synthetic data | `bhojpuri/data/synth/` | 3.1 GB |
| Hindi tokenizers (all 4 modes) | `hindi/tokenizer/` | — |
| Bhojpuri tokenizers (bytelevel, metaspace, sp\_bpe) | `bhojpuri/tokenizer/` | — |

**Phase 2 — Pretrained Checkpoints**

| Artifact | Location on Drive | Size |
|----------|------------------|------|
| Model H 120K checkpoint | `checkpoints/model_h/ckpt_step_0120000.pt` | ~287 MB |
| Model H 240K checkpoint | `checkpoints/model_h/ckpt_step_0240000.pt` | ~287 MB |
| Model L 120K checkpoint | `checkpoints/model_l/ckpt_step_0120000.pt` | ~283 MB |
| Model L 240K checkpoint | `checkpoints/model_l/ckpt_step_0240000.pt` | ~283 MB |

**Phase 2 — Colab Notebooks**

- Hindi (Model H): [Open in Colab](https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj)
- Bhojpuri (Model L): [Open in Colab](https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z)

**Phase 3 — Finetuned Checkpoints**

| Artifact | Location on Drive | Size |
|----------|------------------|------|
| Model H FT 4K checkpoint | `checkpoints/model_h_ft/ft_step_0004000.pt` | ~287 MB |
| Model L FT 4K checkpoint | `checkpoints/model_l_ft/ft_step_0004000.pt` | ~283 MB |

**Phase 3 — Colab Notebooks**

- Hindi finetuning (Model H): [Open in Colab](https://colab.research.google.com/drive/1HdFhQsFszEJFf5GQ2xAKvd9967k9Znxm#scrollTo=t61GRkTQ3lJQ)
- Bhojpuri finetuning (Model L): [Open in Colab](https://colab.research.google.com/drive/1GJZ-_2RMAkvWqDB8ipYsRo6GPNyBgkRg#scrollTo=e5cb73a1)

---

## Phase Branches

| Phase | Branch | Deadline | Status | Content |
|-------|--------|----------|--------|---------|
| Phase 1 | `phase-1` | 19 Aug 2026 | ✓ submitted | Data collection, preprocessing, BPE tokenizer |
| Phase 2 | `phase-2` | 5 Sep 2026 | ✓ submitted | Transformer architecture, training 240K steps, intrinsic eval, attention analysis |
| Phase 3 | `phase-3` | 16 Sep 2026 | ✓ submitted | SFT on reasoning dataset, evaluation, post-FT attention analysis, consolidated report |

