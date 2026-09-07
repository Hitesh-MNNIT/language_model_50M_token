# LMA Individual Project — Monolingual Transformer LMs

**Language Models and Agents — Monsoon 2026**

Building and Analyzing Monolingual Transformer LMs in Two Indian Languages.

| Model | Language | Script | Vocab | Tier |
|-------|----------|--------|-------|------|
| Model H | Hindi | Devanagari | 32,000 | Higher-resource |
| Model L | Bhojpuri | Devanagari | 16,000 | Lower-resource |

---

## Phase Branches

| Phase | Branch | Deadline | Content |
|-------|--------|----------|---------|
| Phase 1 | `phase-1` | 19 Aug 2026 | Data collection, preprocessing, BPE tokenizer |
| Phase 2 | `phase-2` | 5 Sep 2026 | Transformer model, training, evaluation |
| Phase 3 | `phase-3` | 16 Sep 2026 | Finetuning, attention analysis, final report |

---

## Repository Structure

```
lma-project/
  README.md                  # this file — setup + results + reproduction steps
  phase1_pipeline.ipynb      # Phase 1 main notebook (entry point)
  check_tokens.py            # quick token count verification
  scripts/
    train_tokenizer.py       # BPE/Unigram tokenizer training — HFTokenizer + SPTokenizer
    hindi_to_bhojpuri.py     # Rule-based Hindi→Bhojpuri synthetic data generation
    dict_translate_hindi_bhojpuri.py  # Dict-based translation helper
  hindi/
    data/
      raw/                   # Downloaded Hindi corpora (gitignored — download from Drive)
      manual/                # Hand-collected Hindi text (gitignored — download from Drive)
      processed/             # train.txt, val.txt, test.txt (gitignored — download from Drive)
        corpus_stats_v5.json # Preprocessing stats (committed)
      process.py             # Hindi preprocessing script (15 workers, 645M tokens)
    tokenizer/
      bytelevel/             # tokenizer_hindi.json
      metaspace/             # tokenizer_hindi.json  ← recommended for Phase 2
      sp_bpe/                # tokenizer_hindi.model
      sp_unigram/            # tokenizer_hindi.model
  bhojpuri/
    data/
      raw/                   # Downloaded Bhojpuri corpora (gitignored — download from Drive)
      manual/                # Hand-collected Bhojpuri text (gitignored — download from Drive)
      synth/                 # synth_hindi_to_bhojpuri.txt, 3.1 GB (gitignored — download from Drive)
      processed/             # train.txt, val.txt, test.txt (gitignored — download from Drive)
        corpus_stats.json    # Preprocessing stats (committed)
      process.py             # Bhojpuri preprocessing script
    tokenizer/
      bytelevel/             # tokenizer_bhojpuri.json
      metaspace/             # tokenizer_bhojpuri.json  ← recommended for Phase 2
      sp_bpe/                # tokenizer_bhojpuri.model
      sp_unigram/            # (pending retrain)
  report/
    assignment_report_v3.md        # Phase 1 full report (corpus + tokenizer analysis)
    assignment_report_phase-2.md   # Phase 2 full report
    *.png                          # Plots and visualizations
pylibs/                      # Vendored Python packages (no pip install needed)
```

---

## Google Drive Links

**Phase 1 — Data & Tokenizers**
- Hindi processed splits (train 5.57 GB / val 56 MB / test 57 MB): TBD
- Bhojpuri processed splits (train 4.2 GB / val 40 MB / test 41 MB): TBD
- Bhojpuri synthetic data (`synth_hindi_to_bhojpuri.txt`, 3.1 GB): TBD
- Hindi tokenizers — all 4 modes (bytelevel, metaspace, sp_bpe, sp_unigram): TBD
- Bhojpuri tokenizers — bytelevel, metaspace, sp_bpe (sp_unigram pending): TBD

**Phase 2 — Model Checkpoints & Colab Notebooks**
- Shared Drive folder (checkpoints + data + notebooks): [LMA Project Drive](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing)
- Hindi Colab notebook (Model H training): [Open in Colab](https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj)
- Bhojpuri Colab notebook (Model L training): [Open in Colab](https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z)
- Model H final checkpoint (240K steps, ~287 MB): [`checkpoints/model_h/`](https://drive.google.com/drive/folders/1Pt4rPsMQT8RCMAIkCd-_4WfrG_fRL6Z5)
- Model L final checkpoint (240K steps, ~283 MB): [`checkpoints/model_l/`](https://drive.google.com/drive/folders/1Q5bv7x2bhj3Fq9wBuv4iribDUec0xWxQ)

**Phase 3 — Finetuned Checkpoints** *(to be filled after Phase 3)*
- Hindi finetuned checkpoint: TBD
- Bhojpuri finetuned checkpoint: TBD

---

## Phase 1 — Setup & Running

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

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bat
REM Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

### Step 3 — Download data from Google Drive

Download the data archives from the [Google Drive Links](#google-drive-links) above and extract them into the correct folders:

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

> **Note:** Preprocessing takes 30–60 minutes per language (15 parallel workers). Each tokenizer takes 10–30 minutes.

---

## Phase 1 Results (Data + Tokenizer)

### Corpus

| Language | Clean Docs | Tokens (est.) | Manual% | train.txt | val/test |
|----------|-----------|---------------|---------|-----------|---------|
| Hindi | 2,724,733 | 645M | 24.61% ✓ | 5.57 GB | 56.4 / 56.8 MB |
| Bhojpuri | 3,447,374 | 488M | 2.57% | 4.20 GB | 40.3 / 40.8 MB |

Bhojpuri token composition: manual 2.57% · downloaded 24.08% · synthetic (Hindi→Bhojpuri) 74.05%.  
Split: 98 / 1 / 1 train / val / test — hash-based, seed 42.

### Tokenizers (4 algorithms per language)

| Language | Algorithm | Fertility | Vocab Used | Vocab Util | Status |
|----------|-----------|-----------|-----------|------------|--------|
| Hindi | bytelevel | 1.615 | 6,433 / 32K | 20.1% | ✓ |
| Hindi | metaspace | 4.367 | 16,748 / 32K | 52.3% | ✓ |
| Hindi | sp_bpe | 4.091 | 17,253 / 32K | 53.9% | ✓ |
| Hindi | sp_unigram | 4.117 | 17,025 / 32K | 53.2% | ✓ |
| Bhojpuri | bytelevel | 1.600 | 6,498 / 16K | 40.6% | ✓ |
| Bhojpuri | metaspace | 3.947 | 12,502 / 16K | 78.1% | ✓ |
| Bhojpuri | sp_bpe | 3.901 | 13,838 / 16K | 86.5% | ✓ |
| Bhojpuri | sp_unigram | — | — | — | pending retrain |

UNK rate: 0.000% for all trained tokenizers. **Recommended for Phase 2: metaspace** (highest fertility + entropy ratio).

See [`report/assignment_report_v3.md`](report/assignment_report_v3.md) for full analysis.

---

## Phase 2 — Running on Google Colab

Phase 2 training requires a GPU. The notebooks are designed for Google Colab free tier (Tesla T4).

### Prerequisites

- Google account with Google Drive access
- Phase 1 tokenizer and data files already on your Drive (see [Google Drive Links](#google-drive-links))

---

### Step A — Open the Colab notebook

Open the notebook for your target language:

- **Hindi (Model H):** [https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj](https://colab.research.google.com/drive/1eSTREIIRuSBjF6rGuqLPtDck2TTwnIjj)
- **Bhojpuri (Model L):** [https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z](https://colab.research.google.com/drive/1PFE8RCUJczdmJOqD6E5AKXuAsDr6JN7z)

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

Download tokenizer files from the [shared Google Drive folder](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing) and copy them into the paths above.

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

1. Re-open the notebook and re-run Steps B–E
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
| Model H 120K | [`checkpoints/model_h/ckpt_step_0120000.pt`](https://drive.google.com/drive/folders/1Pt4rPsMQT8RCMAIkCd-_4WfrG_fRL6Z5) | ~287 MB |
| Model H 240K | [`checkpoints/model_h/ckpt_step_0240000.pt`](https://drive.google.com/drive/folders/1Pt4rPsMQT8RCMAIkCd-_4WfrG_fRL6Z5) | ~287 MB |
| Model L 120K | [`checkpoints/model_l/ckpt_step_0120000.pt`](https://drive.google.com/drive/folders/1Q5bv7x2bhj3Fq9wBuv4iribDUec0xWxQ) | ~283 MB |
| Model L 240K | [`checkpoints/model_l/ckpt_step_0240000.pt`](https://drive.google.com/drive/folders/1Q5bv7x2bhj3Fq9wBuv4iribDUec0xWxQ) | ~283 MB |

Each `.pt` file contains `model_state_dict`, `optimizer_state_dict`, `step`, and `config`.

---

## Phase 2 Results (Model + Training + Eval)

### Models

| Model | Layers | Vocab | Params | Hardware |
|-------|--------|-------|--------|----------|
| Model H (Hindi) | 7 | 32K | 24.83M | Google Colab T4 |
| Model L (Bhojpuri) | 10 | 16K | 23.99M | Google Colab T4 |

Architecture: decoder-only GPT-style, d_model=384, 6 heads, d_ff=1536, seq_len=256, pre-norm, weight-tied embeddings.

### Training

| Setting | Model H | Model L |
|---------|---------|---------|
| Steps | 240,000 | 240,000 |
| Epochs | ~3.6 | ~4.5 |
| Total tokens seen | ~1.97B | ~1.97B |
| Final val loss | 3.2529 | 3.4561 |
| Final PPL | 25.87 | 31.69 |
| Final BPB | 0.3653 | 0.4305 |

See [`report/assignment_report_phase-2.md`](report/assignment_report_phase-2.md) for full analysis.

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'tokenizers'` | `PYTHONPATH` not set — redo Step 2 |
| `ModuleNotFoundError: No module named 'sentencepiece'` | `PYTHONPATH` not set — sentencepiece is in `pylibs/` |
| `ModuleNotFoundError: No module named 'torch'` | PyTorch is NOT in pylibs — Phase 2 model training runs on Google Colab (free GPU). Phase 1 notebook does not need PyTorch. |
| `FileNotFoundError: train.txt` | Download processed splits from Google Drive (Step 3) or run preprocessing (Step 5) |
| `FileNotFoundError: tokenizer_hindi.model` | sp_bpe / sp_unigram tokenizer not trained yet — run Step 5 or download from Drive |
| `jupyter: command not found` | Use `python3 -m jupyter` (not bare `jupyter`) |
| Port 8888 in use (Windows) | `python -m jupyter lab --port 8889 phase1_pipeline.ipynb` |
| Notebook shows garbled Devanagari | Open in JupyterLab (not classic Notebook); ensure browser uses UTF-8 |
