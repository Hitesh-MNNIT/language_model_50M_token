# LMA Individual Project — Monolingual Transformer LMs

**Language Models and Agents — Monsoon 2026**

Building and Analyzing Monolingual Transformer LMs in Two Indian Languages.

| Model | Language | Script | Vocab | Tier |
|-------|----------|--------|-------|------|
| Model H | Hindi | Devanagari | 32,000 | Higher-resource |
| Model L | Bhojpuri | Devanagari | 16,000 | Lower-resource |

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

## Quick Start — Running the Notebook

### Requirements

- Python 3.10+ (3.10.x recommended to match vendored packages)
- No internet required — all packages are vendored in `pylibs/`
- Data files must be downloaded separately (see [Google Drive Links](#google-drive-links))

---

### Step 1 — Clone the repository

**Linux / macOS:**
```bash
git clone <repo-url> individual-project-Hitesh-MNNIT
cd individual-project-Hitesh-MNNIT
```

**Windows (Command Prompt or PowerShell):**
```bat
git clone <repo-url> individual-project-Hitesh-MNNIT
cd individual-project-Hitesh-MNNIT
```

---

### Step 2 — Set the PYTHONPATH to vendored packages

All dependencies are in the `pylibs/` folder (one level above `individual-project-Hitesh-MNNIT/`). Set `PYTHONPATH` so Python finds them without `pip install`.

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
individual-project-Hitesh-MNNIT/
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
# From inside individual-project-Hitesh-MNNIT/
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
cd individual-project-Hitesh-MNNIT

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
cd individual-project-Hitesh-MNNIT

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
| `ModuleNotFoundError: No module named 'torch'` | PyTorch is NOT in pylibs — Phase 2 model training runs on Google Colab (free GPU). Phase 1 notebook does not need PyTorch. |
| `FileNotFoundError: train.txt` | Download processed splits from Google Drive (Step 3) or run preprocessing (Step 5) |
| `FileNotFoundError: tokenizer_hindi.model` | sp_bpe / sp_unigram tokenizer not trained yet — run Step 5 or download from Drive |
| `jupyter: command not found` | Use `python3 -m jupyter` (not bare `jupyter`) |
| Port 8888 in use (Windows) | `python -m jupyter lab --port 8889 phase1_pipeline.ipynb` |
| Notebook shows garbled Devanagari | Open in JupyterLab (not classic Notebook); ensure browser uses UTF-8 |

---

## Repository Structure

```
individual-project-Hitesh-MNNIT/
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
    assignment_report_v3.md  # Phase 1 full report (corpus + tokenizer analysis)
    assignment_report_v2.md  # Previous version
    *.png                    # Plots and visualizations
pylibs/                      # Vendored Python packages (no pip install needed)
```

---

## Google Drive Links

*(Upload large artifacts after Phase 1 submission — datasets, tokenizers, checkpoints)*

**Phase 1 — Data & Tokenizers**

Hindi:
- Hindi raw corpora: [Google Drive](https://drive.google.com/drive/folders/1ZtlJ0jt8cLzY6jIweY1BDJ18Bkqop-Iy)
- Hindi manual data: [Google Drive](https://drive.google.com/drive/folders/1dmHUYUCQZju4I5oafLBAYc5SuhvYW-Mi)
- Hindi processed splits (train 5.57 GB / val 56 MB / test 57 MB): [Google Drive](https://drive.google.com/drive/folders/1yDA9GxJ428d48vJa35AHyvbuPqr1e07r)
- Hindi tokenizers — all 4 modes (bytelevel, metaspace, sp_bpe, sp_unigram): TBD

Bhojpuri:
- Bhojpuri raw corpora: [Google Drive](https://drive.google.com/drive/folders/1LyygqfL3sYp7Y-RR2_piVtFVc2c7cJa2)
- Bhojpuri manual data: [Google Drive](https://drive.google.com/drive/folders/1NQ60eAB4y2gas6ML_FyXKsPUqJ1DCm9O)
- Bhojpuri processed splits (train 4.2 GB / val 40 MB / test 41 MB): [Google Drive](https://drive.google.com/drive/folders/1JOE37JZvNFhQfuxuYVNu5N_WigTG1hwG)
- Bhojpuri synthetic data (`synth_hindi_to_bhojpuri.txt`, 3.1 GB): TBD
- Bhojpuri tokenizers — bytelevel, metaspace, sp_bpe (sp_unigram pending): TBD

**Phase 2 — Model Checkpoints** *(to be filled after Phase 2)*
- Hindi pretrained checkpoint (Model H, ~25M params): TBD
- Bhojpuri pretrained checkpoint (Model L, ~25M params): TBD

**Phase 3 — Finetuned Checkpoints** *(to be filled after Phase 3)*
- Hindi finetuned checkpoint: TBD
- Bhojpuri finetuned checkpoint: TBD

---

## Phase Branches

| Phase | Branch | Deadline | Content |
|-------|--------|----------|---------|
| Phase 1 | `phase-1` | 19 Aug 2026 | Data collection, preprocessing, BPE tokenizer |
| Phase 2 | `phase-2` | 5 Sep 2026 | Transformer model, training, evaluation |
| Phase 3 | `phase-3` | 16 Sep 2026 | Finetuning, attention analysis, final report |

