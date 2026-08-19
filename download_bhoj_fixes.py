#!/usr/bin/env python3
"""Fix downloads for: xnli (use test split) and karya (non-streaming fallback)."""

import os, json, unicodedata
from pathlib import Path

_MS = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_MS / '.hf_cache'))
os.environ.setdefault("HF_DATASETS_CACHE", str(_MS / '.hf_cache' / 'datasets'))

from datasets import load_dataset

RAW_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'raw')

def is_devanagari_char(ch):
    try:
        return "DEVANAGARI" in unicodedata.name(ch, "")
    except:
        return False

def passes_filter(text):
    if not text or len(text) < 20:
        return False
    deva_count = sum(1 for ch in text if is_devanagari_char(ch))
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha == 0:
        return False
    return (deva_count / total_alpha) >= 0.25

def save_texts(texts, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        for t in texts:
            t = t.strip()
            if t:
                f.write(t + "\n")

# Load existing stats
stats_path = os.path.join(RAW_DIR, "new_datasets_stats.json")
with open(stats_path) as f:
    stats = json.load(f)

# -----------------------------------------------------------------------
# 5. Harsit/xnli2.0_bhojpuri — use split='test'
# -----------------------------------------------------------------------
print("\n" + "="*60)
print("5. Harsit/xnli2.0_bhojpuri (split=test)")
print("="*60)
try:
    ds = load_dataset("Harsit/xnli2.0_bhojpuri", split="test", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    texts = []
    for ex in ds:
        for col in ["premise", "hypothesis", "sentence1", "sentence2"]:
            t = str(ex.get(col, "") or "").strip()
            if passes_filter(t):
                texts.append(t)

    outpath = os.path.join(RAW_DIR, "bhojpuri_xnli.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["bhojpuri_xnli"] = {"docs": len(texts), "chars": char_count, "split": "test"}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["bhojpuri_xnli"] = {"error": str(e)}

# -----------------------------------------------------------------------
# 4. 1rsh/translate-bhojpuri-hi-karya — explore dataset info first
# -----------------------------------------------------------------------
print("\n" + "="*60)
print("4. 1rsh/translate-bhojpuri-hi-karya — exploring")
print("="*60)
try:
    # Try non-streaming load with ignore_verifications
    ds_info = load_dataset("1rsh/translate-bhojpuri-hi-karya", streaming=True)
    print("  Available splits:", list(ds_info.keys()) if hasattr(ds_info, 'keys') else type(ds_info))

    # Try first split
    split_name = "train"
    if hasattr(ds_info, 'keys'):
        splits = list(ds_info.keys())
        print("  Splits:", splits)
        split_name = splits[0]

    ds = ds_info[split_name] if hasattr(ds_info, 'keys') else ds_info
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    text_col = None
    for col in ["bhojpuri", "Bhojpuri", "bho", "source", "src", "text", "sentence"]:
        if col in first:
            text_col = col
            break
    if text_col is None:
        if "translation" in first and isinstance(first["translation"], dict):
            trans = first["translation"]
            print("  Translation keys:", list(trans.keys()))
            for k in trans:
                if "bho" in k.lower() or "bhoj" in k.lower():
                    text_col = ("translation", k)
                    break
    if text_col is None:
        text_col = list(first.keys())[0]
    print(f"  Using column: {text_col}")

    texts = []
    for ex in ds:
        if isinstance(text_col, tuple):
            t = str((ex.get(text_col[0], {}) or {}).get(text_col[1], "") or "").strip()
        else:
            t = str(ex.get(text_col, "") or "").strip()
        if passes_filter(t):
            texts.append(t)

    outpath = os.path.join(RAW_DIR, "bhojpuri_karya.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["bhojpuri_karya"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    # Try alternate approach: load without streaming
    try:
        print("  Trying without streaming...")
        ds = load_dataset("1rsh/translate-bhojpuri-hi-karya", split="train")
        first = ds[0]
        print("  Columns:", list(first.keys()))

        texts = []
        for ex in ds:
            for col in ["bhojpuri", "Bhojpuri", "bho", "source", "src", "text"]:
                t = str(ex.get(col, "") or "").strip()
                if passes_filter(t):
                    texts.append(t)
                    break

        outpath = os.path.join(RAW_DIR, "bhojpuri_karya.txt")
        save_texts(texts, outpath)
        char_count = sum(len(t) for t in texts)
        print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
        stats["bhojpuri_karya"] = {"docs": len(texts), "chars": char_count}
    except Exception as e2:
        print(f"  Also failed without streaming: {e2}")
        stats["bhojpuri_karya"] = {"error": f"streaming: {e}; non-streaming: {e2}"}

# Save updated stats
with open(stats_path, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(f"\nUpdated stats saved to {stats_path}")
print(json.dumps(stats, indent=2, ensure_ascii=False))
