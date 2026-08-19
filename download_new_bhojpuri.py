#!/usr/bin/env python3
"""
Download newly discovered Bhojpuri datasets from HuggingFace.
"""

import os
import sys
import json
import unicodedata
from pathlib import Path

_MS = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_MS / '.hf_cache'))
os.environ.setdefault("HF_DATASETS_CACHE", str(_MS / '.hf_cache' / 'datasets'))

from datasets import load_dataset
from pathlib import Path

RAW_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'raw')
os.makedirs(RAW_DIR, exist_ok=True)

DEVANAGARI_MIN_RATIO = 0.25
MIN_CHARS = 20


def is_devanagari_char(ch):
    try:
        name = unicodedata.name(ch, "")
        return "DEVANAGARI" in name
    except Exception:
        return False


def passes_filter(text):
    if not text or len(text) < MIN_CHARS:
        return False
    deva_count = sum(1 for ch in text if is_devanagari_char(ch))
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha == 0:
        return False
    return (deva_count / total_alpha) >= DEVANAGARI_MIN_RATIO


def save_texts(texts, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        for t in texts:
            t = t.strip()
            if t:
                f.write(t + "\n")


stats = {}


# -----------------------------------------------------------------------
# 1. Satyam810/BhojpuriCorpus
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("1. Satyam810/BhojpuriCorpus")
print("=" * 60)
try:
    ds = load_dataset("Satyam810/BhojpuriCorpus", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    # Try common text columns
    text_col = None
    for col in ["text", "sentence", "content", "data"]:
        if col in first:
            text_col = col
            break
    if text_col is None:
        text_col = list(first.keys())[0]
    print(f"  Using column: {text_col}")

    texts = []
    for ex in ds:
        t = str(ex.get(text_col, "") or "").strip()
        if passes_filter(t):
            texts.append(t)
        if len(texts) % 10000 == 0 and len(texts) > 0:
            print(f"    ... collected {len(texts)} so far")

    outpath = os.path.join(RAW_DIR, "bhojpuri_corpus_satyam.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["bhojpuri_corpus_satyam"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["bhojpuri_corpus_satyam"] = {"error": str(e)}


# -----------------------------------------------------------------------
# 2. abhiprd2000/Bhojpuri-Behavioral-Corpus-8K
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("2. abhiprd2000/Bhojpuri-Behavioral-Corpus-8K")
print("=" * 60)
try:
    ds = load_dataset("abhiprd2000/Bhojpuri-Behavioral-Corpus-8K", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    text_col = None
    for col in ["text", "sentence", "content", "bhojpuri", "output", "response"]:
        if col in first:
            text_col = col
            break
    if text_col is None:
        text_col = list(first.keys())[0]
    print(f"  Using column: {text_col}")

    texts = []
    for ex in ds:
        t = str(ex.get(text_col, "") or "").strip()
        if passes_filter(t):
            texts.append(t)

    outpath = os.path.join(RAW_DIR, "bhojpuri_behavioral.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["bhojpuri_behavioral"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["bhojpuri_behavioral"] = {"error": str(e)}


# -----------------------------------------------------------------------
# 3. nilayshenai/English-Bhojpuri_Translation_Dataset
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("3. nilayshenai/English-Bhojpuri_Translation_Dataset")
print("=" * 60)
try:
    ds = load_dataset("nilayshenai/English-Bhojpuri_Translation_Dataset", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    # Look for Bhojpuri column
    text_col = None
    for col in ["bhojpuri", "Bhojpuri", "bho", "target", "tgt", "translation_bho"]:
        if col in first:
            text_col = col
            break
    if text_col is None:
        # Check for nested translation dict
        if "translation" in first and isinstance(first["translation"], dict):
            trans = first["translation"]
            print("  Translation keys:", list(trans.keys()))
            for k in trans:
                if "bho" in k.lower() or "bhoj" in k.lower():
                    text_col = ("translation", k)
                    break
            if text_col is None:
                text_col = list(first.keys())[0]
        else:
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

    outpath = os.path.join(RAW_DIR, "bhojpuri_translation.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["bhojpuri_translation"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["bhojpuri_translation"] = {"error": str(e)}


# -----------------------------------------------------------------------
# 4. 1rsh/translate-bhojpuri-hi-karya
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("4. 1rsh/translate-bhojpuri-hi-karya")
print("=" * 60)
try:
    ds = load_dataset("1rsh/translate-bhojpuri-hi-karya", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    text_col = None
    for col in ["bhojpuri", "Bhojpuri", "bho", "source", "src", "text"]:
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
    stats["bhojpuri_karya"] = {"error": str(e)}


# -----------------------------------------------------------------------
# 5. Harsit/xnli2.0_bhojpuri
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("5. Harsit/xnli2.0_bhojpuri")
print("=" * 60)
try:
    ds = load_dataset("Harsit/xnli2.0_bhojpuri", split="train", streaming=True)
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
    stats["bhojpuri_xnli"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["bhojpuri_xnli"] = {"error": str(e)}


# -----------------------------------------------------------------------
# 6. SatyamDev/alpaca_data_cleaned_bhojpuri
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("6. SatyamDev/alpaca_data_cleaned_bhojpuri")
print("=" * 60)
try:
    ds = load_dataset("SatyamDev/alpaca_data_cleaned_bhojpuri", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    texts = []
    for ex in ds:
        # Alpaca format: instruction, input, output
        parts = []
        for col in ["output", "instruction", "input"]:
            t = str(ex.get(col, "") or "").strip()
            if t and passes_filter(t):
                parts.append(t)
        if parts:
            texts.extend(parts)

    outpath = os.path.join(RAW_DIR, "bhojpuri_alpaca_satyamdev.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["bhojpuri_alpaca_satyamdev"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["bhojpuri_alpaca_satyamdev"] = {"error": str(e)}


# -----------------------------------------------------------------------
# 7a. saillab/alpaca_bhojpuri_taco
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("7a. saillab/alpaca_bhojpuri_taco")
print("=" * 60)
texts_saillab = []
try:
    ds = load_dataset("saillab/alpaca_bhojpuri_taco", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    for ex in ds:
        for col in ["output", "instruction", "input", "text", "response"]:
            t = str(ex.get(col, "") or "").strip()
            if t and passes_filter(t):
                texts_saillab.append(t)

    print(f"  Collected {len(texts_saillab)} from saillab/alpaca_bhojpuri_taco")
    stats["saillab_taco"] = {"docs": len(texts_saillab), "chars": sum(len(t) for t in texts_saillab)}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["saillab_taco"] = {"error": str(e)}

# -----------------------------------------------------------------------
# 7b. saillab/alpaca-bhojpuri-cleaned
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("7b. saillab/alpaca-bhojpuri-cleaned")
print("=" * 60)
try:
    ds = load_dataset("saillab/alpaca-bhojpuri-cleaned", split="train", streaming=True)
    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    count_before = len(texts_saillab)
    for ex in ds:
        for col in ["output", "instruction", "input", "text", "response"]:
            t = str(ex.get(col, "") or "").strip()
            if t and passes_filter(t):
                texts_saillab.append(t)

    added = len(texts_saillab) - count_before
    print(f"  Collected {added} additional from saillab/alpaca-bhojpuri-cleaned")
    stats["saillab_cleaned"] = {"docs": added, "chars": sum(len(t) for t in texts_saillab[count_before:])}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["saillab_cleaned"] = {"error": str(e)}

# Save combined saillab
outpath = os.path.join(RAW_DIR, "bhojpuri_saillab.txt")
save_texts(texts_saillab, outpath)
char_count = sum(len(t) for t in texts_saillab)
print(f"\n  Total saillab: {len(texts_saillab)} docs, {char_count:,} chars -> {outpath}")
stats["bhojpuri_saillab_combined"] = {"docs": len(texts_saillab), "chars": char_count}


# -----------------------------------------------------------------------
# 8. ai4bharat/sangraha config='synthetic', split with bho_Deva
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("8. ai4bharat/sangraha (synthetic, bho_Deva)")
print("=" * 60)
try:
    # Try the specific split name
    try:
        ds = load_dataset("ai4bharat/sangraha", "synthetic", split="bho_Deva", streaming=True)
    except Exception as e1:
        print(f"  Split 'bho_Deva' failed: {e1}")
        # Try train split
        print("  Trying split='train' ...")
        ds = load_dataset("ai4bharat/sangraha", "synthetic", split="train", streaming=True)

    first = next(iter(ds))
    print("  Columns:", list(first.keys()))

    text_col = None
    for col in ["text", "content", "data", "sentence"]:
        if col in first:
            text_col = col
            break
    if text_col is None:
        text_col = list(first.keys())[0]
    print(f"  Using column: {text_col}")

    texts = []
    MAX_SANGRAHA = 200000  # cap to avoid huge download
    for ex in ds:
        t = str(ex.get(text_col, "") or "").strip()
        if passes_filter(t):
            texts.append(t)
        if len(texts) >= MAX_SANGRAHA:
            print(f"  Capped at {MAX_SANGRAHA} docs")
            break
        if len(texts) % 20000 == 0 and len(texts) > 0:
            print(f"    ... collected {len(texts)} so far")

    outpath = os.path.join(RAW_DIR, "sangraha_synthetic_bho.txt")
    save_texts(texts, outpath)
    char_count = sum(len(t) for t in texts)
    print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
    stats["sangraha_synthetic_bho"] = {"docs": len(texts), "chars": char_count}
except Exception as e:
    print(f"  FAILED: {e}")
    stats["sangraha_synthetic_bho"] = {"error": str(e)}


# -----------------------------------------------------------------------
# Save stats
# -----------------------------------------------------------------------
stats_path = os.path.join(RAW_DIR, "new_datasets_stats.json")
with open(stats_path, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(f"\n\nStats saved to {stats_path}")
print(json.dumps(stats, indent=2, ensure_ascii=False))
