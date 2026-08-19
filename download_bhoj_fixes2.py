#!/usr/bin/env python3
"""Fix karya dataset (has audio) and try sangraha curated config."""

import os, json, unicodedata
from pathlib import Path

_MS = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_MS / '.hf_cache'))
os.environ.setdefault("HF_DATASETS_CACHE", str(_MS / '.hf_cache' / 'datasets'))

from datasets import load_dataset, load_dataset_builder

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

stats_path = os.path.join(RAW_DIR, "new_datasets_stats.json")
with open(stats_path) as f:
    stats = json.load(f)

# -----------------------------------------------------------------------
# 4. 1rsh/translate-bhojpuri-hi-karya — use dataset builder info to find text cols
# -----------------------------------------------------------------------
print("\n" + "="*60)
print("4. 1rsh/translate-bhojpuri-hi-karya — audio dataset, extract text cols")
print("="*60)
try:
    builder = load_dataset_builder("1rsh/translate-bhojpuri-hi-karya")
    info = builder.info
    print("  Features:", info.features)

    # Identify text-only columns (not Audio)
    text_cols = []
    for col_name, feat in info.features.items():
        feat_str = str(type(feat).__name__)
        print(f"  Column '{col_name}': {feat_str}")
        if "Audio" not in feat_str and "Sequence" not in feat_str:
            text_cols.append(col_name)

    print(f"  Text columns identified: {text_cols}")
except Exception as e:
    print(f"  Could not inspect builder: {e}")
    text_cols = ["bhojpuri", "hindi", "sentence", "text", "transcript"]

# Try loading with remove_columns workaround via pandas
print("\n  Trying to load as parquet directly from HF...")
try:
    import pandas as pd
    # Use the datasets API with explicit columns parameter
    ds = load_dataset("1rsh/translate-bhojpuri-hi-karya", split="train",
                      streaming=True)
    # Skip audio-triggering iteration; instead use the builder cache
    # Actually: datasets library triggers audio decode on iteration.
    # We need to load the parquet files directly.

    # Get cache path for this dataset
    import subprocess
    result = subprocess.run(
        ["python3", "-c", """
import os
os.environ['HF_HOME'] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ['HF_DATASETS_CACHE'] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))
from huggingface_hub import hf_hub_download
import json
# Try to get file listing
from huggingface_hub import list_repo_files
from pathlib import Path
for f in list_repo_files("1rsh/translate-bhojpuri-hi-karya", repo_type="dataset"):
    print(f)
"""],
        capture_output=True, text=True, timeout=60
    )
    print("  Repo files:")
    print(result.stdout[:2000] if result.stdout else "(none)")
    if result.stderr:
        print("  Stderr:", result.stderr[:500])
except Exception as e:
    print(f"  parquet approach failed: {e}")

# Try downloading parquet directly
print("\n  Trying direct parquet download...")
try:
    from huggingface_hub import hf_hub_download, list_repo_files
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))

    files = list(list_repo_files("1rsh/translate-bhojpuri-hi-karya", repo_type="dataset"))
    print("  Files:", files)

    import pandas as pd
    texts = []
    for f in files:
        if f.endswith(".parquet"):
            print(f"  Downloading {f}...")
            local = hf_hub_download("1rsh/translate-bhojpuri-hi-karya", f, repo_type="dataset",
                                    cache_dir=str(Path(__file__).resolve().parents[1] / '.hf_cache'))
            df = pd.read_parquet(local)
            print(f"  Columns: {list(df.columns)}")
            # Find text columns (non-binary)
            for col in df.columns:
                if df[col].dtype == object:
                    sample = str(df[col].iloc[0]) if len(df) > 0 else ""
                    if len(sample) < 1000:  # likely text, not audio bytes
                        print(f"  Text col candidate: {col}, sample: {sample[:80]}")

            # Try bhojpuri/hindi columns
            for col in ["bhojpuri", "hindi", "sentence_bho", "text", "transcript",
                        "sentence", "target", "source"]:
                if col in df.columns:
                    for t in df[col].dropna():
                        t = str(t).strip()
                        if passes_filter(t):
                            texts.append(t)
                    if texts:
                        print(f"  Got {len(texts)} from col '{col}'")
                        break

    if texts:
        outpath = os.path.join(RAW_DIR, "bhojpuri_karya.txt")
        save_texts(texts, outpath)
        char_count = sum(len(t) for t in texts)
        print(f"  Saved {len(texts)} docs, {char_count:,} chars -> {outpath}")
        stats["bhojpuri_karya"] = {"docs": len(texts), "chars": char_count}
    else:
        print("  No text data extracted")
        stats["bhojpuri_karya"] = {"error": "No text extracted from parquet (audio-only dataset)"}
except Exception as e:
    print(f"  Direct parquet failed: {e}")
    stats["bhojpuri_karya"] = {"error": f"All approaches failed: {e}"}


# -----------------------------------------------------------------------
# 8b. ai4bharat/sangraha — try 'curated' config with bho-related splits
# -----------------------------------------------------------------------
print("\n" + "="*60)
print("8b. ai4bharat/sangraha — curated config")
print("="*60)
try:
    # Try the curated config with 'bho_Deva' split
    ds = load_dataset("ai4bharat/sangraha", "curated", split="bho_Deva", streaming=True)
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
    MAX_SANGRAHA = 200000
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
    stats["sangraha_synthetic_bho"] = {"docs": len(texts), "chars": char_count, "config": "curated"}
except Exception as e:
    print(f"  curated/bho_Deva failed: {e}")
    # Try unfiltered config listing
    try:
        print("  Listing all available configs...")
        builder = load_dataset_builder("ai4bharat/sangraha")
        print("  Default config splits:", builder.info.splits)
    except Exception as e2:
        print(f"  Config listing failed: {e2}")
    stats["sangraha_synthetic_bho"] = {"error": f"No Bhojpuri split available in sangraha synthetic config. Available splits shown above."}


# Save updated stats
with open(stats_path, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(f"\nUpdated stats saved to {stats_path}")
print(json.dumps(stats, indent=2, ensure_ascii=False))
