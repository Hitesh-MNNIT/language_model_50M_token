#!/usr/bin/env python3
"""
Download AI4Bharat / IndicNLP sources for Hindi and Bhojpuri.
Tries each dataset in a try/except and moves on gracefully.
"""

import os
import sys
import json
import time
import unicodedata

# --- env vars must be set BEFORE imports ---
os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ["HF_DATASETS_CACHE"] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / 'pylibs:') + os.environ.get("PYTHONPATH", "")

from datasets import load_dataset
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
HINDI_RAW   = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'raw')
BHOJPURI_RAW = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'raw')
os.makedirs(HINDI_RAW, exist_ok=True)
os.makedirs(BHOJPURI_RAW, exist_ok=True)

HINDI_CAP    = 500 * 1024 * 1024   # 500 MB per dataset
BHOJPURI_CAP = 200 * 1024 * 1024   # 200 MB per dataset
FINEWEB_CAP  =   2 * 1024 * 1024 * 1024  # 2 GB for fineweb2

# ─── Helpers ──────────────────────────────────────────────────────────────────
DEVANAGARI_RANGE = (0x0900, 0x097F)

def devanagari_ratio(text: str) -> float:
    if not text:
        return 0.0
    deva = sum(1 for ch in text if DEVANAGARI_RANGE[0] <= ord(ch) <= DEVANAGARI_RANGE[1])
    return deva / len(text)

def extract_text(example: dict, field_hints=("text", "sentence", "translation",
                                              "headline", "summary", "output",
                                              "source", "target", "answer",
                                              "context")) -> str:
    """Try common field names and return the first non-empty string."""
    for f in field_hints:
        v = example.get(f)
        if isinstance(v, str) and v.strip():
            return v.strip()
    # nested translation dict: {"hi": "...", "en": "..."}
    for f in ("translation",):
        v = example.get(f)
        if isinstance(v, dict):
            for lang in ("hi", "hin", "bho"):
                if v.get(lang, "").strip():
                    return v[lang].strip()
    # last resort: join all string values
    parts = [str(v) for v in example.values() if isinstance(v, str) and v.strip()]
    return " ".join(parts) if parts else ""

def stream_and_save(name: str, dataset_iter, out_path: str, cap: int,
                    lang_filter: str = "hi") -> dict:
    """
    Stream dataset, filter for Devanagari, write to out_path up to cap bytes.
    Returns stats dict.
    """
    written = 0
    total_seen = 0
    skipped_deva = 0
    start = time.time()

    with open(out_path, "w", encoding="utf-8") as fout:
        for ex in dataset_iter:
            total_seen += 1
            text = extract_text(ex)
            if not text:
                continue
            if devanagari_ratio(text) < 0.30:
                skipped_deva += 1
                continue
            line = text.replace("\n", " ").strip() + "\n"
            encoded = line.encode("utf-8")
            if written + len(encoded) > cap:
                print(f"  [cap reached] {name} @ {written / 1e6:.1f} MB after {total_seen} examples")
                break
            fout.write(line)
            written += len(encoded)
            if total_seen % 10000 == 0:
                print(f"  {name}: {total_seen} seen, {written/1e6:.1f} MB written ...")

    elapsed = time.time() - start
    stats = {
        "dataset": name,
        "output": out_path,
        "total_seen": total_seen,
        "skipped_no_devanagari": skipped_deva,
        "bytes_written": written,
        "mb_written": round(written / 1e6, 2),
        "elapsed_sec": round(elapsed, 1),
        "status": "ok" if written > 0 else "empty",
    }
    print(f"  => {name}: {written/1e6:.1f} MB written in {elapsed:.0f}s")
    return stats

# ─── Stats accumulators ───────────────────────────────────────────────────────
hindi_stats    = {}
bhojpuri_stats = {}

def try_dataset(tag: str, loader_args: dict, loader_kwargs: dict,
                out_hi: str | None, out_bho: str | None,
                cap_hi=HINDI_CAP, cap_bho=BHOJPURI_CAP):
    """
    loader_args:  positional args to load_dataset (first positional is path)
    loader_kwargs: keyword args (split, streaming, config, …)
    """
    global hindi_stats, bhojpuri_stats
    print(f"\n{'='*60}")
    print(f"Trying: {tag}")
    print(f"  args={loader_args}  kwargs={loader_kwargs}")
    try:
        ds = load_dataset(*loader_args, **loader_kwargs)
        # streaming=True returns IterableDataset directly
        print(f"  Loaded OK: {type(ds)}")

        if out_hi:
            s = stream_and_save(tag, iter(ds), out_hi, cap_hi, lang_filter="hi")
            hindi_stats[tag] = s
        if out_bho:
            # Need to re-load for Bhojpuri (separate iter)
            if out_hi:
                # Re-load since we already consumed the iterator above for Hindi
                try:
                    ds2 = load_dataset(*loader_args, **loader_kwargs)
                    s2 = stream_and_save(tag + "_bho", iter(ds2), out_bho, cap_bho, lang_filter="bho")
                    bhojpuri_stats[tag] = s2
                except Exception as e2:
                    print(f"  [bho re-load fail] {e2}")
                    bhojpuri_stats[tag] = {"status": "failed", "error": str(e2)}
            else:
                s = stream_and_save(tag, iter(ds), out_bho, cap_bho, lang_filter="bho")
                bhojpuri_stats[tag] = s
    except Exception as e:
        msg = str(e)
        print(f"  FAILED: {msg[:200]}")
        if out_hi:
            hindi_stats[tag]    = {"status": "failed", "error": msg[:300]}
        if out_bho:
            bhojpuri_stats[tag] = {"status": "failed", "error": msg[:300]}


# ══════════════════════════════════════════════════════════════════════════════
# 1. AI4BHARAT IndicParaphrase — filter for Hindi
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 1. AI4Bharat IndicParaphrase ###")
try:
    ds = load_dataset("ai4bharat/IndicParaphrase", split="train", streaming=True)
    print(f"  Loaded: {type(ds)}")
    # Filter examples where language == 'hi' or text is mostly Devanagari
    def hi_filter(ex):
        lang = ex.get("language", ex.get("lang", "")).lower()
        if lang in ("hi", "hin", "hindi"):
            return True
        text = extract_text(ex)
        return devanagari_ratio(text) >= 0.30

    ds_hi = ds.filter(hi_filter)
    s = stream_and_save("indicparaphrase_hi", ds_hi,
                        os.path.join(HINDI_RAW, "indicparaphrase_hi.txt"),
                        HINDI_CAP)
    hindi_stats["indicparaphrase"] = s
except Exception as e:
    print(f"  FAILED: {str(e)[:300]}")
    hindi_stats["indicparaphrase"] = {"status": "failed", "error": str(e)[:300]}

# ══════════════════════════════════════════════════════════════════════════════
# 2. AI4BHARAT IN22-Gen — Hindi translations
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 2. AI4Bharat IN22-Gen ###")
try:
    ds = load_dataset("ai4bharat/IN22-Gen", split="gen", streaming=True)
    # Has 'translation' field: {"hi": "...", "en": "..."}
    def extract_in22(ex):
        t = ex.get("translation", {})
        return t.get("hi", t.get("hin", ""))

    print(f"  Loaded: {type(ds)}")
    out_path = os.path.join(HINDI_RAW, "in22gen_hi.txt")
    written = 0
    total_seen = 0
    start = time.time()
    with open(out_path, "w", encoding="utf-8") as fout:
        for ex in ds:
            total_seen += 1
            text = extract_in22(ex)
            if not text or devanagari_ratio(text) < 0.30:
                continue
            line = text.replace("\n", " ").strip() + "\n"
            encoded = line.encode("utf-8")
            if written + len(encoded) > HINDI_CAP:
                break
            fout.write(line)
            written += len(encoded)
    elapsed = time.time() - start
    hindi_stats["in22gen"] = {"bytes_written": written, "mb_written": round(written/1e6,2),
                               "total_seen": total_seen, "elapsed_sec": round(elapsed,1),
                               "status": "ok" if written > 0 else "empty"}
    print(f"  => in22gen: {written/1e6:.1f} MB in {elapsed:.0f}s")
except Exception as e:
    print(f"  FAILED: {str(e)[:300]}")
    hindi_stats["in22gen"] = {"status": "failed", "error": str(e)[:300]}

# ══════════════════════════════════════════════════════════════════════════════
# 3. AI4BHARAT Airavata — instruction data in Hindi
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 3. AI4Bharat Airavata ###")
try_dataset(
    "airavata",
    ("ai4bharat/Airavata",),
    {"split": "train", "streaming": True},
    os.path.join(HINDI_RAW, "airavata_hi.txt"),
    None,
)

# ══════════════════════════════════════════════════════════════════════════════
# 4. AI4BHARAT Bhasha-Abhignano
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 4. AI4Bharat Bhasha-Abhignano ###")
try_dataset(
    "bhasha_abhignano",
    ("ai4bharat/Bhasha-Abhignano",),
    {"split": "train", "streaming": True},
    os.path.join(HINDI_RAW, "bhasha_abhignano_hi.txt"),
    None,
)

# ══════════════════════════════════════════════════════════════════════════════
# 5. IndicQA — Hindi config
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 5. AI4Bharat IndicQA Hindi ###")
try_dataset(
    "indicqa_hi",
    ("ai4bharat/IndicQA", "indicqa.hi"),
    {"split": "train", "streaming": True},
    os.path.join(HINDI_RAW, "indicqa_hi.txt"),
    None,
)

# ══════════════════════════════════════════════════════════════════════════════
# 6. IndicXParaphrase — Hindi
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 6. AI4Bharat IndicXParaphrase Hindi ###")
try_dataset(
    "indicxparaphrase_hi",
    ("ai4bharat/IndicXParaphrase", "hi"),
    {"split": "train", "streaming": True},
    os.path.join(HINDI_RAW, "indicxparaphrase_hi.txt"),
    None,
)

# ══════════════════════════════════════════════════════════════════════════════
# 7. IndicHeadlineGeneration — Hindi
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 7. AI4Bharat IndicHeadlineGeneration Hindi ###")
try_dataset(
    "indicheadline_hi",
    ("ai4bharat/IndicHeadlineGeneration", "hi"),
    {"split": "train", "streaming": True},
    os.path.join(HINDI_RAW, "indicheadline_hi.txt"),
    None,
)

# ══════════════════════════════════════════════════════════════════════════════
# 8. IndicSentenceSummarization — Hindi
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 8. AI4Bharat IndicSentenceSummarization Hindi ###")
try_dataset(
    "indicsentsum_hi",
    ("ai4bharat/IndicSentenceSummarization", "hi"),
    {"split": "train", "streaming": True},
    os.path.join(HINDI_RAW, "indicsentsum_hi.txt"),
    None,
)

# ══════════════════════════════════════════════════════════════════════════════
# 9. BHOJPURI — Try each AI4Bharat dataset with "bho" config
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 9. AI4Bharat IndicQA Bhojpuri ###")
try_dataset(
    "indicqa_bho",
    ("ai4bharat/IndicQA", "indicqa.bho"),
    {"split": "train", "streaming": True},
    None,
    os.path.join(BHOJPURI_RAW, "indicqa_bho.txt"),
)

print("\n\n### 9b. AI4Bharat IndicXParaphrase Bhojpuri ###")
try_dataset(
    "indicxparaphrase_bho",
    ("ai4bharat/IndicXParaphrase", "bho"),
    {"split": "train", "streaming": True},
    None,
    os.path.join(BHOJPURI_RAW, "indicxparaphrase_bho.txt"),
)

print("\n\n### 9c. AI4Bharat IndicHeadlineGeneration Bhojpuri ###")
try_dataset(
    "indicheadline_bho",
    ("ai4bharat/IndicHeadlineGeneration", "bho"),
    {"split": "train", "streaming": True},
    None,
    os.path.join(BHOJPURI_RAW, "indicheadline_bho.txt"),
)

print("\n\n### 9d. AI4Bharat IndicSentenceSummarization Bhojpuri ###")
try_dataset(
    "indicsentsum_bho",
    ("ai4bharat/IndicSentenceSummarization", "bho"),
    {"split": "train", "streaming": True},
    None,
    os.path.join(BHOJPURI_RAW, "indicsentsum_bho.txt"),
)

print("\n\n### 9e. AI4Bharat IndicNLG Bhojpuri ###")
try_dataset(
    "indicnlg_bho",
    ("ai4bharat/IndicNLG", "bho"),
    {"split": "train", "streaming": True},
    None,
    os.path.join(BHOJPURI_RAW, "indicnlg_bho.txt"),
)

print("\n\n### 9f. AI4Bharat IndicParaphrase Bhojpuri ###")
try:
    ds = load_dataset("ai4bharat/IndicParaphrase", split="train", streaming=True)
    def bho_filter(ex):
        lang = ex.get("language", ex.get("lang", "")).lower()
        return lang in ("bho", "bhojpuri")
    ds_bho = ds.filter(bho_filter)
    s = stream_and_save("indicparaphrase_bho", ds_bho,
                        os.path.join(BHOJPURI_RAW, "indicparaphrase_bho.txt"),
                        BHOJPURI_CAP, lang_filter="bho")
    bhojpuri_stats["indicparaphrase_bho"] = s
except Exception as e:
    print(f"  FAILED: {str(e)[:300]}")
    bhojpuri_stats["indicparaphrase_bho"] = {"status": "failed", "error": str(e)[:300]}

# ══════════════════════════════════════════════════════════════════════════════
# 10. FineWeb-2 Hindi — cap at 2 GB
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 10. HuggingFaceFW FineWeb-2 Hindi ###")
try:
    ds = load_dataset("HuggingFaceFW/fineweb-2", "hin_Deva", split="train", streaming=True)
    print(f"  Loaded fineweb-2 hin_Deva: {type(ds)}")
    out_path = os.path.join(HINDI_RAW, "fineweb2_hi.txt")
    written = 0
    total_seen = 0
    start = time.time()
    with open(out_path, "w", encoding="utf-8") as fout:
        for ex in ds:
            total_seen += 1
            text = ex.get("text", "")
            if not text or devanagari_ratio(text) < 0.30:
                continue
            line = text.replace("\n", " ").strip() + "\n"
            encoded = line.encode("utf-8")
            if written + len(encoded) > FINEWEB_CAP:
                print(f"  [2GB cap] fineweb2_hi @ {written/1e9:.2f} GB after {total_seen} examples")
                break
            fout.write(line)
            written += len(encoded)
            if total_seen % 50000 == 0:
                print(f"  fineweb2_hi: {total_seen} seen, {written/1e9:.2f} GB written ...")
    elapsed = time.time() - start
    hindi_stats["fineweb2_hi"] = {
        "bytes_written": written, "mb_written": round(written/1e6,2),
        "gb_written": round(written/1e9,3),
        "total_seen": total_seen, "elapsed_sec": round(elapsed,1),
        "status": "ok" if written > 0 else "empty"
    }
    print(f"  => fineweb2_hi: {written/1e9:.2f} GB in {elapsed:.0f}s")
except Exception as e:
    print(f"  FAILED: {str(e)[:300]}")
    hindi_stats["fineweb2_hi"] = {"status": "failed", "error": str(e)[:300]}

# ══════════════════════════════════════════════════════════════════════════════
# 11. XL-Sum Hindi — news summaries
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### 11. csebuetnlp XL-Sum Hindi ###")
try:
    # Load all splits to get both title+summary+text
    xlsum_stats = {"bytes_written": 0, "total_seen": 0}
    out_path = os.path.join(HINDI_RAW, "xlsum_hi.txt")
    start = time.time()
    written = 0
    total_seen = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for split_name in ("train", "validation", "test"):
            try:
                ds = load_dataset("csebuetnlp/xlsum", "hindi", split=split_name, streaming=True)
                print(f"  xlsum hindi {split_name}: loaded")
                for ex in ds:
                    total_seen += 1
                    # Use text (article body) and summary
                    for field in ("text", "summary", "title"):
                        text = ex.get(field, "")
                        if not text or devanagari_ratio(text) < 0.30:
                            continue
                        line = text.replace("\n", " ").strip() + "\n"
                        encoded = line.encode("utf-8")
                        if written + len(encoded) > HINDI_CAP:
                            break
                        fout.write(line)
                        written += len(encoded)
                    if written >= HINDI_CAP:
                        break
            except Exception as e2:
                print(f"  xlsum {split_name} failed: {str(e2)[:200]}")
            if written >= HINDI_CAP:
                break
    elapsed = time.time() - start
    hindi_stats["xlsum_hi"] = {
        "bytes_written": written, "mb_written": round(written/1e6,2),
        "total_seen": total_seen, "elapsed_sec": round(elapsed,1),
        "status": "ok" if written > 0 else "empty"
    }
    print(f"  => xlsum_hi: {written/1e6:.1f} MB in {elapsed:.0f}s")
except Exception as e:
    print(f"  FAILED: {str(e)[:300]}")
    hindi_stats["xlsum_hi"] = {"status": "failed", "error": str(e)[:300]}

# ══════════════════════════════════════════════════════════════════════════════
# Save stats
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n### Saving stats ###")

hi_stats_path  = os.path.join(HINDI_RAW, "indicnlp_stats.json")
bho_stats_path = os.path.join(BHOJPURI_RAW, "indicnlp_stats.json")

with open(hi_stats_path, "w") as f:
    json.dump(hindi_stats, f, indent=2)
print(f"Hindi stats saved: {hi_stats_path}")

with open(bho_stats_path, "w") as f:
    json.dump(bhojpuri_stats, f, indent=2)
print(f"Bhojpuri stats saved: {bho_stats_path}")

# ─── Summary ──────────────────────────────────────────────────────────────────
print("\n\n" + "="*60)
print("SUMMARY — HINDI")
print("="*60)
for k, v in sorted(hindi_stats.items()):
    status = v.get("status", "?")
    mb     = v.get("mb_written", 0)
    err    = v.get("error", "")[:100] if status == "failed" else ""
    print(f"  {k:35s}  {status:8s}  {mb:8.1f} MB  {err}")

print("\n" + "="*60)
print("SUMMARY — BHOJPURI")
print("="*60)
for k, v in sorted(bhojpuri_stats.items()):
    status = v.get("status", "?")
    mb     = v.get("mb_written", 0)
    err    = v.get("error", "")[:100] if status == "failed" else ""
    print(f"  {k:35s}  {status:8s}  {mb:8.1f} MB  {err}")

print("\nDone.")
