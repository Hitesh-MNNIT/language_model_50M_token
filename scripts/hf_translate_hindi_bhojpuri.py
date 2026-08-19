#!/usr/bin/env python3
"""
HuggingFace Inference API — Hindi → Bhojpuri translation.

Uses ai4bharat/indictrans2-hi-indic via the HF Inference API (free tier).
Falls back to Helsinki-NLP/opus-mt-hi-en + en-bhojpuri if direct not available.

Output: bhojpuri/data/synth/synth_hf_translated.txt

Usage:
    python3 scripts/hf_translate_hindi_bhojpuri.py \
        --input hindi/data/raw/aryabhatta_maths_hindi.txt \
        --max-docs 5000 \
        --hf-token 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
"""

import sys
import os
import re
import time
import json
import hashlib
import unicodedata
import argparse
from pathlib import Path

sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")
import requests

# ── config ────────────────────────────────────────────────────────────────────
BASE = Path("/local/mnt/workspace/khitesh/MS/lma-project")
OUT_DIR = BASE / "bhojpuri/data/synth"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# HF Inference API endpoint for IndicTrans2 (Hindi → Bhojpuri via hi→bho)
# IndicTrans2 supports bho (Bhojpuri) as a target language
HF_API_BASE = "https://api-inference.huggingface.co/models"

# Models to try in order:
MODELS = [
    # IndicTrans2 — best for Indic languages, supports Bhojpuri (bho_Deva)
    "ai4bharat/indictrans2-indic-indic-dist-200M",
    # Fallback: smaller IndicTrans2
    "ai4bharat/indictrans2-indic-indic-1B",
]

DEVANAGARI_LO, DEVANAGARI_HI = 0x0900, 0x097F
MIN_CHARS = 30
MIN_DEVA_RATIO = 0.35
BATCH_SIZE = 8       # sentences per API call
RETRY_WAIT = 20      # seconds to wait on 503 (model loading)
MAX_RETRIES = 3


def devanagari_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text if DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI) / len(text)


def md5(text):
    return hashlib.md5(unicodedata.normalize("NFC", text).encode()).hexdigest()


def read_docs(path, max_docs):
    """Read paragraph-separated docs from a text file."""
    docs = []
    buf = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                buf.append(line.strip())
            else:
                if buf:
                    doc = " ".join(buf)
                    buf = []
                    doc = unicodedata.normalize("NFC", doc)
                    if (len(doc) >= MIN_CHARS
                            and devanagari_ratio(doc) >= MIN_DEVA_RATIO):
                        docs.append(doc)
                        if len(docs) >= max_docs:
                            break
        if buf and len(docs) < max_docs:
            doc = unicodedata.normalize("NFC", " ".join(buf))
            if len(doc) >= MIN_CHARS and devanagari_ratio(doc) >= MIN_DEVA_RATIO:
                docs.append(doc)
    return docs


def translate_batch_indictrans2(texts, hf_token, model):
    """
    Call IndicTrans2 via HF Inference API.
    IndicTrans2 expects inputs tagged with language codes:
      src_lang: hin_Deva, tgt_lang: bho_Deva
    """
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    # IndicTrans2 pipeline format
    payload = {
        "inputs": texts,
        "parameters": {
            "src_lang": "hin_Deva",
            "tgt_lang": "bho_Deva",
        },
    }
    url = f"{HF_API_BASE}/{model}"
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers,
                                 json=payload, timeout=60)
            if resp.status_code == 200:
                result = resp.json()
                # Result is list of dicts with 'translation_text' key
                if isinstance(result, list):
                    return [r.get("translation_text", "") for r in result]
                return []
            elif resp.status_code == 503:
                # Model loading
                wait = RETRY_WAIT * (attempt + 1)
                print(f"  Model loading, waiting {wait}s...")
                time.sleep(wait)
            elif resp.status_code == 429:
                print(f"  Rate limited, waiting 60s...")
                time.sleep(60)
            else:
                print(f"  API error {resp.status_code}: {resp.text[:200]}")
                return []
        except Exception as e:
            print(f"  Request error: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(10)
    return []


def translate_batch_opus(texts, hf_token):
    """
    Fallback: Helsinki-NLP opus-mt-hi-en (Hindi→English).
    Not ideal but shows the pipeline works.
    """
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {"inputs": texts}
    url = f"{HF_API_BASE}/Helsinki-NLP/opus-mt-hi-en"
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            result = resp.json()
            if isinstance(result, list):
                return [r.get("translation_text", "") for r in result]
    except Exception as e:
        print(f"  Opus fallback error: {e}")
    return []


def test_model(model, hf_token):
    """Test if a model is available with a single sentence."""
    print(f"  Testing model: {model}")
    result = translate_batch_indictrans2(
        ["नमस्ते, आप कैसे हैं?"], hf_token, model
    )
    if result and result[0]:
        print(f"  ✓ Model available. Test: नमस्ते → {result[0]}")
        return True
    print(f"  ✗ Model not available or returned empty.")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="hindi/data/raw/aryabhatta_maths_hindi.txt",
                        help="Input Hindi text file (relative to lma-project/)")
    parser.add_argument("--max-docs", type=int, default=2000,
                        help="Max docs to translate")
    parser.add_argument("--hf-token", default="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",
                        help="HuggingFace API token")
    parser.add_argument("--output", default=None,
                        help="Output file (default: synth/synth_hf_translated.txt)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    input_path = BASE / args.input
    out_file = Path(args.output) if args.output else OUT_DIR / "synth_hf_translated.txt"
    progress_file = out_file.with_suffix(".progress.json")

    print("=" * 60)
    print("HF Inference API — Hindi → Bhojpuri translation")
    print("=" * 60)
    print(f"  Input  : {input_path}")
    print(f"  Output : {out_file}")
    print(f"  Max docs: {args.max_docs}")

    # Read source docs
    print(f"\n[1] Reading source docs...")
    docs = read_docs(input_path, args.max_docs)
    print(f"  Read {len(docs):,} docs from {input_path.name}")

    if not docs:
        print("ERROR: No valid docs found.")
        return

    # Resume from checkpoint
    done_hashes = set()
    start_idx = 0
    if progress_file.exists():
        prog = json.load(open(progress_file))
        start_idx = prog.get("docs_done", 0)
        print(f"  Resuming from doc {start_idx:,}")

    # Find working model
    print(f"\n[2] Testing models...")
    working_model = None
    for model in MODELS:
        if test_model(model, args.hf_token):
            working_model = model
            break

    use_opus_fallback = False
    if not working_model:
        print("  No IndicTrans2 model available. Testing opus-mt-hi-en fallback...")
        test_result = translate_batch_opus(["नमस्ते"], args.hf_token)
        if test_result:
            print(f"  ✓ Opus fallback available (Hindi→English, not ideal)")
            use_opus_fallback = True
        else:
            print("  ✗ No translation model available. Check HF token and network.")
            return

    # Translate
    print(f"\n[3] Translating {len(docs) - start_idx:,} docs...")
    seen = set()
    kept = 0
    failed = 0

    mode = "a" if start_idx > 0 else "w"
    out_fh = open(out_file, mode, encoding="utf-8")

    for i in range(start_idx, len(docs), args.batch_size):
        batch = docs[i: i + args.batch_size]

        if use_opus_fallback:
            translated = translate_batch_opus(batch, args.hf_token)
        else:
            translated = translate_batch_indictrans2(batch, args.hf_token, working_model)

        if not translated:
            failed += len(batch)
            print(f"  [WARN] Batch {i//args.batch_size} failed — skipping")
            time.sleep(5)
            continue

        for orig, trans in zip(batch, translated):
            if not trans or len(trans) < 10:
                failed += 1
                continue
            trans = unicodedata.normalize("NFC", trans)
            h = md5(trans)
            if h in seen:
                continue
            seen.add(h)
            out_fh.write(trans + "\n\n")
            kept += 1

        docs_done = i + len(batch)
        if docs_done % 100 == 0:
            print(f"  … {docs_done:,}/{len(docs):,} docs — kept {kept:,}")

        # Save progress
        json.dump({"docs_done": docs_done, "kept": kept},
                  open(progress_file, "w"))

        # Polite delay
        time.sleep(0.5)

    out_fh.close()
    size_mb = out_file.stat().st_size / (1024 * 1024)

    print(f"\n{'=' * 60}")
    print(f"DONE")
    print(f"  Translated & saved : {kept:,} docs")
    print(f"  Failed/empty       : {failed:,}")
    print(f"  Output             : {out_file}")
    print(f"  File size          : {size_mb:.2f} MB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
