#!/usr/bin/env python3
"""
Parallel HuggingFace Inference API — Hindi → Bhojpuri translation.

- Reads a ~1GB Hindi raw file
- Splits into N chunks, translates each chunk in a separate thread
- Uses ai4bharat/indictrans2-indic-indic-dist-200M (hin_Deva → bho_Deva)
- Checkpointed: safe to kill and resume
- Output: bhojpuri/data/synth/synth_hf_parallel_<filename>.txt

Usage:
    python3 scripts/hf_translate_parallel.py \
        --input hindi/data/raw/fineweb2_hi.txt \
        --workers 4 \
        --max-docs 50000 \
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
import threading
import queue
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")
import requests

# ── paths ─────────────────────────────────────────────────────────────────────
BASE = Path("/local/mnt/workspace/khitesh/MS/lma-project")
OUT_DIR = BASE / "bhojpuri/data/synth"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── constants ─────────────────────────────────────────────────────────────────
HF_API_BASE   = "https://api-inference.huggingface.co/models"
MODEL         = "ai4bharat/indictrans2-indic-indic-dist-200M"
SRC_LANG      = "hin_Deva"
TGT_LANG      = "bho_Deva"
BATCH_SIZE    = 8       # sentences per API call per worker
MAX_RETRIES   = 4
RETRY_WAIT    = 25      # seconds on 503
RATE_LIMIT_WAIT = 65    # seconds on 429
REQUEST_TIMEOUT = 90    # seconds

DEVANAGARI_LO = 0x0900
DEVANAGARI_HI = 0x097F
MIN_CHARS     = 30
MIN_DEVA      = 0.35


# ── helpers ───────────────────────────────────────────────────────────────────

def deva_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text if DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI) / len(text)


def md5(text):
    return hashlib.md5(unicodedata.normalize("NFC", text).encode()).hexdigest()


def read_all_docs(path, max_docs):
    """Read paragraph-separated docs; return list[str]."""
    docs, buf = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                buf.append(line.strip())
            else:
                if buf:
                    doc = unicodedata.normalize("NFC", " ".join(buf))
                    buf = []
                    if len(doc) >= MIN_CHARS and deva_ratio(doc) >= MIN_DEVA:
                        docs.append(doc)
                        if len(docs) >= max_docs:
                            break
        if buf and len(docs) < max_docs:
            doc = unicodedata.normalize("NFC", " ".join(buf))
            if len(doc) >= MIN_CHARS and deva_ratio(doc) >= MIN_DEVA:
                docs.append(doc)
    return docs


def translate_batch(texts, hf_token, worker_id=0):
    """POST a batch to HF Inference API, return list of translated strings."""
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": texts,
        "parameters": {"src_lang": SRC_LANG, "tgt_lang": TGT_LANG},
    }
    url = f"{HF_API_BASE}/{MODEL}"

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers,
                                 json=payload, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                result = resp.json()
                if isinstance(result, list):
                    return [r.get("translation_text", "") if isinstance(r, dict)
                            else str(r) for r in result]
                return []
            elif resp.status_code == 503:
                wait = RETRY_WAIT * (attempt + 1)
                print(f"  [W{worker_id}] Model loading, waiting {wait}s...")
                time.sleep(wait)
            elif resp.status_code == 429:
                print(f"  [W{worker_id}] Rate limited, waiting {RATE_LIMIT_WAIT}s...")
                time.sleep(RATE_LIMIT_WAIT)
            elif resp.status_code == 401:
                print(f"  [W{worker_id}] Auth error — check HF token")
                return []
            else:
                print(f"  [W{worker_id}] HTTP {resp.status_code}: {resp.text[:150]}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(10)
        except requests.exceptions.Timeout:
            print(f"  [W{worker_id}] Timeout on attempt {attempt+1}")
            time.sleep(10)
        except Exception as e:
            print(f"  [W{worker_id}] Error: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(10)
    return []


# ── worker ────────────────────────────────────────────────────────────────────

def worker_fn(worker_id, doc_chunk, hf_token, result_queue, progress_lock,
              progress_counter, total_docs):
    """Translate a chunk of docs and push results to result_queue."""
    local_results = []
    for i in range(0, len(doc_chunk), BATCH_SIZE):
        batch = doc_chunk[i: i + BATCH_SIZE]
        translated = translate_batch(batch, hf_token, worker_id)

        for orig, trans in zip(batch, translated or []):
            trans = unicodedata.normalize("NFC", trans) if trans else ""
            if trans and len(trans) >= 10:
                local_results.append(trans)

        with progress_lock:
            progress_counter[0] += len(batch)
            done = progress_counter[0]
            if done % (BATCH_SIZE * 10) == 0:
                pct = done / total_docs * 100
                print(f"  Progress: {done:,}/{total_docs:,} ({pct:.1f}%) | "
                      f"W{worker_id} batch {i//BATCH_SIZE}")

        # Stagger workers slightly to avoid hammering API simultaneously
        time.sleep(0.3 + worker_id * 0.1)

    result_queue.put((worker_id, local_results))
    print(f"  [W{worker_id}] Done — {len(local_results):,} translations")


# ── checkpoint ────────────────────────────────────────────────────────────────

def save_checkpoint(ckpt_path, docs_done, kept):
    json.dump({"docs_done": docs_done, "kept": kept},
              open(ckpt_path, "w"))


def load_checkpoint(ckpt_path):
    if ckpt_path.exists():
        d = json.load(open(ckpt_path))
        return d.get("docs_done", 0), d.get("kept", 0)
    return 0, 0


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",
                        default="hindi/data/raw/fineweb2_hi.txt",
                        help="Input Hindi raw file (relative to lma-project/)")
    parser.add_argument("--max-docs", type=int, default=50000,
                        help="Max docs to translate (default 50000 ≈ 1GB file sample)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel translation threads (default 4)")
    parser.add_argument("--hf-token",
                        default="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")
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    global BATCH_SIZE  # noqa: PLW0603
    BATCH_SIZE = args.batch_size  # override module-level constant

    input_path = BASE / args.input
    stem = input_path.stem[:30]
    out_file  = Path(args.output) if args.output else OUT_DIR / f"synth_hf_{stem}.txt"
    ckpt_file = out_file.with_suffix(".ckpt.json")

    print("=" * 60)
    print("Parallel HF Translation — Hindi → Bhojpuri")
    print("=" * 60)
    print(f"  Input    : {input_path.name}  ({input_path.stat().st_size/1e9:.2f} GB)")
    print(f"  Output   : {out_file}")
    print(f"  Workers  : {args.workers}")
    print(f"  Max docs : {args.max_docs:,}")
    print(f"  Model    : {MODEL}")

    # Resume check
    docs_done_prev, kept_prev = load_checkpoint(ckpt_file)
    if docs_done_prev > 0:
        print(f"\n  Resuming from checkpoint: {docs_done_prev:,} docs done, {kept_prev:,} kept")

    # Read docs
    print(f"\n[1] Reading source docs (up to {args.max_docs:,})...")
    t0 = time.time()
    all_docs = read_all_docs(input_path, args.max_docs)
    print(f"  Read {len(all_docs):,} valid docs in {time.time()-t0:.1f}s")

    # Skip already-done docs
    docs_to_do = all_docs[docs_done_prev:]
    if not docs_to_do:
        print("  All docs already translated.")
        return

    # Quick model test
    print(f"\n[2] Testing model availability...")
    test = translate_batch(["नमस्ते, आप कैसे हैं?"], args.hf_token, 0)
    if test and test[0]:
        print(f"  ✓ Model OK. Test: → {test[0]}")
    else:
        print("  ✗ Model unavailable. Check token/network. Exiting.")
        return

    # Split docs across workers
    print(f"\n[3] Translating {len(docs_to_do):,} docs with {args.workers} workers...")
    chunk_size = (len(docs_to_do) + args.workers - 1) // args.workers
    chunks = [docs_to_do[i: i + chunk_size]
              for i in range(0, len(docs_to_do), chunk_size)]

    result_queue = queue.Queue()
    progress_lock = threading.Lock()
    progress_counter = [0]

    threads = []
    for wid, chunk in enumerate(chunks):
        t = threading.Thread(
            target=worker_fn,
            args=(wid, chunk, args.hf_token, result_queue,
                  progress_lock, progress_counter, len(docs_to_do)),
            daemon=True,
        )
        threads.append(t)
        t.start()
        # Stagger thread starts by 2s to avoid simultaneous 503s
        time.sleep(2)

    # Collect results as they come in
    all_results = []
    for _ in chunks:
        wid, results = result_queue.get()
        all_results.extend(results)
        print(f"  [W{wid}] Results collected: {len(results):,}")

    for t in threads:
        t.join()

    # Dedup and write
    print(f"\n[4] Deduplicating and writing output...")
    seen = set()
    kept = kept_prev
    mode = "a" if docs_done_prev > 0 else "w"

    with open(out_file, mode, encoding="utf-8") as fh:
        for trans in all_results:
            trans = unicodedata.normalize("NFC", trans)
            h = md5(trans)
            if h in seen:
                continue
            seen.add(h)
            fh.write(trans + "\n\n")
            kept += 1

    save_checkpoint(ckpt_file, docs_done_prev + len(docs_to_do), kept)

    size_mb = out_file.stat().st_size / (1024 * 1024)
    est_tokens = out_file.stat().st_size / 11.4 / 1e6

    print(f"\n{'=' * 60}")
    print(f"DONE")
    print(f"  Docs translated    : {len(docs_to_do):,}")
    print(f"  Unique saved       : {kept:,}")
    print(f"  Output             : {out_file}")
    print(f"  File size          : {size_mb:.1f} MB")
    print(f"  Est. tokens (MS)   : {est_tokens:.1f}M")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
