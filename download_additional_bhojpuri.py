#!/usr/bin/env python3
"""Download additional Bhojpuri text data from various HuggingFace datasets.

Sources that actually have Bhojpuri data (confirmed):
1. HuggingFaceFW/fineweb-2 config="bho_Deva" - web crawl data
2. allenai/MADLAD-400 - direct file download (data/bho/bho_clean_0000.jsonl.gz)
3. KonthouKabiAI/bhojpuri-lr-v3 - Bhojpuri text dataset
4. kumarmanishiiit/bhojpuri - Bhojpuri JSONL files
"""

import os
import sys
import json
import time
import gzip

# CRITICAL: Set environment variables BEFORE any HF imports
os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ["HF_DATASETS_CACHE"] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / 'pylibs:') + os.environ.get("PYTHONPATH", "")

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from pathlib import Path

OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'raw')
MIN_CHARS = 30
PROGRESS_INTERVAL = 5000

stats = {}


def download_fineweb2_bho():
    """Download Bhojpuri from HuggingFaceFW/fineweb-2 (bho_Deva config)."""
    name = "fineweb2_bho"
    filepath = os.path.join(OUTPUT_DIR, "fineweb2_bho.txt")
    print(f"\n{'='*60}")
    print(f"Source 1: HuggingFaceFW/fineweb-2 (config=bho_Deva)")
    print(f"{'='*60}")

    doc_count = 0
    char_count = 0
    skipped = 0

    try:
        ds = load_dataset(
            "HuggingFaceFW/fineweb-2",
            name="bho_Deva",
            streaming=True,
            split="train",
            trust_remote_code=False
        )

        with open(filepath, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get("text", "")
                if text and len(text.strip()) > MIN_CHARS:
                    clean_text = text.strip().replace('\n', ' ')
                    f.write(clean_text + '\n')
                    doc_count += 1
                    char_count += len(clean_text)
                    if doc_count % PROGRESS_INTERVAL == 0:
                        print(f"  Progress: {doc_count} docs, {char_count/1e6:.2f}M chars")
                else:
                    skipped += 1

        if doc_count == 0:
            os.remove(filepath)
            print(f"  No data found.")
        else:
            file_size = os.path.getsize(filepath)
            print(f"  SUCCESS: {doc_count} docs, {char_count/1e6:.2f}M chars, {file_size/1e6:.2f}MB")

        stats[name] = {
            "status": "success" if doc_count > 0 else "empty",
            "docs": doc_count,
            "chars": char_count,
            "skipped": skipped,
            "file": "fineweb2_bho.txt" if doc_count > 0 else None,
            "file_size_bytes": os.path.getsize(filepath) if doc_count > 0 else 0
        }
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"  FAILED: {error_msg}")
        stats[name] = {"status": "failed", "error": error_msg, "docs": 0, "chars": 0}
        if os.path.exists(filepath) and doc_count == 0:
            os.remove(filepath)


def download_madlad400_bho():
    """Download Bhojpuri from allenai/MADLAD-400 (direct jsonl.gz file)."""
    name = "madlad400_bho"
    filepath = os.path.join(OUTPUT_DIR, "madlad_bho.txt")
    print(f"\n{'='*60}")
    print(f"Source 2: allenai/MADLAD-400 (data/bho/bho_clean_0000.jsonl.gz)")
    print(f"{'='*60}")

    doc_count = 0
    char_count = 0
    skipped = 0

    try:
        # Download the specific file
        local_file = hf_hub_download(
            repo_id="allenai/MADLAD-400",
            filename="data/bho/bho_clean_0000.jsonl.gz",
            repo_type="dataset",
            cache_dir=os.environ["HF_DATASETS_CACHE"]
        )
        print(f"  Downloaded to: {local_file}")

        with open(filepath, 'w', encoding='utf-8') as out_f:
            with gzip.open(local_file, 'rt', encoding='utf-8') as gz_f:
                for line in gz_f:
                    try:
                        obj = json.loads(line.strip())
                        text = obj.get("text", "")
                        if text and len(text.strip()) > MIN_CHARS:
                            clean_text = text.strip().replace('\n', ' ')
                            out_f.write(clean_text + '\n')
                            doc_count += 1
                            char_count += len(clean_text)
                            if doc_count % PROGRESS_INTERVAL == 0:
                                print(f"  Progress: {doc_count} docs, {char_count/1e6:.2f}M chars")
                        else:
                            skipped += 1
                    except json.JSONDecodeError:
                        skipped += 1

        # Also try the noisy file
        print(f"  Also downloading noisy data...")
        try:
            local_file_noisy = hf_hub_download(
                repo_id="allenai/MADLAD-400",
                filename="data/bho/bho_noisy_0000.jsonl.gz",
                repo_type="dataset",
                cache_dir=os.environ["HF_DATASETS_CACHE"]
            )
            with open(filepath, 'a', encoding='utf-8') as out_f:
                with gzip.open(local_file_noisy, 'rt', encoding='utf-8') as gz_f:
                    for line in gz_f:
                        try:
                            obj = json.loads(line.strip())
                            text = obj.get("text", "")
                            if text and len(text.strip()) > MIN_CHARS:
                                clean_text = text.strip().replace('\n', ' ')
                                out_f.write(clean_text + '\n')
                                doc_count += 1
                                char_count += len(clean_text)
                                if doc_count % PROGRESS_INTERVAL == 0:
                                    print(f"  Progress (noisy): {doc_count} docs, {char_count/1e6:.2f}M chars")
                            else:
                                skipped += 1
                        except json.JSONDecodeError:
                            skipped += 1
        except Exception as e2:
            print(f"  Noisy file skipped: {e2}")

        if doc_count == 0:
            os.remove(filepath)
            print(f"  No data found.")
        else:
            file_size = os.path.getsize(filepath)
            print(f"  SUCCESS: {doc_count} docs, {char_count/1e6:.2f}M chars, {file_size/1e6:.2f}MB")

        stats[name] = {
            "status": "success" if doc_count > 0 else "empty",
            "docs": doc_count,
            "chars": char_count,
            "skipped": skipped,
            "file": "madlad_bho.txt" if doc_count > 0 else None,
            "file_size_bytes": os.path.getsize(filepath) if doc_count > 0 else 0
        }
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"  FAILED: {error_msg}")
        stats[name] = {"status": "failed", "error": error_msg, "docs": 0, "chars": 0}
        if os.path.exists(filepath) and doc_count == 0:
            os.remove(filepath)


def download_bhojpuri_lr():
    """Download from KonthouKabiAI/bhojpuri-lr-v3."""
    name = "bhojpuri_lr_v3"
    filepath = os.path.join(OUTPUT_DIR, "bhojpuri_lr_v3.txt")
    print(f"\n{'='*60}")
    print(f"Source 3: KonthouKabiAI/bhojpuri-lr-v3")
    print(f"{'='*60}")

    doc_count = 0
    char_count = 0
    skipped = 0

    try:
        ds = load_dataset(
            "KonthouKabiAI/bhojpuri-lr-v3",
            streaming=True,
            trust_remote_code=False
        )

        with open(filepath, 'w', encoding='utf-8') as f:
            for split in ds.keys():
                print(f"  Processing split: {split}")
                for example in ds[split]:
                    # Try multiple field names
                    text = example.get("text", "") or example.get("content", "") or example.get("sentence", "")
                    if not text:
                        # Try all string fields
                        for key, val in example.items():
                            if isinstance(val, str) and len(val) > MIN_CHARS:
                                text = val
                                break
                    if text and len(text.strip()) > MIN_CHARS:
                        clean_text = text.strip().replace('\n', ' ')
                        f.write(clean_text + '\n')
                        doc_count += 1
                        char_count += len(clean_text)
                        if doc_count % PROGRESS_INTERVAL == 0:
                            print(f"  Progress: {doc_count} docs, {char_count/1e6:.2f}M chars")
                    else:
                        skipped += 1

        if doc_count == 0:
            os.remove(filepath)
            print(f"  No data found.")
        else:
            file_size = os.path.getsize(filepath)
            print(f"  SUCCESS: {doc_count} docs, {char_count/1e6:.2f}M chars, {file_size/1e6:.2f}MB")

        stats[name] = {
            "status": "success" if doc_count > 0 else "empty",
            "docs": doc_count,
            "chars": char_count,
            "skipped": skipped,
            "file": "bhojpuri_lr_v3.txt" if doc_count > 0 else None,
            "file_size_bytes": os.path.getsize(filepath) if doc_count > 0 else 0
        }
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"  FAILED: {error_msg}")
        stats[name] = {"status": "failed", "error": error_msg, "docs": 0, "chars": 0}
        if os.path.exists(filepath) and doc_count == 0:
            os.remove(filepath)


def download_kumarmanish_bhojpuri():
    """Download from kumarmanishiiit/bhojpuri (JSONL files)."""
    name = "kumarmanish_bhojpuri"
    filepath = os.path.join(OUTPUT_DIR, "kumarmanish_bho.txt")
    print(f"\n{'='*60}")
    print(f"Source 4: kumarmanishiiit/bhojpuri (JSONL files)")
    print(f"{'='*60}")

    doc_count = 0
    char_count = 0
    skipped = 0

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        files = api.list_repo_files('kumarmanishiiit/bhojpuri', repo_type='dataset')
        jsonl_files = [f for f in files if f.endswith('.jsonl')]
        print(f"  Found {len(jsonl_files)} JSONL files")

        with open(filepath, 'w', encoding='utf-8') as out_f:
            for jsonl_file in jsonl_files:
                print(f"  Downloading: {jsonl_file}")
                local_file = hf_hub_download(
                    repo_id="kumarmanishiiit/bhojpuri",
                    filename=jsonl_file,
                    repo_type="dataset",
                    cache_dir=os.environ["HF_DATASETS_CACHE"]
                )
                with open(local_file, 'r', encoding='utf-8') as in_f:
                    for line in in_f:
                        try:
                            obj = json.loads(line.strip())
                            # Try different text fields
                            text = obj.get("text", "") or obj.get("content", "") or obj.get("output", "") or obj.get("instruction", "")
                            if text and len(text.strip()) > MIN_CHARS:
                                clean_text = text.strip().replace('\n', ' ')
                                out_f.write(clean_text + '\n')
                                doc_count += 1
                                char_count += len(clean_text)
                                if doc_count % PROGRESS_INTERVAL == 0:
                                    print(f"  Progress: {doc_count} docs, {char_count/1e6:.2f}M chars")
                            else:
                                skipped += 1
                        except json.JSONDecodeError:
                            skipped += 1

        if doc_count == 0:
            os.remove(filepath)
            print(f"  No data found.")
        else:
            file_size = os.path.getsize(filepath)
            print(f"  SUCCESS: {doc_count} docs, {char_count/1e6:.2f}M chars, {file_size/1e6:.2f}MB")

        stats[name] = {
            "status": "success" if doc_count > 0 else "empty",
            "docs": doc_count,
            "chars": char_count,
            "skipped": skipped,
            "file": "kumarmanish_bho.txt" if doc_count > 0 else None,
            "file_size_bytes": os.path.getsize(filepath) if doc_count > 0 else 0
        }
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"  FAILED: {error_msg}")
        stats[name] = {"status": "failed", "error": error_msg, "docs": 0, "chars": 0}
        if os.path.exists(filepath) and doc_count == 0:
            os.remove(filepath)


def download_cc100_bh():
    """Try cc100 via direct parquet/data files from statmt/cc100."""
    name = "cc100_bh"
    filepath = os.path.join(OUTPUT_DIR, "cc100_bh.txt")
    print(f"\n{'='*60}")
    print(f"Source 5: cc100 (trying grosenthal/cc100_fixed with lang filter)")
    print(f"{'='*60}")

    doc_count = 0
    char_count = 0
    skipped = 0

    try:
        # Try the fixed version which doesn't use deprecated scripts
        ds = load_dataset(
            "grosenthal/cc100_fixed",
            "bh",
            streaming=True,
            split="train",
            trust_remote_code=False
        )

        with open(filepath, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get("text", "")
                if text and len(text.strip()) > MIN_CHARS:
                    clean_text = text.strip().replace('\n', ' ')
                    f.write(clean_text + '\n')
                    doc_count += 1
                    char_count += len(clean_text)
                    if doc_count % PROGRESS_INTERVAL == 0:
                        print(f"  Progress: {doc_count} docs, {char_count/1e6:.2f}M chars")
                else:
                    skipped += 1

        if doc_count == 0:
            os.remove(filepath)
            print(f"  No data found.")
        else:
            file_size = os.path.getsize(filepath)
            print(f"  SUCCESS: {doc_count} docs, {char_count/1e6:.2f}M chars, {file_size/1e6:.2f}MB")

        stats[name] = {
            "status": "success" if doc_count > 0 else "empty",
            "docs": doc_count,
            "chars": char_count,
            "skipped": skipped,
            "file": "cc100_bh.txt" if doc_count > 0 else None,
            "file_size_bytes": os.path.getsize(filepath) if doc_count > 0 else 0
        }
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"  FAILED: {error_msg}")
        stats[name] = {"status": "failed", "error": error_msg, "docs": 0, "chars": 0}
        if os.path.exists(filepath) and doc_count == 0:
            os.remove(filepath)


def download_oscar_bho():
    """Try OSCAR corpus (may need auth, skip if gated)."""
    name = "oscar_bho"
    filepath = os.path.join(OUTPUT_DIR, "oscar_bho.txt")
    print(f"\n{'='*60}")
    print(f"Source 6: oscar-corpus/OSCAR-2301 (language=bho) - likely gated")
    print(f"{'='*60}")

    try:
        ds = load_dataset(
            "oscar-corpus/OSCAR-2301",
            language="bho",
            streaming=True,
            split="train",
            trust_remote_code=False
        )

        doc_count = 0
        char_count = 0
        with open(filepath, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get("text", "")
                if text and len(text.strip()) > MIN_CHARS:
                    clean_text = text.strip().replace('\n', ' ')
                    f.write(clean_text + '\n')
                    doc_count += 1
                    char_count += len(clean_text)
                    if doc_count % PROGRESS_INTERVAL == 0:
                        print(f"  Progress: {doc_count} docs, {char_count/1e6:.2f}M chars")

        if doc_count > 0:
            file_size = os.path.getsize(filepath)
            print(f"  SUCCESS: {doc_count} docs, {char_count/1e6:.2f}M chars, {file_size/1e6:.2f}MB")
            stats[name] = {"status": "success", "docs": doc_count, "chars": char_count,
                          "file": "oscar_bho.txt", "file_size_bytes": file_size}
        else:
            os.remove(filepath)
            stats[name] = {"status": "empty", "docs": 0, "chars": 0}
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"  SKIPPED (gated/auth required): {error_msg[:80]}")
        stats[name] = {"status": "skipped", "error": error_msg, "docs": 0, "chars": 0}
        if os.path.exists(filepath):
            os.remove(filepath)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start_time = time.time()

    # 1. FineWeb-2 Bhojpuri (most promising large source)
    download_fineweb2_bho()

    # 2. MADLAD-400 Bhojpuri (direct file download)
    download_madlad400_bho()

    # 3. KonthouKabiAI/bhojpuri-lr-v3
    download_bhojpuri_lr()

    # 4. kumarmanishiiit/bhojpuri
    download_kumarmanish_bhojpuri()

    # 5. CC100 (grosenthal fixed version)
    download_cc100_bh()

    # 6. OSCAR (likely gated, but try)
    download_oscar_bho()

    elapsed = time.time() - start_time

    # Print final stats
    print(f"\n{'='*60}")
    print(f"FINAL STATS (elapsed: {elapsed:.1f}s)")
    print(f"{'='*60}")
    total_docs = 0
    total_chars = 0
    for src_name, s in stats.items():
        status_str = s["status"].upper()
        print(f"  [{status_str:7s}] {src_name}: {s['docs']} docs, {s.get('chars',0)/1e6:.2f}M chars")
        if s["status"] in ("failed", "skipped"):
            print(f"           Error: {s.get('error','')[:100]}")
        total_docs += s["docs"]
        total_chars += s.get("chars", 0)

    print(f"\n  TOTAL NEW DATA: {total_docs} docs, {total_chars/1e6:.2f}M chars")

    # Check existing wikipedia file
    wiki_file = os.path.join(OUTPUT_DIR, "wikipedia_bh.txt")
    if os.path.exists(wiki_file):
        wiki_size = os.path.getsize(wiki_file)
        print(f"  Existing Wikipedia: {wiki_size/1e6:.2f}MB")

    # Save stats JSON
    stats_file = os.path.join(OUTPUT_DIR, "additional_download_stats.json")
    stats["_summary"] = {
        "total_docs": total_docs,
        "total_chars": total_chars,
        "elapsed_seconds": elapsed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Stats saved to: {stats_file}")

    # List all files in output dir
    print(f"\n  Files in {OUTPUT_DIR}:")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.isfile(fpath):
            print(f"    {fname}: {os.path.getsize(fpath)/1e6:.2f}MB")


if __name__ == "__main__":
    main()
