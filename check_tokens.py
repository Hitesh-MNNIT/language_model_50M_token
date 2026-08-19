#!/usr/bin/env python3
"""
Token estimation script for Hindi training data.
Checks if we have >= 500M tokens (target: flag SUFFICIENT at 600M estimate).
If not, downloads more data from HuggingFace.
"""

import os
import sys
import json
import time
from pathlib import Path

# Set env vars before any HF imports
os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ["HF_DATASETS_CACHE"] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))

RAW_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'raw')
SAMPLE_SIZE = 10 * 1024 * 1024  # 10MB
CHARS_PER_TOKEN = 3.5
SUFFICIENT_TOKENS = 600_000_000  # 600M tokens = SUFFICIENT
CAP_BYTES = 1 * 1024 * 1024 * 1024  # 1GB cap per new source

FILES = {
    "wikipedia_hi": os.path.join(RAW_DIR, "wikipedia_hi.txt"),
    "sangraha_hi": os.path.join(RAW_DIR, "sangraha_hi.txt"),
}


def file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def sample_chars_and_estimate(path, sample_bytes=SAMPLE_SIZE):
    """Read first sample_bytes, count chars, extrapolate to full file."""
    fsize = file_size(path)
    if fsize == 0:
        return 0, 0, 0

    chars_sampled = 0
    read_bytes = 0
    try:
        with open(path, "rb") as f:
            chunk = f.read(sample_bytes)
        read_bytes = len(chunk)
        # Decode leniently to count Unicode chars
        text = chunk.decode("utf-8", errors="replace")
        chars_sampled = len(text)
    except Exception as e:
        print(f"  Warning reading {path}: {e}")
        return 0, 0, 0

    # Extrapolate: chars_per_byte ratio * full file size
    if read_bytes == 0:
        return 0, 0, 0
    chars_per_byte = chars_sampled / read_bytes
    total_chars_est = int(chars_per_byte * fsize)
    total_tokens_est = int(total_chars_est / CHARS_PER_TOKEN)
    return chars_sampled, total_chars_est, total_tokens_est


def calculate_current_tokens():
    print("=" * 60)
    print("STEP 1: Estimating tokens from existing files")
    print("=" * 60)

    stats = {}
    grand_total_chars = 0
    grand_total_tokens = 0

    for name, path in FILES.items():
        fsize = file_size(path)
        if fsize == 0:
            print(f"  {name}: NOT FOUND or empty")
            stats[name] = {"size_bytes": 0, "estimated_chars": 0, "estimated_tokens": 0}
            continue

        print(f"\n  {name}:")
        print(f"    File size: {fsize / (1024**3):.2f} GB ({fsize:,} bytes)")

        sampled_chars, total_chars_est, total_tokens_est = sample_chars_and_estimate(path)
        print(f"    Sampled chars (first 10MB): {sampled_chars:,}")
        print(f"    Estimated total chars:      {total_chars_est:,}")
        print(f"    Estimated total tokens:     {total_tokens_est:,}  ({total_tokens_est/1e6:.1f}M)")

        stats[name] = {
            "size_bytes": fsize,
            "size_gb": round(fsize / (1024**3), 2),
            "sampled_chars": sampled_chars,
            "estimated_chars": total_chars_est,
            "estimated_tokens": total_tokens_est,
            "chars_per_token_assumed": CHARS_PER_TOKEN,
        }
        grand_total_chars += total_chars_est
        grand_total_tokens += total_tokens_est

    print(f"\n{'='*60}")
    print(f"TOTAL estimated chars:  {grand_total_chars:,}")
    print(f"TOTAL estimated tokens: {grand_total_tokens:,}  ({grand_total_tokens/1e6:.1f}M)")
    print(f"Target: 500M tokens  |  SUFFICIENT threshold: 600M tokens")
    print(f"{'='*60}")

    return stats, grand_total_chars, grand_total_tokens


def download_fineweb2(out_path, cap_bytes=CAP_BYTES):
    """Download HuggingFaceFW/fineweb-2 hin_Deva config, streaming, no trust_remote_code."""
    print("\n  Downloading HuggingFaceFW/fineweb-2 (hin_Deva)...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ERROR: datasets library not available")
        return 0, 0

    total_chars = 0
    total_docs = 0
    bytes_written = 0

    try:
        ds = load_dataset(
            "HuggingFaceFW/fineweb-2",
            name="hin_Deva",
            split="train",
            streaming=True,
            # NO trust_remote_code
        )
        with open(out_path, "w", encoding="utf-8") as f:
            for doc in ds:
                text = doc.get("text", "")
                if not text:
                    continue
                line = text.replace("\n", " ").strip() + "\n"
                encoded = line.encode("utf-8")
                if bytes_written + len(encoded) > cap_bytes:
                    print(f"  Reached 1GB cap at {total_docs:,} docs")
                    break
                f.write(line)
                bytes_written += len(encoded)
                total_chars += len(text)
                total_docs += 1
                if total_docs % 10000 == 0:
                    print(f"    fineweb2: {total_docs:,} docs, {bytes_written/(1024**2):.1f} MB written...")

        print(f"  fineweb2: DONE — {total_docs:,} docs, {bytes_written/(1024**2):.1f} MB, ~{total_chars/CHARS_PER_TOKEN/1e6:.1f}M tokens")
    except Exception as e:
        print(f"  fineweb2 FAILED: {e}")
        return 0, 0

    return total_chars, total_docs


def download_madlad(out_path, cap_bytes=CAP_BYTES):
    """Download allenai/MADLAD-400 Hindi, streaming, no trust_remote_code."""
    print("\n  Downloading allenai/MADLAD-400 (Hindi)...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ERROR: datasets library not available")
        return 0, 0

    total_chars = 0
    total_docs = 0
    bytes_written = 0

    try:
        ds = load_dataset(
            "allenai/MADLAD-400",
            name="hi",
            split="train",
            streaming=True,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            for doc in ds:
                text = doc.get("text", "")
                if not text:
                    continue
                line = text.replace("\n", " ").strip() + "\n"
                encoded = line.encode("utf-8")
                if bytes_written + len(encoded) > cap_bytes:
                    print(f"  Reached 1GB cap at {total_docs:,} docs")
                    break
                f.write(line)
                bytes_written += len(encoded)
                total_chars += len(text)
                total_docs += 1
                if total_docs % 10000 == 0:
                    print(f"    madlad: {total_docs:,} docs, {bytes_written/(1024**2):.1f} MB written...")

        print(f"  MADLAD: DONE — {total_docs:,} docs, {bytes_written/(1024**2):.1f} MB, ~{total_chars/CHARS_PER_TOKEN/1e6:.1f}M tokens")
    except Exception as e:
        print(f"  MADLAD FAILED: {e}")
        return 0, 0

    return total_chars, total_docs


def download_sangraha_unverified(out_path, cap_bytes=CAP_BYTES):
    """Download ai4bharat/sangraha unverified/hin split, streaming, no trust_remote_code."""
    print("\n  Downloading ai4bharat/sangraha (unverified, hin)...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ERROR: datasets library not available")
        return 0, 0

    total_chars = 0
    total_docs = 0
    bytes_written = 0

    try:
        ds = load_dataset(
            "ai4bharat/sangraha",
            name="unverified",
            split="hin",
            streaming=True,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            for doc in ds:
                text = doc.get("text", "")
                if not text:
                    continue
                line = text.replace("\n", " ").strip() + "\n"
                encoded = line.encode("utf-8")
                if bytes_written + len(encoded) > cap_bytes:
                    print(f"  Reached 1GB cap at {total_docs:,} docs")
                    break
                f.write(line)
                bytes_written += len(encoded)
                total_chars += len(text)
                total_docs += 1
                if total_docs % 10000 == 0:
                    print(f"    sangraha_unverified: {total_docs:,} docs, {bytes_written/(1024**2):.1f} MB written...")

        print(f"  sangraha_unverified: DONE — {total_docs:,} docs, {bytes_written/(1024**2):.1f} MB, ~{total_chars/CHARS_PER_TOKEN/1e6:.1f}M tokens")
    except Exception as e:
        print(f"  sangraha_unverified FAILED: {e}")
        return 0, 0

    return total_chars, total_docs


def main():
    os.makedirs(RAW_DIR, exist_ok=True)

    # STEP 1: Calculate current tokens
    stats, grand_total_chars, grand_total_tokens = calculate_current_tokens()

    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chars_per_token_assumed": CHARS_PER_TOKEN,
        "sufficient_threshold_tokens": SUFFICIENT_TOKENS,
        "sources": stats,
        "total_estimated_chars": grand_total_chars,
        "total_estimated_tokens": grand_total_tokens,
        "total_estimated_tokens_M": round(grand_total_tokens / 1e6, 1),
        "status": None,
        "additional_downloads": {},
    }

    if grand_total_tokens >= SUFFICIENT_TOKENS:
        print("\n>>> SUFFICIENT <<<")
        print(f"    Estimated {grand_total_tokens/1e6:.1f}M tokens >= 600M threshold.")
        print(f"    We have well above 500M tokens. No additional downloads needed.")
        result["status"] = "SUFFICIENT"
    else:
        print(f"\nNOT SUFFICIENT: only ~{grand_total_tokens/1e6:.1f}M tokens estimated.")
        print("Attempting additional downloads...\n")
        result["status"] = "INSUFFICIENT — downloading more"

        # Download fineweb-2
        fw2_path = os.path.join(RAW_DIR, "fineweb2_hi.txt")
        fw2_chars, fw2_docs = download_fineweb2(fw2_path)
        result["additional_downloads"]["fineweb2_hi"] = {
            "path": fw2_path,
            "chars": fw2_chars,
            "docs": fw2_docs,
            "estimated_tokens": int(fw2_chars / CHARS_PER_TOKEN),
        }

        # Download MADLAD-400
        madlad_path = os.path.join(RAW_DIR, "madlad_hi.txt")
        madlad_chars, madlad_docs = download_madlad(madlad_path)
        result["additional_downloads"]["madlad_hi"] = {
            "path": madlad_path,
            "chars": madlad_chars,
            "docs": madlad_docs,
            "estimated_tokens": int(madlad_chars / CHARS_PER_TOKEN),
        }

        # Download sangraha unverified
        sgu_path = os.path.join(RAW_DIR, "sangraha_unverified_hi.txt")
        sgu_chars, sgu_docs = download_sangraha_unverified(sgu_path)
        result["additional_downloads"]["sangraha_unverified_hi"] = {
            "path": sgu_path,
            "chars": sgu_chars,
            "docs": sgu_docs,
            "estimated_tokens": int(sgu_chars / CHARS_PER_TOKEN),
        }

        # Recompute total
        extra_tokens = sum(
            v["estimated_tokens"] for v in result["additional_downloads"].values()
        )
        new_total = grand_total_tokens + extra_tokens
        result["new_total_estimated_tokens"] = new_total
        result["new_total_estimated_tokens_M"] = round(new_total / 1e6, 1)
        print(f"\nNew total estimated tokens after downloads: {new_total/1e6:.1f}M")

    # Save stats
    stats_path = os.path.join(RAW_DIR, "token_estimate.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nStats saved to: {stats_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
