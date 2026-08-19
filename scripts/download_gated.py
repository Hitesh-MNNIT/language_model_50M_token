"""
Download Gated HuggingFace Datasets
====================================
Reads HF token from .hf_credentials file and downloads gated datasets
that require authentication.

Usage:
  1. Get your token from https://huggingface.co/settings/tokens (Read access)
  2. Paste it in .hf_credentials: HF_TOKEN=hf_xxxxx
  3. Request access to gated datasets on their HuggingFace pages
  4. Run this script: python scripts/download_gated.py

Gated datasets this script handles:
  - oscar-corpus/OSCAR-2301 (Hindi)
  - ai4bharat/IndicCorpV2 (Hindi, Bhojpuri if available)
  - ai4bharat/IN22-Gen (Hindi)
  - abhiprd2000/Bhojpuri-Behavioral-Corpus-8K (Bhojpuri)
"""

import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

# Load credentials from file
CRED_FILE = str(Path(__file__).resolve().parents[2] / 'lma-project' / '.hf_credentials')

def load_hf_token():
    """Read HF_TOKEN from credentials file."""
    if not os.path.exists(CRED_FILE):
        print(f"ERROR: Credentials file not found: {CRED_FILE}")
        print("Create it with: HF_TOKEN=hf_your_token_here")
        sys.exit(1)

    with open(CRED_FILE, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('HF_TOKEN=') and not line.endswith('HERE'):
                token = line.split('=', 1)[1].strip()
                if token and token.startswith('hf_'):
                    return token

    print("ERROR: No valid HF_TOKEN found in .hf_credentials")
    print("Get your token from: https://huggingface.co/settings/tokens")
    print("Paste it as: HF_TOKEN=hf_xxxxx")
    sys.exit(1)


# Set environment BEFORE importing datasets
token = load_hf_token()
os.environ['HF_TOKEN'] = token
os.environ['HF_HOME'] = str(Path(__file__).resolve().parents[2] / '.hf_cache')
os.environ['HF_DATASETS_CACHE'] = str(Path(__file__).resolve().parents[2] / '.hf_cache' / 'datasets')
os.environ['HUGGING_FACE_HUB_TOKEN'] = token

import json
from datasets import load_dataset
from huggingface_hub import login
from pathlib import Path

# Authenticate
login(token=token)
print("HuggingFace authentication successful!\n")

HINDI_OUTPUT = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'raw')
BHOJPURI_OUTPUT = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'bhojpuri' / 'data' / 'raw')
HINDI_MANUAL = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
BHOJPURI_MANUAL = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'bhojpuri' / 'data' / 'manual')

os.makedirs(HINDI_OUTPUT, exist_ok=True)
os.makedirs(BHOJPURI_OUTPUT, exist_ok=True)
os.makedirs(HINDI_MANUAL, exist_ok=True)
os.makedirs(BHOJPURI_MANUAL, exist_ok=True)

stats = {}


def download_oscar_hindi():
    """Download OSCAR-2301 Hindi (gated)."""
    print("=" * 60)
    print("Downloading OSCAR-2301 Hindi (gated)")
    print("  Request access first at: https://huggingface.co/datasets/oscar-corpus/OSCAR-2301")
    print("=" * 60)

    output_file = os.path.join(HINDI_MANUAL, "oscar_hi.txt")
    if os.path.exists(output_file) and os.path.getsize(output_file) > 1_000_000:
        print(f"  Already exists: {output_file}, skipping.")
        return

    try:
        ds = load_dataset(
            "oscar-corpus/OSCAR-2301",
            language="hi",
            split="train",
            streaming=True,
        )

        char_count = 0
        doc_count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get('text', '')
                if len(text.strip()) > 50:
                    f.write(text.strip() + '\n\n')
                    char_count += len(text)
                    doc_count += 1
                if doc_count % 100000 == 0 and doc_count > 0:
                    print(f"  Progress: {doc_count:,} docs, {char_count:,} chars")
                if char_count > 2_000_000_000:  # 2GB cap
                    break

        stats['oscar_hi'] = {"docs": doc_count, "chars": char_count, "status": "success"}
        print(f"  Done: {doc_count:,} docs, {char_count:,} chars")

    except Exception as e:
        stats['oscar_hi'] = {"error": str(e), "status": "failed"}
        print(f"  Failed: {e}")
        print("  → Have you requested access at the dataset page?")


def download_indiccorp_v2():
    """Download IndicCorp v2 (gated)."""
    print("\n" + "=" * 60)
    print("Downloading AI4Bharat IndicCorp v2 (gated)")
    print("  Request access at: https://huggingface.co/datasets/ai4bharat/IndicCorpV2")
    print("=" * 60)

    # Try Hindi
    output_file = os.path.join(HINDI_MANUAL, "indiccorp_v2_hi.txt")
    if os.path.exists(output_file) and os.path.getsize(output_file) > 1_000_000:
        print(f"  Already exists: {output_file}, skipping.")
    else:
        try:
            ds = load_dataset(
                "ai4bharat/IndicCorpV2",
                "hi",
                split="train",
                streaming=True,
            )

            char_count = 0
            doc_count = 0
            with open(output_file, 'w', encoding='utf-8') as f:
                for example in ds:
                    text = example.get('text', '')
                    if len(text.strip()) > 50:
                        f.write(text.strip() + '\n\n')
                        char_count += len(text)
                        doc_count += 1
                    if doc_count % 100000 == 0 and doc_count > 0:
                        print(f"  Hindi progress: {doc_count:,} docs, {char_count:,} chars")
                    if char_count > 2_000_000_000:
                        break

            stats['indiccorp_v2_hi'] = {"docs": doc_count, "chars": char_count, "status": "success"}
            print(f"  Hindi done: {doc_count:,} docs, {char_count:,} chars")

        except Exception as e:
            stats['indiccorp_v2_hi'] = {"error": str(e), "status": "failed"}
            print(f"  Hindi failed: {e}")

    # Try Bhojpuri
    output_file_bho = os.path.join(BHOJPURI_MANUAL, "indiccorp_v2_bho.txt")
    try:
        ds = load_dataset(
            "ai4bharat/IndicCorpV2",
            "bho",
            split="train",
            streaming=True,
        )

        char_count = 0
        doc_count = 0
        with open(output_file_bho, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get('text', '')
                if len(text.strip()) > 30:
                    f.write(text.strip() + '\n\n')
                    char_count += len(text)
                    doc_count += 1
                if doc_count % 10000 == 0 and doc_count > 0:
                    print(f"  Bhojpuri progress: {doc_count:,} docs, {char_count:,} chars")

        stats['indiccorp_v2_bho'] = {"docs": doc_count, "chars": char_count, "status": "success"}
        print(f"  Bhojpuri done: {doc_count:,} docs, {char_count:,} chars")

    except Exception as e:
        stats['indiccorp_v2_bho'] = {"error": str(e), "status": "failed"}
        print(f"  Bhojpuri failed: {e}")


def download_in22_gen():
    """Download IN22-Gen Hindi (gated)."""
    print("\n" + "=" * 60)
    print("Downloading AI4Bharat IN22-Gen (gated)")
    print("  Request access at: https://huggingface.co/datasets/ai4bharat/IN22-Gen")
    print("=" * 60)

    output_file = os.path.join(HINDI_MANUAL, "in22_gen_hi.txt")
    if os.path.exists(output_file) and os.path.getsize(output_file) > 100_000:
        print(f"  Already exists, skipping.")
        return

    try:
        ds = load_dataset(
            "ai4bharat/IN22-Gen",
            split="train",
            streaming=True,
        )

        char_count = 0
        doc_count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in ds:
                # Try to find Hindi text in the example
                text = ""
                for key in ['hi', 'hin', 'hindi', 'sentence_hi', 'text']:
                    if key in example:
                        text = str(example[key])
                        break
                if not text:
                    # Try nested structure
                    if 'translation' in example and 'hi' in example['translation']:
                        text = example['translation']['hi']

                if text and len(text.strip()) > 20:
                    f.write(text.strip() + '\n\n')
                    char_count += len(text)
                    doc_count += 1
                if doc_count % 50000 == 0 and doc_count > 0:
                    print(f"  Progress: {doc_count:,} docs, {char_count:,} chars")

        stats['in22_gen_hi'] = {"docs": doc_count, "chars": char_count, "status": "success"}
        print(f"  Done: {doc_count:,} docs, {char_count:,} chars")

    except Exception as e:
        stats['in22_gen_hi'] = {"error": str(e), "status": "failed"}
        print(f"  Failed: {e}")


def download_bhojpuri_behavioral():
    """Download Bhojpuri Behavioral Corpus 8K (gated)."""
    print("\n" + "=" * 60)
    print("Downloading Bhojpuri-Behavioral-Corpus-8K (gated)")
    print("  Request access at: https://huggingface.co/datasets/abhiprd2000/Bhojpuri-Behavioral-Corpus-8K")
    print("=" * 60)

    output_file = os.path.join(BHOJPURI_MANUAL, "bhojpuri_behavioral.txt")
    if os.path.exists(output_file) and os.path.getsize(output_file) > 10_000:
        print(f"  Already exists, skipping.")
        return

    try:
        ds = load_dataset(
            "abhiprd2000/Bhojpuri-Behavioral-Corpus-8K",
            split="train",
            streaming=True,
        )

        char_count = 0
        doc_count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get('text', '') or example.get('sentence', '') or str(list(example.values())[0])
                if len(text.strip()) > 20:
                    f.write(text.strip() + '\n\n')
                    char_count += len(text)
                    doc_count += 1

        stats['bhojpuri_behavioral'] = {"docs": doc_count, "chars": char_count, "status": "success"}
        print(f"  Done: {doc_count:,} docs, {char_count:,} chars")

    except Exception as e:
        stats['bhojpuri_behavioral'] = {"error": str(e), "status": "failed"}
        print(f"  Failed: {e}")


def download_xlsum_hindi():
    """Download XLSum Hindi summaries."""
    print("\n" + "=" * 60)
    print("Downloading XLSum Hindi (news summaries)")
    print("=" * 60)

    output_file = os.path.join(HINDI_MANUAL, "xlsum_hi.txt")
    if os.path.exists(output_file) and os.path.getsize(output_file) > 100_000:
        print(f"  Already exists, skipping.")
        return

    try:
        ds = load_dataset(
            "csebuetnlp/xlsum",
            "hindi",
            split="train",
            streaming=True,
        )

        char_count = 0
        doc_count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in ds:
                text = example.get('text', '') + ' ' + example.get('summary', '')
                if len(text.strip()) > 100:
                    f.write(text.strip() + '\n\n')
                    char_count += len(text)
                    doc_count += 1
                if doc_count % 10000 == 0 and doc_count > 0:
                    print(f"  Progress: {doc_count:,} docs, {char_count:,} chars")

        stats['xlsum_hi'] = {"docs": doc_count, "chars": char_count, "status": "success"}
        print(f"  Done: {doc_count:,} docs, {char_count:,} chars")

    except Exception as e:
        stats['xlsum_hi'] = {"error": str(e), "status": "failed"}
        print(f"  Failed: {e}")


if __name__ == "__main__":
    print("Downloading gated datasets with HF authentication")
    print("=" * 60)

    download_oscar_hindi()
    download_indiccorp_v2()
    download_in22_gen()
    download_bhojpuri_behavioral()
    download_xlsum_hindi()

    # Save stats
    stats_file = os.path.join(str(Path(__file__).resolve().parents[1]), "gated_download_stats.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n\nAll downloads attempted. Stats: {stats_file}")
    print("\nResults:")
    for k, v in stats.items():
        if v.get('status') == 'success':
            print(f"  ✓ {k}: {v.get('docs', 0):,} docs, {v.get('chars', 0):,} chars")
        else:
            print(f"  ✗ {k}: {v.get('error', 'unknown error')[:80]}")
