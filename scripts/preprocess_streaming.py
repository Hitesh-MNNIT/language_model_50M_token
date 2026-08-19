"""
Streaming Batch Preprocessor — memory-efficient version.

Processes each source file independently:
1. Read file in chunks → filter → write passing docs to intermediate file
2. After all files processed, streaming dedup (only hashes in RAM)
3. Count lines, then stream-write train/val/test splits

Peak memory: O(hash_set) ≈ 200MB for 10M docs, NOT O(corpus_size).
"""

import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import unicodedata
import hashlib
import json
import re
import random
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from pathlib import Path

NUM_WORKERS = max(1, multiprocessing.cpu_count() - 1)
CHUNK_SIZE = 5000


def normalize_unicode(text):
    """NFC normalization + Devanagari-specific cleanup."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r'[​‌‍﻿]', '', text)
    text = text.replace('।।', '॥')
    return text


def is_devanagari_dominant(text, threshold=0.4):
    """Check if text is at least threshold% Devanagari characters."""
    if len(text) == 0:
        return False
    devanagari = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    return devanagari / len(text) >= threshold


def compute_hash(text):
    """Compute MD5 hash of normalized text for deduplication."""
    normalized = re.sub(r'\s+', ' ', text.strip().lower())
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()


def quality_filter(text, min_chars=100, max_repetition_ratio=0.5):
    """Filter out low-quality documents."""
    if len(text) < min_chars:
        return False
    words = text.split()
    if len(words) < 5:
        return False
    word_counts = Counter(words)
    most_common_freq = word_counts.most_common(1)[0][1]
    if most_common_freq / len(words) > max_repetition_ratio:
        return False
    alpha_ratio = sum(1 for c in text if c.isalpha()) / len(text)
    if alpha_ratio < 0.4:
        return False
    return True


def _process_chunk(chunk):
    """Filter a chunk of docs: normalize + Devanagari check + quality filter."""
    results = []
    for doc in chunk:
        doc = normalize_unicode(doc)
        if is_devanagari_dominant(doc) and quality_filter(doc):
            results.append(doc)
    return results


def _chunks(lst, n):
    """Yield successive chunks of size n."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def process_single_file(filepath, output_path, min_doc_chars=100):
    """
    Process a single source file: read, filter, write passing docs to output.
    For large files (>500MB), reads in streaming chunks to avoid memory issues.

    Args:
        filepath: input .txt file
        output_path: intermediate output file (append mode)
        min_doc_chars: minimum document length

    Returns:
        (total_docs, kept_docs) counts
    """
    fsize = os.path.getsize(filepath)

    # For files > 500MB, stream in chunks
    if fsize > 500 * 1024 * 1024:
        return _process_large_file(filepath, output_path, min_doc_chars)

    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
    except Exception as e:
        print(f"    [ERROR] {filepath}: {e}")
        return 0, 0

    docs = [d.strip() for d in content.split('\n\n') if len(d.strip()) > min_doc_chars]
    total = len(docs)
    del content

    if total == 0:
        return 0, 0

    # Process in parallel chunks
    doc_chunks = list(_chunks(docs, CHUNK_SIZE))
    kept_count = 0

    with ProcessPoolExecutor(max_workers=min(NUM_WORKERS, len(doc_chunks))) as ex:
        with open(output_path, 'a', encoding='utf-8') as f:
            for result in ex.map(_process_chunk, doc_chunks):
                for doc in result:
                    f.write(doc.replace('\n', ' ') + '\n')
                    kept_count += 1

    del docs  # free memory immediately
    return total, kept_count


def _process_large_file(filepath, output_path, min_doc_chars=100):
    """
    Stream-process a large file in 200MB read chunks.
    Splits on paragraph boundaries, filters, writes immediately.

    Args:
        filepath: large input file
        output_path: intermediate output (append)
        min_doc_chars: minimum doc length

    Returns:
        (total_docs, kept_docs)
    """
    total = 0
    kept_count = 0
    buffer = ""
    read_size = 200 * 1024 * 1024  # 200MB chunks

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        while True:
            chunk = f.read(read_size)
            if not chunk:
                break
            buffer += chunk

            # Split on double-newline, keep last incomplete part in buffer
            parts = buffer.split('\n\n')
            buffer = parts[-1]  # might be incomplete doc
            docs = [d.strip() for d in parts[:-1] if len(d.strip()) > min_doc_chars]

            if not docs:
                continue

            total += len(docs)
            doc_chunks = list(_chunks(docs, CHUNK_SIZE))

            with ProcessPoolExecutor(max_workers=min(NUM_WORKERS, len(doc_chunks))) as ex:
                with open(output_path, 'a', encoding='utf-8') as fout:
                    for result in ex.map(_process_chunk, doc_chunks):
                        for doc in result:
                            fout.write(doc.replace('\n', ' ') + '\n')
                            kept_count += 1

            del docs, doc_chunks

    # Process remaining buffer
    if buffer.strip() and len(buffer.strip()) > min_doc_chars:
        total += 1
        doc = normalize_unicode(buffer.strip())
        if is_devanagari_dominant(doc) and quality_filter(doc):
            with open(output_path, 'a', encoding='utf-8') as fout:
                fout.write(doc.replace('\n', ' ') + '\n')
                kept_count += 1

    return total, kept_count


def streaming_dedup(input_path, output_path):
    """
    Deduplicate line-by-line (streaming). Only hash set in memory.

    Args:
        input_path: intermediate file (one doc per line)
        output_path: deduplicated output file

    Returns:
        (total_lines, unique_lines) counts
    """
    seen = set()
    total = 0
    unique = 0

    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in tqdm(fin, desc="    Deduplicating", unit="doc",
                        dynamic_ncols=True, miniters=100000):
            total += 1
            h = hashlib.md5(re.sub(r'\s+', ' ', line.strip().lower()).encode('utf-8')).hexdigest()
            if h not in seen:
                seen.add(h)
                fout.write(line)
                unique += 1

    return total, unique


def streaming_split(input_path, output_dir, seed=42):
    """
    Split deduplicated file into train/val/test (98/1/1) by streaming.

    Shuffles line offsets, then writes each split.

    Args:
        input_path: deduplicated file (one doc per line)
        output_dir: directory for train.txt, val.txt, test.txt
        seed: random seed

    Returns:
        dict of split sizes
    """
    # Count lines
    print("    Counting documents...")
    n_lines = 0
    with open(input_path, 'r', encoding='utf-8') as f:
        for _ in f:
            n_lines += 1
    print(f"    Total: {n_lines:,} documents")

    # Generate shuffled indices
    random.seed(seed)
    indices = list(range(n_lines))
    random.shuffle(indices)

    train_end = int(n_lines * 0.98)
    val_end = int(n_lines * 0.99)

    # Assign each index to a split
    split_assignment = ['test'] * n_lines
    for i in range(train_end):
        split_assignment[indices[i]] = 'train'
    for i in range(train_end, val_end):
        split_assignment[indices[i]] = 'val'

    del indices  # free memory

    # Stream through file, write to appropriate split
    train_path = os.path.join(output_dir, "train.txt")
    val_path = os.path.join(output_dir, "val.txt")
    test_path = os.path.join(output_dir, "test.txt")

    counts = {'train': 0, 'val': 0, 'test': 0}
    chars = {'train': 0, 'val': 0, 'test': 0}

    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(train_path, 'w', encoding='utf-8') as f_train, \
         open(val_path, 'w', encoding='utf-8') as f_val, \
         open(test_path, 'w', encoding='utf-8') as f_test:

        handles = {'train': f_train, 'val': f_val, 'test': f_test}

        for i, line in enumerate(tqdm(fin, total=n_lines, desc="    Writing splits",
                                       unit="doc", dynamic_ncols=True, miniters=100000)):
            split = split_assignment[i]
            # Write as paragraph (double newline separated) for compatibility
            handles[split].write(line.strip() + '\n\n')
            counts[split] += 1
            chars[split] += len(line)

    return counts, chars


def preprocess_corpus_streaming(input_dir, output_dir, language, min_doc_chars=100):
    """
    Full streaming preprocessing pipeline for a single language.

    Memory-efficient: processes one file at a time, streams dedup and split.
    """
    print(f"\n{'='*60}")
    print(f"Preprocessing (streaming): {language.upper()}")
    print(f"  Workers: {NUM_WORKERS}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    txt_files = sorted(
        [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith('.txt')]
    )
    if not txt_files:
        print(f"  [WARNING] No .txt files in {input_dir}")
        return {}

    # Step 1: Process each file → intermediate filtered output
    intermediate_path = os.path.join(output_dir, "_intermediate_filtered.txt")
    # Remove old intermediate if exists
    if os.path.exists(intermediate_path):
        os.remove(intermediate_path)

    print(f"\n  Step 1/3 — Filtering {len(txt_files)} files (one at a time)...")
    total_raw = 0
    total_kept = 0

    pbar = tqdm(txt_files, desc="  Files processed", unit="file", dynamic_ncols=True)
    for filepath in pbar:
        fname = os.path.basename(filepath)
        fsize = os.path.getsize(filepath) / (1024*1024)
        pbar.set_postfix({"file": fname[:25], "MB": f"{fsize:.0f}"})

        raw, kept = process_single_file(filepath, intermediate_path, min_doc_chars)
        total_raw += raw
        total_kept += kept
        pct = (kept/raw*100) if raw > 0 else 0
        tqdm.write(f"    {fname}: {raw:,} → {kept:,} ({pct:.0f}%)")

    pbar.close()

    print(f"\n  Step 1 done: {total_raw:,} raw → {total_kept:,} kept ({total_kept/max(total_raw,1)*100:.1f}%)")
    int_size = os.path.getsize(intermediate_path) / (1024*1024*1024)
    print(f"  Intermediate file: {int_size:.2f} GB")

    # Step 2: Streaming deduplication
    print(f"\n  Step 2/3 — Streaming deduplication...")
    deduped_path = os.path.join(output_dir, "_deduped.txt")
    total_lines, unique_lines = streaming_dedup(intermediate_path, deduped_path)
    print(f"  Dedup: {total_lines:,} → {unique_lines:,} (removed {total_lines - unique_lines:,})")

    # Remove intermediate
    os.remove(intermediate_path)

    # Step 3: Stream split
    print(f"\n  Step 3/3 — Splitting (98/1/1, seed=42)...")
    counts, chars = streaming_split(deduped_path, output_dir, seed=42)

    # Remove deduped intermediate
    os.remove(deduped_path)

    # Stats
    total_chars = sum(chars.values())
    avg_doc_len = total_chars / max(unique_lines, 1)

    stats = {
        "language": language,
        "num_workers": NUM_WORKERS,
        "total_documents": unique_lines,
        "total_characters": total_chars,
        "avg_doc_length_chars": round(avg_doc_len, 1),
        "splits": counts,
        "train_chars": chars['train'],
        "val_chars": chars['val'],
        "test_chars": chars['test'],
        "raw_documents": total_raw,
        "filter_pass_rate": round(total_kept / max(total_raw, 1) * 100, 2),
        "duplicates_removed": total_lines - unique_lines,
    }

    stats_path = os.path.join(output_dir, "corpus_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n  SUMMARY — {language.upper()}:")
    print(f"    Raw docs:      {total_raw:,}")
    print(f"    After filter:  {total_kept:,} ({stats['filter_pass_rate']}% pass)")
    print(f"    After dedup:   {unique_lines:,}")
    print(f"    Total chars:   {total_chars:,}")
    print(f"    Avg doc len:   {avg_doc_len:.0f} chars")
    print(f"    Train/Val/Test: {counts['train']:,} / {counts['val']:,} / {counts['test']:,}")

    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Streaming batch preprocessor")
    parser.add_argument("--language", choices=["hindi", "bhojpuri", "both"], default="both")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    if args.workers != NUM_WORKERS:
        NUM_WORKERS = args.workers

    base_dir = str(Path(__file__).resolve().parents[2] / 'lma-project')

    if args.language in ("hindi", "both"):
        preprocess_corpus_streaming(
            input_dir=os.path.join(base_dir, "hindi/data/combined_raw"),
            output_dir=os.path.join(base_dir, "hindi/data/processed"),
            language="hindi",
        )

    if args.language in ("bhojpuri", "both"):
        preprocess_corpus_streaming(
            input_dir=os.path.join(base_dir, "bhojpuri/data/combined_raw"),
            output_dir=os.path.join(base_dir, "bhojpuri/data/processed"),
            language="bhojpuri",
        )

    print("\n\nPreprocessing complete!")
