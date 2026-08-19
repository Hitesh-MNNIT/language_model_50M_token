"""
Data Preprocessing Pipeline
Shared preprocessing logic for both Hindi and Bhojpuri.

Steps:
1. Unicode normalization (NFC)
2. Document splitting — paragraph + line level
3. Line-level cleaning: strip URLs, HTML tags, English-dominant lines
4. Remove non-Devanagari characters (keep Devanagari, spaces, Devanagari punctuation,
   Hindi numerals; strip Latin letters entirely)
5. Script-based filtering — keep only Devanagari-dominant documents (>=60%)
6. Quality filtering (min length, repetition ratio)
7. Deduplication (MD5 hash)
8. Train/validation/test split (98/1/1)
9. Statistics reporting
"""

import os
import sys
from pathlib import Path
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

NUM_WORKERS = max(1, multiprocessing.cpu_count() - 1)
CHUNK_SIZE  = 5000  # docs per parallel chunk

# ---------------------------------------------------------------------------
# Unicode ranges
# ---------------------------------------------------------------------------
# Devanagari block: U+0900–U+097F
# Devanagari Extended: U+A8E0–U+A8FF  (Vedic extensions — keep)
# Common Indic Number Forms: U+A830–U+A83F
_DEVANAGARI_RE = re.compile(r'[ऀ-ॿ꣠-ꣿ꠰-꠿]')

# Characters to KEEP in cleaned text:
#   - Devanagari block + extensions
#   - ASCII digits 0-9
#   - Devanagari digits ०-९ (U+0966–U+096F)
#   - Space, newline, tab
#   - Devanagari punctuation: । ॥ , . ! ? ; : ( ) " ' - –
#   - Common quote/dash chars
_KEEP_RE = re.compile(
    r'[^ऀ-ॿ꣠-ꣿ꠰-꠿'   # Devanagari
    r'0-9०-९'                              # digits
    r' \t\n'                                          # whitespace
    r'।॥,\.!\?;:\(\)\"\'\-\–\—'                     # punctuation
    r']'
)

# URL pattern
_URL_RE = re.compile(
    r'https?://\S+|www\.\S+|[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}',
    re.IGNORECASE
)

# HTML tag residue
_HTML_RE = re.compile(r'<[^>]{1,80}>')

# Lines that are mostly ASCII (likely English — skip entire line)
_ASCII_DOMINANT_RE = re.compile(r'^[a-zA-Z0-9 \t\.,!\?;:\-\(\)\"\'/]{10,}$')


# ---------------------------------------------------------------------------
# Per-document cleaning helpers
# ---------------------------------------------------------------------------

def normalize_unicode(text: str) -> str:
    """NFC normalization + zero-width char removal + dandas fix."""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[​‌‍﻿]', '', text)  # zero-width chars
    text = text.replace('।।', '॥')
    return text


def clean_line(line: str) -> str:
    """
    Clean a single line:
      - strip URLs and HTML tags
      - remove non-Devanagari/non-essential characters
      - collapse whitespace
    """
    line = _URL_RE.sub(' ', line)
    line = _HTML_RE.sub(' ', line)
    line = _KEEP_RE.sub(' ', line)         # strip Latin letters etc.
    line = re.sub(r' {2,}', ' ', line)    # collapse spaces
    return line.strip()


def split_into_docs(raw_text: str, min_line_chars: int = 20) -> list:
    """
    Split raw file content into documents.

    Strategy:
      1. Split on blank lines (paragraph boundaries) → candidate paragraphs
      2. Within each paragraph, further split on sentence-ending dandas (। ॥)
         if the paragraph is very long (>800 chars) to avoid monster docs
      3. Drop lines shorter than min_line_chars or ASCII-dominant before joining
    """
    paragraphs = re.split(r'\n{2,}', raw_text)
    docs = []
    for para in paragraphs:
        # Filter individual lines
        lines = []
        for ln in para.split('\n'):
            ln = ln.strip()
            if len(ln) < min_line_chars:
                continue
            if _ASCII_DOMINANT_RE.match(ln):
                continue          # skip English-dominant lines
            lines.append(ln)
        if not lines:
            continue
        joined = ' '.join(lines)
        # If very long, split on sentence boundaries to keep docs manageable
        if len(joined) > 800:
            sentences = re.split(r'(?<=[।॥])\s+', joined)
            current = []
            current_len = 0
            for sent in sentences:
                current.append(sent)
                current_len += len(sent)
                if current_len >= 300:
                    docs.append(' '.join(current))
                    current = []
                    current_len = 0
            if current:
                docs.append(' '.join(current))
        else:
            docs.append(joined)
    return docs


def is_devanagari_dominant(text: str, threshold: float = 0.60) -> bool:
    """At least `threshold` fraction of chars must be Devanagari."""
    if not text:
        return False
    dev = len(_DEVANAGARI_RE.findall(text))
    return dev / len(text) >= threshold


def quality_filter(text: str, min_chars: int = 150,
                   max_rep_ratio: float = 0.4) -> bool:
    """Filter low-quality documents."""
    if len(text) < min_chars:
        return False
    words = text.split()
    if len(words) < 10:
        return False
    # Repetition: most common word dominates
    counts = Counter(words)
    if counts.most_common(1)[0][1] / len(words) > max_rep_ratio:
        return False
    # Must have some alphabetic Devanagari content
    dev_chars = len(_DEVANAGARI_RE.findall(text))
    if dev_chars < 50:
        return False
    return True


def compute_hash(text: str) -> str:
    """MD5 hash of whitespace-normalised lowercase text for dedup."""
    normalised = re.sub(r'\s+', ' ', text.strip().lower())
    return hashlib.md5(normalised.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Parallel worker (top-level for pickling)
# ---------------------------------------------------------------------------

def _process_chunk(chunk: list) -> list:
    """
    Per-chunk pipeline: normalize → split → clean → filter → return docs.
    Called from ProcessPoolExecutor workers.
    """
    results = []
    for raw_doc in chunk:
        # 1. NFC normalise
        raw_doc = normalize_unicode(raw_doc)
        # 2. Split into sub-docs (handles long paragraphs)
        sub_docs = split_into_docs(raw_doc)
        for doc in sub_docs:
            # 3. Clean each line / remove Latin chars
            doc = clean_line(doc)
            if not doc:
                continue
            # 4. Script filter
            if not is_devanagari_dominant(doc):
                continue
            # 5. Quality filter
            if not quality_filter(doc):
                continue
            results.append(doc)
    return results


def _chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def preprocess_corpus(input_dir, output_dir, language, min_doc_chars=150):
    """
    Streaming preprocessing pipeline — one file at a time to stay within RAM.
    """
    print(f"\n{'='*60}")
    print(f"Preprocessing: {language.upper()}  [{NUM_WORKERS} workers, streaming]")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    txt_files = sorted(
        [os.path.join(input_dir, f)
         for f in os.listdir(input_dir) if f.endswith('.txt')]
    )
    if not txt_files:
        print(f"  [WARNING] No .txt files in {input_dir}")
        return {}

    train_path = os.path.join(output_dir, 'train.txt')
    val_path   = os.path.join(output_dir, 'val.txt')
    test_path  = os.path.join(output_dir, 'test.txt')

    seen_hashes = set()
    random.seed(42)

    counts = {'train': 0, 'val': 0, 'test': 0}
    chars  = {'train': 0, 'val': 0, 'test': 0}
    total_raw = total_filtered = total_unique = 0

    print(f"\n  Processing {len(txt_files)} files...")

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex, \
         open(train_path, 'w', encoding='utf-8') as train_f, \
         open(val_path,   'w', encoding='utf-8') as val_f, \
         open(test_path,  'w', encoding='utf-8') as test_f:

        split_files = {'train': train_f, 'val': val_f, 'test': test_f}

        for filepath in tqdm(txt_files, desc='  Files', unit='file',
                             dynamic_ncols=True):
            fname = os.path.basename(filepath)
            try:
                with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                    content = f.read()
                # Top-level split: blank-line separated chunks as raw docs
                raw_docs = [d.strip() for d in content.split('\n\n')
                            if len(d.strip()) > min_doc_chars]
                del content
            except Exception as e:
                tqdm.write(f'    [SKIP] {fname}: {e}')
                continue

            total_raw += len(raw_docs)

            # Filter in parallel chunks
            doc_chunks = list(_chunks(raw_docs, CHUNK_SIZE))
            del raw_docs

            filtered = []
            for result in ex.map(_process_chunk, doc_chunks):
                filtered.extend(result)
            del doc_chunks

            # Dedup + probabilistic 98/1/1 split
            file_unique = 0
            for doc in filtered:
                h = compute_hash(doc)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                file_unique += 1

                r = random.random()
                split = 'train' if r < 0.98 else ('val' if r < 0.99 else 'test')
                split_files[split].write(doc + '\n\n')
                counts[split] += 1
                chars[split]  += len(doc)

            tqdm.write(f'    {fname}: {len(filtered):,} filtered → {file_unique:,} unique')
            total_filtered += len(filtered)
            total_unique   += file_unique
            del filtered

    total_chars = sum(chars.values())
    avg_doc_len = total_chars / max(total_unique, 1)

    stats = {
        'language': language,
        'num_workers': NUM_WORKERS,
        'total_documents': total_unique,
        'total_characters': total_chars,
        'avg_doc_length_chars': round(avg_doc_len, 1),
        'splits': counts,
        'train_chars': chars['train'],
        'val_chars':   chars['val'],
        'test_chars':  chars['test'],
        'raw_documents':       total_raw,
        'filter_pass_rate':    round(100 * total_filtered / max(total_raw, 1), 2),
        'duplicates_removed':  total_filtered - total_unique,
    }

    stats_path = os.path.join(output_dir, 'corpus_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n  SUMMARY — {language.upper()}:")
    print(f"    Workers:        {NUM_WORKERS}")
    print(f"    Raw docs:       {total_raw:,}")
    print(f"    After filter:   {total_filtered:,}")
    print(f"    After dedup:    {total_unique:,}")
    print(f"    Filter rate:    {stats['filter_pass_rate']}%")
    print(f"    Duplicates:     {stats['duplicates_removed']:,}")
    print(f"    Avg doc length: {avg_doc_len:.0f} chars")
    print(f"    Train/Val/Test: {counts['train']:,} / {counts['val']:,} / {counts['test']:,}")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Preprocess corpus for tokenizer training')
    parser.add_argument('--language', choices=['hindi', 'bhojpuri', 'both'],
                        default='both')
    parser.add_argument('--workers', type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    if args.workers != NUM_WORKERS:
        NUM_WORKERS = args.workers

    base_dir = str(Path(__file__).resolve().parents[1])

    def _combine_and_run(lang, raw_dir, manual_dir, output_dir):
        combined = os.path.join(base_dir, f'{lang}/data/combined_raw')
        os.makedirs(combined, exist_ok=True)
        for src_dir in [raw_dir, manual_dir]:
            if os.path.exists(src_dir):
                for fn in os.listdir(src_dir):
                    if fn.endswith('.txt'):
                        src = os.path.join(src_dir, fn)
                        dst = os.path.join(combined, fn)
                        if not os.path.exists(dst):
                            os.symlink(src, dst)
        return preprocess_corpus(combined, output_dir, lang)

    if args.language in ('hindi', 'both'):
        _combine_and_run(
            'hindi',
            os.path.join(base_dir, 'hindi/data/raw'),
            os.path.join(base_dir, 'hindi/data/manual'),
            os.path.join(base_dir, 'hindi/data/processed'),
        )

    if args.language in ('bhojpuri', 'both'):
        _combine_and_run(
            'bhojpuri',
            os.path.join(base_dir, 'bhojpuri/data/raw'),
            os.path.join(base_dir, 'bhojpuri/data/manual'),
            os.path.join(base_dir, 'bhojpuri/data/processed'),
        )

    print('\n\nPreprocessing complete!')
