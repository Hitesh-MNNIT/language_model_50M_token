#!/usr/bin/env python3
"""
Part 1: Collect Hindi Wikipedia text via MediaWiki API (fast batch method).
"""
import sys
import json
import time
import re
import requests
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

OUTPUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'hindi_wikipedia.txt')
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) ManualDataCollector/1.0 (Academic)"}
API_URL = "https://hi.wikipedia.org/w/api.php"
TARGET_DOCS = 250
BATCH_SIZE = 20


def devanagari_ratio(text):
    if not text or len(text.strip()) < 20:
        return 0.0
    d = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    t = sum(1 for ch in text if not ch.isspace())
    return d / t if t > 0 else 0.0


def clean_text(text):
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\[संपादित करें\]|\[edit\]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    collected = []
    attempts = 0

    print(f"Collecting Hindi Wikipedia text (target: {TARGET_DOCS} docs)...")

    while len(collected) < TARGET_DOCS and attempts < TARGET_DOCS * 3:
        # Get random pages
        try:
            resp = session.get(API_URL, params={
                "action": "query", "format": "json",
                "list": "random", "rnnamespace": "0",
                "rnlimit": str(BATCH_SIZE)
            }, timeout=15)
            pages = resp.json().get("query", {}).get("random", [])
            page_ids = [str(p["id"]) for p in pages]
        except Exception as e:
            print(f"  Error getting random pages: {e}")
            attempts += BATCH_SIZE
            time.sleep(1)
            continue

        time.sleep(0.5)

        # Fetch extracts
        try:
            resp2 = session.get(API_URL, params={
                "action": "query", "format": "json",
                "prop": "extracts", "explaintext": "true",
                "exsectionformat": "plain",
                "pageids": "|".join(page_ids)
            }, timeout=20)
            pages_data = resp2.json().get("query", {}).get("pages", {})
        except Exception as e:
            print(f"  Error fetching extracts: {e}")
            attempts += BATCH_SIZE
            time.sleep(1)
            continue

        for pid, pdata in pages_data.items():
            extract = pdata.get("extract", "")
            if extract:
                extract = clean_text(extract)
                if len(extract) > 100 and devanagari_ratio(extract) >= 0.35:
                    collected.append(extract)

        attempts += BATCH_SIZE
        if attempts % 100 < BATCH_SIZE:
            print(f"  Progress: {attempts} pages processed, {len(collected)} docs collected")

        time.sleep(1)

    # Save
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        f.write("\n\n".join(collected))

    total_chars = sum(len(t) for t in collected)
    print(f"\nDone: {len(collected)} docs, {total_chars:,} chars")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
