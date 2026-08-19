#!/usr/bin/env python3
"""
Part 3: Collect Bhojpuri Wikipedia text via MediaWiki API.
"""
import sys
import json
import time
import re
import requests
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

OUTPUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_bhojpuri.txt')
STATS_OUTPUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_stats.json')
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) ManualDataCollector/1.0 (Academic)"}
API_URL = "https://bh.wikipedia.org/w/api.php"
TARGET_DOCS = 300
BATCH_SIZE = 20


def devanagari_ratio(text):
    if not text or len(text.strip()) < 20:
        return 0.0
    d = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    t = sum(1 for ch in text if not ch.isspace())
    return d / t if t > 0 else 0.0


def clean_text(text):
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\[संपादन करीं\]|\[edit\]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    collected = []
    attempts = 0

    print(f"Collecting Bhojpuri Wikipedia text (target: {TARGET_DOCS} docs)...")

    while len(collected) < TARGET_DOCS and attempts < TARGET_DOCS * 4:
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
                # Lower threshold for Bhojpuri - may have mixed scripts
                if len(extract) > 50 and devanagari_ratio(extract) >= 0.25:
                    collected.append(extract)

        attempts += BATCH_SIZE
        if attempts % 100 < BATCH_SIZE:
            print(f"  Progress: {attempts} pages processed, {len(collected)} docs collected")

        time.sleep(1)

    # Save
    text_output = "\n\n".join(collected)
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        f.write(text_output)

    stats = {
        "total_chars": len(text_output),
        "total_docs": len(collected),
        "sources": [{"name": "Bhojpuri Wikipedia", "url": "https://bh.wikipedia.org", "docs": len(collected)}]
    }
    with open(STATS_OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nDone: {len(collected)} docs, {len(text_output):,} chars")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
