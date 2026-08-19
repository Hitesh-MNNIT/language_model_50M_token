#!/usr/bin/env python3
"""
Part 2: Collect Hindi Wikisource text via HTML scraping.
"""
import sys
import json
import time
import re
import requests
from bs4 import BeautifulSoup
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

OUTPUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'hindi_wikisource.txt')
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) ManualDataCollector/1.0 (Academic)"}
RANDOM_URL = "https://hi.wikisource.org/wiki/Special:Random"
TARGET_PAGES = 250
DELAY = 1.0


def devanagari_ratio(text):
    if not text or len(text.strip()) < 20:
        return 0.0
    d = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    t = sum(1 for ch in text if not ch.isspace())
    return d / t if t > 0 else 0.0


def clean_text(text):
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\[सम्पादन\]|\[संपादित करें\]|\[edit\]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    collected = []
    visited = set()
    failed = 0

    print(f"Collecting Hindi Wikisource text (target: {TARGET_PAGES} pages)...")

    for i in range(1, TARGET_PAGES + 1):
        try:
            resp = session.get(RANDOM_URL, allow_redirects=True, timeout=15)
            if resp.status_code == 200:
                url = resp.url
                if url in visited:
                    time.sleep(DELAY)
                    continue
                visited.add(url)

                soup = BeautifulSoup(resp.text, 'lxml')
                for tag in soup.find_all(['script', 'style', 'nav', 'footer', 'table', 'sup']):
                    tag.decompose()
                for cls in ['navbox', 'sidebar', 'metadata', 'mw-editsection',
                            'reflist', 'toc', 'catlinks', 'noprint']:
                    for elem in soup.find_all(class_=cls):
                        elem.decompose()

                content = soup.find('div', {'class': 'mw-parser-output'})
                if not content:
                    content = soup.find('div', {'id': 'mw-content-text'})
                if content:
                    parts = []
                    for el in content.find_all(['p', 'li', 'dd', 'div']):
                        t = el.get_text(separator=' ', strip=True)
                        if t and len(t) > 15:
                            parts.append(t)
                    text = "\n".join(parts)
                    text = clean_text(text)
                    if text and len(text) > 80 and devanagari_ratio(text) >= 0.40:
                        collected.append(text)
                    else:
                        failed += 1
                else:
                    failed += 1
            else:
                failed += 1
        except Exception as e:
            failed += 1

        if i % 50 == 0:
            print(f"  Progress: {i}/{TARGET_PAGES} | {len(collected)} docs | {failed} filtered")
        time.sleep(DELAY)

    # Save
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        f.write("\n\n".join(collected))

    total_chars = sum(len(t) for t in collected)
    print(f"\nDone: {len(collected)} docs, {total_chars:,} chars")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
