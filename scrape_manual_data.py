#!/usr/bin/env python3
"""
Supplemental scraper: collect Hindi Wikipedia + Bhojpuri Wikipedia via HTML.
Merges with existing Hindi Wikisource data.
"""

import sys
import json
import time
import re
import requests
from bs4 import BeautifulSoup
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

# Output paths
HINDI_OUTPUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi.txt')
HINDI_STATS = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_stats.json')
BHOJPURI_OUTPUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_bhojpuri.txt')
BHOJPURI_STATS = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_stats.json')

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0 ManualDataCollector/1.0"
}
DELAY = 0.5


def devanagari_ratio(text):
    if not text or len(text.strip()) < 20:
        return 0.0
    devanagari_chars = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    total_chars = sum(1 for ch in text if not ch.isspace())
    if total_chars == 0:
        return 0.0
    return devanagari_chars / total_chars


def clean_text(text):
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\[सम्पादन\]|\[संपादित करें\]|\[edit\]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def scrape_html(random_url, num_pages, language_name, threshold):
    """Scrape random pages from a wiki via HTML."""
    collected = []
    session = requests.Session()
    session.headers.update(HEADERS)
    visited = set()
    successful = 0
    failed = 0

    print(f"    Scraping {language_name} ({num_pages} pages, threshold={threshold})...")

    for i in range(1, num_pages + 1):
        try:
            resp = session.get(random_url, allow_redirects=True, timeout=15)
            if resp.status_code == 200:
                final_url = resp.url
                if final_url in visited:
                    time.sleep(DELAY)
                    continue
                visited.add(final_url)

                soup = BeautifulSoup(resp.text, 'lxml')
                # Remove unwanted elements
                for tag in soup.find_all(['script', 'style', 'nav', 'footer',
                                          'table', 'sup']):
                    tag.decompose()
                for cls in ['navbox', 'sidebar', 'metadata', 'mw-editsection',
                            'reflist', 'toc', 'catlinks', 'noprint', 'infobox',
                            'references']:
                    for elem in soup.find_all(class_=cls):
                        elem.decompose()

                content = soup.find('div', {'class': 'mw-parser-output'})
                if not content:
                    content = soup.find('div', {'id': 'mw-content-text'})
                if content:
                    parts = []
                    for el in content.find_all(['p', 'li', 'dd', 'h2', 'h3', 'h4']):
                        t = el.get_text(separator=' ', strip=True)
                        if t and len(t) > 10:
                            parts.append(t)
                    text = "\n".join(parts)
                    text = clean_text(text)
                    if text and len(text) > 50 and devanagari_ratio(text) >= threshold:
                        collected.append(text)
                        successful += 1
                    else:
                        failed += 1
                else:
                    failed += 1
            else:
                failed += 1
        except Exception as e:
            failed += 1

        if i % 50 == 0:
            print(f"      [{language_name}] {i}/{num_pages} | {successful} kept | {failed} filtered")
        time.sleep(DELAY)

    print(f"      Done: {successful} docs from {language_name}")
    return collected


def main():
    print("=" * 60)
    print("Manual Text Data Collection (Hindi + Bhojpuri)")
    print("=" * 60)

    # ===== HINDI =====
    print("\n[HINDI] Collecting data...")

    # Check if we already have Wikisource data
    existing_hindi = ""
    try:
        with open(HINDI_OUTPUT, 'r', encoding='utf-8') as f:
            existing_hindi = f.read()
        if len(existing_hindi) > 100000:
            print(f"  Found existing Hindi data: {len(existing_hindi):,} chars (keeping Wikisource data)")
    except FileNotFoundError:
        pass

    # Phase 1: Hindi Wikisource (only if we don't have it already)
    hindi_ws_texts = []
    if len(existing_hindi) < 100000:
        print("  Phase 1: Hindi Wikisource (300 pages)")
        hindi_ws_texts = scrape_html(
            random_url="https://hi.wikisource.org/wiki/%E0%A4%B5%E0%A4%BF%E0%A4%B6%E0%A5%87%E0%A4%B7:Random",
            num_pages=300,
            language_name="Hindi-Wikisource",
            threshold=0.40
        )
    else:
        print("  Phase 1: Using existing Wikisource data (already collected)")

    # Phase 2: Hindi Wikipedia (always scrape fresh)
    print("  Phase 2: Hindi Wikipedia (300 pages)")
    hindi_wp_texts = scrape_html(
        random_url="https://hi.wikipedia.org/wiki/Special:Random",
        num_pages=300,
        language_name="Hindi-Wikipedia",
        threshold=0.40
    )

    # Combine and save
    if hindi_ws_texts:
        # Fresh collection
        all_hindi_text = "\n\n".join(hindi_ws_texts + hindi_wp_texts)
        hindi_ws_count = len(hindi_ws_texts)
    else:
        # Append new Wikipedia data to existing Wikisource data
        wp_text = "\n\n".join(hindi_wp_texts)
        if existing_hindi:
            all_hindi_text = existing_hindi.rstrip() + "\n\n" + wp_text
        else:
            all_hindi_text = wp_text
        hindi_ws_count = existing_hindi.count("\n\n") + 1 if existing_hindi else 0

    with open(HINDI_OUTPUT, 'w', encoding='utf-8') as f:
        f.write(all_hindi_text)

    total_hindi_docs = (hindi_ws_count if not hindi_ws_texts else len(hindi_ws_texts)) + len(hindi_wp_texts)
    hindi_stats = {
        "total_chars": len(all_hindi_text),
        "total_docs": total_hindi_docs,
        "sources": ["hi.wikisource.org", "hi.wikipedia.org"]
    }
    with open(HINDI_STATS, 'w', encoding='utf-8') as f:
        json.dump(hindi_stats, f, ensure_ascii=False, indent=2)

    print(f"\n  [HINDI RESULT] {total_hindi_docs} docs | {len(all_hindi_text):,} chars")

    # ===== BHOJPURI =====
    print("\n[BHOJPURI] Collecting data...")
    print("  Bhojpuri Wikipedia (500 pages)")
    bhojpuri_texts = scrape_html(
        random_url="https://bh.wikipedia.org/wiki/Special:Random",
        num_pages=500,
        language_name="Bhojpuri-Wikipedia",
        threshold=0.30
    )

    bhojpuri_text = "\n\n".join(bhojpuri_texts)
    with open(BHOJPURI_OUTPUT, 'w', encoding='utf-8') as f:
        f.write(bhojpuri_text)

    bhojpuri_stats = {
        "total_chars": len(bhojpuri_text),
        "total_docs": len(bhojpuri_texts),
        "sources": ["bh.wikipedia.org"]
    }
    with open(BHOJPURI_STATS, 'w', encoding='utf-8') as f:
        json.dump(bhojpuri_stats, f, ensure_ascii=False, indent=2)

    print(f"\n  [BHOJPURI RESULT] {len(bhojpuri_texts)} docs | {len(bhojpuri_text):,} chars")

    # Final summary
    print("\n" + "=" * 60)
    print("COLLECTION COMPLETE")
    print("=" * 60)
    print(f"  Hindi:    {total_hindi_docs} docs, {len(all_hindi_text):,} chars")
    print(f"  Bhojpuri: {len(bhojpuri_texts)} docs, {len(bhojpuri_text):,} chars")
    print(f"  TOTAL:    {total_hindi_docs + len(bhojpuri_texts)} docs")
    print("=" * 60)


if __name__ == "__main__":
    main()
