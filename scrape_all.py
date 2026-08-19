#!/usr/bin/env python3
"""
Conservative web scraper for Hindi and Bhojpuri text data.
Uses Wikipedia API with generous delays to avoid rate limiting.
Can be run in phases: hindi_wiki, hindi_ws, bhojpuri, merge
"""
import sys
import os
import json
import time
import re
import requests
from bs4 import BeautifulSoup
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project')
HINDI_DIR = os.path.join(BASE_DIR, "hindi/data/manual")
BHOJPURI_DIR = os.path.join(BASE_DIR, "bhojpuri/data/manual")

HEADERS = {"User-Agent": "AcademicResearchBot/1.0 (LMA Project; Hindi/Bhojpuri text collection)"}


def devanagari_ratio(text):
    if not text or len(text.strip()) < 20:
        return 0.0
    d = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    t = sum(1 for ch in text if not ch.isspace())
    return d / t if t > 0 else 0.0


def clean_text(text):
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\[सम्पादन\]|\[संपादित करें\]|\[संपादन करीं\]|\[edit\]', '', text)
    text = re.sub(r'==+[^=]+=+', '', text)  # Remove == Section headers ==
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def api_collect_conservative(api_url, target_docs, lang_name, threshold=0.35):
    """
    Collect using generator=random with extracts in one call.
    This is more efficient (one request gets both random pages AND their text).
    Uses 5-second delay between requests to be very gentle on the API.
    """
    session = requests.Session()
    session.headers.update(HEADERS)
    collected = []
    seen_ids = set()
    consecutive_errors = 0

    print(f"  [{lang_name}] Target: {target_docs} docs (conservative API mode)")

    round_num = 0
    while len(collected) < target_docs and round_num < 200:
        round_num += 1

        # Use generator=random with prop=extracts - single request for everything
        try:
            params = {
                "action": "query",
                "format": "json",
                "generator": "random",
                "grnnamespace": "0",
                "grnlimit": "5",  # Small batch to avoid issues
                "prop": "extracts",
                "explaintext": "true",
                "exsectionformat": "plain",
                "exlimit": "5"
            }
            resp = session.get(api_url, params=params, timeout=30)

            if resp.status_code == 429:
                # Rate limited - wait longer
                retry_after = int(resp.headers.get('Retry-After', '10'))
                print(f"    Rate limited, waiting {retry_after}s...")
                time.sleep(retry_after)
                consecutive_errors += 1
                if consecutive_errors > 10:
                    print(f"    Too many rate limits, stopping with {len(collected)} docs")
                    break
                continue

            if resp.status_code != 200:
                time.sleep(5)
                consecutive_errors += 1
                continue

            data = resp.json()
            pages = data.get("query", {}).get("pages", {})

            for pid, pdata in pages.items():
                if int(pid) in seen_ids:
                    continue
                seen_ids.add(int(pid))
                extract = pdata.get("extract", "")
                if extract:
                    extract = clean_text(extract)
                    if len(extract) > 100 and devanagari_ratio(extract) >= threshold:
                        collected.append(extract)

            consecutive_errors = 0

        except (requests.RequestException, ValueError, KeyError) as e:
            consecutive_errors += 1
            if consecutive_errors > 5:
                time.sleep(10)
            else:
                time.sleep(5)
            continue

        # Progress
        if round_num % 10 == 0:
            print(f"    Round {round_num}: {len(collected)}/{target_docs} docs")

        # Conservative delay - 5 seconds between requests
        time.sleep(5)

    print(f"  [{lang_name}] Collected: {len(collected)} docs, "
          f"{sum(len(t) for t in collected):,} chars")
    return collected


def html_collect_conservative(random_url, target_pages, lang_name, threshold=0.40):
    """HTML page scraping with 2s delay."""
    session = requests.Session()
    session.headers.update(HEADERS)
    collected = []
    visited = set()
    consecutive_errors = 0

    print(f"  [{lang_name}] Target: {target_pages} pages via HTML")

    for i in range(1, target_pages + 1):
        if consecutive_errors > 20:
            print(f"    Too many errors, stopping at {len(collected)} docs")
            break

        try:
            resp = session.get(random_url, allow_redirects=True, timeout=20)

            if resp.status_code == 429:
                retry_after = int(resp.headers.get('Retry-After', '10'))
                print(f"    Rate limited at page {i}, waiting {retry_after}s...")
                time.sleep(retry_after)
                consecutive_errors += 1
                continue

            if resp.status_code == 200:
                url = resp.url
                if url in visited:
                    time.sleep(2)
                    continue
                visited.add(url)

                soup = BeautifulSoup(resp.text, 'lxml')
                for tag in soup.find_all(['script', 'style', 'nav', 'footer', 'table', 'sup']):
                    tag.decompose()
                for cls in ['navbox', 'sidebar', 'metadata', 'mw-editsection',
                            'reflist', 'toc', 'catlinks', 'noprint', 'references']:
                    for elem in soup.find_all(class_=cls):
                        elem.decompose()

                content = soup.find('div', {'class': 'mw-parser-output'})
                if not content:
                    content = soup.find('div', {'id': 'mw-content-text'})
                if content:
                    parts = []
                    for el in content.find_all(['p', 'li', 'dd']):
                        t = el.get_text(separator=' ', strip=True)
                        if t and len(t) > 15:
                            parts.append(t)
                    text = "\n".join(parts)
                    text = clean_text(text)
                    if text and len(text) > 80 and devanagari_ratio(text) >= threshold:
                        collected.append(text)
                        consecutive_errors = 0
                    else:
                        consecutive_errors = 0  # Not an error, just filtered
            else:
                consecutive_errors += 1
        except Exception:
            consecutive_errors += 1

        if i % 50 == 0:
            print(f"    [{lang_name}] {i}/{target_pages} pages | {len(collected)} docs")
        time.sleep(2)

    print(f"  [{lang_name}] Collected: {len(collected)} docs, "
          f"{sum(len(t) for t in collected):,} chars")
    return collected


def save_texts(texts, output_file):
    """Save texts to file."""
    combined = "\n\n".join(texts)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(combined)
    return combined


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"Phase: {phase}")
    print("=" * 50)

    if phase in ("hindi_wiki", "all", "hindi"):
        print("\n[Hindi Wikipedia - API]")
        docs = api_collect_conservative(
            api_url="https://hi.wikipedia.org/w/api.php",
            target_docs=220,
            lang_name="Hindi-WP",
            threshold=0.35
        )
        outfile = os.path.join(HINDI_DIR, "hindi_wikipedia.txt")
        save_texts(docs, outfile)
        print(f"  -> {outfile}")

    if phase in ("hindi_ws", "all", "hindi"):
        print("\n[Hindi Wikisource - HTML]")
        docs = html_collect_conservative(
            random_url="https://hi.wikisource.org/wiki/Special:Random",
            target_pages=200,
            lang_name="Hindi-WS",
            threshold=0.40
        )
        outfile = os.path.join(HINDI_DIR, "hindi_wikisource.txt")
        save_texts(docs, outfile)
        print(f"  -> {outfile}")

    if phase in ("bhojpuri", "all"):
        print("\n[Bhojpuri Wikipedia - API]")
        docs = api_collect_conservative(
            api_url="https://bh.wikipedia.org/w/api.php",
            target_docs=300,
            lang_name="Bhojpuri-WP",
            threshold=0.25
        )
        outfile = os.path.join(BHOJPURI_DIR, "manual_bhojpuri.txt")
        save_texts(docs, outfile)
        # Save stats
        stats = {
            "total_chars": sum(len(t) for t in docs),
            "total_docs": len(docs),
            "sources": [{"name": "Bhojpuri Wikipedia", "url": "https://bh.wikipedia.org", "docs": len(docs)}]
        }
        with open(os.path.join(BHOJPURI_DIR, "manual_stats.json"), 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"  -> {outfile}")

    if phase in ("merge", "all"):
        print("\n[Merging Hindi files]")
        hindi_texts = []
        sources = []

        for fname, src_name, src_url in [
            ("hindi_wikipedia.txt", "Hindi Wikipedia", "https://hi.wikipedia.org"),
            ("hindi_wikisource.txt", "Hindi Wikisource", "https://hi.wikisource.org")
        ]:
            fpath = os.path.join(HINDI_DIR, fname)
            if os.path.exists(fpath):
                with open(fpath, 'r', encoding='utf-8') as f:
                    t = f.read().strip()
                if t:
                    ndocs = len([x for x in t.split("\n\n") if x.strip()])
                    hindi_texts.append(t)
                    sources.append({"name": src_name, "url": src_url, "docs": ndocs})
                    print(f"  {src_name}: {ndocs} docs, {len(t):,} chars")

        final = "\n\n".join(hindi_texts)
        outfile = os.path.join(HINDI_DIR, "manual_hindi.txt")
        with open(outfile, 'w', encoding='utf-8') as f:
            f.write(final)

        total_docs = len([x for x in final.split("\n\n") if x.strip()])
        stats = {"total_chars": len(final), "total_docs": total_docs, "sources": sources}
        with open(os.path.join(HINDI_DIR, "manual_stats.json"), 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"  Final Hindi: {total_docs} docs, {len(final):,} chars -> {outfile}")

    print("\n" + "=" * 50)
    print("Phase complete.")


if __name__ == "__main__":
    main()
