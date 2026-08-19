#!/usr/bin/env python3
"""
Scrape Bhojpuri & Hindi using Wikimedia database dumps.
The dumps are static files hosted on dumps.wikimedia.org and are NOT rate-limited.
Strategy:
1. Download the article titles/abstracts dump for bh.wikipedia
2. Download article dump for hi.wikipedia
3. Parse XML to extract text
"""

import sys
import os
import json
import time
import re
import gzip
import bz2
import requests
from io import BytesIO
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0"
HEADERS = {"User-Agent": USER_AGENT}
TIMEOUT = 60

BHOJPURI_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_bhojpuri.txt')
BHOJPURI_STATS = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_stats.json')
HINDI_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_extra.txt')
HINDI_STATS = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_extra_stats.json')

DUMP_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'dumps')


def is_devanagari_ratio(text, threshold=0.30):
    if not text:
        return False
    devanagari_count = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    total_chars = sum(1 for ch in text if not ch.isspace())
    if total_chars == 0:
        return False
    return (devanagari_count / total_chars) >= threshold


def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def strip_wikitext(wikitext):
    """Convert wikitext to plain text."""
    if not wikitext:
        return ""
    text = re.sub(r'\{\{[^}]*\}\}', '', wikitext)
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'\[\[(?:Category|श्रेणी|वर्ग):[^\]]*\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[[^|\]]*\|([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[\[([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[https?://[^\]]*\]', '', text)
    text = re.sub(r'\[\[(?:File|Image|चित्र|फ़ाइल):[^\]]*\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r"'{2,5}", '', text)
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', '', text)
    text = re.sub(r'<[^>]+/?>', '', text)
    text = re.sub(r'==+\s*([^=]+?)\s*==+', r'\n\1\n', text)
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def download_file(url, dest_path):
    """Download a file with progress."""
    print(f"    Downloading: {url}")
    print(f"    To: {dest_path}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=300, stream=True)
        resp.raise_for_status()
        total_size = int(resp.headers.get('content-length', 0))
        downloaded = 0
        with open(dest_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=1024*1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0 and downloaded % (5*1024*1024) == 0:
                    print(f"    Downloaded: {downloaded/(1024*1024):.1f} MB / {total_size/(1024*1024):.1f} MB")
        print(f"    Done: {downloaded/(1024*1024):.1f} MB")
        return True
    except Exception as e:
        print(f"    Download failed: {e}")
        return False


def parse_abstract_dump(filepath):
    """Parse a Wikipedia abstract dump (XML gz file) to extract text."""
    print(f"    Parsing abstracts from: {filepath}")
    articles = []

    try:
        if filepath.endswith('.gz'):
            f = gzip.open(filepath, 'rt', encoding='utf-8')
        else:
            f = open(filepath, 'r', encoding='utf-8')

        current_title = ""
        current_abstract = ""
        in_abstract = False

        for line in f:
            if '<title>' in line:
                match = re.search(r'<title>(?:Wikipedia: )?(.+?)</title>', line)
                if match:
                    current_title = match.group(1)
            elif '<abstract>' in line:
                match = re.search(r'<abstract>(.*?)(?:</abstract>)?', line)
                if match:
                    current_abstract = match.group(1)
                    if '</abstract>' not in line:
                        in_abstract = True
                    else:
                        # Complete abstract on one line
                        text = clean_text(current_abstract)
                        if len(text) >= 50 and is_devanagari_ratio(text):
                            articles.append(text)
                        current_abstract = ""
            elif in_abstract:
                if '</abstract>' in line:
                    current_abstract += line.split('</abstract>')[0]
                    in_abstract = False
                    text = clean_text(current_abstract)
                    if len(text) >= 50 and is_devanagari_ratio(text):
                        articles.append(text)
                    current_abstract = ""
                else:
                    current_abstract += line

            if len(articles) % 100 == 0 and len(articles) > 0 and articles[-1] == text:
                print(f"    Parsed {len(articles)} articles so far...")

        f.close()
    except Exception as e:
        print(f"    Parse error: {e}")

    print(f"    Extracted {len(articles)} articles from abstracts")
    return articles


def parse_pages_articles_dump(filepath, target=500):
    """Parse a Wikipedia pages-articles dump (XML bz2) to extract text."""
    print(f"    Parsing articles from: {filepath}")
    articles = []

    try:
        if filepath.endswith('.bz2'):
            f = bz2.open(filepath, 'rt', encoding='utf-8')
        elif filepath.endswith('.gz'):
            f = gzip.open(filepath, 'rt', encoding='utf-8')
        else:
            f = open(filepath, 'r', encoding='utf-8')

        in_text = False
        current_text = []
        page_count = 0
        ns = ""

        for line in f:
            # Track namespace
            if '<ns>' in line:
                match = re.search(r'<ns>(\d+)</ns>', line)
                if match:
                    ns = match.group(1)

            if '<text' in line and 'bytes=' in line:
                # Start of text content
                match = re.search(r'<text[^>]*>(.*?)(?:</text>)?', line)
                if match:
                    content = match.group(1)
                    if '</text>' in line:
                        # Text on single line
                        if ns == "0":  # Main namespace only
                            plain = strip_wikitext(content)
                            plain = clean_text(plain)
                            if len(plain) >= 50 and is_devanagari_ratio(plain):
                                articles.append(plain)
                                if len(articles) % 50 == 0:
                                    print(f"    Got {len(articles)} articles ({page_count} pages scanned)")
                                if len(articles) >= target:
                                    break
                    else:
                        in_text = True
                        current_text = [content]
            elif in_text:
                if '</text>' in line:
                    current_text.append(line.split('</text>')[0])
                    in_text = False
                    if ns == "0":
                        full_text = '\n'.join(current_text)
                        plain = strip_wikitext(full_text)
                        plain = clean_text(plain)
                        if len(plain) >= 50 and is_devanagari_ratio(plain):
                            articles.append(plain)
                            if len(articles) % 50 == 0:
                                print(f"    Got {len(articles)} articles ({page_count} pages scanned)")
                            if len(articles) >= target:
                                break
                    current_text = []
                else:
                    current_text.append(line)

            if '<page>' in line:
                page_count += 1

        f.close()
    except Exception as e:
        print(f"    Parse error: {e}")
        import traceback
        traceback.print_exc()

    print(f"    Final: {len(articles)} articles from {page_count} pages")
    return articles


def get_latest_dump_date(wiki_code):
    """Find the latest available dump date for a wiki."""
    url = f"https://dumps.wikimedia.org/{wiki_code}wiki/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            # Find dates like 20260801
            dates = re.findall(r'href="(\d{8})/"', resp.text)
            if dates:
                dates.sort(reverse=True)
                return dates[0]
    except Exception as e:
        print(f"    Could not get dump listing: {e}")
    return None


def main():
    print("=" * 60)
    print("BHOJPURI & HINDI SCRAPING via Wikimedia Dumps")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    os.makedirs(DUMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(BHOJPURI_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(HINDI_OUT), exist_ok=True)

    # ==========================================
    # BHOJPURI - Check existing data first
    # ==========================================
    print(f"\n{'='*60}")
    print("BHOJPURI WIKIPEDIA DUMP")
    print(f"{'='*60}")

    # Check existing bhojpuri data
    existing_bh_chars = 0
    existing_bh_text = ""
    if os.path.exists(BHOJPURI_OUT):
        with open(BHOJPURI_OUT, 'r', encoding='utf-8') as f:
            existing_bh_text = f.read()
        existing_bh_chars = len(existing_bh_text)
        print(f"  Existing Bhojpuri data: {existing_bh_chars:,} chars")

    # Try to download Bhojpuri abstract dump
    bh_articles = []

    # First try abstract dump (smaller, faster)
    print("\n  Trying Bhojpuri Wikipedia abstract dump...")
    bh_date = get_latest_dump_date("bh")
    if bh_date:
        print(f"  Latest dump date: {bh_date}")
        abstract_url = f"https://dumps.wikimedia.org/bhwiki/{bh_date}/bhwiki-{bh_date}-abstract.xml.gz"
        abstract_path = os.path.join(DUMP_DIR, f"bhwiki-{bh_date}-abstract.xml.gz")

        if not os.path.exists(abstract_path):
            success = download_file(abstract_url, abstract_path)
        else:
            success = True
            print(f"    Using cached: {abstract_path}")

        if success and os.path.exists(abstract_path):
            bh_articles = parse_abstract_dump(abstract_path)

    # If we didn't get enough from abstracts, try pages-articles dump
    if len(bh_articles) < 200 and bh_date:
        print(f"\n  Abstracts gave {len(bh_articles)}, trying pages-articles dump...")
        # Try the smaller articles dump
        pages_url = f"https://dumps.wikimedia.org/bhwiki/{bh_date}/bhwiki-{bh_date}-pages-articles.xml.bz2"
        pages_path = os.path.join(DUMP_DIR, f"bhwiki-{bh_date}-pages-articles.xml.bz2")

        if not os.path.exists(pages_path):
            success = download_file(pages_url, pages_path)
        else:
            success = True
            print(f"    Using cached: {pages_path}")

        if success and os.path.exists(pages_path):
            bh_articles_extra = parse_pages_articles_dump(pages_path, target=500)
            # Merge without duplicates
            existing_starts = set(a[:80] for a in bh_articles)
            for a in bh_articles_extra:
                if a[:80] not in existing_starts:
                    bh_articles.append(a)
                    existing_starts.add(a[:80])

    # Combine with existing data
    if existing_bh_text and bh_articles:
        # Append new articles to existing
        new_text = "\n\n".join(bh_articles)
        combined_text = existing_bh_text + "\n\n" + new_text
    elif bh_articles:
        combined_text = "\n\n".join(bh_articles)
    else:
        combined_text = existing_bh_text

    # Save Bhojpuri
    with open(BHOJPURI_OUT, 'w', encoding='utf-8') as f:
        f.write(combined_text)

    # Count total articles (split by double newline)
    total_bh_articles = len([a for a in combined_text.split("\n\n") if len(a.strip()) >= 50])

    bh_stats = {
        "total_articles": total_bh_articles,
        "new_articles_this_run": len(bh_articles),
        "total_chars": len(combined_text),
        "total_words": len(combined_text.split()),
        "sources": ["bh.wikipedia.org", "dumps.wikimedia.org/bhwiki"],
        "scrape_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "filters": {"min_devanagari_ratio": 0.30, "min_length_chars": 50}
    }
    with open(BHOJPURI_STATS, 'w', encoding='utf-8') as f:
        json.dump(bh_stats, f, indent=2, ensure_ascii=False)

    print(f"\n  BHOJPURI RESULT:")
    print(f"    Total articles: {total_bh_articles}")
    print(f"    New from dump: {len(bh_articles)}")
    print(f"    Total chars: {len(combined_text):,}")

    # ==========================================
    # HINDI
    # ==========================================
    print(f"\n{'='*60}")
    print("HINDI WIKIPEDIA/WIKISOURCE DUMP")
    print(f"{'='*60}")

    hi_articles = []

    # Try Hindi Wikisource abstract dump
    print("\n  Trying Hindi Wikisource abstract dump...")
    hi_ws_date = get_latest_dump_date("hisource")

    # Try Hindi Wikipedia abstract dump (much larger, will have content)
    print("\n  Trying Hindi Wikipedia abstract dump...")
    hi_date = get_latest_dump_date("hi")
    if hi_date:
        print(f"  Latest Hindi Wikipedia dump date: {hi_date}")
        hi_abstract_url = f"https://dumps.wikimedia.org/hiwiki/{hi_date}/hiwiki-{hi_date}-abstract.xml.gz"
        hi_abstract_path = os.path.join(DUMP_DIR, f"hiwiki-{hi_date}-abstract.xml.gz")

        if not os.path.exists(hi_abstract_path):
            success = download_file(hi_abstract_url, hi_abstract_path)
        else:
            success = True
            print(f"    Using cached: {hi_abstract_path}")

        if success and os.path.exists(hi_abstract_path):
            hi_articles = parse_abstract_dump(hi_abstract_path)
            # We only need 500
            if len(hi_articles) > 500:
                hi_articles = hi_articles[:500]

    # Save Hindi
    hindi_text = "\n\n".join(hi_articles)
    with open(HINDI_OUT, 'w', encoding='utf-8') as f:
        f.write(hindi_text)

    hi_stats = {
        "total_articles": len(hi_articles),
        "sources": ["hi.wikipedia.org (dump)", "dumps.wikimedia.org/hiwiki"],
        "total_chars": len(hindi_text),
        "total_words": len(hindi_text.split()),
        "scrape_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "filters": {"min_devanagari_ratio": 0.30, "min_length_chars": 50}
    }
    with open(HINDI_STATS, 'w', encoding='utf-8') as f:
        json.dump(hi_stats, f, indent=2, ensure_ascii=False)

    print(f"\n  HINDI RESULT:")
    print(f"    Total articles: {len(hi_articles)}")
    print(f"    Total chars: {len(hindi_text):,}")

    # Final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Bhojpuri: {total_bh_articles} articles, {len(combined_text):,} chars")
    print(f"  Hindi extra: {len(hi_articles)} articles, {len(hindi_text):,} chars")
    print(f"  Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("DONE!")


if __name__ == "__main__":
    main()
