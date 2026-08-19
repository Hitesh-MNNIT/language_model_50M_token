#!/usr/bin/env python3
"""
Scrape Hindi text from Indian Government websites.
Priority: PIB press releases (huge volume), PM India speeches, India.gov.in
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import time
import random
import unicodedata
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from pathlib import Path

# Output directory
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Browser headers to avoid 403
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.7,en;q=0.3",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

session = requests.Session()
session.headers.update(HEADERS)


def is_devanagari_dominant(text, threshold=0.4):
    """Check if text has >= threshold fraction of Devanagari characters."""
    if not text:
        return False
    total = 0
    devanagari = 0
    for ch in text:
        if ch.isalpha():
            total += 1
            if 'ऀ' <= ch <= 'ॿ':
                devanagari += 1
    if total == 0:
        return False
    return (devanagari / total) >= threshold


def extract_text_from_html(html):
    """Extract main content text from HTML page."""
    soup = BeautifulSoup(html, 'lxml')

    # Remove script, style, nav, header, footer elements
    for tag in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside']):
        tag.decompose()

    # Try multiple selectors for content area
    content = None
    selectors = [
        ('div', {'id': 'main_content'}),
        ('div', {'class': 'innercontent'}),
        ('div', {'id': 'content'}),
        ('div', {'class': 'content'}),
        ('article', {}),
        ('div', {'class': 'press-release-content'}),
        ('div', {'id': 'printableArea'}),
        ('div', {'class': 'field-items'}),
    ]

    for tag, attrs in selectors:
        content = soup.find(tag, attrs)
        if content:
            break

    if not content:
        # Fall back to body
        content = soup.find('body')

    if content:
        text = content.get_text(separator='\n', strip=True)
        # Clean up: collapse multiple newlines
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text = '\n'.join(lines)
        return text
    return ""


def scrape_pib(start_prid=1900000, end_prid=2100000, output_file="manual_hindi_pib.txt"):
    """Scrape PIB press releases - sequential scan, ~35% are Hindi."""
    output_path = os.path.join(OUTPUT_DIR, output_file)

    # Check existing file to resume from where we left off
    existing_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    if existing_size > 0:
        print(f"  Existing file: {existing_size/(1024*1024):.2f} MB - appending")

    total_pages = 0
    hindi_pages = 0
    total_chars = 0
    errors = 0
    consecutive_errors = 0

    print(f"\n{'='*60}")
    print(f"SCRAPING PIB PRESS RELEASES")
    print(f"PRID range: {start_prid} to {end_prid} ({end_prid - start_prid + 1:,} pages)")
    print(f"Expected Hindi pages (~35%): ~{int((end_prid - start_prid) * 0.35):,}")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")

    with open(output_path, 'a', encoding='utf-8') as f:
        pbar = tqdm(range(start_prid, end_prid + 1), desc="PIB", unit="page")

        for prid in pbar:
            try:
                url = f"https://pib.gov.in/PressReleasePage.aspx?PRID={prid}"
                resp = session.get(url, timeout=15)
                total_pages += 1
                consecutive_errors = 0

                if resp.status_code != 200:
                    errors += 1
                    continue

                text = extract_text_from_html(resp.text)

                # Check minimum length and Devanagari dominance
                if len(text) < 200:
                    continue

                if not is_devanagari_dominant(text):
                    continue

                # NFC normalize
                text = unicodedata.normalize('NFC', text)

                # Write document
                f.write(text)
                f.write('\n\n')

                hindi_pages += 1
                total_chars += len(text)

                pbar.set_postfix({
                    'hindi': hindi_pages,
                    'size_MB': f"{total_chars/(1024*1024):.1f}",
                    'err': errors
                })

                # Flush every 50 pages
                if hindi_pages % 50 == 0:
                    f.flush()

            except (requests.RequestException, Exception) as e:
                errors += 1
                consecutive_errors += 1
                if errors % 100 == 0:
                    print(f"\n  [!] {errors} errors so far. Latest: {e}")
                # If too many consecutive errors, back off
                if consecutive_errors >= 10:
                    print(f"\n  [!] {consecutive_errors} consecutive errors, backing off 5s...")
                    time.sleep(5)
                    consecutive_errors = 0
                continue

            # Rate limit - 0.3s is safe for PIB
            time.sleep(0.3)

    file_size = os.path.getsize(output_path)
    print(f"\n{'='*60}")
    print(f"PIB SCRAPING COMPLETE")
    print(f"  Pages fetched: {total_pages}")
    print(f"  Hindi pages found: {hindi_pages}")
    print(f"  Total chars: {total_chars:,}")
    print(f"  File size: {file_size/(1024*1024):.2f} MB")
    print(f"  Errors: {errors}")
    print(f"{'='*60}\n")

    return hindi_pages, total_chars


def scrape_pmindia(output_file="manual_hindi_pm_speeches2.txt"):
    """Scrape PM India Hindi speeches."""
    output_path = os.path.join(OUTPUT_DIR, output_file)

    base_url = "https://www.pmindia.gov.in/hi/"

    # Speech archive pages
    speech_urls = []

    print(f"\n{'='*60}")
    print(f"SCRAPING PM INDIA SPEECHES")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")

    # First get list of speech pages
    list_pages = [
        "https://www.pmindia.gov.in/hi/news_updates/",
        "https://www.pmindia.gov.in/hi/mann-ki-baat/",
    ]

    # Also try paginated archives
    for page_num in range(1, 51):
        list_pages.append(f"https://www.pmindia.gov.in/hi/news_updates/?page={page_num}")

    total_pages = 0
    hindi_pages = 0
    total_chars = 0

    # Collect speech links
    print("Collecting speech links...")
    for list_url in tqdm(list_pages, desc="Index pages"):
        try:
            resp = session.get(list_url, timeout=15)
            if resp.status_code != 200:
                continue
            soup = BeautifulSoup(resp.text, 'lxml')
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/hi/' in href and ('speech' in href or 'news_updates' in href or 'mann-ki-baat' in href):
                    if href.startswith('/'):
                        href = 'https://www.pmindia.gov.in' + href
                    if href not in speech_urls and 'page=' not in href:
                        speech_urls.append(href)
            time.sleep(0.5)
        except Exception:
            continue

    print(f"Found {len(speech_urls)} speech links")

    # Fetch each speech
    with open(output_path, 'a', encoding='utf-8') as f:
        for url in tqdm(speech_urls, desc="PM speeches"):
            try:
                resp = session.get(url, timeout=15)
                total_pages += 1
                if resp.status_code != 200:
                    continue

                text = extract_text_from_html(resp.text)

                if len(text) < 200:
                    continue
                if not is_devanagari_dominant(text):
                    continue

                text = unicodedata.normalize('NFC', text)
                f.write(text)
                f.write('\n\n')

                hindi_pages += 1
                total_chars += len(text)

            except Exception:
                continue

            time.sleep(0.5)

    file_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    print(f"\n  PM India: {hindi_pages} Hindi pages, {total_chars:,} chars, {file_size/(1024*1024):.2f} MB")
    return hindi_pages, total_chars


def scrape_india_gov(output_file="manual_hindi_indiagov.txt"):
    """Scrape India.gov.in Hindi section."""
    output_path = os.path.join(OUTPUT_DIR, output_file)

    print(f"\n{'='*60}")
    print(f"SCRAPING INDIA.GOV.IN HINDI")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")

    # Various sections of india.gov.in/hi
    base_urls = [
        "https://www.india.gov.in/hi/topics",
        "https://www.india.gov.in/hi/spotlight",
        "https://www.india.gov.in/hi/schemes",
    ]

    article_urls = set()

    # Collect article links
    print("Collecting article links...")
    for base_url in base_urls:
        for page in range(0, 20):
            try:
                url = f"{base_url}?page={page}" if page > 0 else base_url
                resp = session.get(url, timeout=15)
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, 'lxml')
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    if '/hi/' in href:
                        if href.startswith('/'):
                            href = 'https://www.india.gov.in' + href
                        article_urls.add(href)
                time.sleep(0.5)
            except Exception:
                continue

    print(f"Found {len(article_urls)} article links")

    total_pages = 0
    hindi_pages = 0
    total_chars = 0

    with open(output_path, 'a', encoding='utf-8') as f:
        for url in tqdm(list(article_urls), desc="India.gov.in"):
            try:
                resp = session.get(url, timeout=15)
                total_pages += 1
                if resp.status_code != 200:
                    continue

                text = extract_text_from_html(resp.text)

                if len(text) < 200:
                    continue
                if not is_devanagari_dominant(text):
                    continue

                text = unicodedata.normalize('NFC', text)
                f.write(text)
                f.write('\n\n')

                hindi_pages += 1
                total_chars += len(text)

            except Exception:
                continue

            time.sleep(0.5)

    file_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    print(f"\n  India.gov.in: {hindi_pages} Hindi pages, {total_chars:,} chars, {file_size/(1024*1024):.2f} MB")
    return hindi_pages, total_chars


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=1900000, help='Start PRID')
    parser.add_argument('--end', type=int, default=2100000, help='End PRID')
    parser.add_argument('--pib-only', action='store_true', help='Only scrape PIB')
    args = parser.parse_args()

    print("="*60)
    print("HINDI GOVERNMENT WEBSITE SCRAPER v2")
    print("="*60)

    grand_total_pages = 0
    grand_total_chars = 0

    # 1. PIB Press Releases (highest priority - largest volume)
    pages, chars = scrape_pib(start_prid=args.start, end_prid=args.end)
    grand_total_pages += pages
    grand_total_chars += chars

    if not args.pib_only:
        # 2. PM India Speeches
        pages, chars = scrape_pmindia()
        grand_total_pages += pages
        grand_total_chars += chars

        # 3. India.gov.in
        pages, chars = scrape_india_gov()
        grand_total_pages += pages
        grand_total_chars += chars

    # Final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print(f"  Total Hindi documents: {grand_total_pages}")
    print(f"  Total characters: {grand_total_chars:,}")
    print(f"  Estimated size: {grand_total_chars/(1024*1024):.2f} MB")
    print("="*60)

    # Show all manual file sizes
    print("\nAll manual files:")
    total_size = 0
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        if fname.endswith('.txt'):
            fpath = os.path.join(OUTPUT_DIR, fname)
            size = os.path.getsize(fpath)
            total_size += size
            if size > 0:
                print(f"  {fname}: {size/(1024*1024):.2f} MB")
    print(f"\n  TOTAL: {total_size/(1024*1024):.2f} MB")
