#!/usr/bin/env python3
"""Fast PIB Hindi press release scraper. Runs continuously, appending Hindi text."""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
from bs4 import BeautifulSoup
import time
import unicodedata
import os
import re
from pathlib import Path

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.7,en;q=0.3",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

OUTPUT_FILE = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_pib.txt')
BASE_URL = "https://pib.gov.in/PressReleasePage.aspx?PRID={}"

# Start from 2050000 and go downward
START_PRID = 2050000
DELAY = 0.3


def is_devanagari(char):
    """Check if character is Devanagari."""
    try:
        return 'DEVANAGARI' in unicodedata.name(char, '')
    except:
        return False


def devanagari_ratio(text):
    """Calculate ratio of Devanagari characters in text."""
    if not text:
        return 0
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return 0
    hindi_chars = sum(1 for c in alpha_chars if is_devanagari(c))
    return hindi_chars / len(alpha_chars)


def extract_text(html):
    """Extract meaningful text from PIB page."""
    soup = BeautifulSoup(html, 'lxml')
    # Remove script/style/nav/header/footer
    for tag in soup(['script', 'style', 'nav', 'header', 'footer']):
        tag.decompose()
    # Get all text
    text = soup.get_text(separator='\n', strip=True)
    # Keep only lines with substantial content
    lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 50]
    content = '\n'.join(lines)
    return content


def fetch_page(session, prid):
    """Fetch a single PIB page. Returns text or None."""
    url = BASE_URL.format(prid)
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code == 200:
            return resp.text
        elif resp.status_code in (403, 429):
            # Retry once after a short wait
            time.sleep(2)
            resp = session.get(url, timeout=15)
            if resp.status_code == 200:
                return resp.text
        return None
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
        # Retry once
        try:
            time.sleep(2)
            resp = session.get(url, timeout=15)
            if resp.status_code == 200:
                return resp.text
        except:
            pass
        return None


def main():
    session = requests.Session()
    session.headers.update(HEADERS)

    total_fetched = 0
    hindi_count = 0
    bytes_written = 0
    start_time = time.time()

    # Check existing file size
    if os.path.exists(OUTPUT_FILE):
        bytes_written = os.path.getsize(OUTPUT_FILE)

    print(f"Starting PIB scraper from PRID {START_PRID} downward")
    print(f"Existing file size: {bytes_written / 1024 / 1024:.2f} MB")
    print(f"Output: {OUTPUT_FILE}")
    print("-" * 60)

    prid = START_PRID

    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        while True:
            html = fetch_page(session, prid)
            total_fetched += 1

            if html:
                content = extract_text(html)
                if len(content) >= 500 and devanagari_ratio(content) > 0.4:
                    f.write(content + '\n\n')
                    f.flush()
                    written = len(content.encode('utf-8')) + 2
                    bytes_written += written
                    hindi_count += 1

            # Progress report every 20 pages
            if total_fetched % 20 == 0:
                elapsed = time.time() - start_time
                rate = total_fetched / elapsed * 60 if elapsed > 0 else 0
                print(f"[PRID {prid}] Fetched {total_fetched} pages, "
                      f"{hindi_count} Hindi, "
                      f"{bytes_written / 1024 / 1024:.2f} MB total, "
                      f"{rate:.0f} pages/min")

            prid -= 1
            time.sleep(DELAY)


if __name__ == "__main__":
    main()
