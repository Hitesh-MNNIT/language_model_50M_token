#!/usr/bin/env python3
"""
Scrape Hindi court judgments from Allahabad High Court eLegalix portal.
URL: https://elegalix.allahabadhighcourt.in/elegalix/WebTranslatedSCJudgmentHTMLDisplay.do?SCJudgmentID={id}
"""

import sys
import os
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
import warnings
from pathlib import Path
try:
    from bs4 import XMLParsedAsHTMLWarning, BeautifulSoup
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:
    from bs4 import BeautifulSoup

OUTPUT_FILE = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_court.txt')
BASE_URL = "https://elegalix.allahabadhighcourt.in/elegalix/WebTranslatedSCJudgmentHTMLDisplay.do"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.7,en;q=0.3",
    "Connection": "keep-alive",
}

DELAY = 3          # seconds between requests
RETRY_WAIT = 30    # seconds to wait on 429/403
ID_START = 404
ID_END = 5000
MIN_CHARS = 5000
MIN_DEVANAGARI_RATIO = 0.40


def is_devanagari(ch):
    """Return True if character is in the Devanagari Unicode block."""
    cp = ord(ch)
    return 0x0900 <= cp <= 0x097F


def devanagari_ratio(text):
    if not text:
        return 0.0
    dev_count = sum(1 for ch in text if is_devanagari(ch))
    return dev_count / len(text)


def extract_text(html):
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['script', 'style']):
        tag.decompose()
    text = soup.get_text(separator='\n', strip=True)
    lines = [l for l in text.split('\n') if len(l.strip()) > 20]
    content = '\n'.join(lines)
    return content


def fetch_judgment(session, judgment_id):
    """Fetch a single judgment. Returns (text, status_code) or (None, status_code) on failure."""
    url = BASE_URL
    params = {"SCJudgmentID": judgment_id}
    try:
        resp = session.get(url, params=params, headers=HEADERS, timeout=30)
        status = resp.status_code
        if status == 200:
            text = extract_text(resp.text)
            return text, status
        return None, status
    except requests.exceptions.RequestException as e:
        return None, -1


def get_last_scraped_id(filepath):
    """Scan output file for highest judgment ID already written, to allow resume."""
    if not os.path.exists(filepath):
        return 0
    last_id = 0
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith("=== Allahabad HC Judgment ID="):
                    try:
                        jid = int(line.strip().split("ID=")[1].split(" ")[0].rstrip("="))
                        if jid > last_id:
                            last_id = jid
                    except (IndexError, ValueError):
                        pass
    except Exception:
        pass
    return last_id


def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    session = requests.Session()

    accepted = 0
    skipped_short = 0
    skipped_lang = 0
    skipped_http = 0
    total_chars = 0

    # Resume from last scraped ID if file exists
    last_done = get_last_scraped_id(OUTPUT_FILE)
    start_id = max(ID_START, last_done + 1) if last_done > 0 else ID_START
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as outf:
        for jid in range(start_id, ID_END + 1):

            text, status = fetch_judgment(session, jid)

            # Handle rate-limiting
            if status in (429, 403):
                time.sleep(RETRY_WAIT)
                text, status = fetch_judgment(session, jid)

            if status != 200 or text is None:
                skipped_http += 1
                time.sleep(DELAY)
                continue

            # Check length
            if len(text) < MIN_CHARS:
                skipped_short += 1
                time.sleep(DELAY)
                continue

            # Check Devanagari ratio
            ratio = devanagari_ratio(text)
            if ratio < MIN_DEVANAGARI_RATIO:
                skipped_lang += 1
                time.sleep(DELAY)
                continue

            # Accepted — write to file
            # Normalize to NFC
            text = unicodedata.normalize('NFC', text)
            outf.write(f"=== Allahabad HC Judgment ID={jid} ===\n")
            outf.write(text)
            outf.write('\n\n')
            outf.flush()

            total_chars += len(text)
            accepted += 1

            if accepted % 5 == 0:
                pass

            time.sleep(DELAY)

    pass


if __name__ == "__main__":
    main()
