#!/usr/bin/env python3
"""
Scrape Hindi text from Indian court judgments, PIB press releases, and India Code.
Sources:
1. Indian Kanoon (indiankanoon.org) - Court judgments in Hindi
2. PIB (pib.gov.in) - Press releases in Hindi
3. India Code (indiacode.nic.in) - Laws/acts in Hindi

Output files:
- manual_hindi_court.txt - Court judgments from Indian Kanoon
- manual_hindi_parliament_v2.txt - PIB press releases (govt content)
- manual_hindi_ddnews.txt - India Code legislation text
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import time
import re
import hashlib
from urllib.parse import urljoin, quote
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from pathlib import Path

# Configuration
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
RATE_LIMIT = 0.5  # seconds between requests
MIN_DOC_LENGTH = 200  # minimum chars per document
MIN_HINDI_RATIO = 0.40  # minimum 40% Devanagari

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


def is_hindi_text(text, threshold=MIN_HINDI_RATIO):
    """Check if text has sufficient Devanagari characters."""
    if not text or len(text) < MIN_DOC_LENGTH:
        return False
    # Count Devanagari chars (Unicode block 0900-097F)
    devanagari = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return False
    return devanagari / total_alpha >= threshold


def clean_text(text):
    """Clean scraped text: normalize whitespace, remove excessive blank lines."""
    # Remove HTML artifacts
    text = re.sub(r'<[^>]+>', '', text)
    # Normalize whitespace within lines
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if line:
            # Collapse multiple spaces
            line = re.sub(r'[ \t]+', ' ', line)
            cleaned_lines.append(line)
    # Join with single newlines, paragraphs separated by double newline
    result = '\n'.join(cleaned_lines)
    # Collapse 3+ newlines to 2
    result = re.sub(r'\n{3,}', '\n\n', result)
    return result.strip()


def safe_get(url, timeout=15, retries=2):
    """Make a GET request with retries."""
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            elif r.status_code == 429:
                print(f"  Rate limited, waiting 10s...")
                time.sleep(10)
            else:
                print(f"  HTTP {r.status_code} for {url[:80]}")
                return None
        except requests.exceptions.RequestException as e:
            if attempt < retries - 1:
                time.sleep(2)
            else:
                print(f"  Request failed: {type(e).__name__}: {str(e)[:60]}")
                return None
    return None


# ============================================================================
# SOURCE 1: Indian Kanoon - Court Judgments
# ============================================================================

def scrape_indian_kanoon():
    """Scrape Hindi court judgments from indiankanoon.org."""
    print("=" * 70)
    print("SCRAPING INDIAN KANOON - Hindi Court Judgments")
    print("=" * 70)

    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_court.txt")

    # Hindi legal search terms to find Hindi-language judgments
    search_queries = [
        "न्यायालय",           # court
        "उच्चतम न्यायालय",    # Supreme Court
        "उच्च न्यायालय",      # High Court
        "अपील",              # appeal
        "याचिका",            # petition
        "आदेश",              # order
        "निर्णय",             # judgment
        "अभियुक्त",           # accused
        "दंड प्रक्रिया",       # criminal procedure
        "भारतीय दंड संहिता",   # IPC
        "संविधान",            # constitution
        "अनुच्छेद",           # article (constitutional)
        "धारा",              # section
        "जमानत",             # bail
        "तलाक",              # divorce
        "भरण पोषण",          # maintenance
        "संपत्ति",            # property
        "भूमि अधिग्रहण",     # land acquisition
        "सेवा निवृत्ति",       # retirement
        "मजदूरी",            # wages
        "श्रम कानून",         # labor law
        "किरायेदार",          # tenant
        "मकान मालिक",        # landlord
        "सरकारी कर्मचारी",    # govt employee
        "पुलिस",             # police
        "हत्या",              # murder
        "चोरी",              # theft
        "धोखाधड़ी",           # fraud
        "अनुसूचित जाति",      # SC
        "अनुसूचित जनजाति",    # ST
        "दहेज",              # dowry
        "बलात्कार",           # rape
        "आतंकवाद",           # terrorism
        "ड्रग्स",             # drugs
        "भ्रष्टाचार",          # corruption
        "चुनाव",             # election
        "नगर निगम",          # municipal
        "पर्यावरण",           # environment
        "वन",               # forest
        "खनिज",             # minerals
        "कर",               # tax
        "आयकर",             # income tax
        "जीएसटी",            # GST
        "बैंक",              # bank
        "बीमा",              # insurance
        "उपभोक्ता",          # consumer
        "शिक्षा",            # education
        "विश्वविद्यालय",      # university
        "अस्पताल",           # hospital
        "चिकित्सा",           # medical
    ]

    collected_docs = []
    seen_hashes = set()
    doc_ids_seen = set()

    for query in search_queries:
        print(f"\n--- Searching: {query} ---")

        # Paginate through results (pagenum 0-based for first page via no param)
        for page in range(10):  # Up to 10 pages per query
            if page == 0:
                url = f"https://indiankanoon.org/search/?formInput={quote(query)}"
            else:
                url = f"https://indiankanoon.org/search/?formInput={quote(query)}&pagenum={page}"

            r = safe_get(url)
            if not r:
                break

            soup = BeautifulSoup(r.text, 'lxml')

            # Check if "No Matching results"
            if soup.title and "No Matching" in soup.title.text:
                break

            # Find document links
            doc_links = []
            for a in soup.find_all('a', href=True):
                href = a.get('href', '')
                if '/doc/' in href and href not in doc_ids_seen:
                    doc_id = href.strip('/')
                    doc_links.append(href)
                    doc_ids_seen.add(href)

            if not doc_links:
                break

            print(f"  Page {page+1}: {len(doc_links)} new docs", end="", flush=True)

            # Fetch each document
            docs_this_page = 0
            for doc_href in doc_links:
                doc_url = urljoin("https://indiankanoon.org", doc_href)

                time.sleep(RATE_LIMIT)
                r2 = safe_get(doc_url)
                if not r2:
                    continue

                soup2 = BeautifulSoup(r2.text, 'lxml')

                # Extract judgment text
                judgment_div = soup2.find('div', class_='judgments')
                if not judgment_div:
                    judgment_div = soup2.find('div', class_='doc_content')
                if not judgment_div:
                    # Fallback: look for pre tag
                    judgment_div = soup2.find('pre')

                if not judgment_div:
                    continue

                text = judgment_div.get_text(separator='\n', strip=True)
                text = clean_text(text)

                # Check if it's Hindi
                if not is_hindi_text(text):
                    continue

                # Deduplicate
                text_hash = hashlib.md5(text.encode()).hexdigest()
                if text_hash in seen_hashes:
                    continue
                seen_hashes.add(text_hash)

                collected_docs.append(text)
                docs_this_page += 1

            print(f" -> {docs_this_page} Hindi docs collected")
            time.sleep(RATE_LIMIT)

            # If we got fewer than expected doc links, stop paginating
            if len(doc_links) < 5:
                break

        # Print running total
        total_chars = sum(len(d) for d in collected_docs)
        print(f"  Running total: {len(collected_docs)} docs, {total_chars:,} chars")

    # Save results
    if collected_docs:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(collected_docs))
        total_chars = sum(len(d) for d in collected_docs)
        print(f"\n[Indian Kanoon] Saved {len(collected_docs)} documents ({total_chars:,} chars) to {output_file}")
    else:
        print("\n[Indian Kanoon] No documents collected!")

    return len(collected_docs)


# ============================================================================
# SOURCE 2: PIB Hindi Press Releases
# ============================================================================

def scrape_pib_hindi():
    """Scrape Hindi press releases from PIB (Press Information Bureau)."""
    print("\n" + "=" * 70)
    print("SCRAPING PIB - Hindi Press Releases")
    print("=" * 70)

    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_parliament_v2.txt")

    collected_docs = []
    seen_hashes = set()

    # Strategy: PIB has press releases with PRID numbers
    # We'll iterate through a range of PRIDs and fetch Hindi versions
    # Recent PRIDs are around 2300000+
    # Let's also try the listing pages

    # First, get links from the listing page
    print("\n--- Fetching PIB press release listings ---")

    prid_list = []

    # Scan the all-releases page for Hindi
    listing_urls = [
        "https://pib.gov.in/allRel.aspx?lang=2",
    ]

    for listing_url in listing_urls:
        r = safe_get(listing_url)
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a.get('href', '')
            if 'PRID=' in href:
                try:
                    prid = int(href.split('PRID=')[1].split('&')[0])
                    if prid not in prid_list:
                        prid_list.append(prid)
                except (ValueError, IndexError):
                    pass

    print(f"  Found {len(prid_list)} PRIDs from listings")

    # Also scan by iterating backwards from recent PRIDs
    # Recent ones are around 2300000-2300200
    start_prid = 2300212
    # Generate a larger range
    for prid in range(start_prid, start_prid - 5000, -1):
        if prid not in prid_list:
            prid_list.append(prid)

    print(f"  Total PRIDs to check: {len(prid_list)}")

    # Fetch press releases
    success_count = 0
    fail_streak = 0

    for i, prid in enumerate(tqdm(prid_list, desc="PIB Press Releases")):
        url = f"https://pib.gov.in/PressReleaseIframePage.aspx?PRID={prid}"

        time.sleep(RATE_LIMIT)
        r = safe_get(url, timeout=10)
        if not r:
            fail_streak += 1
            if fail_streak > 20:
                print(f"\n  20 consecutive failures, stopping at PRID {prid}")
                break
            continue

        fail_streak = 0
        soup = BeautifulSoup(r.text, 'lxml')

        # Find content - look for divs with substantial Hindi text
        best_text = ""
        for div in soup.find_all('div'):
            text = div.get_text(separator='\n', strip=True)
            if len(text) > len(best_text):
                # Check Hindi ratio before accepting
                devanagari = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
                total_alpha = sum(1 for c in text if c.isalpha())
                if total_alpha > 0 and devanagari / total_alpha > 0.5:
                    if len(text) > 300:
                        best_text = text

        if not best_text:
            continue

        text = clean_text(best_text)

        if not is_hindi_text(text):
            continue

        # Deduplicate
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash in seen_hashes:
            continue
        seen_hashes.add(text_hash)

        collected_docs.append(text)
        success_count += 1

        if success_count % 50 == 0:
            total_chars = sum(len(d) for d in collected_docs)
            print(f"\n  Progress: {success_count} docs collected, {total_chars:,} chars")

    # Save results
    if collected_docs:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(collected_docs))
        total_chars = sum(len(d) for d in collected_docs)
        print(f"\n[PIB] Saved {len(collected_docs)} documents ({total_chars:,} chars) to {output_file}")
    else:
        print("\n[PIB] No documents collected!")

    return len(collected_docs)


# ============================================================================
# SOURCE 3: India Code - Legislation in Hindi
# ============================================================================

def scrape_india_code():
    """Scrape Hindi legislation text from India Code (indiacode.nic.in)."""
    print("\n" + "=" * 70)
    print("SCRAPING INDIA CODE - Legislation in Hindi")
    print("=" * 70)

    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_ddnews.txt")

    collected_docs = []
    seen_hashes = set()

    # India Code provides acts in Hindi
    # Main Hindi page: https://www.indiacode.nic.in/handle/123456789/1362?locale=hi
    base_url = "https://www.indiacode.nic.in"

    # Get the main Hindi acts listing
    print("\n--- Fetching India Code Hindi acts listing ---")

    act_links = []

    # Try multiple listing pages
    listing_urls = [
        f"{base_url}/handle/123456789/1362?locale=hi",
        f"{base_url}/handle/123456789/1362/browse?type=year&locale=hi",
        f"{base_url}/handle/123456789/1362/recent-submissions?locale=hi",
    ]

    for listing_url in listing_urls:
        r = safe_get(listing_url)
        if not r:
            continue

        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a.get('href', '')
            if '/handle/' in href and href not in act_links:
                full_url = urljoin(base_url, href)
                if 'locale=hi' not in full_url:
                    full_url += '?locale=hi' if '?' not in full_url else '&locale=hi'
                act_links.append(full_url)

        time.sleep(RATE_LIMIT)

    print(f"  Found {len(act_links)} potential act links")

    # Fetch individual acts
    for url in tqdm(act_links[:500], desc="India Code Acts"):
        time.sleep(RATE_LIMIT)
        r = safe_get(url, timeout=12)
        if not r:
            continue

        soup = BeautifulSoup(r.text, 'lxml')

        # Look for the main content
        content = soup.find('div', class_='item-page-field-wrapper') or \
                  soup.find('div', id='aspect_artifactbrowser_ItemViewer_div_item-view') or \
                  soup.find('div', class_='ds-static-div')

        if content:
            text = content.get_text(separator='\n', strip=True)
        else:
            # Try getting all text from the main area
            main = soup.find('main') or soup.find('div', id='content')
            if main:
                text = main.get_text(separator='\n', strip=True)
            else:
                continue

        text = clean_text(text)

        if not is_hindi_text(text):
            continue

        # Deduplicate
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash in seen_hashes:
            continue
        seen_hashes.add(text_hash)

        collected_docs.append(text)

    # Also try to get some specific popular acts in Hindi
    # RTI Act PDF link was found earlier
    print("\n--- Trying additional Hindi legislation sources ---")

    # Try Rajasthan High Court judgments (another good Hindi source)
    additional_urls = [
        "https://indiankanoon.org/search/?formInput=राजस्थान+उच्च+न्यायालय",
        "https://indiankanoon.org/search/?formInput=मध्यप्रदेश+उच्च+न्यायालय",
        "https://indiankanoon.org/search/?formInput=इलाहाबाद+उच्च+न्यायालय",
        "https://indiankanoon.org/search/?formInput=छत्तीसगढ़+उच्च+न्यायालय",
    ]

    extra_doc_ids = set()
    for search_url in additional_urls:
        r = safe_get(search_url)
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')

        for a in soup.find_all('a', href=True):
            href = a.get('href', '')
            if '/doc/' in href and href not in extra_doc_ids:
                extra_doc_ids.add(href)
                doc_url = urljoin("https://indiankanoon.org", href)

                time.sleep(RATE_LIMIT)
                r2 = safe_get(doc_url)
                if not r2:
                    continue

                soup2 = BeautifulSoup(r2.text, 'lxml')
                judgment_div = soup2.find('div', class_='judgments')
                if not judgment_div:
                    continue

                text = judgment_div.get_text(separator='\n', strip=True)
                text = clean_text(text)

                if not is_hindi_text(text):
                    continue

                text_hash = hashlib.md5(text.encode()).hexdigest()
                if text_hash in seen_hashes:
                    continue
                seen_hashes.add(text_hash)

                collected_docs.append(text)

        time.sleep(RATE_LIMIT)

    # Save results
    if collected_docs:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(collected_docs))
        total_chars = sum(len(d) for d in collected_docs)
        print(f"\n[India Code + Extra Courts] Saved {len(collected_docs)} documents ({total_chars:,} chars) to {output_file}")
    else:
        print("\n[India Code + Extra Courts] No documents collected!")

    return len(collected_docs)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Rate limit: {RATE_LIMIT}s between requests")
    print(f"Min document length: {MIN_DOC_LENGTH} chars")
    print(f"Min Hindi ratio: {MIN_HINDI_RATIO}")
    print()

    start_time = time.time()

    # Run all scrapers
    court_count = scrape_indian_kanoon()
    pib_count = scrape_pib_hindi()
    code_count = scrape_india_code()

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("SCRAPING COMPLETE")
    print("=" * 70)
    print(f"Time elapsed: {elapsed/60:.1f} minutes")
    print(f"Court judgments: {court_count} documents")
    print(f"PIB press releases: {pib_count} documents")
    print(f"India Code + Extra: {code_count} documents")
    print(f"Total: {court_count + pib_count + code_count} documents")

    # Print file sizes
    for fname in ["manual_hindi_court.txt", "manual_hindi_parliament_v2.txt", "manual_hindi_ddnews.txt"]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath):
            size = os.path.getsize(fpath)
            print(f"  {fname}: {size:,} bytes ({size/1024/1024:.1f} MB)")
