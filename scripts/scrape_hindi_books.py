#!/usr/bin/env python3
"""
Scrape Hindi public domain books and literature for NLP project.
Targets 1+ GB of clean Hindi Devanagari text.

Sources:
  1. Hindi Wikisource (hi.wikisource.org) — MediaWiki API, 10,000+ pages
  2. Kavita Kosh (kavitakosh.org) — Thousands of Hindi poems (deep crawl)
  3. Hindi Samay (hindisamay.com) — Public domain literature

Output files:
  - manual_hindi_wikisource.txt   (Wikisource full crawl)
  - manual_hindi_kavitakosh.txt   (Poetry from Kavita Kosh)
  - manual_hindi_literature2.txt  (Other literature sources)
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
from bs4 import BeautifulSoup
import time
import os
import re
import json
import hashlib
import unicodedata
from collections import defaultdict
from pathlib import Path

# ── Configuration ────────────────────────────────────────────────────────────

OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
HEADERS = {
    "User-Agent": "HindiNLPResearch/1.0 (Academic project; contact: student@university.edu)"
}
DELAY = 1.0          # 1 second between API calls
MIN_CHARS = 100      # Minimum characters per document
MIN_DEVANAGARI = 0.40  # Minimum Devanagari character ratio
TIMEOUT = 30         # Request timeout in seconds

WIKISOURCE_FILE = os.path.join(OUTPUT_DIR, "manual_hindi_wikisource.txt")
KAVITAKOSH_FILE = os.path.join(OUTPUT_DIR, "manual_hindi_kavitakosh.txt")
LITERATURE_FILE = os.path.join(OUTPUT_DIR, "manual_hindi_literature2.txt")

# Track already-scraped content to avoid duplicates
seen_hashes = set()

# ── Helper Functions ─────────────────────────────────────────────────────────

def devanagari_ratio(text):
    """Calculate ratio of Devanagari characters in text."""
    if not text:
        return 0.0
    devanagari = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    total = len(text.replace(' ', '').replace('\n', ''))
    if total == 0:
        return 0.0
    return devanagari / total


def is_valid_hindi(text):
    """Check if text is valid Hindi content."""
    text = text.strip()
    if len(text) < MIN_CHARS:
        return False
    if devanagari_ratio(text) < MIN_DEVANAGARI:
        return False
    return True


def content_hash(text):
    """MD5 hash of normalized text for deduplication."""
    normalized = ' '.join(text.split())
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()


def is_duplicate(text):
    """Check and register a text for deduplication."""
    h = content_hash(text)
    if h in seen_hashes:
        return True
    seen_hashes.add(h)
    return False


def clean_text(text):
    """Clean extracted text."""
    # Normalize unicode
    text = unicodedata.normalize('NFC', text)
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    # Remove common wiki/web artifacts
    text = re.sub(r'\[edit\]', '', text)
    text = re.sub(r'\[संपादित करें\]', '', text)
    text = re.sub(r'\[.*?\]', '', text)  # Remove bracket references
    return text.strip()


def get_request(url, params=None, retries=3):
    """Make a GET request with retries."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                return r
            elif r.status_code == 429:
                # Rate limited - wait longer
                wait = (attempt + 1) * 5
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  HTTP {r.status_code} for {url}")
                if attempt < retries - 1:
                    time.sleep(2)
        except requests.exceptions.Timeout:
            print(f"  Timeout for {url} (attempt {attempt+1})")
            time.sleep(2)
        except requests.exceptions.ConnectionError:
            print(f"  Connection error for {url} (attempt {attempt+1})")
            time.sleep(5)
        except Exception as e:
            print(f"  Error fetching {url}: {e}")
            time.sleep(2)
    return None


def append_to_file(filepath, text):
    """Append text to file."""
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(text.strip() + "\n\n")


def file_size_mb(filepath):
    """Get file size in MB."""
    if os.path.exists(filepath):
        return os.path.getsize(filepath) / (1024 * 1024)
    return 0.0


# ── Source 1: Hindi Wikisource (MediaWiki API) ───────────────────────────────

def scrape_wikisource():
    """
    Crawl Hindi Wikisource using MediaWiki API.
    Uses allpages API to enumerate all pages, then fetches full text.
    """
    print("=" * 70)
    print("SOURCE 1: Hindi Wikisource (hi.wikisource.org)")
    print("=" * 70)

    api_url = "https://hi.wikisource.org/w/api.php"
    docs_written = 0
    bytes_written = 0
    errors = 0

    # Load existing content hashes to avoid re-scraping
    if os.path.exists(WIKISOURCE_FILE):
        existing_size = file_size_mb(WIKISOURCE_FILE)
        print(f"  Existing file: {existing_size:.1f} MB")
        # Load existing hashes from file
        with open(WIKISOURCE_FILE, 'r', encoding='utf-8') as f:
            for block in f.read().split('\n\n'):
                if block.strip():
                    seen_hashes.add(content_hash(block))
        print(f"  Loaded {len(seen_hashes)} existing document hashes")
    else:
        existing_size = 0

    # Step 1: Enumerate ALL pages via allpages API
    print("\n  Step 1: Enumerating all pages...")
    all_page_ids = []
    apcontinue = None
    batch = 0

    while True:
        params = {
            'action': 'query',
            'list': 'allpages',
            'aplimit': '500',
            'apnamespace': '0',  # Main namespace only
            'format': 'json'
        }
        if apcontinue:
            params['apcontinue'] = apcontinue

        r = get_request(api_url, params=params)
        if not r:
            errors += 1
            if errors > 10:
                print("  Too many consecutive errors in page enumeration, stopping.")
                break
            time.sleep(2)
            continue

        try:
            data = r.json()
        except:
            errors += 1
            time.sleep(2)
            continue

        pages = data.get('query', {}).get('allpages', [])
        for page in pages:
            all_page_ids.append((page['pageid'], page['title']))

        batch += 1
        if batch % 5 == 0:
            print(f"    Enumerated {len(all_page_ids)} pages so far...")

        # Check for continuation
        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break

        time.sleep(0.5)  # Lighter delay for listing

    print(f"  Found {len(all_page_ids)} total pages in main namespace")

    # Also get pages from other relevant namespaces (Author=102, etc.)
    print("  Checking Author namespace (ns=102)...")
    apcontinue = None
    author_pages = []
    while True:
        params = {
            'action': 'query',
            'list': 'allpages',
            'aplimit': '500',
            'apnamespace': '102',  # Author namespace
            'format': 'json'
        }
        if apcontinue:
            params['apcontinue'] = apcontinue

        r = get_request(api_url, params=params)
        if not r:
            break

        try:
            data = r.json()
        except:
            break

        pages = data.get('query', {}).get('allpages', [])
        for page in pages:
            author_pages.append((page['pageid'], page['title']))

        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break
        time.sleep(0.5)

    print(f"  Found {len(author_pages)} author pages")

    # Combine — main namespace pages first (more content)
    all_page_ids.extend(author_pages)
    print(f"  Total pages to fetch: {len(all_page_ids)}")

    # Step 2: Fetch text for each page
    print("\n  Step 2: Fetching page content...")

    for i, (pageid, title) in enumerate(all_page_ids):
        if i % 100 == 0:
            current_size = file_size_mb(WIKISOURCE_FILE)
            print(f"  Progress: {i}/{len(all_page_ids)} pages | "
                  f"docs={docs_written} | size={current_size:.1f}MB | errors={errors}")

        # Fetch page text using parse API
        params = {
            'action': 'parse',
            'pageid': pageid,
            'prop': 'text',
            'format': 'json',
            'disablelimitreport': 'true',
            'disableeditsection': 'true',
            'disabletoc': 'true'
        }

        r = get_request(api_url, params=params)
        if not r:
            errors += 1
            time.sleep(DELAY)
            continue

        try:
            data = r.json()
            html_content = data.get('parse', {}).get('text', {}).get('*', '')
        except:
            errors += 1
            time.sleep(DELAY)
            continue

        if not html_content:
            time.sleep(DELAY)
            continue

        # Parse HTML to extract text
        soup = BeautifulSoup(html_content, 'html.parser')

        # Remove navigation, edit links, categories, etc.
        for tag in soup(["script", "style", "nav", "table", "sup", "span.mw-editsection"]):
            tag.decompose()
        # Remove category links
        for cat in soup.find_all('div', class_='catlinks'):
            cat.decompose()
        # Remove disambiguation notices
        for notice in soup.find_all('div', class_=re.compile(r'hatnote|disambig|notice')):
            notice.decompose()

        # Get text
        text = soup.get_text(separator='\n', strip=True)
        text = clean_text(text)

        if not is_valid_hindi(text):
            time.sleep(DELAY)
            continue

        if is_duplicate(text):
            time.sleep(DELAY)
            continue

        # Write to file
        append_to_file(WIKISOURCE_FILE, text)
        docs_written += 1
        bytes_written += len(text.encode('utf-8'))

        time.sleep(DELAY)

    final_size = file_size_mb(WIKISOURCE_FILE)
    print(f"\n  Wikisource DONE: {docs_written} new docs | {bytes_written/(1024*1024):.1f}MB new | "
          f"Total file: {final_size:.1f}MB | Errors: {errors}")
    return docs_written, bytes_written


# ── Source 2: Kavita Kosh (Deep Crawl) ───────────────────────────────────────

def scrape_kavitakosh():
    """
    Deep crawl of kavitakosh.org — MediaWiki-based poetry site.
    Uses AllPages API to enumerate all pages, then fetches poem text.
    """
    print("\n" + "=" * 70)
    print("SOURCE 2: Kavita Kosh (kavitakosh.org)")
    print("=" * 70)

    base_url = "https://www.kavitakosh.org"
    api_url = "https://www.kavitakosh.org/kk/api.php"
    docs_written = 0
    bytes_written = 0
    errors = 0

    # Check existing file
    if os.path.exists(KAVITAKOSH_FILE):
        existing_size = file_size_mb(KAVITAKOSH_FILE)
        print(f"  Existing file: {existing_size:.1f} MB")
    else:
        existing_size = 0

    # Try MediaWiki API first (kavitakosh runs on MediaWiki)
    print("\n  Step 1: Trying MediaWiki API for page enumeration...")
    all_pages = []
    apcontinue = None
    api_works = True

    while True:
        params = {
            'action': 'query',
            'list': 'allpages',
            'aplimit': '500',
            'apnamespace': '0',
            'format': 'json'
        }
        if apcontinue:
            params['apcontinue'] = apcontinue

        r = get_request(api_url, params=params)
        if not r:
            # Try alternate API path
            api_url = "https://www.kavitakosh.org/w/api.php"
            r = get_request(api_url, params=params)
            if not r:
                api_works = False
                break

        try:
            data = r.json()
        except:
            api_works = False
            break

        pages = data.get('query', {}).get('allpages', [])
        if not pages:
            if not all_pages:
                api_works = False
            break

        for page in pages:
            all_pages.append((page.get('pageid', 0), page.get('title', '')))

        if len(all_pages) % 2000 == 0:
            print(f"    Enumerated {len(all_pages)} pages...")

        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break
        time.sleep(0.5)

    if api_works and all_pages:
        print(f"  Found {len(all_pages)} pages via API")

        # Fetch each page
        print("  Step 2: Fetching page content...")
        for i, (pageid, title) in enumerate(all_pages):
            if i % 100 == 0:
                current_size = file_size_mb(KAVITAKOSH_FILE)
                print(f"  Progress: {i}/{len(all_pages)} | docs={docs_written} | "
                      f"size={current_size:.1f}MB | errors={errors}")

            # Skip non-content pages
            if any(skip in title for skip in [':', 'Special:', 'Category:', 'Template:',
                                                'Talk:', 'User:', 'Help:', 'MediaWiki:']):
                continue

            params = {
                'action': 'parse',
                'pageid': pageid,
                'prop': 'text',
                'format': 'json',
                'disablelimitreport': 'true'
            }

            r = get_request(api_url, params=params)
            if not r:
                errors += 1
                time.sleep(DELAY)
                continue

            try:
                data = r.json()
                html = data.get('parse', {}).get('text', {}).get('*', '')
            except:
                errors += 1
                time.sleep(DELAY)
                continue

            if not html:
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(html, 'html.parser')
            for tag in soup(["script", "style", "nav", "table"]):
                tag.decompose()

            # KavitaKosh has poems in the main content
            poem_div = soup.find('div', class_='poem') or soup.find('div', id='mw-content-text')
            if poem_div:
                text = poem_div.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)

            text = clean_text(text)

            if not is_valid_hindi(text):
                time.sleep(DELAY)
                continue

            if is_duplicate(text):
                time.sleep(DELAY)
                continue

            append_to_file(KAVITAKOSH_FILE, text)
            docs_written += 1
            bytes_written += len(text.encode('utf-8'))
            time.sleep(DELAY)

    else:
        # Fallback: HTML crawling approach
        print("  API not available, using HTML crawl approach...")
        print("  Step 1: Discovering poet pages...")

        # Get poet index pages
        poet_urls = set()
        index_urls = [
            f"{base_url}/kk/%E0%A4%95%E0%A4%B5%E0%A4%BF_%E0%A4%B8%E0%A5%82%E0%A4%9A%E0%A5%80",
            f"{base_url}/kk/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%B9%E0%A4%BF%E0%A4%A8%E0%A5%8D%E0%A4%A6%E0%A5%80_%E0%A4%95%E0%A4%B5%E0%A4%BF",
        ]

        # Get Special:AllPages with pagination
        allpages_base = f"{base_url}/kk/Special:AllPages"
        page_from = ""
        while True:
            url = allpages_base
            if page_from:
                url += f"?from={page_from}"

            r = get_request(url)
            if not r:
                break

            soup = BeautifulSoup(r.text, 'html.parser')
            links_found = 0
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/kk/' in href and 'Special:' not in href and 'action=' not in href:
                    full_url = href if href.startswith('http') else base_url + href
                    if full_url not in poet_urls:
                        poet_urls.add(full_url)
                        links_found += 1

            # Find next page link
            next_link = soup.find('a', string=re.compile(r'अगला|next', re.IGNORECASE))
            if next_link and next_link.get('href'):
                href = next_link['href']
                # Extract 'from' parameter
                match = re.search(r'from=([^&]+)', href)
                if match:
                    page_from = match.group(1)
                else:
                    break
            else:
                break

            if len(poet_urls) % 500 == 0:
                print(f"    Discovered {len(poet_urls)} page URLs...")
            time.sleep(DELAY)

        # Also crawl index pages for more links
        for idx_url in index_urls:
            r = get_request(idx_url)
            if r:
                soup = BeautifulSoup(r.text, 'html.parser')
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    if '/kk/' in href and 'Special:' not in href:
                        full_url = href if href.startswith('http') else base_url + href
                        poet_urls.add(full_url)
            time.sleep(DELAY)

        print(f"  Found {len(poet_urls)} content URLs")

        # Step 2: Fetch each page
        print("  Step 2: Fetching page content...")
        for i, url in enumerate(poet_urls):
            if i % 100 == 0:
                current_size = file_size_mb(KAVITAKOSH_FILE)
                print(f"  Progress: {i}/{len(poet_urls)} | docs={docs_written} | "
                      f"size={current_size:.1f}MB | errors={errors}")

            r = get_request(url)
            if not r:
                errors += 1
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(r.text, 'html.parser')
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()

            # Look for content div
            content = (soup.find('div', id='mw-content-text') or
                      soup.find('div', class_='mw-content-ltr') or
                      soup.find('div', class_='poem') or
                      soup.find('article'))

            if content:
                text = content.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)

            text = clean_text(text)

            if not is_valid_hindi(text):
                time.sleep(DELAY)
                continue

            if is_duplicate(text):
                time.sleep(DELAY)
                continue

            append_to_file(KAVITAKOSH_FILE, text)
            docs_written += 1
            bytes_written += len(text.encode('utf-8'))
            time.sleep(DELAY)

    final_size = file_size_mb(KAVITAKOSH_FILE)
    print(f"\n  KavitaKosh DONE: {docs_written} new docs | {bytes_written/(1024*1024):.1f}MB new | "
          f"Total file: {final_size:.1f}MB | Errors: {errors}")
    return docs_written, bytes_written


# ── Source 3: Hindi Samay (hindisamay.com) ───────────────────────────────────

def scrape_hindisamay():
    """
    Crawl hindisamay.com — public domain Hindi literature.
    Has novels, stories, poetry, essays by major Hindi authors.
    """
    print("\n" + "=" * 70)
    print("SOURCE 3: Hindi Samay (hindisamay.com)")
    print("=" * 70)

    base_url = "https://www.hindisamay.com"
    docs_written = 0
    bytes_written = 0
    errors = 0

    # Check existing file
    if os.path.exists(LITERATURE_FILE):
        existing_size = file_size_mb(LITERATURE_FILE)
        print(f"  Existing file: {existing_size:.1f} MB")
    else:
        existing_size = 0

    # Hindi Samay has sections: gadya (prose), padya (poetry), etc.
    sections = [
        '/content/category/gadya',      # Prose
        '/content/category/padya',      # Poetry
        '/content/category/natak',      # Plays
        '/content/category/nibandh',    # Essays
        '/content/category/upanyas',    # Novels
        '/content/category/kahani',     # Stories
    ]

    # Also try direct author listing
    author_pages = set()
    content_urls = set()

    # Step 1: Discover content URLs
    print("\n  Step 1: Discovering content pages...")

    # Try main page and sitemap
    r = get_request(base_url)
    if r:
        soup = BeautifulSoup(r.text, 'html.parser')
        for a in soup.find_all('a', href=True):
            href = a['href']
            if href.startswith('/') and not any(skip in href for skip in
                ['login', 'register', 'contact', 'about', '.css', '.js', '.jpg', '.png']):
                content_urls.add(base_url + href)
            elif href.startswith(base_url):
                content_urls.add(href)
        print(f"  Found {len(content_urls)} links from main page")
    time.sleep(DELAY)

    # Try each section
    for section in sections:
        url = base_url + section
        page = 1
        while page <= 50:  # Pagination limit per section
            page_url = f"{url}?page={page}" if page > 1 else url
            r = get_request(page_url)
            if not r:
                break

            soup = BeautifulSoup(r.text, 'html.parser')
            new_links = 0
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/content/' in href:
                    full_url = href if href.startswith('http') else base_url + href
                    if full_url not in content_urls:
                        content_urls.add(full_url)
                        new_links += 1

            if new_links == 0:
                break  # No new content on this page

            page += 1
            time.sleep(DELAY)

        print(f"  Section {section}: total URLs = {len(content_urls)}")

    # Also try sitemap if available
    sitemap_urls = [
        f"{base_url}/sitemap.xml",
        f"{base_url}/sitemap_index.xml",
    ]
    for sitemap_url in sitemap_urls:
        r = get_request(sitemap_url)
        if r and r.status_code == 200:
            # Parse sitemap XML
            try:
                soup = BeautifulSoup(r.text, 'xml')
                for loc in soup.find_all('loc'):
                    url = loc.text.strip()
                    if 'hindisamay.com' in url:
                        content_urls.add(url)
            except:
                pass
        time.sleep(DELAY)

    print(f"  Total content URLs discovered: {len(content_urls)}")

    # Step 2: Fetch content pages
    print("\n  Step 2: Fetching page content...")
    content_urls = list(content_urls)

    for i, url in enumerate(content_urls):
        if i % 100 == 0:
            current_size = file_size_mb(LITERATURE_FILE)
            print(f"  Progress: {i}/{len(content_urls)} | docs={docs_written} | "
                  f"size={current_size:.1f}MB | errors={errors}")

        r = get_request(url)
        if not r:
            errors += 1
            time.sleep(DELAY)
            continue

        soup = BeautifulSoup(r.text, 'html.parser')
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            tag.decompose()

        # Look for main content area
        content = (soup.find('div', class_=re.compile(r'content|article|body|text', re.I)) or
                  soup.find('article') or
                  soup.find('main') or
                  soup.find('div', id=re.compile(r'content|article|main', re.I)))

        if content:
            text = content.get_text(separator='\n', strip=True)
        else:
            # Try body text directly
            body = soup.find('body')
            if body:
                text = body.get_text(separator='\n', strip=True)
            else:
                time.sleep(DELAY)
                continue

        text = clean_text(text)

        if not is_valid_hindi(text):
            time.sleep(DELAY)
            continue

        if is_duplicate(text):
            time.sleep(DELAY)
            continue

        append_to_file(LITERATURE_FILE, text)
        docs_written += 1
        bytes_written += len(text.encode('utf-8'))
        time.sleep(DELAY)

    final_size = file_size_mb(LITERATURE_FILE)
    print(f"\n  HindiSamay DONE: {docs_written} new docs | {bytes_written/(1024*1024):.1f}MB new | "
          f"Total file: {final_size:.1f}MB | Errors: {errors}")
    return docs_written, bytes_written


# ── Source 4: Bharat Discovery (bharatdiscovery.org) ─────────────────────────

def scrape_bharatdiscovery():
    """
    Crawl bharatdiscovery.org — Hindi encyclopedia.
    MediaWiki-based, so we can use the API.
    """
    print("\n" + "=" * 70)
    print("SOURCE 4: Bharat Discovery (bharatdiscovery.org)")
    print("=" * 70)

    api_url = "https://bharatdiscovery.org/india/w/api.php"
    docs_written = 0
    bytes_written = 0
    errors = 0

    # Step 1: Enumerate pages
    print("\n  Step 1: Enumerating pages...")
    all_pages = []
    apcontinue = None

    while True:
        params = {
            'action': 'query',
            'list': 'allpages',
            'aplimit': '500',
            'apnamespace': '0',
            'format': 'json'
        }
        if apcontinue:
            params['apcontinue'] = apcontinue

        r = get_request(api_url, params=params)
        if not r:
            # Try alternate URL
            api_url = "https://bharatdiscovery.org/w/api.php"
            r = get_request(api_url, params=params)
            if not r:
                print("  Could not connect to Bharat Discovery API")
                return 0, 0

        try:
            data = r.json()
        except:
            break

        pages = data.get('query', {}).get('allpages', [])
        if not pages:
            break

        for page in pages:
            all_pages.append((page['pageid'], page.get('title', '')))

        if len(all_pages) % 2000 == 0:
            print(f"    Enumerated {len(all_pages)} pages...")

        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break
        time.sleep(0.5)

    print(f"  Found {len(all_pages)} pages")

    # Step 2: Fetch content
    print("\n  Step 2: Fetching page content...")
    for i, (pageid, title) in enumerate(all_pages):
        if i % 100 == 0:
            current_size = file_size_mb(LITERATURE_FILE)
            print(f"  Progress: {i}/{len(all_pages)} | docs={docs_written} | "
                  f"size={current_size:.1f}MB | errors={errors}")

        params = {
            'action': 'parse',
            'pageid': pageid,
            'prop': 'text',
            'format': 'json',
            'disablelimitreport': 'true'
        }

        r = get_request(api_url, params=params)
        if not r:
            errors += 1
            time.sleep(DELAY)
            continue

        try:
            data = r.json()
            html = data.get('parse', {}).get('text', {}).get('*', '')
        except:
            errors += 1
            time.sleep(DELAY)
            continue

        if not html:
            time.sleep(DELAY)
            continue

        soup = BeautifulSoup(html, 'html.parser')
        for tag in soup(["script", "style", "table", "sup"]):
            tag.decompose()
        for cat in soup.find_all('div', class_='catlinks'):
            cat.decompose()

        text = soup.get_text(separator='\n', strip=True)
        text = clean_text(text)

        if not is_valid_hindi(text):
            time.sleep(DELAY)
            continue

        if is_duplicate(text):
            time.sleep(DELAY)
            continue

        append_to_file(LITERATURE_FILE, text)
        docs_written += 1
        bytes_written += len(text.encode('utf-8'))
        time.sleep(DELAY)

    final_size = file_size_mb(LITERATURE_FILE)
    print(f"\n  BharatDiscovery DONE: {docs_written} new docs | {bytes_written/(1024*1024):.1f}MB new | "
          f"Total file: {final_size:.1f}MB | Errors: {errors}")
    return docs_written, bytes_written


# ── Source 5: Gadya Kosh (gadyakosh.org) ─────────────────────────────────────

def scrape_gadyakosh():
    """
    Crawl gadyakosh.org — Hindi prose (stories, essays, etc.)
    Also MediaWiki-based.
    """
    print("\n" + "=" * 70)
    print("SOURCE 5: Gadya Kosh (gadyakosh.org)")
    print("=" * 70)

    base_url = "https://gadyakosh.org"
    api_url = "https://gadyakosh.org/gs/api.php"
    docs_written = 0
    bytes_written = 0
    errors = 0

    # Try API approach
    print("\n  Step 1: Enumerating pages via API...")
    all_pages = []
    apcontinue = None

    while True:
        params = {
            'action': 'query',
            'list': 'allpages',
            'aplimit': '500',
            'apnamespace': '0',
            'format': 'json'
        }
        if apcontinue:
            params['apcontinue'] = apcontinue

        r = get_request(api_url, params=params)
        if not r:
            # Try without /gs/ path
            api_url = "https://gadyakosh.org/w/api.php"
            r = get_request(api_url, params=params)
            if not r:
                # Try another path
                api_url = "https://www.gadyakosh.org/gs/api.php"
                r = get_request(api_url, params=params)
                if not r:
                    print("  Could not connect to Gadya Kosh API, trying HTML crawl...")
                    break

        try:
            data = r.json()
        except:
            break

        pages = data.get('query', {}).get('allpages', [])
        if not pages:
            break

        for page in pages:
            all_pages.append((page['pageid'], page.get('title', '')))

        if len(all_pages) % 2000 == 0:
            print(f"    Enumerated {len(all_pages)} pages...")

        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break
        time.sleep(0.5)

    if all_pages:
        print(f"  Found {len(all_pages)} pages")

        # Fetch content
        print("\n  Step 2: Fetching page content...")
        for i, (pageid, title) in enumerate(all_pages):
            if i % 100 == 0:
                current_size = file_size_mb(LITERATURE_FILE)
                print(f"  Progress: {i}/{len(all_pages)} | docs={docs_written} | "
                      f"size={current_size:.1f}MB | errors={errors}")

            # Skip meta pages
            if ':' in title:
                continue

            params = {
                'action': 'parse',
                'pageid': pageid,
                'prop': 'text',
                'format': 'json',
                'disablelimitreport': 'true'
            }

            r = get_request(api_url, params=params)
            if not r:
                errors += 1
                time.sleep(DELAY)
                continue

            try:
                data = r.json()
                html = data.get('parse', {}).get('text', {}).get('*', '')
            except:
                errors += 1
                time.sleep(DELAY)
                continue

            if not html:
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(html, 'html.parser')
            for tag in soup(["script", "style", "table", "sup"]):
                tag.decompose()

            text = soup.get_text(separator='\n', strip=True)
            text = clean_text(text)

            if not is_valid_hindi(text):
                time.sleep(DELAY)
                continue

            if is_duplicate(text):
                time.sleep(DELAY)
                continue

            append_to_file(LITERATURE_FILE, text)
            docs_written += 1
            bytes_written += len(text.encode('utf-8'))
            time.sleep(DELAY)
    else:
        # HTML fallback: crawl main page links
        print("  Using HTML crawl fallback...")
        page_urls = set()

        r = get_request(base_url)
        if not r:
            r = get_request("https://www.gadyakosh.org/gs/")
        if r:
            soup = BeautifulSoup(r.text, 'html.parser')
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/gs/' in href and 'Special:' not in href and ':' not in href.split('/')[-1]:
                    full_url = href if href.startswith('http') else base_url + href
                    page_urls.add(full_url)

        # Try Special:AllPages
        allpages_url = f"{base_url}/gs/Special:AllPages"
        r = get_request(allpages_url)
        if r:
            soup = BeautifulSoup(r.text, 'html.parser')
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/gs/' in href and 'Special:' not in href:
                    full_url = href if href.startswith('http') else base_url + href
                    page_urls.add(full_url)

        print(f"  Found {len(page_urls)} page URLs via HTML")

        for i, url in enumerate(list(page_urls)):
            if i % 100 == 0:
                print(f"  Progress: {i}/{len(page_urls)} | docs={docs_written}")

            r = get_request(url)
            if not r:
                errors += 1
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(r.text, 'html.parser')
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()

            content = soup.find('div', id='mw-content-text') or soup.find('div', class_='mw-content-ltr')
            if content:
                text = content.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)

            text = clean_text(text)

            if not is_valid_hindi(text):
                time.sleep(DELAY)
                continue

            if is_duplicate(text):
                time.sleep(DELAY)
                continue

            append_to_file(LITERATURE_FILE, text)
            docs_written += 1
            bytes_written += len(text.encode('utf-8'))
            time.sleep(DELAY)

    final_size = file_size_mb(LITERATURE_FILE)
    print(f"\n  GadyaKosh DONE: {docs_written} new docs | {bytes_written/(1024*1024):.1f}MB new | "
          f"Total file: {final_size:.1f}MB | Errors: {errors}")
    return docs_written, bytes_written


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("HINDI PUBLIC DOMAIN BOOKS SCRAPER")
    print("Target: 1+ GB of clean Hindi Devanagari text")
    print("=" * 70)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Settings: delay={DELAY}s, min_chars={MIN_CHARS}, "
          f"min_devanagari={MIN_DEVANAGARI*100}%")

    # Report existing data
    total_existing = 0
    for f in os.listdir(OUTPUT_DIR):
        if f.endswith('.txt'):
            total_existing += os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"\nExisting manual data: {total_existing/(1024*1024):.1f} MB")

    results = {}

    # Source 1: Hindi Wikisource (highest priority - most content)
    try:
        docs, bytes_w = scrape_wikisource()
        results['wikisource'] = (docs, bytes_w)
    except Exception as e:
        print(f"\n  ERROR in Wikisource scraping: {e}")
        import traceback
        traceback.print_exc()
        results['wikisource'] = (0, 0)

    # Source 2: Kavita Kosh
    try:
        docs, bytes_w = scrape_kavitakosh()
        results['kavitakosh'] = (docs, bytes_w)
    except Exception as e:
        print(f"\n  ERROR in KavitaKosh scraping: {e}")
        import traceback
        traceback.print_exc()
        results['kavitakosh'] = (0, 0)

    # Source 3: Hindi Samay
    try:
        docs, bytes_w = scrape_hindisamay()
        results['hindisamay'] = (docs, bytes_w)
    except Exception as e:
        print(f"\n  ERROR in HindiSamay scraping: {e}")
        import traceback
        traceback.print_exc()
        results['hindisamay'] = (0, 0)

    # Source 4: Bharat Discovery
    try:
        docs, bytes_w = scrape_bharatdiscovery()
        results['bharatdiscovery'] = (docs, bytes_w)
    except Exception as e:
        print(f"\n  ERROR in BharatDiscovery scraping: {e}")
        import traceback
        traceback.print_exc()
        results['bharatdiscovery'] = (0, 0)

    # Source 5: Gadya Kosh
    try:
        docs, bytes_w = scrape_gadyakosh()
        results['gadyakosh'] = (docs, bytes_w)
    except Exception as e:
        print(f"\n  ERROR in GadyaKosh scraping: {e}")
        import traceback
        traceback.print_exc()
        results['gadyakosh'] = (0, 0)

    # Final report
    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)

    total_new_docs = 0
    total_new_bytes = 0
    for source, (docs, bytes_w) in results.items():
        print(f"  {source:20s}: {docs:6d} docs, {bytes_w/(1024*1024):8.1f} MB")
        total_new_docs += docs
        total_new_bytes += bytes_w

    print(f"  {'TOTAL NEW':20s}: {total_new_docs:6d} docs, {total_new_bytes/(1024*1024):8.1f} MB")

    # Report final file sizes
    print("\n  Output file sizes:")
    for fname in [WIKISOURCE_FILE, KAVITAKOSH_FILE, LITERATURE_FILE]:
        if os.path.exists(fname):
            size_mb = os.path.getsize(fname) / (1024 * 1024)
            print(f"    {os.path.basename(fname):40s}: {size_mb:8.1f} MB")

    # Total manual data
    total_manual = 0
    for f in os.listdir(OUTPUT_DIR):
        if f.endswith('.txt'):
            total_manual += os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"\n  Total manual data directory: {total_manual/(1024*1024):.1f} MB")
    print(f"  Target: 1000 MB")
    print(f"  Progress: {total_manual/(1024*1024*10):.1f}%")


if __name__ == '__main__':
    main()
