#!/usr/bin/env python3
"""
Scrape Hindi text from literature sites and news archives.
Target: 1+ GB of Hindi Devanagari text.

Sources (in priority order):
A. Hindi Wikisource (API-based, highest volume, most reliable)
B. Kavita Kosh (poetry archive)
C. Amar Ujala (news articles)
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import time
import json
import hashlib
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from pathlib import Path

# --- Configuration ---
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
RATE_LIMIT = 1.0  # seconds between requests per site

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.7,en;q=0.3",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

# Devanagari Unicode range
DEVANAGARI_RANGE = re.compile(r'[ऀ-ॿ]')

def is_devanagari_dominant(text, threshold=0.4):
    """Check if text has >= threshold proportion of Devanagari characters."""
    if not text:
        return False
    # Only count actual characters (not spaces, punctuation, etc.)
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 50:
        return False
    dev_count = len(DEVANAGARI_RANGE.findall(text))
    return dev_count / len(chars) >= threshold

def normalize_text(text):
    """NFC normalize and clean text."""
    text = unicodedata.normalize('NFC', text)
    # Remove excessive whitespace but keep paragraph breaks
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def strip_html(html_content):
    """Strip all HTML tags and return clean text."""
    soup = BeautifulSoup(html_content, 'lxml')
    # Remove script and style elements
    for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
        element.decompose()
    text = soup.get_text(separator='\n')
    return normalize_text(text)

def get_text_hash(text):
    """Get MD5 hash of whitespace-normalized text for dedup."""
    normalized = re.sub(r'\s+', ' ', text).strip()
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()

def save_text(filepath, text, mode='a'):
    """Append text to file."""
    with open(filepath, mode, encoding='utf-8') as f:
        f.write(text + '\n\n')


# ============================================================
# A. HINDI WIKISOURCE (API-based)
# ============================================================

def scrape_wikisource():
    """Scrape Hindi Wikisource using MediaWiki API."""
    print("=" * 60)
    print("SCRAPING HINDI WIKISOURCE (API)")
    print("=" * 60)

    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_wikisource.txt")
    api_url = "https://hi.wikisource.org/w/api.php"

    session = requests.Session()
    session.headers.update(HEADERS)

    # Track already-processed page IDs
    processed_file = os.path.join(OUTPUT_DIR, ".wikisource_processed_ids.json")
    if os.path.exists(processed_file):
        with open(processed_file, 'r') as f:
            processed_ids = set(json.load(f))
    else:
        processed_ids = set()

    print(f"Already processed: {len(processed_ids)} pages")

    # Step 1: Get all page IDs using allpages API
    print("Fetching page list from allpages API...")
    all_pages = []
    apcontinue = ""
    batch_count = 0

    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "aplimit": "500",
            "format": "json",
            "apnamespace": "0",  # Main namespace only
        }
        if apcontinue:
            params["apcontinue"] = apcontinue

        try:
            resp = session.get(api_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  Error fetching page list: {e}")
            time.sleep(2)
            continue

        pages = data.get("query", {}).get("allpages", [])
        new_pages = [(p["pageid"], p["title"]) for p in pages if str(p["pageid"]) not in processed_ids]
        all_pages.extend(new_pages)
        batch_count += 1

        if batch_count % 5 == 0:
            print(f"  Fetched {batch_count} batches, {len(all_pages)} new pages found...")

        # Check for continuation
        if "continue" in data:
            apcontinue = data["continue"]["apcontinue"]
        else:
            break

        time.sleep(0.5)  # Rate limit for listing

    print(f"Total new pages to fetch: {len(all_pages)}")

    # Step 2: Fetch content for each page
    total_chars = 0
    success_count = 0
    seen_hashes = set()

    for i, (page_id, title) in enumerate(all_pages):
        if i > 0 and i % 50 == 0:
            print(f"  Progress: {i}/{len(all_pages)} pages processed, {success_count} saved, {total_chars/1024/1024:.1f} MB collected")
            # Save processed IDs periodically
            with open(processed_file, 'w') as f:
                json.dump(list(processed_ids), f)

        try:
            params = {
                "action": "parse",
                "pageid": str(page_id),
                "prop": "text",
                "format": "json",
                "disablelimitreport": "true",
            }
            resp = session.get(api_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            html_content = data.get("parse", {}).get("text", {}).get("*", "")
            if not html_content:
                processed_ids.add(str(page_id))
                continue

            # Strip HTML and clean
            text = strip_html(html_content)

            # Quality checks
            if len(text) < 100:
                processed_ids.add(str(page_id))
                continue

            if not is_devanagari_dominant(text):
                processed_ids.add(str(page_id))
                continue

            # Dedup check
            text_hash = get_text_hash(text)
            if text_hash in seen_hashes:
                processed_ids.add(str(page_id))
                continue
            seen_hashes.add(text_hash)

            # Save
            save_text(output_file, text)
            total_chars += len(text)
            success_count += 1
            processed_ids.add(str(page_id))

        except Exception as e:
            if i % 100 == 0:
                print(f"  Error on page {page_id} ({title}): {e}")
            continue

        time.sleep(0.3)  # Rate limit - API is fast, can go a bit quicker

    # Save final processed IDs
    with open(processed_file, 'w') as f:
        json.dump(list(processed_ids), f)

    file_size = os.path.getsize(output_file) if os.path.exists(output_file) else 0
    print(f"\nWikisource complete: {success_count} pages saved, {total_chars/1024/1024:.1f} MB new text")
    print(f"Total file size: {file_size/1024/1024:.1f} MB")
    return success_count


# ============================================================
# B. KAVITA KOSH (Poetry Archive)
# ============================================================

def scrape_kavitakosh():
    """Scrape Kavita Kosh poetry archive."""
    print("\n" + "=" * 60)
    print("SCRAPING KAVITA KOSH (POETRY)")
    print("=" * 60)

    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_kavitakosh.txt")
    base_url = "https://www.kavitakosh.org"

    session = requests.Session()
    session.headers.update(HEADERS)

    # Track processed URLs
    processed_file = os.path.join(OUTPUT_DIR, ".kavitakosh_processed.json")
    if os.path.exists(processed_file):
        with open(processed_file, 'r') as f:
            processed_urls = set(json.load(f))
    else:
        processed_urls = set()

    print(f"Already processed: {len(processed_urls)} URLs")

    # Step 1: Get poet listing pages
    # Kavita Kosh has category-based listing
    poet_urls = set()

    # Try multiple entry points for Hindi poets
    listing_urls = [
        f"{base_url}/kk/%E0%A4%B9%E0%A4%BF%E0%A4%A8%E0%A5%8D%E0%A4%A6%E0%A5%80_%E0%A4%95%E0%A4%B5%E0%A4%BF",  # Hindi poets
        f"{base_url}/kk/%E0%A4%95%E0%A4%B5%E0%A4%BF%E0%A4%A4%E0%A4%BE%E0%A4%95%E0%A5%8B%E0%A4%B6_%E0%A4%AE%E0%A5%81%E0%A4%96%E0%A4%AA%E0%A5%83%E0%A4%B7%E0%A5%8D%E0%A4%A0",  # Main page
    ]

    # Also try the sitemap / category approach
    # Kavita Kosh uses MediaWiki - try Special:AllPages
    allpages_url = f"{base_url}/kk/%E0%A4%B5%E0%A4%BF%E0%A4%B6%E0%A5%87%E0%A4%B7:%E0%A4%B8%E0%A4%AD%E0%A5%80_%E0%A4%AA%E0%A5%83%E0%A4%B7%E0%A5%8D%E0%A4%A0"

    print("Fetching poet/page listings...")

    # Try MediaWiki API approach first (Kavita Kosh runs MediaWiki)
    api_url = f"{base_url}/kk/api.php"
    all_pages = []
    apcontinue = ""
    batch_count = 0

    # Try to use API
    try:
        params = {
            "action": "query",
            "list": "allpages",
            "aplimit": "500",
            "format": "json",
            "apnamespace": "0",
        }
        resp = session.get(api_url, params=params, timeout=30)
        if resp.status_code == 200:
            print("  Kavita Kosh API available! Using API method...")
            data = resp.json()
            pages = data.get("query", {}).get("allpages", [])
            all_pages.extend([(p["pageid"], p["title"]) for p in pages])

            # Continue paginating
            while "continue" in data:
                apcontinue = data["continue"]["apcontinue"]
                params["apcontinue"] = apcontinue
                try:
                    resp = session.get(api_url, params=params, timeout=30)
                    resp.raise_for_status()
                    data = resp.json()
                    pages = data.get("query", {}).get("allpages", [])
                    all_pages.extend([(p["pageid"], p["title"]) for p in pages])
                    batch_count += 1
                    if batch_count % 10 == 0:
                        print(f"  Fetched {batch_count} batches, {len(all_pages)} pages...")
                except Exception as e:
                    print(f"  API pagination error: {e}")
                    break
                time.sleep(0.5)

            print(f"  Total pages from API: {len(all_pages)}")
        else:
            raise Exception(f"API returned {resp.status_code}")
    except Exception as e:
        print(f"  API not available ({e}), falling back to HTML scraping...")
        # Fallback: scrape listing pages
        for listing_url in listing_urls:
            try:
                resp = session.get(listing_url, timeout=30)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'lxml')
                    links = soup.find_all('a', href=True)
                    for link in links:
                        href = link['href']
                        if '/kk/' in href and href not in processed_urls:
                            full_url = href if href.startswith('http') else base_url + href
                            poet_urls.add(full_url)
                time.sleep(RATE_LIMIT)
            except Exception as e2:
                print(f"  Error fetching listing: {e2}")

    # If we got API pages, fetch their content
    if all_pages:
        # Filter out already processed
        new_pages = [(pid, title) for pid, title in all_pages
                     if str(pid) not in processed_urls]
        print(f"  New pages to fetch: {len(new_pages)}")

        total_chars = 0
        success_count = 0
        seen_hashes = set()

        for i, (page_id, title) in enumerate(new_pages):
            if i > 0 and i % 50 == 0:
                print(f"  Progress: {i}/{len(new_pages)}, {success_count} saved, {total_chars/1024/1024:.1f} MB")
                with open(processed_file, 'w') as f:
                    json.dump(list(processed_urls), f)

            try:
                params = {
                    "action": "parse",
                    "pageid": str(page_id),
                    "prop": "text",
                    "format": "json",
                }
                resp = session.get(api_url, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()

                html_content = data.get("parse", {}).get("text", {}).get("*", "")
                if not html_content:
                    processed_urls.add(str(page_id))
                    continue

                text = strip_html(html_content)

                if len(text) < 100:
                    processed_urls.add(str(page_id))
                    continue

                if not is_devanagari_dominant(text):
                    processed_urls.add(str(page_id))
                    continue

                text_hash = get_text_hash(text)
                if text_hash in seen_hashes:
                    processed_urls.add(str(page_id))
                    continue
                seen_hashes.add(text_hash)

                save_text(output_file, text)
                total_chars += len(text)
                success_count += 1
                processed_urls.add(str(page_id))

            except Exception as e:
                if i % 100 == 0:
                    print(f"  Error on page {page_id}: {e}")

            time.sleep(RATE_LIMIT)

        with open(processed_file, 'w') as f:
            json.dump(list(processed_urls), f)

        file_size = os.path.getsize(output_file) if os.path.exists(output_file) else 0
        print(f"\nKavita Kosh complete: {success_count} pages, {total_chars/1024/1024:.1f} MB new")
        print(f"Total file size: {file_size/1024/1024:.1f} MB")
        return success_count

    # Fallback: scrape HTML pages directly
    if poet_urls:
        print(f"  Found {len(poet_urls)} URLs to scrape via HTML")
        total_chars = 0
        success_count = 0
        seen_hashes = set()

        for i, url in enumerate(list(poet_urls)[:5000]):
            if url in processed_urls:
                continue
            if i > 0 and i % 50 == 0:
                print(f"  Progress: {i}/{len(poet_urls)}, {success_count} saved, {total_chars/1024/1024:.1f} MB")

            try:
                resp = session.get(url, timeout=30)
                if resp.status_code != 200:
                    processed_urls.add(url)
                    continue

                soup = BeautifulSoup(resp.text, 'lxml')

                # Try to find poem content - look for main content div
                content_div = soup.find('div', {'id': 'mw-content-text'}) or soup.find('div', class_='mw-parser-output')
                if content_div:
                    text = content_div.get_text(separator='\n')
                else:
                    text = soup.get_text(separator='\n')

                text = normalize_text(text)

                if len(text) < 100 or not is_devanagari_dominant(text):
                    processed_urls.add(url)
                    continue

                text_hash = get_text_hash(text)
                if text_hash in seen_hashes:
                    processed_urls.add(url)
                    continue
                seen_hashes.add(text_hash)

                # Also find more links on this page
                links = soup.find_all('a', href=True)
                for link in links:
                    href = link['href']
                    if '/kk/' in href:
                        full_url = href if href.startswith('http') else base_url + href
                        if full_url not in processed_urls:
                            poet_urls.add(full_url)

                save_text(output_file, text)
                total_chars += len(text)
                success_count += 1
                processed_urls.add(url)

            except Exception as e:
                pass

            time.sleep(RATE_LIMIT)

        with open(processed_file, 'w') as f:
            json.dump(list(processed_urls), f)

        file_size = os.path.getsize(output_file) if os.path.exists(output_file) else 0
        print(f"\nKavita Kosh complete: {success_count} pages, {total_chars/1024/1024:.1f} MB")
        print(f"Total file size: {file_size/1024/1024:.1f} MB")
        return success_count

    print("  No pages found to scrape from Kavita Kosh")
    return 0


# ============================================================
# C. AMAR UJALA (News Articles)
# ============================================================

def scrape_amar_ujala():
    """Scrape Amar Ujala Hindi news articles."""
    print("\n" + "=" * 60)
    print("SCRAPING AMAR UJALA (NEWS)")
    print("=" * 60)

    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_news_articles.txt")
    base_url = "https://www.amarujala.com"

    session = requests.Session()
    session.headers.update(HEADERS)

    # Track processed URLs
    processed_file = os.path.join(OUTPUT_DIR, ".amarujala_processed.json")
    if os.path.exists(processed_file):
        with open(processed_file, 'r') as f:
            processed_urls = set(json.load(f))
    else:
        processed_urls = set()

    print(f"Already processed: {len(processed_urls)} URLs")

    # Amar Ujala sections to crawl
    sections = [
        "/india-news",
        "/rajya",
        "/world",
        "/entertainment",
        "/sports",
        "/business",
        "/education",
        "/technology",
        "/lifestyle",
        "/astrology",
        "/health",
        "/crime",
        "/auto",
        "/india-news?page=2",
        "/india-news?page=3",
        "/india-news?page=4",
        "/india-news?page=5",
        "/india-news?page=6",
        "/india-news?page=7",
        "/india-news?page=8",
        "/india-news?page=9",
        "/india-news?page=10",
        "/rajya?page=2",
        "/rajya?page=3",
        "/rajya?page=4",
        "/rajya?page=5",
        "/world?page=2",
        "/world?page=3",
        "/entertainment?page=2",
        "/entertainment?page=3",
        "/entertainment?page=4",
        "/entertainment?page=5",
        "/sports?page=2",
        "/sports?page=3",
        "/sports?page=4",
        "/sports?page=5",
        "/business?page=2",
        "/business?page=3",
        "/education?page=2",
        "/education?page=3",
        "/technology?page=2",
        "/technology?page=3",
        "/lifestyle?page=2",
        "/lifestyle?page=3",
        "/crime?page=2",
        "/crime?page=3",
        "/crime?page=4",
        "/crime?page=5",
    ]

    # Step 1: Collect article URLs from section pages
    article_urls = set()
    print("Collecting article URLs from section pages...")

    for section in sections:
        url = base_url + section
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code != 200:
                continue

            soup = BeautifulSoup(resp.text, 'lxml')
            links = soup.find_all('a', href=True)

            for link in links:
                href = link['href']
                # Amar Ujala article URLs typically contain date patterns or news-specific paths
                if href and ('news' in href or '2024' in href or '2025' in href or '2026' in href):
                    full_url = href if href.startswith('http') else base_url + href
                    if full_url not in processed_urls and 'amarujala.com' in full_url:
                        article_urls.add(full_url)

            time.sleep(RATE_LIMIT)
        except Exception as e:
            print(f"  Error on section {section}: {e}")

    # Also try to crawl deeper by finding more links
    # Look for pagination and category links
    for section in ["/india-news", "/rajya", "/entertainment", "/sports"]:
        for page in range(11, 51):
            url = f"{base_url}{section}?page={page}"
            try:
                resp = session.get(url, timeout=30)
                if resp.status_code != 200:
                    break  # No more pages

                soup = BeautifulSoup(resp.text, 'lxml')
                links = soup.find_all('a', href=True)

                found_new = False
                for link in links:
                    href = link['href']
                    if href and ('news' in href or '2024' in href or '2025' in href or '2026' in href):
                        full_url = href if href.startswith('http') else base_url + href
                        if full_url not in processed_urls and 'amarujala.com' in full_url:
                            article_urls.add(full_url)
                            found_new = True

                if not found_new:
                    break

                time.sleep(RATE_LIMIT)
            except:
                break

    print(f"  Found {len(article_urls)} article URLs to scrape")

    # Step 2: Fetch each article
    total_chars = 0
    success_count = 0
    seen_hashes = set()

    for i, url in enumerate(sorted(article_urls)):
        if url in processed_urls:
            continue

        if i > 0 and i % 50 == 0:
            print(f"  Progress: {i}/{len(article_urls)}, {success_count} saved, {total_chars/1024/1024:.1f} MB")
            with open(processed_file, 'w') as f:
                json.dump(list(processed_urls), f)

        try:
            resp = session.get(url, timeout=30)
            if resp.status_code != 200:
                processed_urls.add(url)
                continue

            soup = BeautifulSoup(resp.text, 'lxml')

            # Try multiple selectors for article body
            article_body = None
            selectors = [
                ('div', {'class': 'story-content'}),
                ('div', {'class': 'article-content'}),
                ('div', {'class': 'content-area'}),
                ('article', {}),
                ('div', {'class': 'story_details'}),
                ('div', {'id': 'article-body'}),
            ]

            for tag, attrs in selectors:
                article_body = soup.find(tag, attrs)
                if article_body:
                    break

            if article_body:
                # Remove ads, related articles, etc.
                for unwanted in article_body.find_all(['script', 'style', 'aside', 'nav']):
                    unwanted.decompose()
                text = article_body.get_text(separator='\n')
            else:
                # Fallback: get all paragraph text
                paragraphs = soup.find_all('p')
                text = '\n'.join(p.get_text() for p in paragraphs)

            text = normalize_text(text)

            if len(text) < 100:
                processed_urls.add(url)
                continue

            if not is_devanagari_dominant(text):
                processed_urls.add(url)
                continue

            text_hash = get_text_hash(text)
            if text_hash in seen_hashes:
                processed_urls.add(url)
                continue
            seen_hashes.add(text_hash)

            save_text(output_file, text)
            total_chars += len(text)
            success_count += 1
            processed_urls.add(url)

        except Exception as e:
            if i % 200 == 0:
                print(f"  Error on {url}: {e}")
            processed_urls.add(url)

        time.sleep(RATE_LIMIT)

    # Save processed URLs
    with open(processed_file, 'w') as f:
        json.dump(list(processed_urls), f)

    file_size = os.path.getsize(output_file) if os.path.exists(output_file) else 0
    print(f"\nAmar Ujala complete: {success_count} articles, {total_chars/1024/1024:.1f} MB new")
    print(f"Total file size: {file_size/1024/1024:.1f} MB")
    return success_count


# ============================================================
# MAIN
# ============================================================

def report_final_sizes():
    """Report sizes of all manual data files."""
    print("\n" + "=" * 60)
    print("FINAL FILE SIZES")
    print("=" * 60)

    total_size = 0
    files = sorted(os.listdir(OUTPUT_DIR))
    for f in files:
        if f.endswith('.txt'):
            filepath = os.path.join(OUTPUT_DIR, f)
            size = os.path.getsize(filepath)
            if size > 0:
                print(f"  {f}: {size/1024/1024:.2f} MB")
                total_size += size

    print(f"\n  TOTAL manual data: {total_size/1024/1024:.1f} MB ({total_size/1024/1024/1024:.2f} GB)")


if __name__ == "__main__":
    print("Hindi Literature & News Scraper v2")
    print(f"Output directory: {OUTPUT_DIR}")
    print()

    # Run scrapers in priority order
    wikisource_count = scrape_wikisource()
    kavitakosh_count = scrape_kavitakosh()
    amarujala_count = scrape_amar_ujala()

    # Final report
    report_final_sizes()

    print("\n" + "=" * 60)
    print("SCRAPING COMPLETE")
    print(f"  Wikisource: {wikisource_count} pages")
    print(f"  Kavita Kosh: {kavitakosh_count} pages")
    print(f"  Amar Ujala: {amarujala_count} articles")
    print("=" * 60)
