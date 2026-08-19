#!/usr/bin/env python3
"""
Scrape Hindi text from Wikipedia, Wikisource, and news sites.
Saves to manual_hindi_news.txt for LMA project manual data collection.
"""

import requests
import json
import time
import re
import os
import sys
from datetime import datetime
from pathlib import Path

try:
    from bs4 import BeautifulSoup
except ImportError:
    print("ERROR: bs4 not found")
    sys.exit(1)

# Config
OUTPUT_FILE = str(Path(__file__).resolve().parents[3] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_news.txt')
STATS_FILE = str(Path(__file__).resolve().parents[3] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_news_stats.json')
USER_AGENT = "Mozilla/5.0 (academic research)"
TIMEOUT = 15
DELAY = 0.2
HEADERS = {"User-Agent": USER_AGENT}

# Devanagari filter
def devanagari_ratio(text):
    if not text:
        return 0
    devanagari = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    total = sum(1 for c in text if not c.isspace())
    return devanagari / max(total, 1)

def clean_text(text):
    """Collapse whitespace, strip."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def is_valid_hindi(text, min_len=100, min_ratio=0.4):
    """Check if text is valid Hindi content."""
    if not text or len(text) < min_len:
        return False
    return devanagari_ratio(text) >= min_ratio

def fetch_json(url, params=None):
    """Fetch JSON from URL with error handling."""
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return None

def fetch_html(url):
    """Fetch HTML content."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.text
    except Exception:
        return None

# ============================================================
# SOURCE 1: Hindi Wikipedia
# ============================================================
def scrape_hindi_wikipedia(target_articles=1000):
    """Scrape articles from Hindi Wikipedia using MediaWiki API."""
    print(f"\n{'='*60}")
    print(f"SOURCE 1: Hindi Wikipedia (target: {target_articles} articles)")
    print(f"{'='*60}")

    api_url = "https://hi.wikipedia.org/w/api.php"
    collected = []
    seen_titles = set()
    attempts = 0
    max_attempts = 30  # 30 batches of 50 = 1500 random titles

    while len(collected) < target_articles and attempts < max_attempts:
        attempts += 1

        # Get random articles
        params = {
            "action": "query",
            "list": "random",
            "rnlimit": 50,
            "rnnamespace": 0,
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            print(f"  [Batch {attempts}] Failed to get random articles")
            time.sleep(1)
            continue

        titles = [item["title"] for item in data["query"]["random"] if item["title"] not in seen_titles]
        seen_titles.update(titles)

        # Fetch content for each title (batch of up to 20)
        for i in range(0, len(titles), 20):
            batch_titles = titles[i:i+20]
            params = {
                "action": "query",
                "titles": "|".join(batch_titles),
                "prop": "extracts",
                "explaintext": "true",
                "format": "json"
            }
            data = fetch_json(api_url, params)
            if not data or "query" not in data:
                time.sleep(DELAY)
                continue

            pages = data["query"].get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":
                    continue
                text = page.get("extract", "")
                text = clean_text(text)
                if is_valid_hindi(text):
                    collected.append(text)

            time.sleep(DELAY)

        if len(collected) % 100 < 50 or attempts % 5 == 0:
            print(f"  [Batch {attempts}] Collected {len(collected)} articles so far...")

    print(f"  DONE: {len(collected)} articles from Hindi Wikipedia")
    return collected

# ============================================================
# SOURCE 2: Hindi Wikisource
# ============================================================
def scrape_hindi_wikisource(target_pages=500):
    """Scrape pages from Hindi Wikisource."""
    print(f"\n{'='*60}")
    print(f"SOURCE 2: Hindi Wikisource (target: {target_pages} pages)")
    print(f"{'='*60}")

    api_url = "https://hi.wikisource.org/w/api.php"
    collected = []
    seen_titles = set()
    attempts = 0
    max_attempts = 20

    while len(collected) < target_pages and attempts < max_attempts:
        attempts += 1

        # Get random pages
        params = {
            "action": "query",
            "list": "random",
            "rnlimit": 50,
            "rnnamespace": 0,
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            print(f"  [Batch {attempts}] Failed to get random pages")
            time.sleep(1)
            continue

        titles = [item["title"] for item in data["query"]["random"] if item["title"] not in seen_titles]
        seen_titles.update(titles)

        # Fetch content in batches of 20
        for i in range(0, len(titles), 20):
            batch_titles = titles[i:i+20]
            params = {
                "action": "query",
                "titles": "|".join(batch_titles),
                "prop": "extracts",
                "explaintext": "true",
                "format": "json"
            }
            data = fetch_json(api_url, params)
            if not data or "query" not in data:
                time.sleep(DELAY)
                continue

            pages = data["query"].get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":
                    continue
                text = page.get("extract", "")
                text = clean_text(text)
                if is_valid_hindi(text):
                    collected.append(text)

            time.sleep(DELAY)

        if attempts % 5 == 0:
            print(f"  [Batch {attempts}] Collected {len(collected)} pages so far...")

    print(f"  DONE: {len(collected)} pages from Hindi Wikisource")
    return collected

# ============================================================
# SOURCE 3: Hindi Wikipedia - Category-based scraping
# ============================================================
def scrape_wikipedia_categories():
    """Get articles from specific Hindi Wikipedia categories for more coverage."""
    print(f"\n{'='*60}")
    print(f"SOURCE 3: Hindi Wikipedia Categories")
    print(f"{'='*60}")

    api_url = "https://hi.wikipedia.org/w/api.php"
    collected = []

    # Hindi categories with lots of content
    categories = [
        "श्रेणी:भारत",
        "श्रेणी:हिन्दी_साहित्य",
        "श्रेणी:भारतीय_इतिहास",
        "श्रेणी:विज्ञान",
        "श्रेणी:भूगोल",
        "श्रेणी:दर्शनशास्त्र",
        "श्रेणी:भारतीय_राजनीति",
        "श्रेणी:हिन्दी_फ़िल्में",
        "श्रेणी:भारतीय_संस्कृति",
        "श्रेणी:गणित",
        "श्रेणी:जीव_विज्ञान",
        "श्रेणी:भौतिक_विज्ञान",
        "श्रेणी:रसायन_विज्ञान",
        "श्रेणी:कम्प्यूटर_विज्ञान",
        "श्रेणी:खेल",
    ]

    seen_titles = set()

    for cat in categories:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat,
            "cmlimit": 50,
            "cmtype": "page",
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            time.sleep(DELAY)
            continue

        members = data["query"].get("categorymembers", [])
        titles = [m["title"] for m in members if m["title"] not in seen_titles]
        seen_titles.update(titles)

        if not titles:
            continue

        # Fetch in batches of 20
        for i in range(0, len(titles), 20):
            batch_titles = titles[i:i+20]
            params = {
                "action": "query",
                "titles": "|".join(batch_titles),
                "prop": "extracts",
                "explaintext": "true",
                "format": "json"
            }
            data = fetch_json(api_url, params)
            if not data or "query" not in data:
                time.sleep(DELAY)
                continue

            pages = data["query"].get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":
                    continue
                text = page.get("extract", "")
                text = clean_text(text)
                if is_valid_hindi(text):
                    collected.append(text)

            time.sleep(DELAY)

        print(f"  Category '{cat}': total collected = {len(collected)}")

    print(f"  DONE: {len(collected)} articles from Wikipedia categories")
    return collected

# ============================================================
# SOURCE 4: Hindi News Sites
# ============================================================
def scrape_hindi_news():
    """Try to scrape Hindi news sites."""
    print(f"\n{'='*60}")
    print(f"SOURCE 4: Hindi News Sites")
    print(f"{'='*60}")

    collected = []

    # Try hindi.webdunia.com
    print("  Trying hindi.webdunia.com...")
    try:
        html = fetch_html("https://hindi.webdunia.com/")
        if html:
            soup = BeautifulSoup(html, 'lxml')
            links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if 'hindi.webdunia.com' in href and '/article/' in href:
                    links.add(href)
                elif href.startswith('/') and '/article/' in href:
                    links.add("https://hindi.webdunia.com" + href)

            # Also try news section links
            for a in soup.find_all('a', href=True):
                href = a['href']
                if 'hindi.webdunia.com' in href and ('/news/' in href or '/india-news/' in href):
                    links.add(href)
                elif href.startswith('/') and ('/news/' in href or '/india-news/' in href):
                    links.add("https://hindi.webdunia.com" + href)

            print(f"    Found {len(links)} potential article links")

            for link in list(links)[:100]:
                art_html = fetch_html(link)
                if not art_html:
                    continue
                art_soup = BeautifulSoup(art_html, 'lxml')
                # Try to find article content
                content_div = art_soup.find('div', class_='article-content') or \
                             art_soup.find('div', class_='content_area') or \
                             art_soup.find('article') or \
                             art_soup.find('div', id='article_content')
                if content_div:
                    text = clean_text(content_div.get_text())
                    if is_valid_hindi(text):
                        collected.append(text)
                time.sleep(DELAY)

            print(f"    Got {len(collected)} articles from webdunia")
    except Exception as e:
        print(f"    webdunia failed: {e}")

    # Try amarujala.com
    print("  Trying amarujala.com...")
    try:
        html = fetch_html("https://www.amarujala.com/")
        if html:
            soup = BeautifulSoup(html, 'lxml')
            links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if 'amarujala.com' in href and any(x in href for x in ['/india-news/', '/photo-gallery/', '/story/', '/crime/']):
                    links.add(href)
                elif href.startswith('/') and any(x in href for x in ['/india-news/', '/story/', '/crime/']):
                    links.add("https://www.amarujala.com" + href)

            print(f"    Found {len(links)} potential article links")

            for link in list(links)[:100]:
                art_html = fetch_html(link)
                if not art_html:
                    continue
                art_soup = BeautifulSoup(art_html, 'lxml')
                content_div = art_soup.find('div', class_='story-content') or \
                             art_soup.find('div', class_='article-desc') or \
                             art_soup.find('article')
                if content_div:
                    text = clean_text(content_div.get_text())
                    if is_valid_hindi(text):
                        collected.append(text)
                time.sleep(DELAY)

            print(f"    Got {len(collected)} total articles from news sites")
    except Exception as e:
        print(f"    amarujala failed: {e}")

    # Try navbharattimes
    print("  Trying navbharattimes.indiatimes.com...")
    try:
        html = fetch_html("https://navbharattimes.indiatimes.com/")
        if html:
            soup = BeautifulSoup(html, 'lxml')
            links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if 'navbharattimes' in href and '/articleshow/' in href:
                    links.add(href)
                elif href.startswith('/') and '/articleshow/' in href:
                    links.add("https://navbharattimes.indiatimes.com" + href)

            print(f"    Found {len(links)} potential article links")

            for link in list(links)[:80]:
                art_html = fetch_html(link)
                if not art_html:
                    continue
                art_soup = BeautifulSoup(art_html, 'lxml')
                content_div = art_soup.find('div', class_='_3WlLe') or \
                             art_soup.find('div', attrs={'data-articlebody': True}) or \
                             art_soup.find('article')
                if content_div:
                    text = clean_text(content_div.get_text())
                    if is_valid_hindi(text):
                        collected.append(text)
                time.sleep(DELAY)
    except Exception as e:
        print(f"    navbharattimes failed: {e}")

    print(f"  DONE: {len(collected)} articles from news sites")
    return collected

# ============================================================
# SOURCE 5: Hindi Wiktionary
# ============================================================
def scrape_hindi_wiktionary(target_pages=300):
    """Scrape pages from Hindi Wiktionary for word definitions."""
    print(f"\n{'='*60}")
    print(f"SOURCE 5: Hindi Wiktionary (target: {target_pages} pages)")
    print(f"{'='*60}")

    api_url = "https://hi.wiktionary.org/w/api.php"
    collected = []
    seen_titles = set()
    attempts = 0
    max_attempts = 15

    while len(collected) < target_pages and attempts < max_attempts:
        attempts += 1

        params = {
            "action": "query",
            "list": "random",
            "rnlimit": 50,
            "rnnamespace": 0,
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            time.sleep(1)
            continue

        titles = [item["title"] for item in data["query"]["random"] if item["title"] not in seen_titles]
        seen_titles.update(titles)

        for i in range(0, len(titles), 20):
            batch_titles = titles[i:i+20]
            params = {
                "action": "query",
                "titles": "|".join(batch_titles),
                "prop": "extracts",
                "explaintext": "true",
                "format": "json"
            }
            data = fetch_json(api_url, params)
            if not data or "query" not in data:
                time.sleep(DELAY)
                continue

            pages = data["query"].get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":
                    continue
                text = page.get("extract", "")
                text = clean_text(text)
                if is_valid_hindi(text):
                    collected.append(text)

            time.sleep(DELAY)

        if attempts % 5 == 0:
            print(f"  [Batch {attempts}] Collected {len(collected)} pages so far...")

    print(f"  DONE: {len(collected)} pages from Hindi Wiktionary")
    return collected

# ============================================================
# MAIN
# ============================================================
def main():
    print(f"Hindi Text Scraper - Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Stats:  {STATS_FILE}")

    all_texts = []
    source_stats = {}

    # Source 1: Hindi Wikipedia random
    wp_texts = scrape_hindi_wikipedia(target_articles=1000)
    all_texts.extend(wp_texts)
    source_stats["hindi_wikipedia_random"] = {
        "documents": len(wp_texts),
        "chars": sum(len(t) for t in wp_texts)
    }

    # Source 2: Hindi Wikisource
    ws_texts = scrape_hindi_wikisource(target_pages=500)
    all_texts.extend(ws_texts)
    source_stats["hindi_wikisource"] = {
        "documents": len(ws_texts),
        "chars": sum(len(t) for t in ws_texts)
    }

    # Source 3: Wikipedia categories
    cat_texts = scrape_wikipedia_categories()
    all_texts.extend(cat_texts)
    source_stats["hindi_wikipedia_categories"] = {
        "documents": len(cat_texts),
        "chars": sum(len(t) for t in cat_texts)
    }

    # Source 4: News sites
    news_texts = scrape_hindi_news()
    all_texts.extend(news_texts)
    source_stats["hindi_news_sites"] = {
        "documents": len(news_texts),
        "chars": sum(len(t) for t in news_texts)
    }

    # Source 5: Hindi Wiktionary
    wikt_texts = scrape_hindi_wiktionary(target_pages=300)
    all_texts.extend(wikt_texts)
    source_stats["hindi_wiktionary"] = {
        "documents": len(wikt_texts),
        "chars": sum(len(t) for t in wikt_texts)
    }

    # Write output
    print(f"\n{'='*60}")
    print(f"WRITING OUTPUT")
    print(f"{'='*60}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for text in all_texts:
            f.write(text + "\n\n")

    total_chars = sum(len(t) for t in all_texts)
    total_docs = len(all_texts)

    # Write stats
    stats = {
        "timestamp": datetime.now().isoformat(),
        "total_documents": total_docs,
        "total_characters": total_chars,
        "output_file": OUTPUT_FILE,
        "sources": source_stats
    }

    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nFINAL RESULTS:")
    print(f"  Total documents: {total_docs}")
    print(f"  Total characters: {total_chars:,}")
    print(f"  Output file: {OUTPUT_FILE}")
    print(f"  File size: {os.path.getsize(OUTPUT_FILE):,} bytes")
    print(f"\nPer-source breakdown:")
    for src, info in source_stats.items():
        print(f"  {src}: {info['documents']} docs, {info['chars']:,} chars")

    print(f"\nCompleted at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
