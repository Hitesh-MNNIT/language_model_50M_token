#!/usr/bin/env python3
"""
Bhojpuri text scraper for LMA Project Phase 1.
Scrapes Bhojpuri Devanagari text from multiple sources:
1. Bhojpuri Wikipedia (bh.wikipedia.org) - all articles via MediaWiki API
2. YouTube Bhojpuri transcripts
3. Bhojpuri literary/cultural sites

Output: Plain text files in bhojpuri/data/manual/
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import json
import time
import hashlib
import unicodedata
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = Path(__file__).resolve().parents[2] / 'bhojpuri' / 'data' / 'manual'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "BhojpuriLMProject/1.0 (Academic NLP research; language model training data; khitesh@iitd.ac.in)"

# Rate limiting
BASE_DELAY = 1.5  # seconds between requests

# Deduplication
seen_hashes = set()

# ============================================================
# Utility Functions
# ============================================================

def make_request(url, params=None, max_retries=5, delay=BASE_DELAY):
    """Make HTTP request with retry logic and rate limit handling."""
    headers = {'User-Agent': USER_AGENT}
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=60)
            if resp.status_code == 200:
                return resp
            elif resp.status_code == 429:
                wait_time = min(60, (attempt + 1) * 15)
                print(f"    Rate limited (429). Waiting {wait_time}s... (attempt {attempt+1})")
                time.sleep(wait_time)
                continue
            elif resp.status_code == 403:
                print(f"    Forbidden (403) for {url}")
                return None
            else:
                time.sleep(delay * 2)
                continue
        except requests.exceptions.Timeout:
            print(f"    Timeout for {url} (attempt {attempt+1})")
            time.sleep(delay * 2)
        except requests.exceptions.ConnectionError as e:
            print(f"    Connection error (attempt {attempt+1}): {e}")
            time.sleep(delay * 3)
        except Exception as e:
            print(f"    Request error: {e}")
            time.sleep(delay)
    return None


def parse_json(resp):
    """Parse JSON from response, handling encoding issues."""
    if resp is None:
        return None
    try:
        return json.loads(resp.text)
    except (json.JSONDecodeError, ValueError):
        return None


def is_devanagari_dominant(text, threshold=0.40):
    """Check if text has >threshold fraction of Devanagari characters."""
    if not text:
        return False
    devanagari_count = 0
    total_alpha = 0
    for ch in text:
        if unicodedata.category(ch).startswith('L'):
            total_alpha += 1
            if 'ऀ' <= ch <= 'ॿ':
                devanagari_count += 1
    if total_alpha == 0:
        return False
    return (devanagari_count / total_alpha) >= threshold


def clean_text(text):
    """Clean and normalize text."""
    if not text:
        return ""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove [edit] [संपादन] etc.
    text = re.sub(r'\[(?:edit|संपादन|सम्पादन)\]', '', text)
    # Remove reference markers like [1] [2]
    text = re.sub(r'\[\d+\]', '', text)
    return text.strip()


def dedup_text(text):
    """Check if text is duplicate. Returns True if duplicate."""
    normalized = re.sub(r'\s+', ' ', text).strip()
    h = hashlib.md5(normalized.encode('utf-8')).hexdigest()
    if h in seen_hashes:
        return True
    seen_hashes.add(h)
    return False


def save_documents(docs, filepath):
    """Save list of document strings to file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for doc in docs:
            f.write(doc.strip() + '\n\n')
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  Saved {len(docs)} documents to {filepath.name} ({size_mb:.2f} MB)")
    return size_mb


# ============================================================
# Source 1: Bhojpuri Wikipedia - Bulk Extracts API (fast)
# ============================================================

def scrape_bhojpuri_wikipedia():
    """Scrape all articles from Bhojpuri Wikipedia using extracts API."""
    print("\n" + "="*60)
    print("SOURCE 1: Bhojpuri Wikipedia (bh.wikipedia.org)")
    print("="*60)

    output_file = OUTPUT_DIR / "manual_bhojpuri_wikipedia.txt"

    # Step 1: Get all page titles
    print("\n[Wikipedia] Fetching all page titles...")
    all_titles = []
    apcontinue = None
    batch_num = 0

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

        resp = make_request('https://bh.wikipedia.org/w/api.php', params=params, delay=2)
        data = parse_json(resp)

        if data is None:
            print(f"  Failed to fetch page list at batch {batch_num}. Stopping.")
            break

        pages = data.get('query', {}).get('allpages', [])
        all_titles.extend([p['title'] for p in pages])
        batch_num += 1

        if batch_num % 5 == 0:
            print(f"  ... fetched {len(all_titles)} titles so far")

        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break

        time.sleep(1.0)

    print(f"  Total pages found: {len(all_titles)}")

    # Step 2: Fetch content in batches of 20 using extracts API
    print(f"\n[Wikipedia] Fetching extracts for {len(all_titles)} pages in batches of 20...")
    documents = []
    errors = 0
    batch_size = 20

    total_batches = (len(all_titles) + batch_size - 1) // batch_size

    for i in range(0, len(all_titles), batch_size):
        batch = all_titles[i:i+batch_size]
        titles_str = '|'.join(batch)
        batch_idx = i // batch_size

        params = {
            'action': 'query',
            'titles': titles_str,
            'prop': 'extracts',
            'explaintext': 'true',
            'exlimit': str(batch_size),
            'format': 'json'
        }

        resp = make_request('https://bh.wikipedia.org/w/api.php', params=params, delay=2)
        data = parse_json(resp)

        if data is None:
            errors += 1
            continue

        pages = data.get('query', {}).get('pages', {})
        for pid, page_data in pages.items():
            if pid == '-1' or 'missing' in page_data:
                continue
            extract = page_data.get('extract', '')
            if extract and len(extract) >= 100:
                extract = clean_text(extract)
                if is_devanagari_dominant(extract, 0.30):
                    if not dedup_text(extract):
                        documents.append(extract)

        # Progress
        if (batch_idx + 1) % 50 == 0:
            print(f"  Progress: {batch_idx+1}/{total_batches} batches, {len(documents)} docs, {errors} errors")

        time.sleep(BASE_DELAY)

    print(f"\n[Wikipedia] Results: {len(documents)} documents, {errors} batch errors")
    size = save_documents(documents, output_file)
    return documents, size


# ============================================================
# Source 2: Bhojpuri Wikipedia - Full HTML Parse (more text)
# ============================================================

def fetch_page_html_text(pageid):
    """Fetch full parsed HTML and extract text from a Wikipedia page."""
    params = {
        'action': 'parse',
        'pageid': pageid,
        'prop': 'text',
        'format': 'json',
        'disableeditsection': 'true',
        'disabletoc': 'true'
    }

    resp = make_request('https://bh.wikipedia.org/w/api.php', params=params, delay=2)
    data = parse_json(resp)
    if data is None:
        return ""

    html = data.get('parse', {}).get('text', {}).get('*', '')
    if not html:
        return ""

    soup = BeautifulSoup(html, 'lxml')

    # Remove unwanted elements
    for tag in soup.find_all(['table', 'style', 'script', 'sup', 'sub', 'img']):
        tag.decompose()
    for tag in soup.find_all(class_=re.compile(
        r'(navbox|infobox|sidebar|mw-editsection|reference|reflist|metadata|catlinks|hatnote|thumb|gallery)'
    )):
        tag.decompose()

    # Extract text
    paragraphs = []
    for elem in soup.find_all(['p', 'li', 'dd', 'h2', 'h3', 'h4']):
        text = elem.get_text(separator=' ', strip=True)
        text = clean_text(text)
        if len(text) >= 30:
            paragraphs.append(text)

    return '\n'.join(paragraphs)


def scrape_wikipedia_html():
    """Scrape Wikipedia using full HTML parse for more complete text."""
    print("\n" + "="*60)
    print("SOURCE 2: Bhojpuri Wikipedia (HTML parse for extra text)")
    print("="*60)

    output_file = OUTPUT_DIR / "manual_bhojpuri_wiki_html.txt"

    # Get all page IDs
    print("\n[Wiki HTML] Fetching all page IDs...")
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

        resp = make_request('https://bh.wikipedia.org/w/api.php', params=params, delay=2)
        data = parse_json(resp)
        if data is None:
            break

        pages = data.get('query', {}).get('allpages', [])
        all_pages.extend([(p['pageid'], p['title']) for p in pages])

        if 'continue' in data:
            apcontinue = data['continue'].get('apcontinue')
        else:
            break
        time.sleep(1.0)

    print(f"  Found {len(all_pages)} pages")

    # Fetch HTML text for each page
    documents = []
    errors = 0
    skipped = 0

    print(f"\n[Wiki HTML] Fetching full text for {len(all_pages)} pages...")

    for i, (pageid, title) in enumerate(all_pages):
        text = fetch_page_html_text(pageid)

        if not text or len(text) < 100:
            skipped += 1
            continue

        if not is_devanagari_dominant(text, 0.30):
            skipped += 1
            continue

        if dedup_text(text):
            skipped += 1
            continue

        documents.append(text)

        # Progress
        if (i + 1) % 200 == 0:
            print(f"  Progress: {i+1}/{len(all_pages)} pages, {len(documents)} docs, {skipped} skipped")

        time.sleep(BASE_DELAY)

    print(f"\n[Wiki HTML] Results: {len(documents)} documents, {skipped} skipped, {errors} errors")
    if documents:
        size = save_documents(documents, output_file)
    else:
        size = 0
    return documents, size


# ============================================================
# Source 3: YouTube Bhojpuri Transcripts
# ============================================================

def search_youtube_videos(query, max_results=50):
    """Search YouTube for video IDs."""
    video_ids = []
    try:
        url = f"https://www.youtube.com/results?search_query={requests.utils.quote(query)}"
        resp = make_request(url, delay=2)
        if resp:
            ids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', resp.text)
            video_ids = list(dict.fromkeys(ids))[:max_results]
    except Exception as e:
        pass
    return video_ids


def scrape_youtube_transcripts():
    """Scrape Bhojpuri transcripts from YouTube videos."""
    print("\n" + "="*60)
    print("SOURCE 3: YouTube Bhojpuri Transcripts")
    print("="*60)

    output_file = OUTPUT_DIR / "manual_bhojpuri_youtube.txt"

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        print("  youtube_transcript_api not available, skipping YouTube source")
        return [], 0

    search_queries = [
        "भोजपुरी समाचार", "भोजपुरी न्यूज", "bhojpuri news today",
        "भोजपुरी कथा कहानी", "भोजपुरी कविता", "भोजपुरी व्याख्यान",
        "bhojpuri lecture", "भोजपुरी लोककथा", "bhojpuri folk story",
        "भोजपुरी संस्कृति", "bhojpuri culture documentary",
        "भोजपुरी इतिहास", "bhojpuri history documentary",
        "छठ पूजा भोजपुरी", "भोजपुरी धार्मिक प्रवचन",
        "भोजपुरी साहित्य", "bhojpuri sahitya",
        "भोजपुरी बिहार समाचार", "bhojpuri bihar news",
        "भोजपुरी पूर्वांचल", "भोजपुरी चुनाव",
        "भोजपुरी किसान", "भोजपुरी शिक्षा",
        "भोजपुरी राजनीति", "भिखारी ठाकुर नाटक",
        "बिदेसिया भोजपुरी", "भोजपुरी बिरहा",
        "भोजपुरी चइता", "भोजपुरी सोहर",
        "भोजपुरी विवाह गीत", "भोजपुरी होली",
    ]

    # Collect video IDs
    all_video_ids = set()
    print(f"\n[YouTube] Searching with {len(search_queries)} queries...")

    for query in search_queries:
        ids = search_youtube_videos(query)
        all_video_ids.update(ids)
        print(f"  '{query}': found {len(ids)} videos (total unique: {len(all_video_ids)})")
        time.sleep(2)

    print(f"  Total unique video IDs: {len(all_video_ids)}")

    # Fetch transcripts
    documents = []
    errors = 0
    no_transcript = 0

    for idx, video_id in enumerate(list(all_video_ids)):
        try:
            transcript = None
            for lang in [['bho'], ['hi'], ['bho', 'hi']]:
                try:
                    transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=lang)
                    break
                except:
                    continue

            if not transcript:
                no_transcript += 1
                continue

            full_text = ' '.join([entry['text'] for entry in transcript])
            full_text = clean_text(full_text)

            if len(full_text) < 200:
                continue

            if not is_devanagari_dominant(full_text, threshold=0.40):
                continue

            if dedup_text(full_text):
                continue

            documents.append(full_text)

        except Exception as e:
            errors += 1

        if (idx + 1) % 50 == 0:
            print(f"  Progress: {idx+1}/{len(all_video_ids)}, collected {len(documents)} transcripts")

        time.sleep(0.5)

    print(f"\n[YouTube] Results: {len(documents)} documents, {no_transcript} no transcript, {errors} errors")
    if documents:
        size = save_documents(documents, output_file)
    else:
        size = 0
        print("  No YouTube documents collected")
    return documents, size


# ============================================================
# Source 4: Bhojpuri Literary/Cultural Sites
# ============================================================

def scrape_kavitakosh():
    """Scrape Bhojpuri poetry from kavitakosh.org."""
    documents = []
    print("\n  [Kavitakosh] Scraping Bhojpuri poetry...")

    # List of known Bhojpuri poet pages on Kavitakosh
    poet_urls = [
        '/kk/%E0%A4%AD%E0%A5%8B%E0%A4%9C%E0%A4%AA%E0%A5%81%E0%A4%B0%E0%A5%80_%E0%A4%95%E0%A4%B5%E0%A4%BF%E0%A4%A4%E0%A4%BE%E0%A4%8F%E0%A4%81',
        '/kk/%E0%A4%AD%E0%A4%BF%E0%A4%96%E0%A4%BE%E0%A4%B0%E0%A5%80_%E0%A4%A0%E0%A4%BE%E0%A4%95%E0%A5%81%E0%A4%B0',
    ]

    base_url = 'https://www.kavitakosh.org'

    # First get list pages
    all_poem_links = set()
    for path in poet_urls:
        url = base_url + path
        resp = make_request(url)
        if resp is None:
            continue

        soup = BeautifulSoup(resp.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a['href']
            if '/kk/' in href and href not in poet_urls:
                full_url = base_url + href if href.startswith('/') else href
                if 'kavitakosh.org' in full_url:
                    all_poem_links.add(full_url)
        time.sleep(BASE_DELAY)

    print(f"    Found {len(all_poem_links)} poem/page links")

    for link in list(all_poem_links)[:300]:
        resp = make_request(link)
        if resp is None:
            continue

        soup = BeautifulSoup(resp.text, 'lxml')
        content = soup.find('div', class_='poem') or soup.find('div', id='mw-content-text')
        if content:
            for tag in content.find_all(['table', 'style', 'script']):
                tag.decompose()
            text = content.get_text(separator='\n', strip=True)
            text = clean_text(text)
            if len(text) >= 100 and is_devanagari_dominant(text, 0.50):
                if not dedup_text(text):
                    documents.append(text)

        time.sleep(BASE_DELAY)

    print(f"    Kavitakosh collected: {len(documents)} documents")
    return documents


def scrape_hindi_wiki_bhojpuri():
    """Scrape Bhojpuri-related articles from Hindi Wikipedia."""
    documents = []
    print("\n  [Hindi Wikipedia] Fetching Bhojpuri-related articles...")

    search_terms = [
        'भोजपुरी भाषा', 'भोजपुरी साहित्य', 'भोजपुरी लोकगीत',
        'भोजपुरी संस्कृति', 'भोजपुरी सिनेमा', 'भिखारी ठाकुर',
        'भोजपुरी कवि', 'भोजपुरी बोली', 'भोजपुरी व्याकरण',
        'छठ पूजा', 'बिदेसिया', 'भोजपुर जिला',
        'भोजपुरी नाटक', 'भोजपुरी फिल्म', 'भोजपुरी गीत',
        'भोजपुरी लोक संस्कृति', 'भोजपुरी लोकनृत्य',
        'बिहारी भाषाएँ', 'पूर्वी हिन्दी', 'अवधी भोजपुरी',
        'भोजपुरी मैथिली', 'मगही भाषा', 'अंगिका भाषा',
        'छपरा', 'बक्सर', 'आरा', 'बलिया', 'गाजीपुर',
        'देवरिया', 'गोरखपुर', 'वाराणसी भाषा',
    ]

    for term in search_terms:
        params = {
            'action': 'query',
            'list': 'search',
            'srsearch': term,
            'srlimit': '20',
            'format': 'json'
        }
        resp = make_request('https://hi.wikipedia.org/w/api.php', params=params)
        data = parse_json(resp)
        if data is None:
            continue

        results = data.get('query', {}).get('search', [])

        for result in results[:10]:
            pageid = result['pageid']
            params2 = {
                'action': 'query',
                'pageids': str(pageid),
                'prop': 'extracts',
                'explaintext': 'true',
                'format': 'json'
            }
            resp2 = make_request('https://hi.wikipedia.org/w/api.php', params=params2)
            data2 = parse_json(resp2)
            if data2 is None:
                continue

            pages = data2.get('query', {}).get('pages', {})
            for pid, pdata in pages.items():
                extract = pdata.get('extract', '')
                if extract and len(extract) >= 200:
                    extract = clean_text(extract)
                    if is_devanagari_dominant(extract):
                        if not dedup_text(extract):
                            documents.append(extract)

            time.sleep(1.0)
        time.sleep(BASE_DELAY)

    print(f"    Hindi Wiki (Bhojpuri) collected: {len(documents)} documents")
    return documents


def scrape_bharatdiscovery():
    """Scrape Bhojpuri content from bharatdiscovery.org."""
    documents = []
    print("\n  [BharatDiscovery] Scraping Bhojpuri-related pages...")

    terms = [
        'भोजपुरी', 'भोजपुरी_भाषा', 'भोजपुरी_साहित्य',
        'भोजपुरी_लोकगीत', 'भोजपुरी_संस्कृति', 'भिखारी_ठाकुर',
        'छठ_पूजा', 'बिहार', 'भोजपुर', 'छपरा', 'बक्सर', 'आरा',
        'बलिया', 'गाजीपुर', 'देवरिया', 'गोरखपुर',
        'भोजपुरी_सिनेमा', 'बिदेसिया', 'भोजपुरी_लोककथा',
    ]

    for term in terms:
        url = f'https://bharatdiscovery.org/india/{term}'
        resp = make_request(url)
        if resp is None:
            continue

        soup = BeautifulSoup(resp.text, 'lxml')
        content = soup.find('div', id='mw-content-text') or soup.find('div', class_='mw-parser-output')
        if content:
            for tag in content.find_all(['table', 'style', 'script', 'sup']):
                tag.decompose()
            for tag in content.find_all(class_=re.compile(r'(navbox|infobox|sidebar|reference|reflist|metadata)')):
                tag.decompose()
            text = content.get_text(separator='\n', strip=True)
            text = clean_text(text)
            if len(text) >= 200 and is_devanagari_dominant(text):
                if not dedup_text(text):
                    documents.append(text)

        time.sleep(BASE_DELAY)

    print(f"    BharatDiscovery collected: {len(documents)} documents")
    return documents


def scrape_bhojpuri_news_sites():
    """Try scraping various Bhojpuri news/content sites."""
    documents = []
    print("\n  [News/Blog] Scraping Bhojpuri web content...")

    # Try fetching from sites that might have Bhojpuri content
    sites_to_try = [
        ('https://www.bhojpurijagat.com', 'Bhojpuri Jagat'),
        ('https://bhojpuria.com', 'Bhojpuria'),
        ('https://www.bhojpuriplanet.com', 'Bhojpuri Planet'),
    ]

    for base_url, name in sites_to_try:
        try:
            resp = make_request(base_url)
            if resp is None:
                print(f"    {name}: unreachable")
                continue

            soup = BeautifulSoup(resp.text, 'lxml')
            # Find article/content links
            links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if href.startswith('http') and base_url.split('//')[1].split('/')[0] in href:
                    links.add(href)
                elif href.startswith('/') and len(href) > 5:
                    links.add(base_url.rstrip('/') + href)

            print(f"    {name}: found {len(links)} links")

            for link in list(links)[:80]:
                resp2 = make_request(link)
                if resp2 is None:
                    continue

                soup2 = BeautifulSoup(resp2.text, 'lxml')
                article = (soup2.find('article') or
                          soup2.find('div', class_=re.compile(r'(content|entry|post|article)')) or
                          soup2.find('main'))

                if article:
                    for tag in article.find_all(['script', 'style', 'nav', 'header', 'footer']):
                        tag.decompose()
                    text = article.get_text(separator='\n', strip=True)
                else:
                    paragraphs = soup2.find_all('p')
                    text = '\n'.join(p.get_text(strip=True) for p in paragraphs)

                text = clean_text(text)
                if len(text) >= 200 and is_devanagari_dominant(text, 0.40):
                    if not dedup_text(text):
                        documents.append(text)

                time.sleep(BASE_DELAY)
        except Exception as e:
            print(f"    {name} error: {e}")

    print(f"    News/Blog collected: {len(documents)} documents")
    return documents


def scrape_literature_sources():
    """Main function for all literary/cultural sources."""
    print("\n" + "="*60)
    print("SOURCE 4: Literary, Cultural & News Sites")
    print("="*60)

    output_file = OUTPUT_DIR / "manual_bhojpuri_literature.txt"
    all_docs = []

    # Kavitakosh
    docs = scrape_kavitakosh()
    all_docs.extend(docs)

    # Hindi Wikipedia
    docs = scrape_hindi_wiki_bhojpuri()
    all_docs.extend(docs)

    # BharatDiscovery
    docs = scrape_bharatdiscovery()
    all_docs.extend(docs)

    # News sites
    docs = scrape_bhojpuri_news_sites()
    all_docs.extend(docs)

    print(f"\n[Literature] Total collected: {len(all_docs)} documents")
    if all_docs:
        size = save_documents(all_docs, output_file)
    else:
        size = 0
    return all_docs, size


# ============================================================
# Main
# ============================================================

def main():
    print("="*60)
    print("BHOJPURI TEXT SCRAPER - LMA Project Phase 1")
    print("="*60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Target: 200+ MB of Bhojpuri Devanagari text")
    print(f"Rate limit delay: {BASE_DELAY}s between requests")

    total_size = 0
    total_docs = 0
    stats = {}

    # Source 1: Wikipedia extracts (fast bulk method)
    docs, size = scrape_bhojpuri_wikipedia()
    total_size += size
    total_docs += len(docs)
    stats['wikipedia_extracts'] = {'docs': len(docs), 'size_mb': round(size, 2)}

    # Source 2: Wikipedia HTML parse (more text, slower)
    docs, size = scrape_wikipedia_html()
    total_size += size
    total_docs += len(docs)
    stats['wikipedia_html'] = {'docs': len(docs), 'size_mb': round(size, 2)}

    # Source 3: YouTube transcripts
    docs, size = scrape_youtube_transcripts()
    total_size += size
    total_docs += len(docs)
    stats['youtube'] = {'docs': len(docs), 'size_mb': round(size, 2)}

    # Source 4: Literary/cultural sites
    docs, size = scrape_literature_sources()
    total_size += size
    total_docs += len(docs)
    stats['literature'] = {'docs': len(docs), 'size_mb': round(size, 2)}

    # Summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"Total new documents: {total_docs}")
    print(f"Total new data: {total_size:.2f} MB")
    print(f"\nBreakdown:")
    for source, info in stats.items():
        print(f"  {source}: {info['docs']} docs, {info['size_mb']} MB")

    # Check existing data
    existing_files = ['manual_bhojpuri.txt', 'manual_bhojpuri_extra.txt', 'manual_bhojpuri_social.txt']
    existing_size = sum(
        (OUTPUT_DIR / f).stat().st_size / (1024*1024)
        for f in existing_files
        if (OUTPUT_DIR / f).exists()
    )

    print(f"\nExisting data: {existing_size:.2f} MB")
    print(f"New scraped data: {total_size:.2f} MB")
    print(f"GRAND TOTAL: {existing_size + total_size:.2f} MB")

    # Save stats
    stats_file = OUTPUT_DIR / "scrape_stats.json"
    with open(stats_file, 'w') as f:
        json.dump({
            'total_new_docs': total_docs,
            'total_new_size_mb': round(total_size, 2),
            'existing_size_mb': round(existing_size, 2),
            'grand_total_mb': round(existing_size + total_size, 2),
            'sources': stats
        }, f, indent=2)
    print(f"\nStats saved to {stats_file}")


if __name__ == '__main__':
    main()
