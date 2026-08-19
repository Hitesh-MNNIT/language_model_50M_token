#!/usr/bin/env python3
"""
Scrape Hindi text from UPSC prep sites and academic sources.
Sources:
  1. Drishti IAS Hindi - current affairs and study material
  2. NCERT Hindi textbooks (ncert.nic.in)
  3. bharatdiscovery.org - Hindi encyclopedia
  4. hindisamay.com - Hindi literature/academic writing
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import time
import hashlib
import unicodedata
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from pathlib import Path

# Constants
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "hi,en;q=0.5",
}
MIN_DOC_LENGTH = 100
DEVANAGARI_THRESHOLD = 0.40
DELAY_BETWEEN_REQUESTS = 1.5  # seconds

# Track seen content to avoid duplicates
seen_hashes = set()


def is_devanagari_dominant(text):
    """Check if text has >= 40% Devanagari characters."""
    if not text:
        return False
    devanagari_count = 0
    total_alpha = 0
    for ch in text:
        if unicodedata.category(ch).startswith('L'):
            total_alpha += 1
            # Devanagari Unicode range: 0900-097F
            if 'ऀ' <= ch <= 'ॿ':
                devanagari_count += 1
    if total_alpha == 0:
        return False
    return (devanagari_count / total_alpha) >= DEVANAGARI_THRESHOLD


def normalize_text(text):
    """NFC normalize and clean text."""
    text = unicodedata.normalize('NFC', text)
    # Remove excessive whitespace but preserve paragraph breaks
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def is_duplicate(text):
    """Check if text is a duplicate using MD5 hash."""
    normalized = re.sub(r'\s+', ' ', text.strip())
    h = hashlib.md5(normalized.encode('utf-8')).hexdigest()
    if h in seen_hashes:
        return True
    seen_hashes.add(h)
    return False


def safe_request(url, timeout=30, retries=2):
    """Make a request with retries and error handling."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout, verify=False)
            if resp.status_code == 200:
                return resp
            elif resp.status_code == 429:
                print(f"  Rate limited on {url}, sleeping 10s...")
                time.sleep(10)
            else:
                if attempt == retries - 1:
                    print(f"  HTTP {resp.status_code} for {url}")
        except requests.exceptions.RequestException as e:
            if attempt == retries - 1:
                print(f"  Request failed for {url}: {type(e).__name__}")
            time.sleep(2)
    return None


def extract_text_from_soup(soup, selectors=None):
    """Extract clean text from BeautifulSoup object."""
    # Remove script, style, nav, footer, header elements
    for tag in soup.find_all(['script', 'style', 'nav', 'footer', 'header', 'aside',
                              'form', 'button', 'input', 'select', 'iframe']):
        tag.decompose()

    if selectors:
        content_parts = []
        for sel in selectors:
            elements = soup.select(sel)
            for el in elements:
                content_parts.append(el.get_text(separator='\n'))
        text = '\n\n'.join(content_parts)
    else:
        # Try common content containers
        content = (soup.find('article') or
                   soup.find('div', class_=re.compile(r'content|article|entry|post|main', re.I)) or
                   soup.find('div', id=re.compile(r'content|article|entry|post|main', re.I)) or
                   soup.find('main') or
                   soup.find('body'))
        if content:
            text = content.get_text(separator='\n')
        else:
            text = soup.get_text(separator='\n')

    return normalize_text(text)


def save_documents(documents, filename):
    """Save documents to file."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        for doc in documents:
            f.write(doc + '\n\n')
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  Saved {len(documents)} documents to {filename} ({size_mb:.2f} MB)")
    return filepath


# ============================================================
# SOURCE 1: Drishti IAS Hindi
# ============================================================

def scrape_drishti_ias():
    """Scrape Hindi articles from Drishti IAS."""
    print("\n" + "="*60)
    print("SCRAPING: Drishti IAS Hindi")
    print("="*60)

    documents = []
    scraped_urls = set()

    # Category pages to scrape
    categories = [
        # Daily current affairs
        "https://www.drishtiias.com/hindi/daily-updates/daily-news-analysis",
        "https://www.drishtiias.com/hindi/daily-updates/daily-news-editorials",
        "https://www.drishtiias.com/hindi/daily-news-analysis",
        "https://www.drishtiias.com/hindi/daily-news-editorials",
        # Study material
        "https://www.drishtiias.com/hindi/mains-practice-question/topic/general-studies-i",
        "https://www.drishtiias.com/hindi/mains-practice-question/topic/general-studies-ii",
        "https://www.drishtiias.com/hindi/mains-practice-question/topic/general-studies-iii",
        "https://www.drishtiias.com/hindi/mains-practice-question/topic/general-studies-iv",
        # Important topics
        "https://www.drishtiias.com/hindi/important-institution",
        "https://www.drishtiias.com/hindi/loksabha-rajyasabha-discussions",
        "https://www.drishtiias.com/hindi/summary-of-important-reports",
        "https://www.drishtiias.com/hindi/to-the-points",
        "https://www.drishtiias.com/hindi/paper1",
        "https://www.drishtiias.com/hindi/paper2",
        "https://www.drishtiias.com/hindi/paper3",
        # Prelims specific
        "https://www.drishtiias.com/hindi/prelims-facts",
        "https://www.drishtiias.com/hindi/state-pcs",
        # More content
        "https://www.drishtiias.com/hindi/international-relations",
        "https://www.drishtiias.com/hindi/indian-economy",
        "https://www.drishtiias.com/hindi/science-technology",
        "https://www.drishtiias.com/hindi/environment-and-ecology",
        "https://www.drishtiias.com/hindi/governance",
        "https://www.drishtiias.com/hindi/social-justice",
        "https://www.drishtiias.com/hindi/indian-history",
        "https://www.drishtiias.com/hindi/indian-geography",
        "https://www.drishtiias.com/hindi/ethics",
    ]

    # First, collect article URLs from listing pages
    article_urls = []

    for cat_url in categories:
        print(f"\n  Scanning category: {cat_url.split('/')[-1]}")

        # Try multiple pages for each category
        for page_num in range(1, 20):
            if page_num == 1:
                page_url = cat_url
            else:
                page_url = f"{cat_url}/page/{page_num}"

            resp = safe_request(page_url)
            if not resp:
                break

            soup = BeautifulSoup(resp.content, 'lxml')

            # Find article links
            links_found = 0
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if not href.startswith('http'):
                    href = urljoin(page_url, href)

                # Filter for article links
                if ('drishtiias.com/hindi' in href and
                    href not in scraped_urls and
                    href not in article_urls and
                    '/page/' not in href and
                    len(href) > 50 and
                    not href.endswith('.pdf') and
                    not href.endswith('.jpg') and
                    not href.endswith('.png')):
                    # Looks like an article URL (has date or topic slug)
                    if re.search(r'/\d{4}/', href) or re.search(r'/hindi/[a-z-]+/[a-z-]+', href):
                        article_urls.append(href)
                        links_found += 1

            if links_found == 0:
                break

            print(f"    Page {page_num}: found {links_found} article links")
            time.sleep(DELAY_BETWEEN_REQUESTS)

            if len(article_urls) >= 3000:
                break

        if len(article_urls) >= 3000:
            break

    # Deduplicate
    article_urls = list(dict.fromkeys(article_urls))
    print(f"\n  Total unique article URLs found: {len(article_urls)}")

    # Now scrape each article
    for i, url in enumerate(article_urls):
        if url in scraped_urls:
            continue

        if i > 0 and i % 50 == 0:
            print(f"  Progress: {i}/{len(article_urls)} articles, {len(documents)} docs collected")

        resp = safe_request(url)
        if not resp:
            continue

        scraped_urls.add(url)
        soup = BeautifulSoup(resp.content, 'lxml')

        # Extract article text
        text = extract_text_from_soup(soup, [
            '.article-content', '.entry-content', '.post-content',
            '#content-area', '.content-area', 'article'
        ])

        if not text:
            text = extract_text_from_soup(soup)

        if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
            documents.append(text)

        time.sleep(DELAY_BETWEEN_REQUESTS)

        # Save periodically
        if len(documents) > 0 and len(documents) % 200 == 0:
            save_documents(documents, "manual_hindi_upsc.txt")

    if documents:
        save_documents(documents, "manual_hindi_upsc.txt")
    print(f"  Drishti IAS: collected {len(documents)} documents")
    return documents


# ============================================================
# SOURCE 2: NCERT Hindi Textbooks
# ============================================================

def scrape_ncert():
    """Scrape Hindi textbook content from NCERT."""
    print("\n" + "="*60)
    print("SCRAPING: NCERT Hindi Textbooks")
    print("="*60)

    documents = []

    # NCERT textbook listing pages for Hindi medium
    # Format: https://ncert.nic.in/textbook.php?iemh1=0-14 (class + subject code)
    # Hindi medium subject codes for various classes

    # Known NCERT Hindi medium book codes
    book_codes = {
        # Class 6
        'ihss1': ('Class 6 Social Science', 30),
        'fhss1': ('Class 6 Hindi Vasant', 18),
        'fhss2': ('Class 6 Hindi Durva', 28),
        # Class 7
        'ghss1': ('Class 7 Social Science', 28),
        'ghss2': ('Class 7 Hindi Vasant', 20),
        # Class 8
        'hhss1': ('Class 8 Social Science', 28),
        'hhss2': ('Class 8 Hindi Vasant', 18),
        # Class 9
        'ihss1': ('Class 9 Social Science', 30),
        'ihss2': ('Class 9 Hindi Kshitij', 17),
        'ihss3': ('Class 9 Hindi Kritika', 5),
        'ihss4': ('Class 9 Hindi Sparsh', 15),
        # Class 10
        'jhss1': ('Class 10 Social Science', 24),
        'jhss2': ('Class 10 Hindi Kshitij', 17),
        'jhss3': ('Class 10 Hindi Kritika', 5),
        # Class 11
        'khss1': ('Class 11 Hindi Antra', 20),
        'khss2': ('Class 11 Hindi Aroh', 20),
        'khss3': ('Class 11 Hindi Vitan', 4),
        'khss4': ('Class 11 Hindi Antral', 4),
        'khec1': ('Class 11 Economics Hindi', 10),
        'khps1': ('Class 11 Political Science Hindi', 10),
        'khge1': ('Class 11 Geography Hindi', 12),
        'khhe1': ('Class 11 History Hindi', 11),
        # Class 12
        'lhss1': ('Class 12 Hindi Antra', 20),
        'lhss2': ('Class 12 Hindi Aroh', 18),
        'lhss3': ('Class 12 Hindi Vitan', 4),
        'lhss4': ('Class 12 Hindi Antral', 4),
        'lhec1': ('Class 12 Economics Hindi', 10),
        'lhps1': ('Class 12 Political Science Hindi', 10),
        'lhge1': ('Class 12 Geography Hindi', 12),
        'lhhe1': ('Class 12 History Hindi', 15),
    }

    # Alternative: Try the textbook PHP interface
    base_url = "https://ncert.nic.in/textbook.php"

    for code, (name, num_chapters) in book_codes.items():
        print(f"\n  Book: {name} ({code})")
        book_docs = 0

        for ch in range(1, num_chapters + 1):
            # NCERT textbook page format
            ch_str = str(ch).zfill(2) if ch < 10 else str(ch)
            url = f"{base_url}?{code}={ch_str}"

            resp = safe_request(url)
            if not resp:
                continue

            soup = BeautifulSoup(resp.content, 'lxml')
            text = extract_text_from_soup(soup)

            if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
                documents.append(text)
                book_docs += 1

            time.sleep(DELAY_BETWEEN_REQUESTS)

        print(f"    Collected {book_docs} chapters")

    # Also try NCERT's Hindi textbook PDFs page listing
    # and the ebook/flipbook pages
    ncert_hindi_pages = [
        "https://ncert.nic.in/textbook.php?fhlm1=0-16",  # Hindi class 6
        "https://ncert.nic.in/textbook.php?ghlm1=0-18",  # Hindi class 7
        "https://ncert.nic.in/textbook.php?hhlm1=0-18",  # Hindi class 8
        "https://ncert.nic.in/textbook.php?ihlm1=0-17",  # Hindi class 9
        "https://ncert.nic.in/textbook.php?jhlm1=0-17",  # Hindi class 10
    ]

    for page_url in ncert_hindi_pages:
        resp = safe_request(page_url)
        if not resp:
            continue
        soup = BeautifulSoup(resp.content, 'lxml')
        text = extract_text_from_soup(soup)
        if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
            documents.append(text)
        time.sleep(DELAY_BETWEEN_REQUESTS)

    if documents:
        save_documents(documents, "manual_hindi_ncert.txt")
    print(f"  NCERT: collected {len(documents)} documents")
    return documents


# ============================================================
# SOURCE 3: Bharat Discovery (Hindi Encyclopedia)
# ============================================================

def scrape_bharatdiscovery():
    """Scrape Hindi encyclopedia articles from bharatdiscovery.org."""
    print("\n" + "="*60)
    print("SCRAPING: Bharat Discovery (Hindi Encyclopedia)")
    print("="*60)

    documents = []
    scraped_urls = set()

    # Start from category pages and special pages
    seed_urls = [
        "https://bharatdiscovery.org/india/%E0%A4%AE%E0%A5%81%E0%A4%96%E0%A4%AA%E0%A5%83%E0%A4%B7%E0%A5%8D%E0%A4%A0",  # Main page
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%87%E0%A4%A4%E0%A4%BF%E0%A4%B9%E0%A4%BE%E0%A4%B8",  # History
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%AD%E0%A5%82%E0%A4%97%E0%A5%8B%E0%A4%B2",  # Geography
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%B5%E0%A4%BF%E0%A4%9C%E0%A5%8D%E0%A4%9E%E0%A4%BE%E0%A4%A8",  # Science
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%B8%E0%A4%BE%E0%A4%B9%E0%A4%BF%E0%A4%A4%E0%A5%8D%E0%A4%AF",  # Literature
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%B0%E0%A4%BE%E0%A4%9C%E0%A4%A8%E0%A5%80%E0%A4%A4%E0%A4%BF",  # Politics
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%A7%E0%A4%B0%E0%A5%8D%E0%A4%AE",  # Religion
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%95%E0%A4%B2%E0%A4%BE",  # Art
        "https://bharatdiscovery.org/india/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%B8%E0%A4%82%E0%A4%B8%E0%A5%8D%E0%A4%95%E0%A5%83%E0%A4%A4%E0%A4%BF",  # Culture
    ]

    # Also try the alphabetical index
    # Devanagari consonants for alphabetical browsing
    devanagari_letters = [chr(i) for i in range(0x0905, 0x0940)]  # अ to ि
    for letter in devanagari_letters[:20]:
        encoded = requests.utils.quote(letter)
        seed_urls.append(f"https://bharatdiscovery.org/india/{encoded}")

    article_urls = []

    # Collect article URLs from seed pages
    for seed_url in seed_urls:
        print(f"  Scanning: {seed_url[:80]}...")
        resp = safe_request(seed_url)
        if not resp:
            continue

        soup = BeautifulSoup(resp.content, 'lxml')

        # Find internal article links
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            if not href.startswith('http'):
                href = urljoin(seed_url, href)

            if ('bharatdiscovery.org/india/' in href and
                href not in scraped_urls and
                href not in article_urls and
                ':' not in href.split('/india/')[-1] if '/india/' in href else True and
                not href.endswith('.jpg') and
                not href.endswith('.png') and
                not href.endswith('.pdf') and
                '?' not in href and
                '#' not in href):
                article_urls.append(href)

        time.sleep(DELAY_BETWEEN_REQUESTS)

    # Deduplicate
    article_urls = list(dict.fromkeys(article_urls))
    print(f"\n  Total article URLs found: {len(article_urls)}")

    # Scrape articles
    for i, url in enumerate(article_urls[:2000]):
        if url in scraped_urls:
            continue

        if i > 0 and i % 100 == 0:
            print(f"  Progress: {i}/{min(len(article_urls), 2000)}, {len(documents)} docs")
            # Save periodically
            if documents:
                save_documents(documents, "manual_hindi_bharatdiscovery.txt")

        resp = safe_request(url)
        if not resp:
            continue

        scraped_urls.add(url)
        soup = BeautifulSoup(resp.content, 'lxml')

        # bharatdiscovery uses MediaWiki-style content
        content_div = (soup.find('div', id='mw-content-text') or
                       soup.find('div', class_='mw-parser-output') or
                       soup.find('div', id='bodyContent'))

        if content_div:
            # Remove navigation, edit links, references section
            for tag in content_div.find_all(['table', 'div'], class_=re.compile(r'nav|toc|ref|edit|sidebar')):
                tag.decompose()
            text = content_div.get_text(separator='\n')
        else:
            text = extract_text_from_soup(soup)

        text = normalize_text(text)

        if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
            documents.append(text)

        time.sleep(DELAY_BETWEEN_REQUESTS)

    if documents:
        save_documents(documents, "manual_hindi_bharatdiscovery.txt")
    print(f"  Bharat Discovery: collected {len(documents)} documents")
    return documents


# ============================================================
# SOURCE 4: Hindi Samay (Hindi Literature)
# ============================================================

def scrape_hindisamay():
    """Scrape Hindi literature and academic writing from hindisamay.com."""
    print("\n" + "="*60)
    print("SCRAPING: Hindi Samay (Literature & Academic)")
    print("="*60)

    documents = []
    scraped_urls = set()

    # hindisamay.com has sections for different genres
    base_url = "https://www.hindisamay.com"

    # Main sections
    sections = [
        "/content/category/gadya",          # Prose
        "/content/category/kavita",         # Poetry
        "/content/category/kahani",         # Stories
        "/content/category/upanyas",        # Novels
        "/content/category/nibandh",        # Essays
        "/content/category/natak",          # Drama
        "/content/category/vyang",          # Satire
        "/content/category/jivani",         # Biography
        "/content/category/aalochna",       # Criticism
        "/content/category/sansmaran",      # Memoirs
        "/content/category/yatra",          # Travel writing
        "/content/category/patra",          # Letters
        "/content/category/diary",          # Diary
        "/content/category/interview",      # Interviews
        "/content/category/rekhachitra",    # Sketches
        "/content/category/reportage",      # Reportage
    ]

    article_urls = []

    # Collect article URLs
    for section in sections:
        section_url = base_url + section
        print(f"  Scanning section: {section.split('/')[-1]}")

        # Try multiple pages
        for page in range(1, 30):
            if page == 1:
                url = section_url
            else:
                url = f"{section_url}/page/{page}"

            resp = safe_request(url)
            if not resp:
                break

            soup = BeautifulSoup(resp.content, 'lxml')

            links_found = 0
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if not href.startswith('http'):
                    href = urljoin(url, href)

                if ('hindisamay.com' in href and
                    '/content/' in href and
                    href not in article_urls and
                    href not in scraped_urls and
                    '/category/' not in href and
                    '/page/' not in href and
                    not href.endswith('.pdf')):
                    article_urls.append(href)
                    links_found += 1

            if links_found == 0:
                break
            time.sleep(DELAY_BETWEEN_REQUESTS)

        if len(article_urls) >= 2000:
            break

    # Also try direct content pages
    # hindisamay.com has author pages
    author_list_url = f"{base_url}/content/lekhakji"
    resp = safe_request(author_list_url)
    if resp:
        soup = BeautifulSoup(resp.content, 'lxml')
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            if not href.startswith('http'):
                href = urljoin(author_list_url, href)
            if 'hindisamay.com' in href and href not in article_urls:
                article_urls.append(href)

    article_urls = list(dict.fromkeys(article_urls))
    print(f"\n  Total article URLs: {len(article_urls)}")

    # Scrape articles
    for i, url in enumerate(article_urls[:2000]):
        if url in scraped_urls:
            continue

        if i > 0 and i % 100 == 0:
            print(f"  Progress: {i}/{min(len(article_urls), 2000)}, {len(documents)} docs")
            if documents:
                save_documents(documents, "manual_hindi_academic.txt")

        resp = safe_request(url)
        if not resp:
            continue

        scraped_urls.add(url)
        soup = BeautifulSoup(resp.content, 'lxml')

        # Extract content
        text = extract_text_from_soup(soup, [
            '.entry-content', '.post-content', '.content-area',
            'article', '.text-content'
        ])

        if not text or len(text) < MIN_DOC_LENGTH:
            text = extract_text_from_soup(soup)

        if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
            documents.append(text)

        time.sleep(DELAY_BETWEEN_REQUESTS)

    if documents:
        save_documents(documents, "manual_hindi_academic.txt")
    print(f"  Hindi Samay: collected {len(documents)} documents")
    return documents


# ============================================================
# SOURCE 5: Additional UPSC/GK sites
# ============================================================

def scrape_additional_sources():
    """Scrape from additional Hindi content sites for volume."""
    print("\n" + "="*60)
    print("SCRAPING: Additional Hindi Academic/GK Sources")
    print("="*60)

    documents = []
    scraped_urls = set()

    # Sources with substantial Hindi content
    sources = {
        "jagranjosh_gk": {
            "base": "https://www.jagranjosh.com/general-knowledge-hindi",
            "listing_pages": [
                "https://www.jagranjosh.com/general-knowledge-hindi/india-history",
                "https://www.jagranjosh.com/general-knowledge-hindi/geography-hindi",
                "https://www.jagranjosh.com/general-knowledge-hindi/indian-polity-hindi",
                "https://www.jagranjosh.com/general-knowledge-hindi/economy-hindi",
                "https://www.jagranjosh.com/general-knowledge-hindi/science-hindi",
                "https://www.jagranjosh.com/general-knowledge-hindi/current-affairs-hindi",
            ]
        },
        "aajtak_education": {
            "base": "https://www.aajtak.in/education",
            "listing_pages": [
                "https://www.aajtak.in/education/exam/upsc",
                "https://www.aajtak.in/education/exam/ssc",
                "https://www.aajtak.in/education/news",
            ]
        },
        "hindi_webdunia": {
            "base": "https://hindi.webdunia.com",
            "listing_pages": [
                "https://hindi.webdunia.com/education",
                "https://hindi.webdunia.com/knowledge",
                "https://hindi.webdunia.com/article",
                "https://hindi.webdunia.com/science",
                "https://hindi.webdunia.com/literature",
                "https://hindi.webdunia.com/hindi-sahitya",
            ]
        },
        "rajexpress_sahitya": {
            "base": "https://www.rajexpress.co",
            "listing_pages": [
                "https://www.rajexpress.co/sahitya",
                "https://www.rajexpress.co/literature",
            ]
        }
    }

    all_article_urls = []

    for source_name, source_info in sources.items():
        print(f"\n  Source: {source_name}")
        source_articles = []

        for listing_url in source_info["listing_pages"]:
            # Try multiple pages
            for page in range(1, 15):
                if page == 1:
                    url = listing_url
                else:
                    url = f"{listing_url}?page={page}"

                resp = safe_request(url)
                if not resp:
                    break

                soup = BeautifulSoup(resp.content, 'lxml')
                base_domain = urlparse(listing_url).netloc

                links_found = 0
                for a_tag in soup.find_all('a', href=True):
                    href = a_tag['href']
                    if not href.startswith('http'):
                        href = urljoin(listing_url, href)

                    parsed = urlparse(href)
                    if (base_domain in parsed.netloc and
                        href not in source_articles and
                        href not in scraped_urls and
                        len(href) > 50 and
                        not href.endswith(('.jpg', '.png', '.pdf', '.gif')) and
                        '#' not in href):
                        source_articles.append(href)
                        links_found += 1

                if links_found == 0:
                    break
                time.sleep(DELAY_BETWEEN_REQUESTS)

            if len(source_articles) >= 500:
                break

        source_articles = list(dict.fromkeys(source_articles))
        print(f"    Found {len(source_articles)} article URLs")
        all_article_urls.extend(source_articles[:500])

    print(f"\n  Total URLs to scrape: {len(all_article_urls)}")

    # Scrape all collected URLs
    for i, url in enumerate(all_article_urls):
        if url in scraped_urls:
            continue

        if i > 0 and i % 100 == 0:
            print(f"  Progress: {i}/{len(all_article_urls)}, {len(documents)} docs")
            if documents:
                save_documents(documents, "manual_hindi_gk_academic.txt")

        resp = safe_request(url)
        if not resp:
            continue

        scraped_urls.add(url)
        soup = BeautifulSoup(resp.content, 'lxml')
        text = extract_text_from_soup(soup)

        if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
            documents.append(text)

        time.sleep(DELAY_BETWEEN_REQUESTS)

    if documents:
        save_documents(documents, "manual_hindi_gk_academic.txt")
    print(f"  Additional sources: collected {len(documents)} documents")
    return documents


# ============================================================
# SOURCE 6: Drishti IAS - Deep crawl of study material
# ============================================================

def scrape_drishti_study_material():
    """Deep crawl Drishti IAS study material sections."""
    print("\n" + "="*60)
    print("SCRAPING: Drishti IAS Study Material (Deep Crawl)")
    print("="*60)

    documents = []
    scraped_urls = set()

    # Drishti IAS has extensive study material in Hindi
    # These are more structured educational content
    study_urls = [
        # Mains answer writing
        "https://www.drishtiias.com/hindi/mains-practice-question",
        # PCS
        "https://www.drishtiias.com/hindi/state-pcs-current-affairs",
        # Important topics
        "https://www.drishtiias.com/hindi/important-institution",
        "https://www.drishtiias.com/hindi/be-mains-ready-daily-answer-writing-practice",
        # Blog and analysis
        "https://www.drishtiias.com/hindi/blog",
        "https://www.drishtiias.com/hindi/mind-map",
        "https://www.drishtiias.com/hindi/infographics",
    ]

    article_urls = []

    for base_url in study_urls:
        print(f"  Scanning: {base_url.split('/')[-1]}")
        for page in range(1, 50):
            if page == 1:
                url = base_url
            else:
                url = f"{base_url}/page/{page}"

            resp = safe_request(url)
            if not resp:
                break

            soup = BeautifulSoup(resp.content, 'lxml')
            links_found = 0

            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if not href.startswith('http'):
                    href = urljoin(url, href)

                if ('drishtiias.com/hindi' in href and
                    href not in article_urls and
                    href not in scraped_urls and
                    '/page/' not in href and
                    len(href) > 60):
                    article_urls.append(href)
                    links_found += 1

            if links_found == 0:
                break
            time.sleep(DELAY_BETWEEN_REQUESTS)

        if len(article_urls) >= 2000:
            break

    article_urls = list(dict.fromkeys(article_urls))
    print(f"\n  Found {len(article_urls)} study material URLs")

    for i, url in enumerate(article_urls[:2000]):
        if url in scraped_urls:
            continue

        if i > 0 and i % 100 == 0:
            print(f"  Progress: {i}/{min(len(article_urls), 2000)}, {len(documents)} docs")
            if documents:
                save_documents(documents, "manual_hindi_upsc_study.txt")

        resp = safe_request(url)
        if not resp:
            continue

        scraped_urls.add(url)
        soup = BeautifulSoup(resp.content, 'lxml')
        text = extract_text_from_soup(soup)

        if len(text) >= MIN_DOC_LENGTH and is_devanagari_dominant(text) and not is_duplicate(text):
            documents.append(text)

        time.sleep(DELAY_BETWEEN_REQUESTS)

    if documents:
        save_documents(documents, "manual_hindi_upsc_study.txt")
    print(f"  Drishti Study Material: collected {len(documents)} documents")
    return documents


# ============================================================
# MAIN
# ============================================================

def main():
    print("Hindi UPSC & Academic Text Scraper")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Min doc length: {MIN_DOC_LENGTH} chars")
    print(f"Devanagari threshold: {DEVANAGARI_THRESHOLD * 100}%")
    print(f"Delay between requests: {DELAY_BETWEEN_REQUESTS}s")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Suppress SSL warnings
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    total_docs = 0
    total_size = 0

    # Run each scraper
    scrapers = [
        ("Drishti IAS", scrape_drishti_ias),
        ("NCERT", scrape_ncert),
        ("Bharat Discovery", scrape_bharatdiscovery),
        ("Hindi Samay", scrape_hindisamay),
        ("Additional Sources", scrape_additional_sources),
        ("Drishti Study Material", scrape_drishti_study_material),
    ]

    for name, scraper_func in scrapers:
        try:
            docs = scraper_func()
            total_docs += len(docs)
            print(f"\n  [{name}] Done: {len(docs)} documents")
        except Exception as e:
            print(f"\n  [{name}] ERROR: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    # Report final sizes
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    output_files = [
        "manual_hindi_upsc.txt",
        "manual_hindi_ncert.txt",
        "manual_hindi_bharatdiscovery.txt",
        "manual_hindi_academic.txt",
        "manual_hindi_gk_academic.txt",
        "manual_hindi_upsc_study.txt",
    ]

    total_new_size = 0
    for fname in output_files:
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath):
            size = os.path.getsize(fpath)
            total_new_size += size
            print(f"  {fname}: {size / (1024*1024):.2f} MB")

    print(f"\n  Total new data: {total_new_size / (1024*1024):.2f} MB")
    print(f"  Total documents: {total_docs}")

    # Report total manual data
    total_manual = 0
    for f in os.listdir(OUTPUT_DIR):
        fpath = os.path.join(OUTPUT_DIR, f)
        if os.path.isfile(fpath) and f.endswith('.txt'):
            total_manual += os.path.getsize(fpath)
    print(f"\n  Total manual Hindi data (all files): {total_manual / (1024*1024):.2f} MB")
    print(f"  Target: 1500 MB")


if __name__ == "__main__":
    main()
