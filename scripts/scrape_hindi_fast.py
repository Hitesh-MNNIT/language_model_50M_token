#!/usr/bin/env python3
"""
Fast Hindi text scraper - UPSC, NCERT, Encyclopedia, Literature sources.
Optimized for volume with shorter delays.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import time
import hashlib
import unicodedata
from urllib.parse import urljoin, urlparse
from collections import deque

import requests
from bs4 import BeautifulSoup

# Constants
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "hi,en;q=0.5",
}
MIN_DOC_LENGTH = 100
DEVANAGARI_THRESHOLD = 0.40
DELAY = 0.5  # seconds between requests

seen_hashes = set()
session = requests.Session()
session.headers.update(HEADERS)
session.verify = False

# Suppress SSL warnings
import urllib3
from pathlib import Path
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def is_hindi(text):
    """Check if text is predominantly Hindi Devanagari."""
    if not text or len(text) < MIN_DOC_LENGTH:
        return False
    dev_count = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    alpha_count = sum(1 for ch in text if unicodedata.category(ch).startswith('L'))
    if alpha_count == 0:
        return False
    return (dev_count / alpha_count) >= DEVANAGARI_THRESHOLD


def clean_text(text):
    """Normalize and clean text."""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\n ', '\n', text)
    return text.strip()


def is_new(text):
    """Check if text is not a duplicate."""
    h = hashlib.md5(re.sub(r'\s+', ' ', text.strip()).encode()).hexdigest()
    if h in seen_hashes:
        return False
    seen_hashes.add(h)
    return True


def fetch(url, timeout=20):
    """Fetch URL with error handling."""
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 200:
            return r
        if r.status_code == 429:
            time.sleep(5)
    except:
        pass
    return None


def get_text(soup):
    """Extract article text from soup."""
    for tag in soup.find_all(['script', 'style', 'nav', 'footer', 'header', 'aside', 'form', 'iframe', 'noscript']):
        tag.decompose()

    # Try content selectors
    for sel in ['.article-content', '.entry-content', '.post-content', '#content-area',
                '.mw-parser-output', '#mw-content-text', '#bodyContent',
                'article', '.content', 'main', '.text-content', '.story-content']:
        el = soup.select_one(sel)
        if el:
            # Remove internal navs/tocs
            for rm in el.find_all(['table', 'div'], class_=re.compile(r'nav|toc|sidebar|social|share|comment|related|ad')):
                rm.decompose()
            text = el.get_text(separator='\n')
            text = clean_text(text)
            if len(text) >= MIN_DOC_LENGTH:
                return text

    # Fallback
    body = soup.find('body')
    if body:
        text = clean_text(body.get_text(separator='\n'))
        if len(text) >= MIN_DOC_LENGTH:
            return text
    return ""


def collect_links(soup, base_url, domain_filter, exclude_patterns=None):
    """Collect article links from a page."""
    links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        if not href.startswith('http'):
            href = urljoin(base_url, href)
        parsed = urlparse(href)
        if domain_filter not in parsed.netloc:
            continue
        if any(href.endswith(ext) for ext in ['.jpg', '.png', '.gif', '.pdf', '.mp4', '.mp3']):
            continue
        if exclude_patterns and any(p in href for p in exclude_patterns):
            continue
        links.append(href)
    return links


def scrape_source(name, seed_urls, domain_filter, max_articles=2000,
                  exclude_patterns=None, max_depth=2, output_file=None):
    """Generic scraper: BFS from seed URLs, collect and scrape articles."""
    print(f"\n{'='*60}")
    print(f"SCRAPING: {name}")
    print(f"{'='*60}")

    documents = []
    visited = set()
    article_queue = deque()

    # Phase 1: Collect article URLs from seeds
    print(f"  Phase 1: Collecting URLs from {len(seed_urls)} seed pages...")
    for seed_url in seed_urls:
        if seed_url in visited:
            continue
        visited.add(seed_url)

        r = fetch(seed_url)
        if not r:
            continue

        soup = BeautifulSoup(r.content, 'lxml')
        links = collect_links(soup, seed_url, domain_filter, exclude_patterns)

        for link in links:
            if link not in visited and link not in article_queue:
                article_queue.append(link)

        time.sleep(DELAY)

    print(f"  Found {len(article_queue)} candidate URLs")

    # Phase 2: BFS - visit collected links, scrape text, find more links
    depth = 0
    level_size = len(article_queue)
    processed = 0

    while article_queue and len(documents) < max_articles and depth < max_depth:
        url = article_queue.popleft()
        processed += 1

        if url in visited:
            continue
        visited.add(url)

        r = fetch(url)
        if not r:
            continue

        soup = BeautifulSoup(r.content, 'lxml')
        text = get_text(soup)

        if text and is_hindi(text) and is_new(text):
            documents.append(text)

        # Collect more links from this page (depth-limited)
        if depth < max_depth - 1:
            new_links = collect_links(soup, url, domain_filter, exclude_patterns)
            for link in new_links[:20]:  # Limit breadth per page
                if link not in visited and link not in article_queue:
                    article_queue.append(link)

        # Progress reporting
        if processed % 50 == 0:
            print(f"  Processed {processed} pages, collected {len(documents)} docs, queue: {len(article_queue)}")

        # Track BFS depth
        level_size -= 1
        if level_size <= 0:
            depth += 1
            level_size = len(article_queue)

        time.sleep(DELAY)

        # Periodic save
        if len(documents) % 200 == 0 and documents:
            _save(documents, output_file or f"manual_hindi_{name.lower().replace(' ', '_')}.txt")

    # Final save
    if documents:
        _save(documents, output_file or f"manual_hindi_{name.lower().replace(' ', '_')}.txt")

    print(f"  {name}: {len(documents)} documents collected")
    return documents


def _save(docs, filename):
    """Save docs to file."""
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        for doc in docs:
            f.write(doc + '\n\n')
    mb = os.path.getsize(path) / (1024*1024)
    print(f"  -> Saved {len(docs)} docs to {filename} ({mb:.2f} MB)")


def scrape_drishti_deep():
    """Deep crawl Drishti IAS - continue from where the other script left off."""
    seeds = [
        # Extensive article listings
        "https://www.drishtiias.com/hindi/daily-updates/daily-news-analysis",
        "https://www.drishtiias.com/hindi/daily-updates/daily-news-editorials",
        "https://www.drishtiias.com/hindi/to-the-points",
        "https://www.drishtiias.com/hindi/prelims-facts",
        "https://www.drishtiias.com/hindi/important-institution",
        "https://www.drishtiias.com/hindi/loksabha-rajyasabha-discussions",
        "https://www.drishtiias.com/hindi/summary-of-important-reports",
        "https://www.drishtiias.com/hindi/mains-practice-question",
        "https://www.drishtiias.com/hindi/be-mains-ready-daily-answer-writing-practice",
        "https://www.drishtiias.com/hindi/blog",
        "https://www.drishtiias.com/hindi/printable",
        "https://www.drishtiias.com/hindi/state-pcs",
        "https://www.drishtiias.com/hindi/state-pcs-current-affairs",
    ]

    # Add paginated versions
    paginated_seeds = []
    for seed in seeds[:5]:
        for p in range(2, 30):
            paginated_seeds.append(f"{seed}/page/{p}")
    seeds.extend(paginated_seeds)

    return scrape_source(
        "Drishti IAS Deep",
        seeds,
        "drishtiias.com",
        max_articles=3000,
        exclude_patterns=['/page/', '/tag/', '/author/', '.pdf', 'login', 'signup', 'cart'],
        max_depth=2,
        output_file="manual_hindi_upsc_deep.txt"
    )


def scrape_bharatdiscovery():
    """Scrape bharatdiscovery.org Hindi encyclopedia."""
    # Generate category seeds
    seeds = [
        "https://bharatdiscovery.org/india/%E0%A4%AE%E0%A5%81%E0%A4%96%E0%A4%AA%E0%A5%83%E0%A4%B7%E0%A5%8D%E0%A4%A0",
    ]

    # Add Devanagari letter category pages
    categories_hi = [
        "इतिहास", "भूगोल", "विज्ञान", "साहित्य", "राजनीति", "धर्म",
        "कला", "संस्कृति", "शिक्षा", "अर्थशास्त्र", "दर्शन",
        "संगीत", "चित्रकला", "वास्तुकला", "खेल", "सिनेमा",
        "भारत", "गणित", "चिकित्सा", "पर्यावरण", "कृषि",
    ]
    for cat in categories_hi:
        encoded = requests.utils.quote(cat)
        seeds.append(f"https://bharatdiscovery.org/india/{encoded}")

    # All pages listing (alphabetical)
    seeds.append("https://bharatdiscovery.org/india/%E0%A4%B5%E0%A4%BF%E0%A4%B6%E0%A5%87%E0%A4%B7:AllPages")

    return scrape_source(
        "Bharat Discovery",
        seeds,
        "bharatdiscovery.org",
        max_articles=2000,
        exclude_patterns=['Special:', 'विशेष:', '?action=', 'File:', 'चित्र:', 'Talk:', 'User:'],
        max_depth=3,
        output_file="manual_hindi_bharatdiscovery.txt"
    )


def scrape_hindisamay():
    """Scrape hindisamay.com literature."""
    seeds = [
        "https://www.hindisamay.com/content/category/gadya",
        "https://www.hindisamay.com/content/category/kavita",
        "https://www.hindisamay.com/content/category/kahani",
        "https://www.hindisamay.com/content/category/upanyas",
        "https://www.hindisamay.com/content/category/nibandh",
        "https://www.hindisamay.com/content/category/natak",
        "https://www.hindisamay.com/content/category/vyang",
        "https://www.hindisamay.com/content/category/jivani",
        "https://www.hindisamay.com/content/category/aalochna",
        "https://www.hindisamay.com/contentDetail",
        "https://www.hindisamay.com/content/lekhakji",
    ]

    # Add paginated versions
    for base in seeds[:8]:
        for p in range(2, 20):
            seeds.append(f"{base}/page/{p}")

    return scrape_source(
        "Hindi Samay",
        seeds,
        "hindisamay.com",
        max_articles=2000,
        exclude_patterns=['/category/', '/page/', '/tag/', 'login', 'signup'],
        max_depth=2,
        output_file="manual_hindi_academic.txt"
    )


def scrape_ncert():
    """Scrape NCERT Hindi medium textbooks."""
    print(f"\n{'='*60}")
    print("SCRAPING: NCERT Hindi Textbooks")
    print(f"{'='*60}")

    documents = []

    # NCERT textbooks - direct chapter URLs
    # Format: https://ncert.nic.in/textbook.php?CODE=STARTCH-ENDCH
    # Hindi medium codes
    textbooks = [
        # Hindi literature textbooks
        ("fhlm1", 17, "Class 6 Hindi Vasant"),
        ("ghlm1", 20, "Class 7 Hindi Vasant"),
        ("hhlm1", 18, "Class 8 Hindi Vasant"),
        ("ihlm1", 17, "Class 9 Hindi Kshitij"),
        ("ihlm2", 5, "Class 9 Hindi Kritika"),
        ("ihlm3", 14, "Class 9 Hindi Sparsh"),
        ("ihlm4", 5, "Class 9 Hindi Sanchayan"),
        ("jhlm1", 17, "Class 10 Hindi Kshitij"),
        ("jhlm2", 5, "Class 10 Hindi Kritika"),
        ("jhlm3", 17, "Class 10 Hindi Sparsh"),
        ("jhlm4", 3, "Class 10 Hindi Sanchayan"),
        ("khlm1", 20, "Class 11 Hindi Antra"),
        ("khlm2", 20, "Class 11 Hindi Aroh"),
        ("khlm3", 4, "Class 11 Hindi Vitan"),
        ("khlm4", 4, "Class 11 Hindi Antral"),
        ("lhlm1", 18, "Class 12 Hindi Antra"),
        ("lhlm2", 18, "Class 12 Hindi Aroh"),
        ("lhlm3", 4, "Class 12 Hindi Vitan"),
        ("lhlm4", 4, "Class 12 Hindi Antral"),
        # Social Science in Hindi
        ("fhss1", 11, "Class 6 Soc Sci Hindi"),
        ("ghss1", 10, "Class 7 Soc Sci Hindi"),
        ("hhss1", 10, "Class 8 Soc Sci Hindi"),
        ("ihss1", 10, "Class 9 Soc Sci Hindi"),
        ("jhss1", 8, "Class 10 Soc Sci Hindi"),
        # History in Hindi
        ("khhe1", 11, "Class 11 History Hindi"),
        ("lhhe1", 15, "Class 12 History Hindi"),
        ("lhhe2", 15, "Class 12 History Hindi P2"),
        ("lhhe3", 8, "Class 12 History Hindi P3"),
        # Geography in Hindi
        ("khge1", 12, "Class 11 Geography Hindi"),
        ("lhge1", 12, "Class 12 Geography Hindi"),
        ("khge2", 7, "Class 11 Geo Practical Hindi"),
        # Political Science in Hindi
        ("khps1", 10, "Class 11 PolSci Hindi"),
        ("khps2", 10, "Class 11 PolSci Hindi P2"),
        ("lhps1", 9, "Class 12 PolSci Hindi"),
        ("lhps2", 9, "Class 12 PolSci Hindi P2"),
        # Economics in Hindi
        ("khec1", 10, "Class 11 Econ Hindi"),
        ("lhec1", 6, "Class 12 Macro Econ Hindi"),
        ("lhec2", 4, "Class 12 Micro Econ Hindi"),
        # Science in Hindi
        ("ihsc1", 15, "Class 9 Science Hindi"),
        ("jhsc1", 16, "Class 10 Science Hindi"),
    ]

    for code, num_ch, book_name in textbooks:
        print(f"  {book_name} ({code}): ", end="", flush=True)
        ch_count = 0
        for ch in range(1, num_ch + 1):
            url = f"https://ncert.nic.in/textbook.php?{code}={ch:02d}"
            r = fetch(url)
            if not r:
                continue

            soup = BeautifulSoup(r.content, 'lxml')
            text = get_text(soup)

            if text and is_hindi(text) and is_new(text):
                documents.append(text)
                ch_count += 1

            time.sleep(DELAY)
        print(f"{ch_count} chapters")

    # Also try the ePub/readbook pages
    # NCERT has a readbook interface
    for code, num_ch, _ in textbooks[:10]:
        for ch in range(1, num_ch + 1):
            for pg in range(1, 5):
                url = f"https://ncert.nic.in/readbook.php?{code}={ch:02d}&p={pg}"
                r = fetch(url)
                if not r:
                    break
                soup = BeautifulSoup(r.content, 'lxml')
                text = get_text(soup)
                if text and is_hindi(text) and is_new(text):
                    documents.append(text)
                time.sleep(DELAY)

    if documents:
        _save(documents, "manual_hindi_ncert.txt")
    print(f"  NCERT total: {len(documents)} documents")
    return documents


def scrape_jagran_josh():
    """Scrape GK content from Jagran Josh Hindi."""
    seeds = [
        "https://www.jagranjosh.com/general-knowledge-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/india-history-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/geography-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/indian-polity-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/economy-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/science-technology-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/environment-ecology-hindi",
        "https://www.jagranjosh.com/general-knowledge-hindi/world-hindi",
    ]

    # Paginated
    for base in seeds:
        for p in range(2, 20):
            seeds.append(f"{base}/{p}")

    return scrape_source(
        "Jagran Josh GK",
        seeds,
        "jagranjosh.com",
        max_articles=1500,
        exclude_patterns=['/quiz/', '/result/', 'login', '.pdf', '/video/'],
        max_depth=2,
        output_file="manual_hindi_gk_academic.txt"
    )


def scrape_webdunia():
    """Scrape Hindi content from Webdunia."""
    seeds = [
        "https://hindi.webdunia.com/hindi-sahitya",
        "https://hindi.webdunia.com/education-article",
        "https://hindi.webdunia.com/knowledge",
        "https://hindi.webdunia.com/article",
        "https://hindi.webdunia.com/science-and-technology",
        "https://hindi.webdunia.com/hindi-literature",
        "https://hindi.webdunia.com/health-article",
        "https://hindi.webdunia.com/india-latest-news",
        "https://hindi.webdunia.com/state-government-news",
        "https://hindi.webdunia.com/international-hindi-news",
    ]
    for base in seeds:
        for p in range(2, 15):
            seeds.append(f"{base}?page={p}")

    return scrape_source(
        "Webdunia Hindi",
        seeds,
        "webdunia.com",
        max_articles=1500,
        exclude_patterns=['/video/', '/photo/', 'login', '.pdf', '/quiz/'],
        max_depth=2,
        output_file="manual_hindi_webdunia.txt"
    )


def main():
    print("Fast Hindi UPSC & Academic Scraper")
    print("=" * 60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_docs = 0
    results = {}

    scrapers = [
        ("Drishti IAS Deep", scrape_drishti_deep),
        ("NCERT", scrape_ncert),
        ("Bharat Discovery", scrape_bharatdiscovery),
        ("Hindi Samay", scrape_hindisamay),
        ("Jagran Josh", scrape_jagran_josh),
        ("Webdunia", scrape_webdunia),
    ]

    for name, func in scrapers:
        try:
            docs = func()
            results[name] = len(docs)
            total_docs += len(docs)
        except Exception as e:
            print(f"\n  ERROR in {name}: {e}")
            import traceback
            traceback.print_exc()
            results[name] = 0

    # Final report
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    new_files = [
        "manual_hindi_upsc.txt",
        "manual_hindi_upsc_deep.txt",
        "manual_hindi_ncert.txt",
        "manual_hindi_bharatdiscovery.txt",
        "manual_hindi_academic.txt",
        "manual_hindi_gk_academic.txt",
        "manual_hindi_webdunia.txt",
    ]

    total_new = 0
    for fname in new_files:
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            sz = os.path.getsize(fpath)
            total_new += sz
            print(f"  {fname}: {sz/(1024*1024):.2f} MB")

    print(f"\n  Total new data this run: {total_new/(1024*1024):.2f} MB")
    print(f"  Total docs this run: {total_docs}")

    # Total manual data
    total_all = 0
    for f in os.listdir(OUTPUT_DIR):
        fp = os.path.join(OUTPUT_DIR, f)
        if os.path.isfile(fp) and f.endswith('.txt'):
            total_all += os.path.getsize(fp)
    print(f"\n  Total manual Hindi data (all files): {total_all/(1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
