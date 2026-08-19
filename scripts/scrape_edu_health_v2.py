#!/usr/bin/env python3
"""
Scrape Hindi text from four sources:
  1. Navbharat Times (NBT)         → manual_hindi_nbt.txt
  2. Vigyan Prasar                  → manual_hindi_science.txt
  3. Amar Ujala                     → manual_hindi_news_articles.txt
  4. Kavita Kosh                    → manual_hindi_kavitakosh.txt

Run-time cap: 600 seconds (configurable via MAX_RUNTIME).
Rate limit   : 1 s between requests.
Filter       : ≥40 % Devanagari chars, ≥100 total chars.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
import time
import re
import os
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
MAX_RUNTIME  = 600          # seconds total budget
DELAY        = 1.0          # seconds between HTTP requests
TIMEOUT      = 20           # per-request timeout
MIN_CHARS    = 100
MIN_DEVA     = 0.40
PROGRESS_N   = 50           # print progress every N articles

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.7,en;q=0.3",
    "Connection": "keep-alive",
}

session = requests.Session()
session.headers.update(HEADERS)

os.makedirs(OUTPUT_DIR, exist_ok=True)
start_time = time.time()

# ── Helpers ───────────────────────────────────────────────────────────────────

def elapsed():
    return time.time() - start_time

def time_left():
    return MAX_RUNTIME - elapsed()

def devanagari_ratio(text):
    if not text:
        return 0.0
    deva  = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    total = sum(1 for c in text if not c.isspace())
    return deva / max(total, 1)

def is_good(text):
    return len(text) >= MIN_CHARS and devanagari_ratio(text) >= MIN_DEVA

def clean_text(text):
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return '\n'.join(l.strip() for l in text.split('\n') if l.strip())

def fetch(url, retries=2):
    for attempt in range(retries + 1):
        try:
            r = session.get(url, timeout=TIMEOUT, allow_redirects=True)
            if r.status_code == 200:
                return r
            return None
        except Exception:
            if attempt < retries:
                time.sleep(1)
    return None

def safe_sleep():
    time.sleep(DELAY)

def append_text(filepath, text):
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(text + '\n\n')

def file_size_kb(filepath):
    try:
        return os.path.getsize(filepath) / 1024
    except FileNotFoundError:
        return 0.0

# ── 1. Navbharat Times ────────────────────────────────────────────────────────

def nbt_extract_text(soup):
    """Extract article body from NBT article page."""
    selectors = [
        ('div', {'class': re.compile(r'article[_-]?body', re.I)}),
        ('div', {'class': re.compile(r'story[_-]?content', re.I)}),
        ('div', {'itemprop': 'articleBody'}),
        ('article', {}),
        ('div', {'class': re.compile(r'content', re.I)}),
    ]
    for tag, attrs in selectors:
        el = soup.find(tag, attrs)
        if el:
            paras = el.find_all(['p', 'div'])
            texts = [p.get_text(' ', strip=True) for p in paras if p.get_text(strip=True)]
            joined = '\n'.join(texts)
            if len(joined) > MIN_CHARS:
                return clean_text(joined)
    # fallback: all <p>
    paras = soup.find_all('p')
    joined = '\n'.join(p.get_text(' ', strip=True) for p in paras if p.get_text(strip=True))
    return clean_text(joined)

def nbt_collect_article_links(category_url, max_links=200):
    """Collect article URLs from a category/listing page (+ paginate)."""
    links = set()
    url = category_url
    pages_tried = 0
    while url and len(links) < max_links and pages_tried < 5 and time_left() > 30:
        r = fetch(url)
        safe_sleep()
        if not r:
            break
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin('https://navbharattimes.indiatimes.com', href)
            parsed = urlparse(full)
            # article URLs typically end with a numeric suffix
            if (parsed.netloc and 'navbharattimes' in parsed.netloc
                    and re.search(r'/\d+\.cms', parsed.path)):
                links.add(full)
        # try next page
        next_link = soup.find('a', string=re.compile(r'अगला|next|>>|›', re.I))
        if next_link and next_link.get('href'):
            url = urljoin(url, next_link['href'])
        else:
            break
        pages_tried += 1
    return list(links)

def scrape_nbt():
    outfile = os.path.join(OUTPUT_DIR, 'manual_hindi_nbt.txt')
    categories = [
        'https://navbharattimes.indiatimes.com/india',
        'https://navbharattimes.indiatimes.com/state',
        'https://navbharattimes.indiatimes.com/world',
        'https://navbharattimes.indiatimes.com/entertainment',
        'https://navbharattimes.indiatimes.com/sports',
        'https://navbharattimes.indiatimes.com/business',
        'https://navbharattimes.indiatimes.com/tech',
    ]

    print("\n=== Navbharat Times ===")
    # Quick reachability check
    r = fetch('https://navbharattimes.indiatimes.com/india')
    if not r:
        print("  NBT unreachable — skipping.")
        return 0
    safe_sleep()
    print("  NBT reachable. Collecting links …")

    all_links = []
    for cat in categories:
        if time_left() < 60:
            break
        links = nbt_collect_article_links(cat, max_links=150)
        all_links.extend(links)
        print(f"  {cat.split('/')[-1]}: {len(links)} links")

    # Deduplicate
    all_links = list(dict.fromkeys(all_links))
    print(f"  Total unique NBT links: {len(all_links)}")

    count = 0
    for i, url in enumerate(all_links):
        if time_left() < 20:
            print("  Time budget exhausted — stopping NBT early.")
            break
        r = fetch(url)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        text = nbt_extract_text(soup)
        if is_good(text):
            append_text(outfile, text)
            count += 1
        if (i + 1) % PROGRESS_N == 0:
            print(f"  NBT: processed {i+1}/{len(all_links)} articles, saved {count} "
                  f"({file_size_kb(outfile):.1f} KB) | t={elapsed():.0f}s")

    kb = file_size_kb(outfile)
    print(f"  NBT done: {count} articles saved → {outfile} ({kb:.1f} KB)")
    return count

# ── 2. Vigyan Prasar ──────────────────────────────────────────────────────────

def vigyan_extract_text(soup):
    for sel in [
        ('div', {'class': re.compile(r'article|content|body|text', re.I)}),
        ('main', {}),
        ('article', {}),
    ]:
        el = soup.find(sel[0], sel[1])
        if el:
            t = clean_text(el.get_text('\n', strip=True))
            if len(t) > MIN_CHARS:
                return t
    return clean_text(soup.get_text('\n', strip=True))

def vigyan_collect_links():
    base = 'https://vigyanprasar.gov.in'
    seed_pages = [
        f'{base}/hindi-articles/',
        f'{base}/hindi/',
        f'{base}/category/hindi/',
        f'{base}/isro/',
        f'{base}/space/',
        f'{base}/environment/',
    ]
    links = set()
    for seed in seed_pages:
        if time_left() < 30:
            break
        r = fetch(seed)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = urljoin(base, a['href'])
            if base in href and href != seed and len(href) > len(base) + 5:
                links.add(href)
    return list(links)

def scrape_vigyan():
    outfile = os.path.join(OUTPUT_DIR, 'manual_hindi_science.txt')
    print("\n=== Vigyan Prasar ===")
    r = fetch('https://vigyanprasar.gov.in')
    if not r:
        print("  Vigyan Prasar unreachable — skipping.")
        return 0
    safe_sleep()
    print("  Vigyan Prasar reachable. Collecting links …")

    links = vigyan_collect_links()
    print(f"  Total Vigyan Prasar links: {len(links)}")

    count = 0
    for i, url in enumerate(links):
        if time_left() < 20:
            print("  Time budget exhausted — stopping Vigyan Prasar early.")
            break
        r = fetch(url)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        text = vigyan_extract_text(soup)
        if is_good(text):
            append_text(outfile, text)
            count += 1
        if (i + 1) % PROGRESS_N == 0:
            print(f"  Vigyan: {i+1}/{len(links)} processed, {count} saved "
                  f"({file_size_kb(outfile):.1f} KB) | t={elapsed():.0f}s")

    kb = file_size_kb(outfile)
    print(f"  Vigyan done: {count} articles saved → {outfile} ({kb:.1f} KB)")
    return count

# ── 3. Amar Ujala ─────────────────────────────────────────────────────────────

def amarujala_extract_text(soup):
    selectors = [
        ('div', {'class': re.compile(r'article-body|story-body|article_body|story-content', re.I)}),
        ('div', {'itemprop': 'articleBody'}),
        ('section', {'class': re.compile(r'article|story', re.I)}),
        ('article', {}),
    ]
    for tag, attrs in selectors:
        el = soup.find(tag, attrs)
        if el:
            paras = el.find_all('p')
            if paras:
                text = '\n'.join(p.get_text(' ', strip=True) for p in paras)
                text = clean_text(text)
                if len(text) > MIN_CHARS:
                    return text
    # fallback: all paragraphs
    paras = soup.find_all('p')
    text = '\n'.join(p.get_text(' ', strip=True) for p in paras if len(p.get_text(strip=True)) > 30)
    return clean_text(text)

def amarujala_collect_links(section_url, max_links=300):
    """Paginate through Amar Ujala section archives to gather article URLs."""
    links = set()
    url = section_url
    pages = 0
    while url and len(links) < max_links and pages < 8 and time_left() > 40:
        r = fetch(url)
        safe_sleep()
        if not r:
            break
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin('https://www.amarujala.com', href)
            parsed = urlparse(full)
            # article pages: /section/category/headline-id style
            if ('amarujala.com' in parsed.netloc
                    and re.search(r'/[\w-]+-\d+\.html', parsed.path)):
                links.add(full)
        # try "next page" / pagination
        nxt = (soup.find('a', rel='next')
               or soup.find('a', string=re.compile(r'अगला|next', re.I))
               or soup.find('li', {'class': re.compile(r'next', re.I)}))
        if nxt:
            href = nxt.get('href') or (nxt.find('a') and nxt.find('a').get('href'))
            if href:
                url = urljoin(url, href)
                pages += 1
                continue
        break
    return list(links)

def scrape_amarujala():
    outfile = os.path.join(OUTPUT_DIR, 'manual_hindi_news_articles.txt')
    sections = [
        'https://www.amarujala.com/india-news',
        'https://www.amarujala.com/world',
        'https://www.amarujala.com/sports',
        'https://www.amarujala.com/entertainment',
        'https://www.amarujala.com/business',
        'https://www.amarujala.com/education',
        'https://www.amarujala.com/uttar-pradesh',
        'https://www.amarujala.com/delhi-ncr',
        'https://www.amarujala.com/health',
        'https://www.amarujala.com/technology',
    ]

    print("\n=== Amar Ujala ===")
    r = fetch('https://www.amarujala.com/india-news')
    if not r:
        print("  Amar Ujala unreachable — skipping.")
        return 0
    safe_sleep()
    print("  Amar Ujala reachable. Collecting links …")

    all_links = []
    for sec in sections:
        if time_left() < 80:
            break
        links = amarujala_collect_links(sec, max_links=300)
        all_links.extend(links)
        print(f"  {sec.split('/')[-1]}: {len(links)} links")

    all_links = list(dict.fromkeys(all_links))
    print(f"  Total unique Amar Ujala links: {len(all_links)}")

    count = 0
    for i, url in enumerate(all_links):
        if time_left() < 20:
            print("  Time budget exhausted — stopping Amar Ujala early.")
            break
        r = fetch(url)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        text = amarujala_extract_text(soup)
        if is_good(text):
            append_text(outfile, text)
            count += 1
        if (i + 1) % PROGRESS_N == 0:
            print(f"  Amarujala: processed {i+1}/{len(all_links)} articles, saved {count} "
                  f"({file_size_kb(outfile):.1f} KB) | t={elapsed():.0f}s")

    kb = file_size_kb(outfile)
    print(f"  Amar Ujala done: {count} articles saved → {outfile} ({kb:.1f} KB)")
    return count

# ── 4. Kavita Kosh ────────────────────────────────────────────────────────────

def kavitakosh_poet_links():
    """Return list of poet-page URLs from the index."""
    index_urls = [
        'http://kavitakosh.org/kk/index.php?title=%E0%A4%95%E0%A4%B5%E0%A4%BF_'
        '%E0%A4%B8%E0%A5%82%E0%A4%9A%E0%A5%80',
        'http://kavitakosh.org/kk/%E0%A4%95%E0%A4%B5%E0%A4%BF_%E0%A4%B8%E0%A5%82%E0%A4%9A%E0%A5%80',
        'http://kavitakosh.org/kk/index.php?title=%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%95%E0%A4%B5%E0%A4%BF',
    ]
    links = set()
    base = 'http://kavitakosh.org'
    for url in index_urls:
        r = fetch(url)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin(base, href)
            # poet/kavi pages
            if 'kavitakosh.org' in full and 'index.php' not in full and len(full) > len(base) + 10:
                links.add(full)
            elif 'kavitakosh.org' in full and 'title=' in full:
                links.add(full)
        if links:
            break
    return list(links)

def kavitakosh_poem_links(poet_url):
    """Given a poet page, return links to individual poems."""
    r = fetch(poet_url)
    safe_sleep()
    if not r:
        return []
    soup = BeautifulSoup(r.text, 'lxml')
    base = 'http://kavitakosh.org'
    links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        full = urljoin(base, href)
        if 'kavitakosh.org' in full and full != poet_url:
            links.append(full)
    return list(dict.fromkeys(links))

def kavitakosh_extract_poem(soup):
    """Extract poem text from a Kavita Kosh page."""
    content = (soup.find('div', {'id': 'mw-content-text'})
               or soup.find('div', {'class': re.compile(r'mw-parser-output|content', re.I)})
               or soup.find('div', {'id': 'content'}))
    if content:
        # Remove nav boxes, categories, etc.
        for tag in content.find_all(['table', 'div'], {'class': re.compile(r'navbox|catlinks|toc', re.I)}):
            tag.decompose()
        text = content.get_text('\n', strip=True)
        return clean_text(text)
    return clean_text(soup.get_text('\n', strip=True))

def scrape_kavitakosh():
    outfile = os.path.join(OUTPUT_DIR, 'manual_hindi_kavitakosh.txt')
    print("\n=== Kavita Kosh ===")

    # Direct crawl starting from main page
    base = 'http://kavitakosh.org'
    r = fetch(base + '/kk/')
    if not r:
        r = fetch(base)
    if not r:
        print("  Kavita Kosh unreachable — skipping.")
        return 0
    safe_sleep()
    print("  Kavita Kosh reachable. Collecting poet links …")

    # Gather poet pages from the main page and category pages
    poet_links = set()
    cat_pages = [
        base + '/kk/index.php?title=%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%95%E0%A4%B5%E0%A4%BF',
        base + '/kk/index.php?title=Category:Kavi',
        base + '/kk/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%95%E0%A4%B5%E0%A4%BF',
        base + '/kk/',
    ]
    soup_main = BeautifulSoup(r.text, 'lxml')
    for a in soup_main.find_all('a', href=True):
        href = a['href']
        full = urljoin(base, href)
        if 'kavitakosh.org' in full:
            poet_links.add(full)

    for cp in cat_pages[1:]:
        if time_left() < 60:
            break
        r2 = fetch(cp)
        safe_sleep()
        if not r2:
            continue
        soup2 = BeautifulSoup(r2.text, 'lxml')
        for a in soup2.find_all('a', href=True):
            href = a['href']
            full = urljoin(base, href)
            if 'kavitakosh.org' in full:
                poet_links.add(full)

    poet_links = list(poet_links)
    print(f"  Kavita Kosh candidate pages: {len(poet_links)}")

    count = 0
    visited = set()
    # We treat each page as potentially a poem page — extract text from all
    queue = poet_links[:500]  # cap to keep within budget
    i = 0
    while queue and time_left() > 20:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)
        r = fetch(url)
        safe_sleep()
        if not r:
            i += 1
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        text = kavitakosh_extract_poem(soup)
        if is_good(text):
            append_text(outfile, text)
            count += 1

        # Add new links found on this page (up to 10 per page to avoid explosion)
        new_links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin(base, href)
            if 'kavitakosh.org' in full and full not in visited and full not in queue:
                new_links.append(full)
        queue.extend(new_links[:10])
        i += 1
        if i % PROGRESS_N == 0:
            print(f"  KavitaKosh: {i} pages processed, {count} saved "
                  f"({file_size_kb(outfile):.1f} KB) | t={elapsed():.0f}s")

    kb = file_size_kb(outfile)
    print(f"  Kavita Kosh done: {count} texts saved → {outfile} ({kb:.1f} KB)")
    return count

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Starting scrape_edu_health_v2.py | Budget: {MAX_RUNTIME}s")
    print(f"Output dir: {OUTPUT_DIR}\n")

    results = {}

    # Priority order: NBT → Amarujala (high volume) → Vigyan Prasar → Kavita Kosh
    results['nbt']         = scrape_nbt()
    results['amarujala']   = scrape_amarujala()
    results['vigyan']      = scrape_vigyan()
    results['kavitakosh']  = scrape_kavitakosh()

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    files = {
        'NBT':          'manual_hindi_nbt.txt',
        'Vigyan Prasar':'manual_hindi_science.txt',
        'Amar Ujala':   'manual_hindi_news_articles.txt',
        'Kavita Kosh':  'manual_hindi_kavitakosh.txt',
    }
    total_kb = 0
    for name, fname in files.items():
        path = os.path.join(OUTPUT_DIR, fname)
        kb = file_size_kb(path)
        total_kb += kb
        print(f"  {name:20s}: {kb:8.1f} KB  →  {path}")
    print(f"  {'TOTAL':20s}: {total_kb:8.1f} KB")
    print(f"\nTotal elapsed: {elapsed():.1f}s")

if __name__ == '__main__':
    main()
