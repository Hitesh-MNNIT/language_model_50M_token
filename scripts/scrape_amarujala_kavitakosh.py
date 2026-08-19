#!/usr/bin/env python3
"""
scrape_amarujala_kavitakosh.py
  - Amar Ujala: extract articleBody from JSON-LD → manual_hindi_news_articles.txt
  - Kavita Kosh: crawl poet/poem pages           → manual_hindi_kavitakosh.txt (append)

Budget: 600 seconds.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests, time, re, os, json
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from pathlib import Path

OUTPUT_DIR  = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
MAX_RUNTIME = 600
DELAY       = 1.0
TIMEOUT     = 20
MIN_CHARS   = 100
MIN_DEVA    = 0.40
PROGRESS_N  = 50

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

# ── helpers ───────────────────────────────────────────────────────────────────

def elapsed():   return time.time() - start_time
def time_left(): return MAX_RUNTIME - elapsed()

def devanagari_ratio(text):
    if not text: return 0.0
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

def safe_sleep(): time.sleep(DELAY)

def append_text(filepath, text):
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(text + '\n\n')

def file_size_kb(filepath):
    try:    return os.path.getsize(filepath) / 1024
    except: return 0.0

# ── Amar Ujala ────────────────────────────────────────────────────────────────

# Article URL pattern: /section/slug-YYYY-MM-DD  (no .html extension)
AMARUJALA_ART = re.compile(
    r'^/(?!video|live|gallery|topic|subscription|channels)[\w-]+/[\w-]+-\d{4}-\d{2}-\d{2}$'
)

def amarujala_jsonld_body(soup):
    """Extract articleBody from JSON-LD schema.org markup."""
    for tag in soup.find_all('script', type='application/ld+json'):
        try:
            data = json.loads(tag.string or '')
            # data may be a list or a dict
            items = data if isinstance(data, list) else [data]
            for item in items:
                if item.get('@type') in ('NewsArticle', 'Article') and item.get('articleBody'):
                    body = item['articleBody']
                    # unescape HTML entities
                    body = body.replace('&quot;', '"').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
                    return clean_text(body)
        except Exception:
            pass
    return None

def amarujala_fallback_body(soup):
    """Fallback: gather <p> tags with Devanagari text."""
    paras = []
    for p in soup.find_all('p'):
        t = p.get_text(' ', strip=True)
        if len(t) > 40 and devanagari_ratio(t) > 0.3:
            paras.append(t)
    return clean_text('\n'.join(paras)) if paras else None

def amarujala_collect_links(section_url, max_links=400):
    links = set()
    url   = section_url
    pages = 0
    while url and len(links) < max_links and pages < 10 and time_left() > 60:
        r = fetch(url)
        safe_sleep()
        if not r:
            break
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a['href'].split('?')[0].rstrip('/')
            if AMARUJALA_ART.match(href):
                links.add('https://www.amarujala.com' + href)
        # pagination
        nxt = (soup.find('a', rel='next')
               or soup.find('a', string=re.compile(r'अगला|next', re.I)))
        if nxt and nxt.get('href'):
            url = urljoin(url, nxt['href'])
            pages += 1
        else:
            break
    return list(links)

def scrape_amarujala():
    outfile  = os.path.join(OUTPUT_DIR, 'manual_hindi_news_articles.txt')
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
        'https://www.amarujala.com/crime',
        'https://www.amarujala.com/astrology',
        'https://www.amarujala.com/recipes',
        'https://www.amarujala.com/auto',
    ]

    print("\n=== Amar Ujala ===")
    r = fetch('https://www.amarujala.com/india-news')
    if not r:
        print("  Unreachable — skipping.")
        return 0
    safe_sleep()
    print("  Reachable. Collecting links …")

    all_links = []
    for sec in sections:
        if time_left() < 90:
            break
        links = amarujala_collect_links(sec, max_links=400)
        all_links.extend(links)
        print(f"  {sec.split('/')[-1]}: {len(links)} links")

    all_links = list(dict.fromkeys(all_links))
    print(f"  Total unique links: {len(all_links)}")

    count = 0
    for i, url in enumerate(all_links):
        if time_left() < 20:
            print("  Time budget exhausted — stopping early.")
            break
        r = fetch(url)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        text = amarujala_jsonld_body(soup) or amarujala_fallback_body(soup)
        if text and is_good(text):
            append_text(outfile, text)
            count += 1
        if (i + 1) % PROGRESS_N == 0:
            print(f"  Amarujala: {i+1}/{len(all_links)} processed, {count} saved "
                  f"({file_size_kb(outfile):.1f} KB) | t={elapsed():.0f}s")

    kb = file_size_kb(outfile)
    print(f"  Done: {count} articles → {outfile} ({kb:.1f} KB)")
    return count

# ── Kavita Kosh (top-up) ──────────────────────────────────────────────────────

def kavitakosh_extract(soup):
    content = (soup.find('div', {'id': 'mw-content-text'})
               or soup.find('div', {'class': re.compile(r'mw-parser-output|content', re.I)})
               or soup.find('div', {'id': 'content'}))
    if content:
        for tag in content.find_all(['table','div'],
                                    {'class': re.compile(r'navbox|catlinks|toc',re.I)}):
            tag.decompose()
        return clean_text(content.get_text('\n', strip=True))
    return clean_text(soup.get_text('\n', strip=True))

def scrape_kavitakosh_topup():
    outfile = os.path.join(OUTPUT_DIR, 'manual_hindi_kavitakosh.txt')
    existing_kb = file_size_kb(outfile)
    print(f"\n=== Kavita Kosh top-up (existing: {existing_kb:.1f} KB) ===")

    base = 'http://kavitakosh.org'
    # Deep category pages (alphabetical poet listing pages)
    seed_pages = [
        base + '/kk/index.php?title=%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%95%E0%A4%B5%E0%A4%BF',
        base + '/kk/index.php?title=Category:Kavi',
        base + '/kk/%E0%A4%B6%E0%A5%8D%E0%A4%B0%E0%A5%87%E0%A4%A3%E0%A5%80:%E0%A4%95%E0%A4%B5%E0%A4%BF',
        base + '/kk/',
    ]

    # Gather new links not already visited
    links = set()
    for sp in seed_pages:
        if time_left() < 30:
            break
        r = fetch(sp)
        safe_sleep()
        if not r:
            continue
        soup = BeautifulSoup(r.text, 'lxml')
        for a in soup.find_all('a', href=True):
            full = urljoin(base, a['href'])
            if 'kavitakosh.org' in full:
                links.add(full)

    links = list(links)
    print(f"  Candidate pages: {len(links)}")

    count = 0
    visited = set()
    queue = links[:400]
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
        text = kavitakosh_extract(soup)
        if is_good(text):
            append_text(outfile, text)
            count += 1
        for a in soup.find_all('a', href=True):
            full = urljoin(base, a['href'])
            if 'kavitakosh.org' in full and full not in visited:
                queue.append(full)
        # cap queue growth
        queue = list(dict.fromkeys(queue))[:600]
        i += 1
        if i % PROGRESS_N == 0:
            print(f"  KavitaKosh: {i} pages, {count} new saved "
                  f"({file_size_kb(outfile):.1f} KB) | t={elapsed():.0f}s")

    kb = file_size_kb(outfile)
    print(f"  Done: {count} new texts → {outfile} ({kb:.1f} KB)")
    return count

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"scrape_amarujala_kavitakosh.py | Budget: {MAX_RUNTIME}s\n")

    scrape_amarujala()
    if time_left() > 30:
        scrape_kavitakosh_topup()

    print("\n" + "="*60)
    print("FINAL SIZES")
    files = {
        'Amar Ujala':  'manual_hindi_news_articles.txt',
        'Kavita Kosh': 'manual_hindi_kavitakosh.txt',
    }
    total = 0
    for name, fn in files.items():
        kb = file_size_kb(os.path.join(OUTPUT_DIR, fn))
        total += kb
        print(f"  {name:20s}: {kb:8.1f} KB")
    print(f"  {'TOTAL':20s}: {total:8.1f} KB")
    print(f"\nElapsed: {elapsed():.1f}s")

if __name__ == '__main__':
    main()
