#!/usr/bin/env python3
"""
Scrape Bhojpuri articles from bhojpuritimesdaily.com via WordPress REST API.
Filters out Nepali content using vocabulary fingerprinting.
Output: lma-project/bhojpuri/data/manual/scraped_btd.txt
"""
import sys
import json
import time
import re
import unicodedata
from pathlib import Path

sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")
import requests
from bs4 import BeautifulSoup

API_BASE = "https://bhojpuritimesdaily.com/wp-json/wp/v2/posts"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AcademicScraper/1.0 (NLP research, fair-use)"}
OUT_DIR = Path("/local/mnt/workspace/khitesh/MS/lma-project/bhojpuri/data/manual")
OUT_TXT = OUT_DIR / "scraped_btd.txt"
OUT_PROGRESS = OUT_DIR / "scraped_btd_progress.json"
PER_PAGE = 100

# Bhojpuri morphological markers (common word endings / function words)
BHOJPURI_MARKERS = [
    'गइल', 'भइल', 'बाटे', 'बाड़', 'कइल', 'रहल', 'होई', 'जाला', 'करेला',
    'बनल', 'मिलल', 'आइल', 'रहे', 'होखे', 'खातिर', 'बइठल', 'चलल',
    'बोलल', 'देल', 'लेल', 'रहत', 'करत', 'जात', 'आवत', 'चाहत',
    'बतावल', 'बतइल', 'पहुँचल', 'लागल', 'निकलल', 'पड़ल',
]
NEPALI_MARKERS = [
    'गर्यो', 'भयो', 'गएको', 'गर्ने', 'भन्ने', 'गरिएको', 'हुने',
    'आएको', 'गर्दै', 'रहेको', 'गरेको', 'भएको', 'भन्छन्', 'गरे',
    'सम्पन्न', 'छन्', 'छैन', 'गर्छन्', 'भन्दा', 'गराइएको',
]


def is_bhojpuri(text):
    bho = sum(1 for m in BHOJPURI_MARKERS if m in text)
    nep = sum(1 for m in NEPALI_MARKERS if m in text)
    return bho >= 5 and bho > nep + 3


def devanagari_ratio(text):
    if not text or len(text.strip()) < 20:
        return 0.0
    d = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    t = sum(1 for ch in text if not ch.isspace())
    return d / t if t > 0 else 0.0


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def extract_content(post):
    title = BeautifulSoup(post.get('title', {}).get('rendered', ''), 'html.parser').get_text()
    raw_html = post.get('content', {}).get('rendered', '')
    soup = BeautifulSoup(raw_html, 'html.parser')
    for tag in soup.select('script, style, .sharedaddy, .jp-relatedposts, figure, iframe'):
        tag.decompose()
    paras = [el.get_text(' ').strip() for el in soup.find_all(['p', 'h2', 'h3', 'h4', 'blockquote'])]
    body = '\n\n'.join(p for p in paras if len(p) > 10)
    if not body:
        body = soup.get_text('\n').strip()
    full = f"{title}\n\n{body}" if title.strip() else body
    return clean_text(full)


def main():
    session = requests.Session()
    session.headers.update(HEADERS)

    # Load progress
    visited_ids = set()
    docs = []
    last_page = 0

    if OUT_PROGRESS.exists():
        prog = json.loads(OUT_PROGRESS.read_text(encoding='utf-8'))
        visited_ids = set(prog.get('visited_ids', []))
        last_page = prog.get('last_page', 0)
        print(f"Resuming from page {last_page+1}, {len(visited_ids)} posts visited")

    if OUT_TXT.exists():
        existing = OUT_TXT.read_text(encoding='utf-8').strip()
        if existing:
            docs = existing.split('\n\n---\n\n')

    # Get total pages
    try:
        r = session.get(API_BASE, params={'per_page': PER_PAGE, 'page': 1}, timeout=20)
        total_pages = int(r.headers.get('X-WP-TotalPages', 100))
        total_posts = int(r.headers.get('X-WP-Total', 0))
        print(f"Total: {total_posts} posts across {total_pages} pages")
    except Exception as e:
        print(f"Could not get totals: {e}")
        total_pages = 2448

    new_docs = 0
    skipped_lang = 0
    errors = 0

    for page in range(last_page + 1, total_pages + 1):
        try:
            r = session.get(API_BASE, params={'per_page': PER_PAGE, 'page': page}, timeout=25)
            if r.status_code == 400:
                print(f"  Page {page}: 400 (past last page), stopping.")
                break
            r.raise_for_status()
            posts = r.json()
        except Exception as e:
            print(f"  Page {page}: error {e}")
            errors += 1
            if errors > 5:
                print("  Too many errors, stopping.")
                break
            time.sleep(3)
            continue

        errors = 0
        page_bho = 0
        for post in posts:
            pid = post['id']
            if pid in visited_ids:
                continue
            visited_ids.add(pid)
            text = extract_content(post)
            if not text or len(text) < 100:
                continue
            if devanagari_ratio(text) < 0.25:
                skipped_lang += 1
                continue
            if not is_bhojpuri(text):
                skipped_lang += 1
                continue
            docs.append(text)
            new_docs += 1
            page_bho += 1

        last_page = page
        print(f"  Page {page}/{total_pages}: {page_bho} Bhojpuri | total={len(docs)} | skipped_lang={skipped_lang}")

        # Save checkpoint every 10 pages
        if page % 10 == 0:
            _save(docs, visited_ids, last_page, new_docs)

        time.sleep(0.8)

    _save(docs, visited_ids, last_page, new_docs)
    print(f"\nDone: {len(docs)} Bhojpuri docs ({new_docs} new), {sum(len(d) for d in docs):,} chars")
    print(f"Saved to: {OUT_TXT}")


def _save(docs, visited_ids, last_page, new_docs):
    combined = '\n\n---\n\n'.join(docs)
    OUT_TXT.write_text(combined, encoding='utf-8')
    prog = {
        'visited_ids': sorted(visited_ids),
        'last_page': last_page,
        'doc_count': len(docs),
        'char_count': len(combined),
        'source_name': 'bhojpuritimesdaily',
        'source_url': 'https://bhojpuritimesdaily.com',
        'collection_method': 'wp_rest_api',
        'licence': 'all-rights-reserved',
        'permission_notes': 'academic fair-use collection for NLP research',
        'estimated_tokens': len(combined) // 3,
    }
    OUT_PROGRESS.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
