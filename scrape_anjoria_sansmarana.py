#!/usr/bin/env python3
"""
Scrape the Bhojpuri संस्मरण (memoir/literature) category from anjoria.com.
Output: lma-project/bhojpuri/data/manual/scraped_anjoria_sansmarana.txt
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

CATEGORY_URL = "https://anjoria.com/category/literature/%e0%a4%b8%e0%a4%82%e0%a4%b8%e0%a5%8d%e0%a4%ae%e0%a4%b0%e0%a4%a3/"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AcademicScraper/1.0 (NLP research, fair-use)"}
OUT_DIR = Path("/local/mnt/workspace/khitesh/MS/lma-project/bhojpuri/data/manual")
OUT_TXT = OUT_DIR / "scraped_anjoria_sansmarana.txt"
OUT_PROGRESS = OUT_DIR / "scraped_anjoria_sansmarana_progress.json"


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


def get_article_links(session):
    """Walk all paginated pages of the category and collect article URLs."""
    links = []
    page_url = CATEGORY_URL
    seen_pages = set()
    while page_url:
        if page_url in seen_pages:
            break
        seen_pages.add(page_url)
        try:
            r = session.get(page_url, timeout=20)
            r.raise_for_status()
        except Exception as e:
            print(f"  Error fetching category page {page_url}: {e}")
            break
        soup = BeautifulSoup(r.text, "html.parser")
        # Article links — WordPress typically uses <h2 class="entry-title"> or <article> links
        for a in soup.select("article a[rel='bookmark'], h2.entry-title a, h3.entry-title a, .post-title a"):
            href = a.get("href", "")
            if href and href not in links:
                links.append(href)
        # Next page
        next_a = soup.select_one("a.next.page-numbers, .nav-previous a, a[rel='next']")
        page_url = next_a["href"] if next_a else None
        time.sleep(1)
    return links


def scrape_article(session, url):
    """Fetch and extract the main text of a single article."""
    try:
        r = session.get(url, timeout=20)
        r.raise_for_status()
    except Exception as e:
        print(f"  Error fetching {url}: {e}")
        return None
    soup = BeautifulSoup(r.text, "html.parser")
    # Get title
    title_tag = soup.find("h1", class_=re.compile(r"entry-title|post-title")) or soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else ""
    # Get article body
    content_div = (
        soup.find("div", class_="et_pb_post_content")
        or soup.find("div", class_=re.compile(r"entry-content|post-content|article-body"))
        or soup.find("article")
    )
    if not content_div:
        return None
    # Remove unwanted elements
    for tag in content_div.select("script, style, nav, .sharedaddy, .jp-relatedposts, .wpcnt, figure, iframe"):
        tag.decompose()
    paragraphs = []
    for el in content_div.find_all(["p", "h2", "h3", "h4", "blockquote"]):
        t = el.get_text(separator=" ").strip()
        if t:
            paragraphs.append(t)
    body = "\n\n".join(paragraphs)
    if not body:
        return None
    full = f"{title}\n\n{body}" if title else body
    full = clean_text(full)
    return full


def main():
    session = requests.Session()
    session.headers.update(HEADERS)

    # Load existing progress
    visited = set()
    docs = []
    if OUT_PROGRESS.exists():
        prog = json.loads(OUT_PROGRESS.read_text(encoding="utf-8"))
        visited = set(prog.get("visited", []))
        print(f"Resuming: {len(visited)} already visited")
    if OUT_TXT.exists():
        existing = OUT_TXT.read_text(encoding="utf-8").strip()
        if existing:
            docs = existing.split("\n\n---\n\n")

    print(f"Collecting article links from: {CATEGORY_URL}")
    links = get_article_links(session)
    print(f"Found {len(links)} article links")

    new_docs = []
    for i, url in enumerate(links):
        if url in visited:
            print(f"  Skip (visited): {url}")
            continue
        print(f"  [{i+1}/{len(links)}] Scraping: {url}")
        text = scrape_article(session, url)
        visited.add(url)
        if text and len(text) > 100 and devanagari_ratio(text) >= 0.20:
            new_docs.append(text)
            print(f"    OK: {len(text)} chars, dev_ratio={devanagari_ratio(text):.2f}")
        else:
            print(f"    Skipped (low Devanagari or short)")
        time.sleep(1.2)

    all_docs = docs + new_docs
    combined = "\n\n---\n\n".join(all_docs)
    OUT_TXT.write_text(combined, encoding="utf-8")

    progress = {
        "visited": sorted(visited),
        "doc_count": len(all_docs),
        "char_count": len(combined),
        "source_name": "anjoria_sansmarana",
        "source_url": CATEGORY_URL,
        "collection_method": "html_scraping",
        "licence": "all-rights-reserved",
        "permission_notes": "academic fair-use collection for NLP research",
        "estimated_tokens": len(combined) // 3,
    }
    OUT_PROGRESS.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDone: {len(all_docs)} docs ({len(new_docs)} new), {len(combined):,} chars")
    print(f"Saved to: {OUT_TXT}")


if __name__ == "__main__":
    main()
