"""
Scraper for jogira.com — Bhojpuri literary/cultural site.
Pulls all article URLs from sitemaps, extracts main text, saves to manual/.
"""
import sys, os, time, re, json, hashlib
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import requests
from bs4 import BeautifulSoup

OUT_FILE    = "/local/mnt/workspace/khitesh/MS/lma-project/bhojpuri/data/manual/scraped_jogira.txt"
PROGRESS    = "/local/mnt/workspace/khitesh/MS/lma-project/bhojpuri/data/manual/scraped_jogira_progress.json"
SITEMAP_IDX = "https://jogira.com/sitemap_index.xml"
DELAY       = 1.0  # seconds between requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def fetch(url, retries=3):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            return r.text
        except Exception as e:
            if i == retries - 1:
                print(f"  FAILED {url}: {e}")
                return None
            time.sleep(2 ** i)

def get_all_urls():
    """Collect all post URLs from all sitemaps."""
    idx_xml = fetch(SITEMAP_IDX)
    if not idx_xml:
        return []
    sitemap_urls = re.findall(r'<loc>(https://jogira\.com/post-sitemap\d+\.xml)</loc>', idx_xml)
    print(f"Found {len(sitemap_urls)} sitemaps")
    all_urls = []
    for sm_url in sitemap_urls:
        xml = fetch(sm_url)
        if not xml:
            continue
        urls = re.findall(r'<loc>(https://jogira\.com/[^<]+)</loc>', xml)
        all_urls.extend(urls)
        print(f"  {sm_url}: {len(urls)} URLs")
        time.sleep(0.3)
    return all_urls

def extract_text(html, url):
    """Extract main article text from a jogira.com page."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove nav, header, footer, sidebar, ads, comments
    for tag in soup.find_all(['nav', 'header', 'footer', 'script', 'style',
                               'noscript', 'iframe', 'form']):
        tag.decompose()
    for el in soup.find_all(class_=re.compile(
            r'sidebar|widget|comment|footer|header|nav|menu|sharing|share-|'
            r'related|social|breadcrumb|author-bio|pagination', re.I)):
        el.decompose()

    # Try jogira-specific class first, then generic fallbacks
    content = (
        soup.find('div', class_=re.compile(r'td-post-content|entry-content|post-content|article-content', re.I))
        or soup.find('div', class_=re.compile(r'td-ss-main-content|td-main-content', re.I))
        or soup.find('article')
        or soup.find('main')
    )
    if not content:
        return None

    # Get title
    title_tag = soup.find(['h1', 'h2'], class_=re.compile(r'entry-title|post-title', re.I)) \
                or soup.find('h1')
    title = title_tag.get_text(strip=True) if title_tag else ""

    paragraphs = []
    if title:
        paragraphs.append(title)

    for el in content.find_all(['p', 'h2', 'h3', 'h4', 'li', 'blockquote']):
        text = el.get_text(separator=' ', strip=True)
        # Keep lines with Devanagari (≥15% Devanagari chars) or reasonable length
        deva = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
        if deva > 0 or (len(text) > 40 and not re.search(r'(copyright|©|cookie|privacy|terms)', text, re.I)):
            paragraphs.append(text)

    text = '\n'.join(paragraphs).strip()
    # Require at least some Devanagari
    deva_total = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    if deva_total < 20:
        return None
    return text

def load_progress():
    if os.path.exists(PROGRESS):
        with open(PROGRESS) as f:
            return json.load(f)
    return {"done": [], "failed": [], "written": 0}

def save_progress(p):
    with open(PROGRESS, 'w') as f:
        json.dump(p, f)

def main():
    progress = load_progress()
    done_set = set(progress["done"] + progress["failed"])

    # Use cached URL list if available (avoids re-fetching sitemaps)
    if progress.get("all_urls"):
        all_urls = progress["all_urls"]
        print(f"Using cached URL list: {len(all_urls)} URLs")
    else:
        print("Collecting URLs from sitemaps...")
        all_urls = get_all_urls()
        progress["all_urls"] = all_urls
        print(f"Total URLs: {len(all_urls)}")

    pending = [u for u in all_urls if u not in done_set]
    print(f"Already done: {len(done_set)}, Pending: {len(pending)}")

    with open(OUT_FILE, 'a', encoding='utf-8') as out:
        for i, url in enumerate(pending):
            html = fetch(url)
            if not html:
                progress["failed"].append(url)
                save_progress(progress)
                time.sleep(DELAY)
                continue

            text = extract_text(html, url)
            if text:
                out.write(text + "\n\n")
                out.flush()
                progress["written"] += 1
                print(f"  WROTE [{i+1}] {url.split('/')[-2][:50]} ({len(text)} chars)", flush=True)

            progress["done"].append(url)

            if (i + 1) % 10 == 0:
                save_progress(progress)
                print(f"  CHECKPOINT [{i+1}/{len(pending)}] written={progress['written']} failed={len(progress['failed'])}", flush=True)

            time.sleep(DELAY)

    save_progress(progress)
    print(f"\nDone. Written: {progress['written']} articles")
    print(f"Failed: {len(progress['failed'])}")
    if os.path.exists(OUT_FILE):
        print(f"File size: {os.path.getsize(OUT_FILE)/1e6:.1f} MB")

if __name__ == "__main__":
    main()
