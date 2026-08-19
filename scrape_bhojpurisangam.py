#!/usr/bin/env python3
import os
import re
import time
import hashlib
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
from tqdm import tqdm

BASE_URL = "https://bhojpurisangam.com/"
START_URLS = [
    "https://bhojpurisangam.com/category/bhojpuri/",
]

OUT_DIR = "/local/mnt/workspace/khitesh/MS/lma-project/bhojpuri/data/manual"
COMBINED_FILE = os.path.join(OUT_DIR, "bhojpurisangam_all.txt")
URL_LIST_FILE = os.path.join(OUT_DIR, "bhojpurisangam_urls.txt")

REQUEST_DELAY_SEC = 1.0
TIMEOUT = 30
MAX_PAGES = 10000

HEADERS = {
    "User-Agent": "Mozilla/5.0 corpus-research-bot/1.0; respectful academic crawl"
}

os.makedirs(OUT_DIR, exist_ok=True)


def setup_robots():
    rp = RobotFileParser()
    rp.set_url(urljoin(BASE_URL, "robots.txt"))
    try:
        rp.read()
    except Exception:
        pass
    return rp


ROBOTS = setup_robots()


def allowed(url):
    try:
        return ROBOTS.can_fetch(HEADERS["User-Agent"], url)
    except Exception:
        return True


def fetch(url):
    if not allowed(url):
        print(f"[SKIP robots] {url}")
        return None

    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code != 200:
            print(f"[SKIP {r.status_code}] {url}")
            return None
        if "text/html" not in r.headers.get("content-type", ""):
            return None
        return r.text
    except Exception as e:
        print(f"[ERR] {url}: {e}")
        return None


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\xa0", " ")
    text = text.strip()

    # Keep mostly Devanagari/Hindi/Bhojpuri text, punctuation, digits and spaces.
    # This removes menu junk, CSS, latin slugs, scripts, etc.
    text = re.sub(r"[^\u0900-\u097F0-9\s।॥,.!?;:'\"()\-–—]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def is_probably_article(url):
    path = urlparse(url).path.strip("/")

    if not path:
        return False

    bad_parts = [
        "category",
        "tag",
        "author",
        "about-us",
        "privacy-policy",
        "terms-condtions",
        "contact-us",
        "video",
        "emagazine",
        "wp-content",
        "feed",
        "page",
    ]

    if any(part in path for part in bad_parts):
        return False

    return True


def normalize_url(url):
    url = url.split("#")[0].split("?")[0]
    if url.endswith("/"):
        return url
    return url + "/"


def extract_links(html, current_url):
    soup = BeautifulSoup(html, "lxml")
    links = set()

    for a in soup.find_all("a", href=True):
        link = normalize_url(urljoin(current_url, a["href"]))

        if not link.startswith(BASE_URL):
            continue

        # Avoid media/files
        if re.search(r"\.(jpg|jpeg|png|gif|webp|pdf|mp4|mp3|zip)$", link, re.I):
            continue

        links.add(link)

    return links


def extract_article_text(html):
    soup = BeautifulSoup(html, "lxml")

    for bad in soup(["script", "style", "noscript", "iframe", "svg", "form"]):
        bad.decompose()

    # Prefer WordPress article body selectors
    candidates = []

    selectors = [
        "article",
        ".entry-content",
        ".post-content",
        ".td-post-content",
        ".content",
        "main",
    ]

    for sel in selectors:
        for node in soup.select(sel):
            txt = node.get_text(" ", strip=True)
            txt = clean_text(txt)
            if len(txt) > 200:
                candidates.append(txt)

    if candidates:
        return max(candidates, key=len)

    txt = soup.get_text(" ", strip=True)
    return clean_text(txt)


def make_filename(url, idx):
    path = urlparse(url).path.strip("/")
    if not path:
        slug = "home"
    else:
        slug = path.split("/")[-1]

    slug = slug[:80]
    slug = re.sub(r"[^\w\u0900-\u097F\-]+", "_", slug)
    h = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]

    return f"bhojpurisangam_{idx:05d}_{slug}_{h}.txt"


def crawl():
    visited = set()
    queued = []
    article_urls = []

    for u in START_URLS:
        queued.append(normalize_url(u))

    pbar = tqdm(total=MAX_PAGES, desc="Crawling pages")

    while queued and len(visited) < MAX_PAGES:
        url = queued.pop(0)
        url = normalize_url(url)

        if url in visited:
            continue

        visited.add(url)
        pbar.update(1)

        html = fetch(url)
        time.sleep(REQUEST_DELAY_SEC)

        if not html:
            continue

        links = extract_links(html, url)

        for link in links:
            if link not in visited and link not in queued:
                # Keep crawl constrained to Bhojpuri category and discovered articles
                if "/category/bhojpuri/" in link or is_probably_article(link):
                    queued.append(link)

        if is_probably_article(url):
            article_urls.append(url)

    pbar.close()
    return sorted(set(article_urls))


def save_articles(article_urls):
    combined_parts = []

    with open(URL_LIST_FILE, "w", encoding="utf-8") as uf:
        for u in article_urls:
            uf.write(u + "\n")

    for idx, url in enumerate(tqdm(article_urls, desc="Saving article txt"), start=1):
        html = fetch(url)
        time.sleep(REQUEST_DELAY_SEC)

        if not html:
            continue

        text = extract_article_text(html)

        # Skip very small pages/noisy pages
        if len(text) < 300:
            continue

        fname = make_filename(url, idx)
        fpath = os.path.join(OUT_DIR, fname)

        with open(fpath, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")

        combined_parts.append(text)

    with open(COMBINED_FILE, "w", encoding="utf-8") as cf:
        for txt in combined_parts:
            cf.write(txt)
            cf.write("\n\n")

    print("\nDone")
    print(f"Output dir     : {OUT_DIR}")
    print(f"Combined file  : {COMBINED_FILE}")
    print(f"URL list file  : {URL_LIST_FILE}")
    print(f"Saved articles : {len(combined_parts)}")


if __name__ == "__main__":
    urls = crawl()
    print(f"Discovered article-like URLs: {len(urls)}")
    save_articles(urls)
