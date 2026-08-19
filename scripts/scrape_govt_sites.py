#!/usr/bin/env python3
"""
Scrape Hindi text from Indian Government websites.
Focus on HIGH VOLUME — PIB press releases (sequential PRID iteration),
PM India speeches, Parliament transcripts, and state government portals.

Target: 1+ GB of Hindi Devanagari text for LM training.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
from bs4 import BeautifulSoup
import time
import os
import re
import random
import unicodedata
from urllib.parse import urljoin, urlparse
from pathlib import Path

# ── Configuration ────────────────────────────────────────────────────────────
OUTDIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
PIB_FILE = os.path.join(OUTDIR, "manual_hindi_pib.txt")
PM_FILE = os.path.join(OUTDIR, "manual_hindi_pm_speeches.txt")
PARLIAMENT_FILE = os.path.join(OUTDIR, "manual_hindi_parliament.txt")
STATE_FILE = os.path.join(OUTDIR, "manual_hindi_state_govt.txt")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; research bot)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.9,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}

TIMEOUT = 20
MIN_CHARS = 200
DEVA_THRESHOLD = 0.40
DELAY_RANGE = (1.0, 2.0)  # 1-2 sec between requests

# ── Helper Functions ─────────────────────────────────────────────────────────

def is_devanagari(c):
    """Check if character is Devanagari."""
    return 'ऀ' <= c <= 'ॿ'


def devanagari_ratio(text):
    """Calculate ratio of Devanagari characters among all alphabetic chars."""
    if not text:
        return 0.0
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return 0.0
    deva_count = sum(1 for c in alpha_chars if is_devanagari(c))
    return deva_count / len(alpha_chars)


def clean_text(text):
    """Normalize and clean extracted text."""
    text = unicodedata.normalize('NFC', text)
    # Collapse multiple spaces/newlines
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_body_text(soup):
    """Extract text from the main body, stripping nav/footer/sidebars."""
    # Remove non-content elements
    for tag in soup(['script', 'style', 'nav', 'footer', 'header',
                     'form', 'iframe', 'noscript', 'aside', 'meta',
                     'link', 'button', 'input', 'select']):
        tag.decompose()

    # Try to find the main content area
    main_content = (
        soup.find('article') or
        soup.find('div', class_=re.compile(r'content|article|body|main|text', re.I)) or
        soup.find('div', id=re.compile(r'content|article|body|main|text', re.I)) or
        soup.find('main') or
        soup.body or
        soup
    )

    paragraphs = []
    for tag in main_content.find_all(['p', 'div', 'li', 'h1', 'h2', 'h3', 'h4',
                                       'blockquote', 'td', 'span', 'section']):
        text = clean_text(tag.get_text(separator=' ', strip=True))
        if len(text) >= MIN_CHARS and devanagari_ratio(text) >= DEVA_THRESHOLD:
            paragraphs.append(text)

    # Deduplicate (some nested tags repeat text)
    seen = set()
    unique = []
    for p in paragraphs:
        key = p[:100]
        if key not in seen:
            seen.add(key)
            unique.append(p)

    return unique


def fetch_page(session, url, retries=1):
    """Fetch a URL with retry logic. Returns BeautifulSoup or None."""
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=TIMEOUT, allow_redirects=True)
            if resp.status_code == 200:
                # Try UTF-8 decoding
                try:
                    text = resp.content.decode('utf-8')
                except UnicodeDecodeError:
                    text = resp.text
                return BeautifulSoup(text, 'html.parser')
            elif resp.status_code in (403, 429, 503):
                if attempt < retries:
                    time.sleep(5)
                    continue
                return None
            else:
                return None
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if attempt < retries:
                time.sleep(3)
                continue
            return None
        except Exception:
            return None
    return None


def delay():
    """Sleep between requests."""
    time.sleep(random.uniform(*DELAY_RANGE))


def write_blocks(blocks, filepath, mode='a'):
    """Append text blocks to file."""
    with open(filepath, mode, encoding='utf-8') as f:
        for block in blocks:
            f.write(block.strip() + '\n\n')


def file_size_mb(filepath):
    """Get file size in MB."""
    try:
        return os.path.getsize(filepath) / (1024 * 1024)
    except FileNotFoundError:
        return 0.0


# ── PIB Scraper (HIGH VOLUME — sequential PRID iteration) ────────────────────

def scrape_pib(session):
    """
    Scrape PIB Hindi press releases by iterating PRID numbers.
    PIB PRIDs are sequential. Recent range: 1900000 - 2100000+
    We iterate in chunks across this range.
    """
    print("=" * 70)
    print("SCRAPING PIB HINDI PRESS RELEASES")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0
    failures_in_row = 0
    max_failures_in_row = 50  # Skip if 50 consecutive failures

    # PIB URL patterns for Hindi releases (lang=2 is Hindi)
    base_url = "https://pib.gov.in/PressReleasePage.aspx?PRID={prid}"
    # Also try the Hindi-specific URL pattern
    hindi_url = "https://pib.gov.in/PressReleseDetailm.aspx?PRID={prid}"

    # PRID ranges to cover (recent years have PRIDs from ~1800000 to ~2100000)
    # Let's sweep through a wide range
    prid_ranges = [
        (2050000, 2120000, 1),   # Most recent (2024-2025)
        (1950000, 2050000, 2),   # Recent (2023-2024)
        (1850000, 1950000, 3),   # 2022-2023
        (1750000, 1850000, 4),   # 2021-2022
        (1650000, 1750000, 5),   # 2020-2021
        (1550000, 1650000, 7),   # 2019-2020
        (1450000, 1550000, 10),  # 2018-2019
    ]

    for range_start, range_end, step in prid_ranges:
        print(f"\n--- PIB range {range_start} to {range_end} (step={step}) ---")
        failures_in_row = 0

        for prid in range(range_start, range_end, step):
            if failures_in_row >= max_failures_in_row:
                print(f"  [SKIP RANGE] {max_failures_in_row} consecutive failures, moving to next range")
                break

            url = base_url.format(prid=prid)
            soup = fetch_page(session, url)
            delay()

            if soup is None:
                failures_in_row += 1
                continue

            blocks = extract_body_text(soup)

            if not blocks:
                # Try alternate URL pattern
                url2 = hindi_url.format(prid=prid)
                soup2 = fetch_page(session, url2)
                delay()
                if soup2:
                    blocks = extract_body_text(soup2)

            if blocks:
                write_blocks(blocks, PIB_FILE)
                total_blocks += len(blocks)
                total_pages += 1
                failures_in_row = 0
            else:
                failures_in_row += 1

            if total_pages % 50 == 0 and total_pages > 0:
                size = file_size_mb(PIB_FILE)
                print(f"  [PIB progress] Pages: {total_pages}, Blocks: {total_blocks}, "
                      f"File: {size:.1f} MB, PRID: {prid}")

    size = file_size_mb(PIB_FILE)
    print(f"\n[PIB DONE] Total pages: {total_pages}, blocks: {total_blocks}, "
          f"file size: {size:.1f} MB")
    return total_pages, total_blocks


# ── PIB Archive Pages ─────────────────────────────────────────────────────────

def scrape_pib_archives(session):
    """
    Scrape PIB archives by date — they have daily pages listing all releases.
    """
    print("\n" + "=" * 70)
    print("SCRAPING PIB ARCHIVES (DATE-BASED)")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0

    # PIB archive URLs by date (format: dd/mm/yyyy)
    # Cover 2020 to 2025
    import datetime
    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2025, 8, 1)
    delta = datetime.timedelta(days=1)

    current = start_date
    while current <= end_date:
        date_str = current.strftime("%d/%m/%Y")
        # PIB date-based archive
        url = f"https://pib.gov.in/allRel.aspx?lang=2&dt={date_str}"
        soup = fetch_page(session, url)
        delay()

        if soup:
            # Get all press release links from this page
            links = []
            for a in soup.find_all('a', href=True):
                href = a['href']
                if 'PRID' in href or 'PressReles' in href or 'PressRelease' in href:
                    full_url = urljoin(url, href)
                    if 'lang=2' in full_url or 'lang=2' not in full_url:
                        links.append(full_url)

            # Visit each release
            for link in links[:30]:  # Cap per day to avoid being too slow
                page_soup = fetch_page(session, link)
                delay()
                if page_soup:
                    blocks = extract_body_text(page_soup)
                    if blocks:
                        write_blocks(blocks, PIB_FILE)
                        total_blocks += len(blocks)
                        total_pages += 1

        # Move to next day (skip weekends for speed — fewer releases)
        current += delta
        if current.weekday() >= 5:  # Skip sat/sun
            current += datetime.timedelta(days=(7 - current.weekday()))

        if total_pages % 50 == 0 and total_pages > 0:
            size = file_size_mb(PIB_FILE)
            print(f"  [PIB archives] Pages: {total_pages}, Blocks: {total_blocks}, "
                  f"File: {size:.1f} MB, Date: {current}")

    size = file_size_mb(PIB_FILE)
    print(f"\n[PIB ARCHIVES DONE] Pages: {total_pages}, blocks: {total_blocks}, "
          f"file size: {size:.1f} MB")
    return total_pages, total_blocks


# ── PM India Speeches ─────────────────────────────────────────────────────────

def scrape_pm_india(session):
    """
    Scrape PM India Hindi speeches — Mann Ki Baat, addresses, etc.
    """
    print("\n" + "=" * 70)
    print("SCRAPING PM INDIA (SPEECHES / MANN KI BAAT)")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0

    # PM India Hindi pages
    seed_urls = [
        "https://www.pmindia.gov.in/hi/",
        "https://www.pmindia.gov.in/hi/news_updates/",
        "https://www.pmindia.gov.in/hi/mann-ki-baat/",
    ]

    # First crawl seed pages for links
    all_links = set()
    for seed in seed_urls:
        soup = fetch_page(session, seed)
        delay()
        if soup:
            for a in soup.find_all('a', href=True):
                href = a['href']
                full = urljoin(seed, href)
                if 'pmindia.gov.in/hi/' in full:
                    all_links.add(full)

    print(f"  Found {len(all_links)} links from seeds")

    # Try paginated news updates
    for page in range(1, 200):
        url = f"https://www.pmindia.gov.in/hi/news_updates/page/{page}/"
        soup = fetch_page(session, url)
        delay()
        if soup is None:
            break
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin(url, href)
            if 'pmindia.gov.in/hi/' in full and full not in all_links:
                all_links.add(full)
        if page % 20 == 0:
            print(f"  [PM pagination] Page {page}, total links: {len(all_links)}")

    # Also try Mann Ki Baat specific pages
    for ep in range(1, 120):
        mkb_url = f"https://www.pmindia.gov.in/hi/mann-ki-baat/mann-ki-baat-episode-{ep}/"
        all_links.add(mkb_url)

    print(f"  Total PM India links to visit: {len(all_links)}")

    # Visit each link
    for i, link in enumerate(sorted(all_links)):
        soup = fetch_page(session, link)
        delay()
        if soup:
            blocks = extract_body_text(soup)
            if blocks:
                write_blocks(blocks, PM_FILE)
                total_blocks += len(blocks)
                total_pages += 1

        if (i + 1) % 50 == 0:
            size = file_size_mb(PM_FILE)
            print(f"  [PM India] Visited: {i+1}/{len(all_links)}, "
                  f"Pages with content: {total_pages}, Blocks: {total_blocks}, "
                  f"File: {size:.1f} MB")

    size = file_size_mb(PM_FILE)
    print(f"\n[PM INDIA DONE] Pages: {total_pages}, blocks: {total_blocks}, "
          f"file size: {size:.1f} MB")
    return total_pages, total_blocks


# ── Parliament (Lok Sabha + Rajya Sabha) ──────────────────────────────────────

def scrape_parliament(session):
    """
    Scrape Hindi content from Parliament websites.
    """
    print("\n" + "=" * 70)
    print("SCRAPING PARLIAMENT (LOK SABHA + RAJYA SABHA)")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0

    # Lok Sabha seeds
    loksabha_seeds = [
        "https://loksabha.nic.in/",
        "https://loksabha.nic.in/Questions/Questionlist.aspx",
        "https://eparlib.nic.in/",
        "https://eparlib.nic.in/handle/123456789/1",
    ]

    # Rajya Sabha seeds
    rajyasabha_seeds = [
        "https://rajyasabha.nic.in/",
        "https://rajyasabha.nic.in/rsnew/hindi/hindi.asp",
        "https://rajyasabha.nic.in/rsnew/Questions/QList.aspx",
        "https://rajyasabha.nic.in/rsnew/book/hindi_book.asp",
        "https://rajyasabha.nic.in/rsnew/publication_list/Hindi_publications.asp",
    ]

    # Sansad TV (Parliament TV) — transcripts
    sansad_seeds = [
        "https://sansadtv.nic.in/",
        "https://sansadtv.nic.in/hindi",
    ]

    all_seeds = loksabha_seeds + rajyasabha_seeds + sansad_seeds

    # Crawl all seeds
    visited = set()
    queue = list(all_seeds)
    max_pages = 500

    while queue and total_pages < max_pages:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        soup = fetch_page(session, url)
        delay()
        if soup is None:
            continue

        blocks = extract_body_text(soup)
        if blocks:
            write_blocks(blocks, PARLIAMENT_FILE)
            total_blocks += len(blocks)
            total_pages += 1

        # Collect new links
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin(url, href)
            parsed = urlparse(full)
            # Only follow parliament-related domains
            if any(d in parsed.netloc for d in ['loksabha.nic.in', 'rajyasabha.nic.in',
                                                  'eparlib.nic.in', 'sansadtv.nic.in']):
                if full not in visited:
                    queue.append(full)

        if total_pages % 50 == 0 and total_pages > 0:
            size = file_size_mb(PARLIAMENT_FILE)
            print(f"  [Parliament] Pages: {total_pages}, Blocks: {total_blocks}, "
                  f"File: {size:.1f} MB")

    size = file_size_mb(PARLIAMENT_FILE)
    print(f"\n[PARLIAMENT DONE] Pages: {total_pages}, blocks: {total_blocks}, "
          f"file size: {size:.1f} MB")
    return total_pages, total_blocks


# ── State Government Portals ─────────────────────────────────────────────────

def scrape_state_govts(session):
    """
    Scrape Hindi content from major Hindi-speaking state government portals.
    """
    print("\n" + "=" * 70)
    print("SCRAPING STATE GOVERNMENT PORTALS")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0

    states = {
        "UP": [
            "https://up.gov.in/",
            "https://up.gov.in/hi",
            "https://information.up.gov.in/",
            "https://upprd.up.gov.in/",  # Public relations
            "https://uppolice.gov.in/hi",
        ],
        "MP": [
            "https://www.mp.gov.in/",
            "https://www.mp.gov.in/hi",
            "https://mpinfo.org/",
            "https://mpinfo.org/News",
        ],
        "Rajasthan": [
            "https://www.rajasthan.gov.in/",
            "https://dipr.rajasthan.gov.in/",  # Dept of Information
            "https://dipr.rajasthan.gov.in/press-release",
        ],
        "Bihar": [
            "https://state.bihar.gov.in/",
            "https://state.bihar.gov.in/main/CitizenHome.html",
            "https://ipr.bihar.gov.in/",  # Information & Public Relations
        ],
        "CG": [
            "https://www.cgstate.gov.in/",
            "https://dprcg.gov.in/",  # Directorate of Public Relations
        ],
        "Jharkhand": [
            "https://www.jharkhand.gov.in/",
            "https://www.jharkhand.gov.in/hi",
        ],
        "Uttarakhand": [
            "https://uk.gov.in/",
            "https://information.uk.gov.in/",
        ],
        "Haryana": [
            "https://haryana.gov.in/",
            "https://www.haryana.gov.in/hi/",
        ],
    }

    for state_name, seeds in states.items():
        print(f"\n--- {state_name} ---")
        state_blocks = 0
        visited = set()
        queue = list(seeds)
        max_per_state = 150

        pages_this_state = 0
        while queue and pages_this_state < max_per_state:
            url = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)

            soup = fetch_page(session, url)
            delay()
            if soup is None:
                continue

            blocks = extract_body_text(soup)
            if blocks:
                write_blocks(blocks, STATE_FILE)
                total_blocks += len(blocks)
                state_blocks += len(blocks)
                total_pages += 1
                pages_this_state += 1

            # Collect links (stay on same domain)
            parsed_seed = urlparse(url)
            for a in soup.find_all('a', href=True):
                href = a['href']
                full = urljoin(url, href)
                parsed = urlparse(full)
                # Stay on same-ish domain
                if (parsed.netloc == parsed_seed.netloc or
                    any(s in parsed.netloc for s in [state_name.lower(), 'gov.in'])):
                    if full not in visited and len(queue) < 1000:
                        queue.append(full)

            if pages_this_state % 50 == 0 and pages_this_state > 0:
                print(f"  [{state_name}] Pages: {pages_this_state}, Blocks: {state_blocks}")

        print(f"  [{state_name} DONE] Pages: {pages_this_state}, Blocks: {state_blocks}")

    size = file_size_mb(STATE_FILE)
    print(f"\n[STATE GOVTS DONE] Total pages: {total_pages}, blocks: {total_blocks}, "
          f"file size: {size:.1f} MB")
    return total_pages, total_blocks


# ── Additional PIB: Ministry-wise pages ───────────────────────────────────────

def scrape_pib_ministries(session):
    """
    PIB organizes content by ministry. Iterate through ministry IDs.
    """
    print("\n" + "=" * 70)
    print("SCRAPING PIB BY MINISTRY")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0

    # Ministry IDs (PIB uses numeric IDs for ministries)
    # Known range: 1-80+
    for ministry_id in range(1, 80):
        # Get Hindi releases for this ministry
        url = f"https://pib.gov.in/indexd.aspx?lang=2&MinistryId={ministry_id}"
        soup = fetch_page(session, url)
        delay()
        if soup is None:
            continue

        # Extract links from ministry page
        links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            if 'PRID' in href or 'PressReles' in href:
                full = urljoin(url, href)
                links.append(full)

        if not links:
            continue

        print(f"  [Ministry {ministry_id}] Found {len(links)} release links")

        # Visit releases (cap at 50 per ministry to keep it moving)
        for link in links[:50]:
            page_soup = fetch_page(session, link)
            delay()
            if page_soup:
                blocks = extract_body_text(page_soup)
                if blocks:
                    write_blocks(blocks, PIB_FILE)
                    total_blocks += len(blocks)
                    total_pages += 1

        if total_pages % 50 == 0 and total_pages > 0:
            size = file_size_mb(PIB_FILE)
            print(f"  [PIB ministries] Pages: {total_pages}, Blocks: {total_blocks}, "
                  f"File: {size:.1f} MB")

    size = file_size_mb(PIB_FILE)
    print(f"\n[PIB MINISTRIES DONE] Pages: {total_pages}, blocks: {total_blocks}, "
          f"file size: {size:.1f} MB")
    return total_pages, total_blocks


# ── MyGov.in ──────────────────────────────────────────────────────────────────

def scrape_mygov(session):
    """Scrape MyGov Hindi blogs and articles."""
    print("\n" + "=" * 70)
    print("SCRAPING MYGOV.IN HINDI")
    print("=" * 70)

    total_blocks = 0
    total_pages = 0

    # MyGov paginated blog listing
    all_links = set()
    for page in range(0, 100):
        url = f"https://www.mygov.in/hi/blog/?page={page}"
        soup = fetch_page(session, url)
        delay()
        if soup is None:
            break
        new_links = 0
        for a in soup.find_all('a', href=True):
            href = a['href']
            full = urljoin(url, href)
            if 'mygov.in/hi/' in full and full not in all_links:
                all_links.add(full)
                new_links += 1
        if new_links == 0:
            break
        if page % 20 == 0:
            print(f"  [MyGov pagination] Page {page}, links: {len(all_links)}")

    # Also try task/group/editorial pages
    extra_seeds = [
        "https://www.mygov.in/hi/task/",
        "https://www.mygov.in/hi/group-issue/",
        "https://www.mygov.in/hi/editorial/",
    ]
    for seed in extra_seeds:
        for page in range(0, 30):
            url = f"{seed}?page={page}"
            soup = fetch_page(session, url)
            delay()
            if soup is None:
                break
            for a in soup.find_all('a', href=True):
                href = a['href']
                full = urljoin(url, href)
                if 'mygov.in/hi/' in full:
                    all_links.add(full)

    print(f"  Total MyGov links: {len(all_links)}")

    for i, link in enumerate(sorted(all_links)):
        soup = fetch_page(session, link)
        delay()
        if soup:
            blocks = extract_body_text(soup)
            if blocks:
                write_blocks(blocks, STATE_FILE)  # Append to state/misc file
                total_blocks += len(blocks)
                total_pages += 1
        if (i + 1) % 50 == 0:
            print(f"  [MyGov] Visited: {i+1}/{len(all_links)}, "
                  f"Pages: {total_pages}, Blocks: {total_blocks}")

    print(f"\n[MYGOV DONE] Pages: {total_pages}, blocks: {total_blocks}")
    return total_pages, total_blocks


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("GOVERNMENT HINDI TEXT SCRAPER")
    print("Target: Maximum Hindi Devanagari text from government sources")
    print("=" * 70)

    # Create output directory
    os.makedirs(OUTDIR, exist_ok=True)

    # Initialize files (don't overwrite existing — append)
    for f in [PIB_FILE, PM_FILE, PARLIAMENT_FILE, STATE_FILE]:
        if not os.path.exists(f):
            open(f, 'w').close()

    session = requests.Session()
    session.headers.update(HEADERS)

    results = {}

    # 1. PIB — highest volume source
    try:
        pages, blocks = scrape_pib(session)
        results['pib_direct'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in PIB direct] {e}")

    # 2. PIB by Ministry
    try:
        pages, blocks = scrape_pib_ministries(session)
        results['pib_ministries'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in PIB ministries] {e}")

    # 3. PIB Archives (date-based)
    try:
        pages, blocks = scrape_pib_archives(session)
        results['pib_archives'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in PIB archives] {e}")

    # 4. PM India
    try:
        pages, blocks = scrape_pm_india(session)
        results['pm_india'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in PM India] {e}")

    # 5. Parliament
    try:
        pages, blocks = scrape_parliament(session)
        results['parliament'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in Parliament] {e}")

    # 6. State Governments
    try:
        pages, blocks = scrape_state_govts(session)
        results['state_govts'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in State Govts] {e}")

    # 7. MyGov
    try:
        pages, blocks = scrape_mygov(session)
        results['mygov'] = (pages, blocks)
    except Exception as e:
        print(f"[ERROR in MyGov] {e}")

    # ── Final Report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)

    for source, (pages, blocks) in results.items():
        print(f"  {source:20s}: {pages:5d} pages, {blocks:6d} blocks")

    print("\nOutput file sizes:")
    for f in [PIB_FILE, PM_FILE, PARLIAMENT_FILE, STATE_FILE]:
        size = file_size_mb(f)
        print(f"  {os.path.basename(f):40s}: {size:8.1f} MB")

    total_size = sum(file_size_mb(f) for f in [PIB_FILE, PM_FILE, PARLIAMENT_FILE, STATE_FILE])
    print(f"\n  TOTAL NEW DATA: {total_size:.1f} MB")
    print("=" * 70)


if __name__ == "__main__":
    main()
