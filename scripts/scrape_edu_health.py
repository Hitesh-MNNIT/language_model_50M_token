#!/usr/bin/env python3
"""
Scrape Hindi text from educational, agriculture, health, railway, and science sources.
Targets: NCERT textbooks, agriculture advisories, health bulletins, railways, Vigyan Prasar, NBT news.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
import time
import re
import os
import json
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, quote
from collections import defaultdict
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
STATS_FILE = os.path.join(OUTPUT_DIR, "manual_edu_health_stats.json")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "hi,en-US;q=0.7,en;q=0.3",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

TIMEOUT = 20
DELAY = 0.5
MIN_CHARS = 200
MIN_DEVA_RATIO = 0.40

session = requests.Session()
session.headers.update(HEADERS)

# ── Helpers ───────────────────────────────────────────────────────────────────

def devanagari_ratio(text):
    if not text:
        return 0.0
    deva = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    total = sum(1 for c in text if not c.isspace())
    return deva / max(total, 1)

def clean_text(text):
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        line = line.strip()
        if line:
            cleaned.append(line)
    return '\n'.join(cleaned)

def fetch(url, timeout=TIMEOUT):
    try:
        r = session.get(url, timeout=timeout, allow_redirects=True, verify=False)
        r.raise_for_status()
        # Try to detect encoding
        if r.encoding and r.encoding.lower() == 'iso-8859-1':
            r.encoding = r.apparent_encoding
        return r
    except Exception as e:
        return None

def extract_text(html, min_ratio=MIN_DEVA_RATIO, min_len=MIN_CHARS):
    """Extract Hindi text from HTML, filtering by Devanagari ratio."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer",
                     "noscript", "form", "button", "aside", "iframe"]):
        tag.decompose()

    # Try article/main content first
    content = soup.find('article') or soup.find('main') or soup.find(class_=re.compile(r'content|article|post|entry|story'))
    if content:
        text = clean_text(content.get_text(separator='\n'))
    else:
        text = clean_text(soup.get_text(separator='\n'))

    if len(text) >= min_len and devanagari_ratio(text) >= min_ratio:
        return text
    return None

def extract_paragraphs(html, min_ratio=MIN_DEVA_RATIO, min_len=MIN_CHARS):
    """Extract text paragraph by paragraph, more selective."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        tag.decompose()

    paragraphs = []
    for p in soup.find_all(['p', 'div', 'td', 'li', 'blockquote', 'span']):
        text = p.get_text(separator=' ').strip()
        if len(text) > 50 and devanagari_ratio(text) >= min_ratio:
            paragraphs.append(text)

    combined = '\n\n'.join(paragraphs)
    if len(combined) >= min_len:
        return combined
    return None

def save_docs(docs, filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        for doc in docs:
            f.write(doc.strip() + '\n\n')
    total_chars = sum(len(d) for d in docs)
    print(f"\n  [SAVED] {filename}: {len(docs)} docs, {total_chars:,} chars")
    return total_chars

def get_links(html, base_url, pattern=None):
    """Extract links from HTML, optionally matching a pattern."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all('a', href=True):
        href = urljoin(base_url, a['href'])
        if pattern and not re.search(pattern, href):
            continue
        links.append(href)
    return list(set(links))

# ── NCERT Textbook Scraper ────────────────────────────────────────────────────

def scrape_ncert():
    """Scrape NCERT textbook content in Hindi."""
    print("\n" + "="*60)
    print("  NCERT TEXTBOOKS")
    print("="*60)
    docs = []

    # NCERT textbook subject codes for Hindi medium
    # Format: subject_code=chapter_start-chapter_end
    # Hindi medium subjects across classes
    subject_codes = {
        # Class 6 Hindi
        'fhlh1': 'Hindi Vasant (Class 6)',
        'fhlh2': 'Hindi Durva (Class 6)',
        # Class 7 Hindi
        'ghlh1': 'Hindi Vasant (Class 7)',
        'ghlh2': 'Hindi Durva (Class 7)',
        # Class 8 Hindi
        'hhlh1': 'Hindi Vasant (Class 8)',
        'hhlh2': 'Hindi Durva (Class 8)',
        # Class 9 Hindi
        'ihlh1': 'Hindi Kshitij (Class 9)',
        'ihlh2': 'Hindi Sparsh (Class 9)',
        'ihlh3': 'Hindi Kritika (Class 9)',
        'ihlh4': 'Hindi Sanchayan (Class 9)',
        # Class 10 Hindi
        'jhlh1': 'Hindi Kshitij (Class 10)',
        'jhlh2': 'Hindi Sparsh (Class 10)',
        'jhlh3': 'Hindi Kritika (Class 10)',
        'jhlh4': 'Hindi Sanchayan (Class 10)',
        # Class 11 Hindi
        'khlh1': 'Hindi Aroh (Class 11)',
        'khlh2': 'Hindi Vitan (Class 11)',
        'khlh3': 'Hindi Antara (Class 11)',
        'khlh4': 'Hindi Antra (Class 11)',
        # Class 12 Hindi
        'lhlh1': 'Hindi Aroh (Class 12)',
        'lhlh2': 'Hindi Vitan (Class 12)',
        'lhlh3': 'Hindi Antara (Class 12)',
        'lhlh4': 'Hindi Antra (Class 12)',
        # Hindi medium History
        'fhst1': 'History (Class 6 Hindi)',
        'ghst1': 'History (Class 7 Hindi)',
        'hhst1': 'History (Class 8 Hindi)',
        'ihst1': 'History (Class 9 Hindi)',
        'jhst1': 'History (Class 10 Hindi)',
        # Hindi medium Geography
        'fhgy1': 'Geography (Class 6 Hindi)',
        'ghgy1': 'Geography (Class 7 Hindi)',
        'hhgy1': 'Geography (Class 8 Hindi)',
        'ihgy1': 'Geography (Class 9 Hindi)',
        'jhgy1': 'Geography (Class 10 Hindi)',
        # Hindi medium Science
        'fhsc1': 'Science (Class 6 Hindi)',
        'ghsc1': 'Science (Class 7 Hindi)',
        'hhsc1': 'Science (Class 8 Hindi)',
        'ihsc1': 'Science (Class 9 Hindi)',
        'jhsc1': 'Science (Class 10 Hindi)',
        # Hindi medium Civics/Polity
        'fhss1': 'Civics (Class 6 Hindi)',
        'ghss1': 'Civics (Class 7 Hindi)',
        'hhss1': 'Civics (Class 8 Hindi)',
        'ihss1': 'Civics (Class 9 Hindi)',
        'jhss1': 'Civics (Class 10 Hindi)',
        # Hindi medium Economics
        'ihec1': 'Economics (Class 9 Hindi)',
        'jhec1': 'Economics (Class 10 Hindi)',
        'khec1': 'Economics (Class 11 Hindi)',
        'lhec1': 'Economics (Class 12 Hindi)',
    }

    base_url = "https://ncert.nic.in/textbook.php"

    for code, name in subject_codes.items():
        print(f"\n  Trying {name} ({code})...")
        for ch in range(1, 25):
            url = f"{base_url}?{code}={ch:02d}"
            r = fetch(url)
            if r is None:
                continue

            text = extract_text(r.text, min_len=300)
            if text and len(text) > 500:
                docs.append(f"[{name} - Chapter {ch}]\n{text}")
                print(f"    Ch {ch}: {len(text):,} chars")
            time.sleep(DELAY)

        # Also try the textbook page itself for chapter listings
        url = f"{base_url}?{code}"
        r = fetch(url)
        if r and r.text:
            text = extract_text(r.text, min_len=300)
            if text and len(text) > 500:
                docs.append(f"[{name} - Overview]\n{text}")
        time.sleep(DELAY)

    # Also try NCERT Hindi ebooks/epubs
    epub_base = "https://ncert.nic.in/textbook/textbook.php"
    for code in list(subject_codes.keys())[:10]:
        for ch in range(1, 20):
            url = f"{epub_base}?{code}={ch:02d}"
            r = fetch(url)
            if r is None:
                continue
            text = extract_text(r.text, min_len=300)
            if text and len(text) > 500:
                docs.append(text)
                print(f"    [epub] {code} ch{ch}: {len(text):,} chars")
            time.sleep(DELAY)

    return docs

# ── Agriculture Scraper ───────────────────────────────────────────────────────

def scrape_agriculture():
    """Scrape Hindi agriculture content from multiple sources."""
    print("\n" + "="*60)
    print("  AGRICULTURE / FARMING")
    print("="*60)
    docs = []

    # 1. Kisan Portal / farmer.gov.in
    print("\n  [1] farmer.gov.in...")
    farmer_urls = [
        "https://farmer.gov.in/hi/cropstatewise.aspx",
        "https://farmer.gov.in/hi/Schemes.aspx",
        "https://farmer.gov.in/hi/cropstaticshi.aspx",
    ]
    for url in farmer_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    {url[:60]}: {len(text):,} chars")
        time.sleep(DELAY)

    # 2. ICAR Hindi pages
    print("\n  [2] ICAR (icar.org.in)...")
    icar_urls = [
        "https://icar.org.in/hi",
        "https://icar.org.in/hi/node/6",
        "https://icar.org.in/hi/content/about-us",
        "https://icar.org.in/hi/content/research",
    ]
    for url in icar_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    ICAR: {len(text):,} chars")
        time.sleep(DELAY)

    # 3. Krishi Jagran (Hindi agriculture portal)
    print("\n  [3] Krishi Jagran (krishijagran.com)...")
    krishi_urls = [
        "https://hindi.krishijagran.com/",
        "https://hindi.krishijagran.com/farm-activities/",
        "https://hindi.krishijagran.com/animal-husbandry/",
        "https://hindi.krishijagran.com/agriculture-world/",
        "https://hindi.krishijagran.com/health-lifestyle/",
        "https://hindi.krishijagran.com/agripedia/",
    ]
    visited = set()
    for cat_url in krishi_urls:
        r = fetch(cat_url)
        if r is None:
            continue
        # Get article links
        links = get_links(r.text, cat_url, pattern=r'krishijagran\.com/.+/')
        print(f"    Found {len(links)} links at {cat_url[:50]}")
        for link in links[:50]:
            if link in visited:
                continue
            visited.add(link)
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=300)
                if text and len(text) > 300:
                    docs.append(text)
                    if len(docs) % 10 == 0:
                        print(f"    Agriculture docs: {len(docs)}, latest: {len(text):,} chars")
            time.sleep(DELAY)
            if len(docs) >= 500:
                break
        if len(docs) >= 500:
            break

    # 4. Kisan Suvidha app content
    print("\n  [4] mkisan.gov.in...")
    mkisan_urls = [
        "https://mkisan.gov.in/Hindi/advisorystatewise.aspx",
    ]
    for url in mkisan_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    mkisan: {len(text):,} chars")
        time.sleep(DELAY)

    # 5. Pashudhan Praharee (animal husbandry Hindi)
    print("\n  [5] Pashudhan Praharee...")
    pp_url = "https://www.pashudhanpraharee.com/"
    r = fetch(pp_url)
    if r:
        links = get_links(r.text, pp_url, pattern=r'pashudhanpraharee\.com/\d{4}/')
        print(f"    Found {len(links)} article links")
        for link in links[:100]:
            if link in visited:
                continue
            visited.add(link)
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=300)
                if text:
                    docs.append(text)
            time.sleep(DELAY)

    return docs

# ── Health Scraper ────────────────────────────────────────────────────────────

def scrape_health():
    """Scrape Hindi health content."""
    print("\n" + "="*60)
    print("  HEALTH")
    print("="*60)
    docs = []

    # 1. NHM (National Health Mission)
    print("\n  [1] NHM Hindi...")
    nhm_urls = [
        "https://nhm.gov.in/index4.php?lang=1&level=0&linkid=445&lid=38",
        "https://nhm.gov.in/index1.php?lang=2",
        "http://nhm.gov.in/",
    ]
    for url in nhm_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    NHM: {len(text):,} chars")
        time.sleep(DELAY)

    # 2. MyGov Health (Hindi)
    print("\n  [2] MyGov Health...")
    mygov_urls = [
        "https://www.mygov.in/hi/covid-19/",
        "https://www.mygov.in/hi/task/share-your-ideas-and-suggestions-combating-covid-19/",
    ]
    for url in mygov_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    MyGov: {len(text):,} chars")
        time.sleep(DELAY)

    # 3. Swasthya Bharat (Hindi health portal)
    print("\n  [3] Hindi health sites...")
    health_hindi_urls = [
        "https://www.nhp.gov.in/hi",
        "https://www.nhp.gov.in/hi/healthlyliving",
        "https://www.nhp.gov.in/hi/disease-a-z",
    ]
    for url in health_hindi_urls:
        r = fetch(url)
        if r is None:
            continue
        text = extract_text(r.text)
        if text:
            docs.append(text)
            print(f"    NHP: {len(text):,} chars")
        # Try to find article links
        links = get_links(r.text, url, pattern=r'nhp\.gov\.in/hi/')
        for link in links[:50]:
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=300)
                if text:
                    docs.append(text)
            time.sleep(DELAY)

    # 4. Only My Health Hindi
    print("\n  [4] OnlyMyHealth Hindi...")
    omh_cats = [
        "https://www.onlymyhealth.com/hindi/",
        "https://www.onlymyhealth.com/hindi/healthy-living",
        "https://www.onlymyhealth.com/hindi/disease-condition",
        "https://www.onlymyhealth.com/hindi/diet-fitness",
        "https://www.onlymyhealth.com/hindi/home-remedies",
        "https://www.onlymyhealth.com/hindi/pregnancy-parenting",
        "https://www.onlymyhealth.com/hindi/mind-body",
    ]
    visited = set()
    for cat_url in omh_cats:
        r = fetch(cat_url)
        if r is None:
            continue
        links = get_links(r.text, cat_url, pattern=r'onlymyhealth\.com/hindi/.+')
        print(f"    Found {len(links)} links at {cat_url.split('/')[-1] or 'home'}")
        for link in links[:40]:
            if link in visited or '/hindi/' not in link:
                continue
            visited.add(link)
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=300)
                if text and len(text) > 300:
                    docs.append(text)
                    if len(docs) % 20 == 0:
                        print(f"    Health docs: {len(docs)}")
            time.sleep(DELAY)
            if len(docs) >= 500:
                break
        if len(docs) >= 500:
            break

    # 5. Amar Ujala health section
    print("\n  [5] Amar Ujala health...")
    au_health = "https://www.amarujala.com/lifestyle/health"
    r = fetch(au_health)
    if r:
        links = get_links(r.text, au_health, pattern=r'amarujala\.com/lifestyle/health/')
        for link in links[:50]:
            if link in visited:
                continue
            visited.add(link)
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=300)
                if text:
                    docs.append(text)
            time.sleep(DELAY)

    return docs

# ── Railway Scraper ───────────────────────────────────────────────────────────

def scrape_railway():
    """Scrape Hindi content from Indian Railways."""
    print("\n" + "="*60)
    print("  INDIAN RAILWAYS")
    print("="*60)
    docs = []

    # 1. Indian Railways Hindi pages
    print("\n  [1] indianrailways.gov.in Hindi...")
    rail_urls = [
        "https://indianrailways.gov.in/railwayboard/view_section_hindi.jsp?lang=1&id=0,1",
        "https://indianrailways.gov.in/railwayboard/view_section_hindi.jsp?lang=1&id=0,2",
        "https://indianrailways.gov.in/railwayboard/view_section_hindi.jsp?lang=1&id=0,4",
        "https://indianrailways.gov.in/railwayboard/view_section_hindi.jsp?lang=1&id=0,5",
        "https://indianrailways.gov.in/railwayboard/view_section_hindi.jsp?lang=1&id=0,6",
    ]
    for url in rail_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    Railways: {len(text):,} chars")
        time.sleep(DELAY)

    # 2. Railway press releases Hindi
    print("\n  [2] Railway press releases...")
    pr_urls = [
        "https://indianrailways.gov.in/railwayboard/view_section.jsp?lang=1&id=0,1,304,366,554",
    ]
    for url in pr_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    Rail PR: {len(text):,} chars")
            links = get_links(r.text, url, pattern=r'\.jsp')
            for link in links[:30]:
                r2 = fetch(link)
                if r2:
                    text = extract_text(r2.text, min_len=200)
                    if text:
                        docs.append(text)
                time.sleep(DELAY)
        time.sleep(DELAY)

    # 3. IRCTC Hindi
    print("\n  [3] IRCTC info pages...")
    irctc_urls = [
        "https://www.irctc.co.in/nget/train-search",
        "https://contents.irctc.co.in/en/",
    ]
    for url in irctc_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
        time.sleep(DELAY)

    # 4. Rail Encyclopaedia Hindi Wikipedia content
    print("\n  [4] Rail Hindi Wikipedia-style content...")
    rail_wiki_urls = [
        "https://hi.wikipedia.org/wiki/%E0%A4%AD%E0%A4%BE%E0%A4%B0%E0%A4%A4%E0%A5%80%E0%A4%AF_%E0%A4%B0%E0%A5%87%E0%A4%B2",
        "https://hi.wikipedia.org/wiki/%E0%A4%AD%E0%A4%BE%E0%A4%B0%E0%A4%A4%E0%A5%80%E0%A4%AF_%E0%A4%B0%E0%A5%87%E0%A4%B2_%E0%A4%95%E0%A4%BE_%E0%A4%87%E0%A4%A4%E0%A4%BF%E0%A4%B9%E0%A4%BE%E0%A4%B8",
    ]
    for url in rail_wiki_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text, min_len=500)
            if text:
                docs.append(text)
                print(f"    Rail wiki: {len(text):,} chars")
        time.sleep(DELAY)

    # 5. RailNews Hindi
    print("\n  [5] RailNews Hindi...")
    rn_url = "https://railnews.app/news/hindi"
    r = fetch(rn_url)
    if r:
        text = extract_text(r.text)
        if text:
            docs.append(text)
        links = get_links(r.text, rn_url, pattern=r'railnews')
        for link in links[:50]:
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=200)
                if text:
                    docs.append(text)
            time.sleep(DELAY)

    return docs

# ── Science (Vigyan Prasar) Scraper ──────────────────────────────────────────

def scrape_science():
    """Scrape Hindi science content from Vigyan Prasar and related."""
    print("\n" + "="*60)
    print("  SCIENCE / VIGYAN PRASAR")
    print("="*60)
    docs = []

    # 1. Vigyan Prasar
    print("\n  [1] Vigyan Prasar...")
    vp_urls = [
        "https://vigyanprasar.gov.in/hi/",
        "https://vigyanprasar.gov.in/hi/isro-news-in-hindi/",
        "https://vigyanprasar.gov.in/hi/science-and-technology-in-hindi/",
        "https://vigyanprasar.gov.in/hi/health-news-in-hindi/",
    ]
    visited = set()
    for url in vp_urls:
        r = fetch(url)
        if r is None:
            continue
        text = extract_text(r.text)
        if text:
            docs.append(text)
            print(f"    VP main: {len(text):,} chars")
        links = get_links(r.text, url, pattern=r'vigyanprasar\.gov\.in/hi/')
        print(f"    Found {len(links)} links")
        for link in links[:60]:
            if link in visited:
                continue
            visited.add(link)
            r2 = fetch(link)
            if r2:
                text = extract_text(r2.text, min_len=300)
                if text:
                    docs.append(text)
                    if len(docs) % 10 == 0:
                        print(f"    Science docs: {len(docs)}")
            time.sleep(DELAY)

    # 2. Hindi Vigyan (science magazine)
    print("\n  [2] Hindi science sites...")
    sci_urls = [
        "https://www.hindikunj.com/p/science.html",
        "https://www.hindikunj.com/2020/04/vigyan-ke-chamatkar-essay-in-hindi.html",
    ]
    for url in sci_urls:
        r = fetch(url)
        if r:
            text = extract_text(r.text)
            if text:
                docs.append(text)
                print(f"    HindiKunj Science: {len(text):,} chars")
            links = get_links(r.text, url, pattern=r'hindikunj\.com')
            for link in links[:30]:
                if link in visited:
                    continue
                visited.add(link)
                r2 = fetch(link)
                if r2:
                    text = extract_text(r2.text, min_len=300)
                    if text:
                        docs.append(text)
                time.sleep(DELAY)
        time.sleep(DELAY)

    # 3. Science Daily Hindi
    print("\n  [3] Science Hindi Wikipedia articles...")
    sci_wiki_articles = [
        "भौतिक_विज्ञान", "रसायन_विज्ञान", "जीव_विज्ञान",
        "खगोल_विज्ञान", "गणित", "कंप्यूटर_विज्ञान",
        "पर्यावरण_विज्ञान", "भूगोल", "चिकित्सा_विज्ञान",
        "अंतरिक्ष_अनुसंधान", "नाभिकीय_भौतिकी", "क्वांटम_यांत्रिकी",
        "सापेक्षता_सिद्धांत", "विद्युत_चुम्बकत्व", "ऊष्मागतिकी",
        "कार्बनिक_रसायन", "अकार्बनिक_रसायन", "जैव_रसायन",
        "आनुवंशिकी", "कोशिका_जीव_विज्ञान", "पारिस्थितिकी",
        "भारतीय_अंतरिक्ष_अनुसंधान_संगठन",
        "परमाणु_ऊर्जा", "सौर_ऊर्जा", "पवन_ऊर्जा",
    ]
    for article in sci_wiki_articles:
        url = f"https://hi.wikipedia.org/wiki/{quote(article)}"
        r = fetch(url)
        if r:
            text = extract_text(r.text, min_len=500)
            if text:
                docs.append(text)
                print(f"    Wiki Science ({article[:20]}): {len(text):,} chars")
        time.sleep(DELAY)

    return docs

# ── NBT (Navbharat Times) Scraper ────────────────────────────────────────────

def scrape_nbt():
    """Scrape Hindi news from Navbharat Times - MASSIVE archive."""
    print("\n" + "="*60)
    print("  NAVBHARAT TIMES (NBT)")
    print("="*60)
    docs = []
    visited = set()

    # NBT category pages
    nbt_categories = [
        "https://navbharattimes.indiatimes.com/india/articlelist/2279801.cms",
        "https://navbharattimes.indiatimes.com/business/articlelist/2279849.cms",
        "https://navbharattimes.indiatimes.com/sports/articlelist/2279861.cms",
        "https://navbharattimes.indiatimes.com/tech/articlelist/2279833.cms",
        "https://navbharattimes.indiatimes.com/astrology/articlelist/2279840.cms",
        "https://navbharattimes.indiatimes.com/education/articlelist/2279815.cms",
        "https://navbharattimes.indiatimes.com/movie-masti/articlelist/2279873.cms",
        "https://navbharattimes.indiatimes.com/lifestyle/articlelist/2279903.cms",
        "https://navbharattimes.indiatimes.com/metro/articlelist/2279911.cms",
        "https://navbharattimes.indiatimes.com/world/articlelist/2279808.cms",
    ]

    for cat_url in nbt_categories:
        print(f"\n  Category: {cat_url.split('/')[-2]}...")
        # Try multiple pages
        for page in range(1, 20):
            if page == 1:
                url = cat_url
            else:
                url = cat_url.replace('.cms', f'/{page}.cms')

            r = fetch(url)
            if r is None:
                break

            links = get_links(r.text, url, pattern=r'navbharattimes\.indiatimes\.com/.+/articleshow/\d+\.cms')
            if not links:
                # Try alternate pattern
                links = get_links(r.text, url, pattern=r'navbharattimes\.indiatimes\.com/.+\.cms')
                links = [l for l in links if 'articleshow' in l or '/news/' in l]

            if not links:
                break

            print(f"    Page {page}: {len(links)} articles")
            for link in links:
                if link in visited:
                    continue
                visited.add(link)
                r2 = fetch(link)
                if r2:
                    text = extract_text(r2.text, min_len=300)
                    if text and len(text) > 300:
                        docs.append(text)
                        if len(docs) % 50 == 0:
                            total = sum(len(d) for d in docs)
                            print(f"    NBT total: {len(docs)} articles, {total:,} chars")
                time.sleep(DELAY)

            if len(docs) >= 2000:
                break
            time.sleep(DELAY)

        if len(docs) >= 2000:
            break

    # Also try NBT sitemap
    print("\n  Trying NBT sitemap...")
    sitemap_urls = [
        "https://navbharattimes.indiatimes.com/sitemap/today.cms",
        "https://navbharattimes.indiatimes.com/sitemap/yesterday.cms",
    ]
    for smap_url in sitemap_urls:
        r = fetch(smap_url)
        if r:
            links = get_links(r.text, smap_url, pattern=r'articleshow/\d+\.cms')
            print(f"    Sitemap: {len(links)} articles")
            for link in links[:200]:
                if link in visited:
                    continue
                visited.add(link)
                r2 = fetch(link)
                if r2:
                    text = extract_text(r2.text, min_len=300)
                    if text:
                        docs.append(text)
                time.sleep(DELAY)
                if len(docs) >= 2500:
                    break
        if len(docs) >= 2500:
            break

    return docs

# ── Jagran Deep Crawl ─────────────────────────────────────────────────────────

def scrape_jagran():
    """Deep crawl Dainik Jagran for maximum Hindi text."""
    print("\n" + "="*60)
    print("  DAINIK JAGRAN (Deep Crawl)")
    print("="*60)
    docs = []
    visited = set()

    jagran_categories = [
        "https://www.jagran.com/news/national-news-hindi.html",
        "https://www.jagran.com/news/politics-news-hindi.html",
        "https://www.jagran.com/business/biz-news-hindi.html",
        "https://www.jagran.com/sports/cricket-news-hindi.html",
        "https://www.jagran.com/entertainment/bollywood-news-hindi.html",
        "https://www.jagran.com/lifestyle/health-news-hindi.html",
        "https://www.jagran.com/technology/tech-news-hindi.html",
        "https://www.jagran.com/education/exam-results-news-hindi.html",
        "https://www.jagran.com/astrology/horoscope-news-hindi.html",
        "https://www.jagran.com/blogs/",
        "https://www.jagran.com/editorial/apnibaat.html",
        "https://www.jagran.com/editorial/aajkatehelka.html",
    ]

    for cat_url in jagran_categories:
        cat_name = cat_url.split('/')[-1].replace('-news-hindi.html', '').replace('.html', '')
        print(f"\n  Category: {cat_name}...")

        for page in range(1, 15):
            if page == 1:
                url = cat_url
            else:
                url = cat_url.replace('.html', f'-page-{page}.html')

            r = fetch(url)
            if r is None:
                break

            links = get_links(r.text, url, pattern=r'jagran\.com/.+\.html')
            article_links = [l for l in links if 'news-hindi' not in l and l not in visited]

            if not article_links:
                break

            print(f"    Page {page}: {len(article_links)} articles")
            for link in article_links[:30]:
                visited.add(link)
                r2 = fetch(link)
                if r2:
                    text = extract_text(r2.text, min_len=300)
                    if text and len(text) > 300:
                        docs.append(text)
                        if len(docs) % 50 == 0:
                            total = sum(len(d) for d in docs)
                            print(f"    Jagran total: {len(docs)} articles, {total:,} chars")
                time.sleep(DELAY)

            if len(docs) >= 2000:
                break
            time.sleep(DELAY)

        if len(docs) >= 2000:
            break

    return docs

# ── Amar Ujala Deep Crawl ─────────────────────────────────────────────────────

def scrape_amarujala():
    """Deep crawl Amar Ujala."""
    print("\n" + "="*60)
    print("  AMAR UJALA (Deep Crawl)")
    print("="*60)
    docs = []
    visited = set()

    au_categories = [
        "https://www.amarujala.com/india-news",
        "https://www.amarujala.com/business",
        "https://www.amarujala.com/sports",
        "https://www.amarujala.com/entertainment",
        "https://www.amarujala.com/lifestyle",
        "https://www.amarujala.com/technology",
        "https://www.amarujala.com/education",
        "https://www.amarujala.com/crime",
        "https://www.amarujala.com/world",
        "https://www.amarujala.com/kavya",
        "https://www.amarujala.com/sahitya",
    ]

    for cat_url in au_categories:
        cat_name = cat_url.split('/')[-1]
        print(f"\n  Category: {cat_name}...")

        for page in range(1, 15):
            if page == 1:
                url = cat_url
            else:
                url = f"{cat_url}?page={page}"

            r = fetch(url)
            if r is None:
                break

            links = get_links(r.text, url, pattern=r'amarujala\.com/')
            article_links = [l for l in links if l not in visited
                           and not l.endswith(cat_name)
                           and 'page=' not in l
                           and len(l.split('/')) > 4]

            if not article_links:
                break

            print(f"    Page {page}: {len(article_links)} articles")
            for link in article_links[:30]:
                visited.add(link)
                r2 = fetch(link)
                if r2:
                    text = extract_text(r2.text, min_len=300)
                    if text and len(text) > 300:
                        docs.append(text)
                        if len(docs) % 50 == 0:
                            total = sum(len(d) for d in docs)
                            print(f"    AmarUjala total: {len(docs)} articles, {total:,} chars")
                time.sleep(DELAY)

            if len(docs) >= 1500:
                break
            time.sleep(DELAY)

        if len(docs) >= 1500:
            break

    return docs

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import warnings
    warnings.filterwarnings('ignore')

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stats = {}

    print("\n" + "#"*60)
    print("  HINDI EDU/HEALTH/AGRICULTURE SCRAPER")
    print("  Starting at:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("#"*60)

    # 1. NCERT
    try:
        ncert_docs = scrape_ncert()
        if ncert_docs:
            chars = save_docs(ncert_docs, "manual_hindi_ncert.txt")
            stats['ncert'] = {'docs': len(ncert_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] NCERT: {e}")

    # 2. Agriculture
    try:
        agri_docs = scrape_agriculture()
        if agri_docs:
            chars = save_docs(agri_docs, "manual_hindi_agriculture.txt")
            stats['agriculture'] = {'docs': len(agri_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] Agriculture: {e}")

    # 3. Health
    try:
        health_docs = scrape_health()
        if health_docs:
            chars = save_docs(health_docs, "manual_hindi_health.txt")
            stats['health'] = {'docs': len(health_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] Health: {e}")

    # 4. Railway
    try:
        rail_docs = scrape_railway()
        if rail_docs:
            chars = save_docs(rail_docs, "manual_hindi_railway.txt")
            stats['railway'] = {'docs': len(rail_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] Railway: {e}")

    # 5. Science / Vigyan Prasar
    try:
        sci_docs = scrape_science()
        if sci_docs:
            chars = save_docs(sci_docs, "manual_hindi_science.txt")
            stats['science'] = {'docs': len(sci_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] Science: {e}")

    # 6. NBT (Navbharat Times) - high volume
    try:
        nbt_docs = scrape_nbt()
        if nbt_docs:
            chars = save_docs(nbt_docs, "manual_hindi_nbt.txt")
            stats['nbt'] = {'docs': len(nbt_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] NBT: {e}")

    # 7. Jagran deep crawl - high volume
    try:
        jagran_docs = scrape_jagran()
        if jagran_docs:
            # Append to existing jagran file
            filepath = os.path.join(OUTPUT_DIR, "manual_hindi_jagran2.txt")
            with open(filepath, 'w', encoding='utf-8') as f:
                for doc in jagran_docs:
                    f.write(doc.strip() + '\n\n')
            chars = sum(len(d) for d in jagran_docs)
            stats['jagran'] = {'docs': len(jagran_docs), 'chars': chars}
            print(f"\n  [SAVED] manual_hindi_jagran2.txt: {len(jagran_docs)} docs, {chars:,} chars")
    except Exception as e:
        print(f"  [ERROR] Jagran: {e}")

    # 8. Amar Ujala
    try:
        au_docs = scrape_amarujala()
        if au_docs:
            chars = save_docs(au_docs, "manual_hindi_amarujala.txt")
            stats['amarujala'] = {'docs': len(au_docs), 'chars': chars}
    except Exception as e:
        print(f"  [ERROR] AmarUjala: {e}")

    # Save stats
    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Print summary
    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    total_docs = 0
    total_chars = 0
    for source, s in stats.items():
        print(f"  {source:15s}: {s['docs']:5d} docs, {s['chars']:>12,} chars")
        total_docs += s['docs']
        total_chars += s['chars']
    print(f"  {'TOTAL':15s}: {total_docs:5d} docs, {total_chars:>12,} chars")
    print(f"\n  Finished at: {time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
