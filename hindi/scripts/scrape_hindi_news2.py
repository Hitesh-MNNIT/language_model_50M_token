#!/usr/bin/env python3
"""
Scrape MORE Hindi text - Round 2 with more robust Wikipedia strategies.
Uses allpages enumeration and search instead of random (which is rate-limited).
Appends to existing file.
"""

import requests
import json
import time
import re
import os
import sys
from datetime import datetime
from pathlib import Path

try:
    from bs4 import BeautifulSoup
except ImportError:
    print("ERROR: bs4 not found")
    sys.exit(1)

# Config
OUTPUT_FILE = str(Path(__file__).resolve().parents[3] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_news.txt')
STATS_FILE = str(Path(__file__).resolve().parents[3] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_news_stats.json')
USER_AGENT = "Mozilla/5.0 (academic research)"
TIMEOUT = 15
DELAY = 0.3
HEADERS = {"User-Agent": USER_AGENT}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

def devanagari_ratio(text):
    if not text:
        return 0
    devanagari = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    total = sum(1 for c in text if not c.isspace())
    return devanagari / max(total, 1)

def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def is_valid_hindi(text, min_len=100, min_ratio=0.4):
    if not text or len(text) < min_len:
        return False
    return devanagari_ratio(text) >= min_ratio

def fetch_json(url, params=None, retries=3):
    """Fetch JSON with retries."""
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, timeout=TIMEOUT)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            else:
                time.sleep(1)
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1)
    return None

def fetch_html(url, retries=2):
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=TIMEOUT)
            if resp.status_code == 200:
                return resp.text
            time.sleep(1)
        except:
            time.sleep(1)
    return None

# ============================================================
# Strategy 1: Wikipedia allpages enumeration
# ============================================================
def scrape_wikipedia_allpages(target=800):
    """Use allpages API to enumerate Hindi Wikipedia articles."""
    print(f"\n{'='*60}")
    print(f"STRATEGY 1: Hindi Wikipedia allpages (target: {target})")
    print(f"{'='*60}")

    api_url = "https://hi.wikipedia.org/w/api.php"
    collected = []

    # Start from various Devanagari letters to get diverse content
    start_points = [
        "अ", "आ", "इ", "उ", "ए", "क", "ख", "ग", "घ", "च", "छ", "ज",
        "ट", "ठ", "ड", "त", "थ", "द", "ध", "न", "प", "फ", "ब", "भ",
        "म", "य", "र", "ल", "व", "श", "ष", "स", "ह",
        "भारत", "हिन्दी", "विज्ञान", "इतिहास", "राज", "नगर", "जिला",
        "संगीत", "कला", "शिक्षा", "स्वास्थ्य", "अर्थ", "धर्म",
    ]

    for start in start_points:
        if len(collected) >= target:
            break

        # Get list of pages starting from this point
        params = {
            "action": "query",
            "list": "allpages",
            "apfrom": start,
            "aplimit": 50,
            "apnamespace": 0,
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            time.sleep(1)
            continue

        pages_list = data["query"].get("allpages", [])
        titles = [p["title"] for p in pages_list]

        if not titles:
            continue

        # Fetch content in batches of 20
        for i in range(0, len(titles), 20):
            batch = titles[i:i+20]
            params = {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "extracts",
                "explaintext": "true",
                "format": "json"
            }
            data = fetch_json(api_url, params)
            if not data or "query" not in data:
                time.sleep(DELAY)
                continue

            pages = data["query"].get("pages", {})
            for pid, page in pages.items():
                if pid == "-1":
                    continue
                text = clean_text(page.get("extract", ""))
                if is_valid_hindi(text):
                    collected.append(text)

            time.sleep(DELAY)

        if len(collected) % 100 < 50:
            print(f"  Progress: {len(collected)} articles (start='{start}')")

    print(f"  DONE: {len(collected)} articles from allpages")
    return collected

# ============================================================
# Strategy 2: Wikipedia search for Hindi terms
# ============================================================
def scrape_wikipedia_search(target=500):
    """Use search API to find Hindi articles by topic."""
    print(f"\n{'='*60}")
    print(f"STRATEGY 2: Hindi Wikipedia search (target: {target})")
    print(f"{'='*60}")

    api_url = "https://hi.wikipedia.org/w/api.php"
    collected = []
    seen_titles = set()

    # Search terms covering diverse topics
    search_terms = [
        "भारत इतिहास", "हिन्दी साहित्य", "विज्ञान तकनीक", "भूगोल नदी",
        "गणित सिद्धांत", "जीव विज्ञान", "भौतिक विज्ञान", "रसायन",
        "कम्प्यूटर", "खेल क्रिकेट", "संगीत कला", "दर्शन योग",
        "राजनीति सरकार", "अर्थशास्त्र", "शिक्षा विश्वविद्यालय",
        "स्वास्थ्य चिकित्सा", "पर्यावरण", "अंतरिक्ष", "सैन्य युद्ध",
        "धर्म संस्कृति", "फिल्म सिनेमा", "लोक कथा", "महाभारत रामायण",
        "मुगल राजपूत", "स्वतंत्रता आंदोलन", "संविधान कानून",
        "कृषि फसल", "जल वायु", "पहाड़ हिमालय", "मंदिर मस्जिद",
        "नदी गंगा", "रेलवे परिवहन", "उद्योग व्यापार",
        "प्राचीन सभ्यता", "मध्यकालीन भारत", "आधुनिक इतिहास",
        "हिन्दी कविता", "उपन्यास कहानी", "नाटक रंगमंच",
        "चित्रकला मूर्तिकला", "वास्तुकला स्थापत्य",
        "जनसंख्या नगर", "ग्रामीण विकास", "औद्योगिक क्रांति",
        "सूचना प्रौद्योगिकी", "मोबाइल इंटरनेट",
        "पशु पक्षी", "वनस्पति पेड़", "समुद्र महासागर",
        "ज्योतिष नक्षत्र", "आयुर्वेद उपचार",
    ]

    for term in search_terms:
        if len(collected) >= target:
            break

        params = {
            "action": "query",
            "list": "search",
            "srsearch": term,
            "srlimit": 20,
            "srnamespace": 0,
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            time.sleep(1)
            continue

        results = data["query"].get("search", [])
        titles = [r["title"] for r in results if r["title"] not in seen_titles]
        seen_titles.update(titles)

        if not titles:
            continue

        # Fetch content
        params = {
            "action": "query",
            "titles": "|".join(titles[:20]),
            "prop": "extracts",
            "explaintext": "true",
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            time.sleep(DELAY)
            continue

        pages = data["query"].get("pages", {})
        for pid, page in pages.items():
            if pid == "-1":
                continue
            text = clean_text(page.get("extract", ""))
            if is_valid_hindi(text):
                collected.append(text)

        time.sleep(DELAY)

        if len(collected) % 100 < 20:
            print(f"  Progress: {len(collected)} articles (term='{term}')")

    print(f"  DONE: {len(collected)} articles from search")
    return collected

# ============================================================
# Strategy 3: More Wikipedia categories (deeper)
# ============================================================
def scrape_deep_categories(target=400):
    """Get more articles from Wikipedia categories with continuation."""
    print(f"\n{'='*60}")
    print(f"STRATEGY 3: Deep Wikipedia categories (target: {target})")
    print(f"{'='*60}")

    api_url = "https://hi.wikipedia.org/w/api.php"
    collected = []
    seen_titles = set()

    categories = [
        "श्रेणी:भारत के राज्य", "श्रेणी:भारत के शहर",
        "श्रेणी:भारत के जिले", "श्रेणी:भारतीय व्यक्तित्व",
        "श्रेणी:हिन्दी फ़िल्में", "श्रेणी:भारतीय अभिनेता",
        "श्रेणी:भारतीय लेखक", "श्रेणी:हिन्दी कवि",
        "श्रेणी:भारतीय राजनीतिज्ञ", "श्रेणी:भारतीय वैज्ञानिक",
        "श्रेणी:हिन्दू धर्म", "श्रेणी:इस्लाम", "श्रेणी:बौद्ध धर्म",
        "श्रेणी:भारत का भूगोल", "श्रेणी:एशिया",
        "श्रेणी:विश्व इतिहास", "श्रेणी:प्राचीन भारत",
        "श्रेणी:मध्यकालीन भारत", "श्रेणी:स्वतन्त्रता संग्राम",
        "श्रेणी:भारतीय संस्कृति", "श्रेणी:हिन्दी साहित्यकार",
        "श्रेणी:क्रिकेट", "श्रेणी:ओलम्पिक खेल",
        "श्रेणी:जीव विज्ञान", "श्रेणी:पृथ्वी विज्ञान",
        "श्रेणी:चिकित्सा विज्ञान", "श्रेणी:अभियांत्रिकी",
        "श्रेणी:कम्प्यूटर विज्ञान", "श्रेणी:गणित",
        "श्रेणी:भारतीय भाषाएँ", "श्रेणी:विश्व की भाषाएँ",
    ]

    for cat in categories:
        if len(collected) >= target:
            break

        # Get category members with continuation
        cmcontinue = None
        for page_num in range(3):  # up to 3 pages per category
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": 50,
                "cmtype": "page",
                "format": "json"
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue

            data = fetch_json(api_url, params)
            if not data or "query" not in data:
                break

            members = data["query"].get("categorymembers", [])
            titles = [m["title"] for m in members if m["title"] not in seen_titles]
            seen_titles.update(titles)

            # Check for continuation
            cmcontinue = data.get("continue", {}).get("cmcontinue")

            if not titles:
                break

            # Fetch content in batches
            for i in range(0, len(titles), 20):
                batch = titles[i:i+20]
                params2 = {
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "extracts",
                    "explaintext": "true",
                    "format": "json"
                }
                data2 = fetch_json(api_url, params2)
                if not data2 or "query" not in data2:
                    time.sleep(DELAY)
                    continue

                pages = data2["query"].get("pages", {})
                for pid, page in pages.items():
                    if pid == "-1":
                        continue
                    text = clean_text(page.get("extract", ""))
                    if is_valid_hindi(text):
                        collected.append(text)

                time.sleep(DELAY)

            if not cmcontinue:
                break

        if len(collected) % 50 < 30:
            print(f"  Progress: {len(collected)} articles (cat='{cat[:30]}')")

    print(f"  DONE: {len(collected)} articles from deep categories")
    return collected

# ============================================================
# Strategy 4: More news from navbharattimes sections
# ============================================================
def scrape_more_news():
    """Scrape more Hindi news from section pages."""
    print(f"\n{'='*60}")
    print(f"STRATEGY 4: More Hindi news sections")
    print(f"{'='*60}")

    collected = []

    # Navbharat Times sections
    sections = [
        "https://navbharattimes.indiatimes.com/india/articlelist/3214544.cms",
        "https://navbharattimes.indiatimes.com/world/articlelist/3214545.cms",
        "https://navbharattimes.indiatimes.com/business/articlelist/3214546.cms",
        "https://navbharattimes.indiatimes.com/sports/articlelist/3214547.cms",
        "https://navbharattimes.indiatimes.com/entertainment/articlelist/3214548.cms",
        "https://navbharattimes.indiatimes.com/lifestyle/articlelist/3214551.cms",
        "https://navbharattimes.indiatimes.com/metro/articlelist/3214549.cms",
        "https://navbharattimes.indiatimes.com/astrology/articlelist/3214553.cms",
    ]

    all_links = set()
    for section_url in sections:
        html = fetch_html(section_url)
        if not html:
            continue
        soup = BeautifulSoup(html, 'lxml')
        for a in soup.find_all('a', href=True):
            href = a['href']
            if '/articleshow/' in href:
                if href.startswith('/'):
                    href = "https://navbharattimes.indiatimes.com" + href
                if 'navbharattimes' in href:
                    all_links.add(href)
        time.sleep(DELAY)

    print(f"  Found {len(all_links)} unique article links from NBT sections")

    count = 0
    for link in list(all_links)[:200]:
        html = fetch_html(link)
        if not html:
            continue
        soup = BeautifulSoup(html, 'lxml')

        # Try multiple selectors
        content = None
        for selector in ['div._3WlLe', 'div.ga-headlines', 'div.Normal', 'article', 'div._1_Akb']:
            content = soup.select_one(selector)
            if content:
                break

        if not content:
            # Fallback: get all paragraphs
            paras = soup.find_all('p')
            if paras:
                text = ' '.join(p.get_text() for p in paras)
            else:
                continue
        else:
            text = content.get_text()

        text = clean_text(text)
        if is_valid_hindi(text):
            collected.append(text)
            count += 1

        time.sleep(DELAY)

        if count % 50 == 0 and count > 0:
            print(f"  Progress: {count} articles scraped")

    # Try Dainik Jagran
    print("  Trying dainikjagran.com...")
    try:
        html = fetch_html("https://www.jagran.com/news/national-news-hindi.html")
        if html:
            soup = BeautifulSoup(html, 'lxml')
            links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if 'jagran.com' in href and '/news/' in href and href.endswith('.html'):
                    links.add(href)

            print(f"    Found {len(links)} Jagran links")
            for link in list(links)[:50]:
                html = fetch_html(link)
                if not html:
                    continue
                soup = BeautifulSoup(html, 'lxml')
                content = soup.find('div', class_='articleBody') or \
                         soup.find('div', class_='story-content') or \
                         soup.find('article')
                if content:
                    text = clean_text(content.get_text())
                    if is_valid_hindi(text):
                        collected.append(text)
                time.sleep(DELAY)
    except Exception as e:
        print(f"    Jagran failed: {e}")

    print(f"  DONE: {len(collected)} articles from news sections")
    return collected

# ============================================================
# Strategy 5: Hindi Wikiquote
# ============================================================
def scrape_hindi_wikiquote(target=200):
    """Scrape Hindi Wikiquote for quotes."""
    print(f"\n{'='*60}")
    print(f"STRATEGY 5: Hindi Wikiquote (target: {target})")
    print(f"{'='*60}")

    api_url = "https://hi.wikiquote.org/w/api.php"
    collected = []
    seen = set()

    # Use allpages
    start_points = ["अ", "क", "ग", "च", "ज", "त", "द", "न", "प", "ब", "म", "र", "स", "ह"]

    for start in start_points:
        if len(collected) >= target:
            break

        params = {
            "action": "query",
            "list": "allpages",
            "apfrom": start,
            "aplimit": 50,
            "apnamespace": 0,
            "format": "json"
        }
        data = fetch_json(api_url, params)
        if not data or "query" not in data:
            time.sleep(1)
            continue

        titles = [p["title"] for p in data["query"].get("allpages", []) if p["title"] not in seen]
        seen.update(titles)

        for i in range(0, len(titles), 20):
            batch = titles[i:i+20]
            params2 = {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "extracts",
                "explaintext": "true",
                "format": "json"
            }
            data2 = fetch_json(api_url, params2)
            if not data2 or "query" not in data2:
                time.sleep(DELAY)
                continue

            for pid, page in data2["query"].get("pages", {}).items():
                if pid == "-1":
                    continue
                text = clean_text(page.get("extract", ""))
                if is_valid_hindi(text):
                    collected.append(text)

            time.sleep(DELAY)

    print(f"  DONE: {len(collected)} pages from Wikiquote")
    return collected

# ============================================================
# MAIN
# ============================================================
def main():
    print(f"Hindi Text Scraper (Round 2) - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_texts = []
    source_stats = {}

    # Strategy 1: allpages
    texts = scrape_wikipedia_allpages(target=800)
    all_texts.extend(texts)
    source_stats["wikipedia_allpages"] = {"documents": len(texts), "chars": sum(len(t) for t in texts)}

    # Strategy 2: search
    texts = scrape_wikipedia_search(target=500)
    all_texts.extend(texts)
    source_stats["wikipedia_search"] = {"documents": len(texts), "chars": sum(len(t) for t in texts)}

    # Strategy 3: deep categories
    texts = scrape_deep_categories(target=400)
    all_texts.extend(texts)
    source_stats["wikipedia_deep_categories"] = {"documents": len(texts), "chars": sum(len(t) for t in texts)}

    # Strategy 4: more news
    texts = scrape_more_news()
    all_texts.extend(texts)
    source_stats["news_sections"] = {"documents": len(texts), "chars": sum(len(t) for t in texts)}

    # Strategy 5: wikiquote
    texts = scrape_hindi_wikiquote(target=200)
    all_texts.extend(texts)
    source_stats["wikiquote"] = {"documents": len(texts), "chars": sum(len(t) for t in texts)}

    # Load existing content
    existing_chars = 0
    if os.path.exists(OUTPUT_FILE):
        existing_chars = os.path.getsize(OUTPUT_FILE)
        print(f"\nExisting file has {existing_chars:,} bytes")

    # Append to file
    print(f"\n{'='*60}")
    print(f"WRITING OUTPUT (appending to existing)")
    print(f"{'='*60}")

    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for text in all_texts:
            f.write(text + "\n\n")

    new_chars = sum(len(t) for t in all_texts)
    new_docs = len(all_texts)

    # Read final file size
    final_size = os.path.getsize(OUTPUT_FILE)

    # Count total characters in file
    with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
        total_file_chars = len(f.read())

    # Write stats
    stats = {
        "timestamp": datetime.now().isoformat(),
        "round2_new_documents": new_docs,
        "round2_new_characters": new_chars,
        "total_file_characters": total_file_chars,
        "total_file_bytes": final_size,
        "sources": source_stats
    }

    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nROUND 2 RESULTS:")
    print(f"  New documents: {new_docs}")
    print(f"  New characters: {new_chars:,}")
    print(f"  Total file characters: {total_file_chars:,}")
    print(f"  Total file size: {final_size:,} bytes")
    print(f"\nPer-source breakdown:")
    for src, info in source_stats.items():
        print(f"  {src}: {info['documents']} docs, {info['chars']:,} chars")

    print(f"\nCompleted at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
