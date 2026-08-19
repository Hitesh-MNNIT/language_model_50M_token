#!/usr/bin/env python3
"""
Fast Hindi scraper - focused strategies with minimal delays.
Appends to existing output file.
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
    print("ERROR: bs4 not found"); sys.exit(1)

OUTPUT_FILE = str(Path(__file__).resolve().parents[3] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_news.txt')
STATS_FILE = str(Path(__file__).resolve().parents[3] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_news_stats.json')
HEADERS = {"User-Agent": "Mozilla/5.0 (academic research)"}
TIMEOUT = 10

S = requests.Session()
S.headers.update(HEADERS)

def deva_ratio(text):
    if not text: return 0
    d = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    t = sum(1 for c in text if not c.isspace())
    return d / max(t, 1)

def clean(text):
    if not text: return ""
    return re.sub(r'\s+', ' ', text).strip()

def valid(text):
    return text and len(text) >= 100 and deva_ratio(text) >= 0.4

def get_json(url, params=None):
    try:
        r = S.get(url, params=params, timeout=TIMEOUT)
        if r.status_code == 200: return r.json()
    except: pass
    return None

def get_html(url):
    try:
        r = S.get(url, timeout=TIMEOUT)
        if r.status_code == 200: return r.text
    except: pass
    return None

def fetch_wp_articles(api_url, titles):
    """Fetch article extracts for a list of titles."""
    results = []
    for i in range(0, len(titles), 20):
        batch = titles[i:i+20]
        data = get_json(api_url, {
            "action": "query", "titles": "|".join(batch),
            "prop": "extracts", "explaintext": "true", "format": "json"
        })
        if data and "query" in data:
            for pid, p in data["query"].get("pages", {}).items():
                if pid != "-1":
                    t = clean(p.get("extract", ""))
                    if valid(t): results.append(t)
        time.sleep(0.15)
    return results

# ============================================================
print(f"Fast Hindi Scraper - {datetime.now().strftime('%H:%M:%S')}")
all_texts = []
stats = {}

# --- WIKIPEDIA ALLPAGES ---
print("\n[1] Wikipedia allpages...")
api = "https://hi.wikipedia.org/w/api.php"
starts = ["अ","आ","इ","उ","ए","क","ख","ग","घ","च","छ","ज","झ",
          "ट","ड","त","थ","द","ध","न","प","फ","ब","भ","म",
          "य","र","ल","व","श","ष","स","ह",
          "भारत","राज","नगर","जिल","देश","विद्य","सं","प्र"]
wp_texts = []
for st in starts:
    data = get_json(api, {"action":"query","list":"allpages","apfrom":st,"aplimit":50,"apnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [p["title"] for p in data["query"].get("allpages",[])]
    wp_texts.extend(fetch_wp_articles(api, titles))
    if len(wp_texts) >= 600: break

print(f"  Got {len(wp_texts)} articles ({sum(len(t) for t in wp_texts):,} chars)")
all_texts.extend(wp_texts)
stats["wp_allpages"] = {"docs": len(wp_texts), "chars": sum(len(t) for t in wp_texts)}

# --- WIKIPEDIA SEARCH ---
print("\n[2] Wikipedia search...")
terms = [
    "भारत इतिहास","हिन्दी साहित्य","विज्ञान","भूगोल","गणित","जीव विज्ञान",
    "भौतिकी","रसायन","कम्प्यूटर","क्रिकेट","संगीत","दर्शन","राजनीति",
    "अर्थशास्त्र","शिक्षा","चिकित्सा","पर्यावरण","अंतरिक्ष","धर्म","फिल्म",
    "महाभारत","रामायण","स्वतंत्रता","संविधान","कृषि","हिमालय","गंगा",
    "रेलवे","उद्योग","प्राचीन सभ्यता","कविता","उपन्यास","नाटक",
    "चित्रकला","जनसंख्या","सूचना प्रौद्योगिकी","आयुर्वेद",
    "मुगल साम्राज्य","ब्रिटिश राज","गुप्त वंश","मौर्य साम्राज्य",
    "वेद उपनिषद","बुद्ध जैन","सिख","राजस्थान","उत्तर प्रदेश",
    "मध्य प्रदेश","बिहार","महाराष्ट्र","गुजरात","तमिलनाडु",
]
seen = set()
search_texts = []
for term in terms:
    data = get_json(api, {"action":"query","list":"search","srsearch":term,"srlimit":20,"srnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [r["title"] for r in data["query"].get("search",[]) if r["title"] not in seen]
    seen.update(titles)
    search_texts.extend(fetch_wp_articles(api, titles))

print(f"  Got {len(search_texts)} articles ({sum(len(t) for t in search_texts):,} chars)")
all_texts.extend(search_texts)
stats["wp_search"] = {"docs": len(search_texts), "chars": sum(len(t) for t in search_texts)}

# --- WIKIPEDIA CATEGORIES ---
print("\n[3] Wikipedia categories...")
cats = [
    "श्रेणी:भारत के राज्य","श्रेणी:भारत के शहर","श्रेणी:भारतीय व्यक्तित्व",
    "श्रेणी:हिन्दी फ़िल्में","श्रेणी:भारतीय लेखक","श्रेणी:हिन्दू धर्म",
    "श्रेणी:भारत का भूगोल","श्रेणी:विश्व इतिहास","श्रेणी:भारतीय संस्कृति",
    "श्रेणी:क्रिकेट","श्रेणी:गणित","श्रेणी:भारतीय भाषाएँ",
    "श्रेणी:जीव विज्ञान","श्रेणी:अभियांत्रिकी","श्रेणी:भारतीय राजनीतिज्ञ",
    "श्रेणी:भारत के जिले","श्रेणी:भारतीय अभिनेता","श्रेणी:चिकित्सा विज्ञान",
]
cat_texts = []
for cat in cats:
    data = get_json(api, {"action":"query","list":"categorymembers","cmtitle":cat,"cmlimit":50,"cmtype":"page","format":"json"})
    if not data or "query" not in data: continue
    titles = [m["title"] for m in data["query"].get("categorymembers",[]) if m["title"] not in seen]
    seen.update(titles)
    cat_texts.extend(fetch_wp_articles(api, titles))

print(f"  Got {len(cat_texts)} articles ({sum(len(t) for t in cat_texts):,} chars)")
all_texts.extend(cat_texts)
stats["wp_categories"] = {"docs": len(cat_texts), "chars": sum(len(t) for t in cat_texts)}

# --- NAVBHARAT TIMES ---
print("\n[4] NavBharat Times sections...")
nbt_base = "https://navbharattimes.indiatimes.com"
sections = [
    "/india/articlelist/3214544.cms",
    "/world/articlelist/3214545.cms",
    "/business/articlelist/3214546.cms",
    "/sports/articlelist/3214547.cms",
    "/entertainment/articlelist/3214548.cms",
    "/metro/articlelist/3214549.cms",
    "/lifestyle/articlelist/3214551.cms",
]
nbt_links = set()
for sec in sections:
    html = get_html(nbt_base + sec)
    if not html: continue
    soup = BeautifulSoup(html, 'lxml')
    for a in soup.find_all('a', href=True):
        h = a['href']
        if '/articleshow/' in h:
            if h.startswith('/'): h = nbt_base + h
            if 'navbharattimes' in h: nbt_links.add(h)
    time.sleep(0.1)

print(f"  Found {len(nbt_links)} NBT links")
nbt_texts = []
for link in list(nbt_links)[:150]:
    html = get_html(link)
    if not html: continue
    soup = BeautifulSoup(html, 'lxml')
    # Try to extract article text
    text = ""
    for sel in ['div._3WlLe', 'div.ga-headlines', 'div.Normal', 'article', 'div._1_Akb']:
        el = soup.select_one(sel)
        if el:
            text = clean(el.get_text())
            break
    if not text:
        paras = soup.find_all('p')
        text = clean(' '.join(p.get_text() for p in paras))
    if valid(text):
        nbt_texts.append(text)
    time.sleep(0.15)

print(f"  Got {len(nbt_texts)} articles ({sum(len(t) for t in nbt_texts):,} chars)")
all_texts.extend(nbt_texts)
stats["nbt_news"] = {"docs": len(nbt_texts), "chars": sum(len(t) for t in nbt_texts)}

# --- WIKISOURCE ALLPAGES ---
print("\n[5] Wikisource allpages...")
ws_api = "https://hi.wikisource.org/w/api.php"
ws_starts = ["अ","क","ग","च","ज","त","द","न","प","ब","म","र","स","ह","श"]
ws_texts = []
for st in ws_starts:
    data = get_json(ws_api, {"action":"query","list":"allpages","apfrom":st,"aplimit":50,"apnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [p["title"] for p in data["query"].get("allpages",[])]
    ws_texts.extend(fetch_wp_articles(ws_api, titles))

print(f"  Got {len(ws_texts)} pages ({sum(len(t) for t in ws_texts):,} chars)")
all_texts.extend(ws_texts)
stats["wikisource"] = {"docs": len(ws_texts), "chars": sum(len(t) for t in ws_texts)}

# --- WIKIQUOTE ---
print("\n[6] Wikiquote allpages...")
wq_api = "https://hi.wikiquote.org/w/api.php"
wq_starts = ["अ","क","ग","च","ज","त","न","प","ब","म","र","स","ह"]
wq_texts = []
for st in wq_starts:
    data = get_json(wq_api, {"action":"query","list":"allpages","apfrom":st,"aplimit":50,"apnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [p["title"] for p in data["query"].get("allpages",[])]
    wq_texts.extend(fetch_wp_articles(wq_api, titles))

print(f"  Got {len(wq_texts)} pages ({sum(len(t) for t in wq_texts):,} chars)")
all_texts.extend(wq_texts)
stats["wikiquote"] = {"docs": len(wq_texts), "chars": sum(len(t) for t in wq_texts)}

# --- WRITE OUTPUT ---
print(f"\n{'='*60}")
print("WRITING...")

# Append to existing
with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
    for t in all_texts:
        f.write(t + "\n\n")

# Final stats
with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
    total_chars = len(f.read())

new_chars = sum(len(t) for t in all_texts)
final_stats = {
    "timestamp": datetime.now().isoformat(),
    "round2_documents": len(all_texts),
    "round2_characters": new_chars,
    "total_file_characters": total_chars,
    "total_file_bytes": os.path.getsize(OUTPUT_FILE),
    "sources": stats
}

with open(STATS_FILE, 'w', encoding='utf-8') as f:
    json.dump(final_stats, f, indent=2, ensure_ascii=False)

print(f"\nDONE!")
print(f"  New docs: {len(all_texts)}, New chars: {new_chars:,}")
print(f"  Total file chars: {total_chars:,}")
print(f"  Total file bytes: {os.path.getsize(OUTPUT_FILE):,}")
print(f"\nBreakdown:")
for k,v in stats.items():
    print(f"  {k}: {v['docs']} docs, {v['chars']:,} chars")
