#!/usr/bin/env python3
"""
Hindi scraper - incremental writer, writes as it goes.
Faster delays, writes after each source completes.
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

UA = "HindiLMA/1.0 (academic research; lma-hindi@example.org)"
S = requests.Session()
S.headers.update({"User-Agent": UA, "Accept": "application/json"})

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
        r = S.get(url, params=params, timeout=12)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(3)
            r = S.get(url, params=params, timeout=12)
            if r.status_code == 200: return r.json()
    except: pass
    return None

def get_html(url):
    try:
        r = S.get(url, timeout=12)
        if r.status_code == 200: return r.text
    except: pass
    return None

def append_texts(texts):
    """Append texts to output file immediately."""
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for t in texts:
            f.write(t + "\n\n")

def fetch_wp_batch(api_url, titles, delay=0.3):
    """Fetch extracts for titles, return valid ones."""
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
                    if valid(t):
                        results.append(t)
        time.sleep(delay)
    return results

# ============================================================
print(f"Hindi Scraper (incremental) - {datetime.now().strftime('%H:%M:%S')}")
total_new_docs = 0
total_new_chars = 0
stats = {}
api = "https://hi.wikipedia.org/w/api.php"
seen = set()

# --- PHASE 1: Wikipedia allpages (fast) ---
print("\n[1] Wikipedia allpages...")
starts = ["अ","आ","इ","उ","ए","क","ख","ग","घ","च","छ","ज",
          "ट","ड","त","थ","द","ध","न","प","फ","ब","भ","म",
          "य","र","ल","व","श","ष","स","ह",
          "भारत","राज","नगर","जिला","विश्व","संस्","प्रा","महा","गाँव","देश"]
phase1 = []
for st in starts:
    data = get_json(api, {"action":"query","list":"allpages","apfrom":st,"aplimit":50,"apnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [p["title"] for p in data["query"].get("allpages",[]) if p["title"] not in seen]
    seen.update(titles)
    phase1.extend(fetch_wp_batch(api, titles, delay=0.25))

print(f"  => {len(phase1)} articles, {sum(len(t) for t in phase1):,} chars")
append_texts(phase1)
total_new_docs += len(phase1)
total_new_chars += sum(len(t) for t in phase1)
stats["wp_allpages"] = {"docs": len(phase1), "chars": sum(len(t) for t in phase1)}

# --- PHASE 2: Wikipedia search ---
print("\n[2] Wikipedia search...")
terms = [
    "भारत","इतिहास","भूगोल","विज्ञान","गणित","जीवविज्ञान","भौतिकी",
    "रसायन","कम्प्यूटर","क्रिकेट","संगीत","दर्शन","राजनीति",
    "अर्थशास्त्र","शिक्षा","चिकित्सा","पर्यावरण","अंतरिक्ष","धर्म",
    "फिल्म","महाभारत","रामायण","स्वतंत्रता","संविधान","कृषि",
    "हिमालय","गंगा","रेलवे","उद्योग","कविता","उपन्यास","नाटक",
    "मुगल","राजपूत","मराठा","गुप्त","मौर्य","वेद","पुराण",
    "राजस्थान","उत्तर प्रदेश","मध्य प्रदेश","बिहार","महाराष्ट्र",
    "दिल्ली","मुम्बई","कोलकाता","चेन्नई","लखनऊ","जयपुर",
    "पंजाब","गुजरात","हरियाणा","झारखंड","छत्तीसगढ़",
    "नर्मदा","यमुना","गोदावरी","कावेरी","ब्रह्मपुत्र",
    "आयुर्वेद","योग","प्राणायाम","संस्कृत","प्राकृत",
    "बॉलीवुड","टेलीविजन","पत्रकारिता","समाचार",
    "वायुसेना","थलसेना","नौसेना","परमाणु","मिसाइल",
    "लोकसभा","राज्यसभा","चुनाव","न्यायालय",
    "जलवायु","वर्षा","बाढ़","सूखा","भूकम्प","ज्वालामुखी",
]
phase2 = []
for term in terms:
    data = get_json(api, {"action":"query","list":"search","srsearch":term,"srlimit":20,"srnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [r["title"] for r in data["query"].get("search",[]) if r["title"] not in seen]
    seen.update(titles)
    if titles:
        phase2.extend(fetch_wp_batch(api, titles, delay=0.25))

print(f"  => {len(phase2)} articles, {sum(len(t) for t in phase2):,} chars")
append_texts(phase2)
total_new_docs += len(phase2)
total_new_chars += sum(len(t) for t in phase2)
stats["wp_search"] = {"docs": len(phase2), "chars": sum(len(t) for t in phase2)}

# --- PHASE 3: Wikipedia categories ---
print("\n[3] Wikipedia categories...")
cats = [
    "श्रेणी:भारत के राज्य","श्रेणी:भारत के नगर",
    "श्रेणी:भारत के जिले","श्रेणी:भारतीय व्यक्तित्व",
    "श्रेणी:हिन्दी फ़िल्में","श्रेणी:भारतीय अभिनेता",
    "श्रेणी:भारतीय लेखक","श्रेणी:हिन्दी कवि",
    "श्रेणी:हिन्दू देवी-देवता","श्रेणी:भारतीय त्योहार",
    "श्रेणी:भारत की नदियाँ","श्रेणी:भारतीय राजनीतिज्ञ",
    "श्रेणी:भारत के प्रधानमन्त्री","श्रेणी:क्रिकेट खिलाड़ी",
    "श्रेणी:भारतीय वैज्ञानिक","श्रेणी:हिन्दी साहित्य",
    "श्रेणी:विश्व धरोहर स्थल","श्रेणी:संस्कृत ग्रन्थ",
    "श्रेणी:भारत के राष्ट्रीय उद्यान",
    "श्रेणी:भारतीय स्वतन्त्रता संग्राम",
]
phase3 = []
for cat in cats:
    data = get_json(api, {"action":"query","list":"categorymembers","cmtitle":cat,"cmlimit":50,"cmtype":"page","format":"json"})
    if not data or "query" not in data: continue
    titles = [m["title"] for m in data["query"].get("categorymembers",[]) if m["title"] not in seen]
    seen.update(titles)
    if titles:
        phase3.extend(fetch_wp_batch(api, titles, delay=0.25))

print(f"  => {len(phase3)} articles, {sum(len(t) for t in phase3):,} chars")
append_texts(phase3)
total_new_docs += len(phase3)
total_new_chars += sum(len(t) for t in phase3)
stats["wp_categories"] = {"docs": len(phase3), "chars": sum(len(t) for t in phase3)}

# --- PHASE 4: REST API random ---
print("\n[4] REST API random articles...")
phase4 = []
for i in range(80):
    try:
        r = S.get("https://hi.wikipedia.org/api/rest_v1/page/random/summary", timeout=8)
        if r.status_code != 200: continue
        data = r.json()
        title = data.get("title","")
        if title in seen: continue
        seen.add(title)
        # Get full extract
        full = get_json(api, {"action":"query","titles":title,"prop":"extracts","explaintext":"true","format":"json"})
        if full and "query" in full:
            for pid, p in full["query"].get("pages",{}).items():
                if pid != "-1":
                    t = clean(p.get("extract",""))
                    if valid(t):
                        phase4.append(t)
        time.sleep(0.2)
    except: pass

print(f"  => {len(phase4)} articles, {sum(len(t) for t in phase4):,} chars")
append_texts(phase4)
total_new_docs += len(phase4)
total_new_chars += sum(len(t) for t in phase4)
stats["wp_rest_random"] = {"docs": len(phase4), "chars": sum(len(t) for t in phase4)}

# --- PHASE 5: Wikisource ---
print("\n[5] Hindi Wikisource...")
ws_api = "https://hi.wikisource.org/w/api.php"
ws_starts = ["अ","क","ग","च","ज","त","द","न","प","ब","भ","म","र","स","ह"]
phase5 = []
for st in ws_starts:
    data = get_json(ws_api, {"action":"query","list":"allpages","apfrom":st,"aplimit":50,"apnamespace":0,"format":"json"})
    if not data or "query" not in data: continue
    titles = [p["title"] for p in data["query"].get("allpages",[])]
    phase5.extend(fetch_wp_batch(ws_api, titles, delay=0.3))

print(f"  => {len(phase5)} pages, {sum(len(t) for t in phase5):,} chars")
append_texts(phase5)
total_new_docs += len(phase5)
total_new_chars += sum(len(t) for t in phase5)
stats["wikisource"] = {"docs": len(phase5), "chars": sum(len(t) for t in phase5)}

# --- PHASE 6: News sites ---
print("\n[6] News sites...")
phase6 = []

# NBT
nbt_base = "https://navbharattimes.indiatimes.com"
try:
    links = set()
    for page_url in [nbt_base, nbt_base+"/india/", nbt_base+"/world/", nbt_base+"/business/"]:
        html = get_html(page_url)
        if not html: continue
        soup = BeautifulSoup(html, 'lxml')
        for a in soup.find_all('a', href=True):
            h = a['href']
            if '/articleshow/' in h:
                if h.startswith('/'): h = nbt_base + h
                if 'navbharattimes' in h: links.add(h)
        time.sleep(0.1)

    print(f"  NBT: {len(links)} links")
    for link in list(links)[:100]:
        html = get_html(link)
        if not html: continue
        soup = BeautifulSoup(html, 'lxml')
        text = ""
        for sel in ['div._3WlLe','div.ga-headlines','article','div.Normal']:
            el = soup.select_one(sel)
            if el: text = clean(el.get_text()); break
        if not text:
            text = clean(' '.join(p.get_text() for p in soup.find_all('p')))
        if valid(text):
            phase6.append(text)
        time.sleep(0.15)
    print(f"  NBT: got {len(phase6)}")
except Exception as e:
    print(f"  NBT error: {e}")

# Amarujala
try:
    html = get_html("https://www.amarujala.com/india-news")
    if html:
        soup = BeautifulSoup(html, 'lxml')
        links = set()
        for a in soup.find_all('a', href=True):
            h = a['href']
            if h.startswith('/') and len(h) > 10:
                links.add("https://www.amarujala.com" + h)
        print(f"  Amarujala: {len(links)} links")
        for link in list(links)[:50]:
            html = get_html(link)
            if not html: continue
            soup = BeautifulSoup(html, 'lxml')
            el = soup.find('div', class_='story-content') or soup.find('article')
            if el:
                text = clean(el.get_text())
                if valid(text): phase6.append(text)
            time.sleep(0.15)
except Exception as e:
    print(f"  Amarujala error: {e}")

print(f"  => {len(phase6)} news articles, {sum(len(t) for t in phase6):,} chars")
append_texts(phase6)
total_new_docs += len(phase6)
total_new_chars += sum(len(t) for t in phase6)
stats["news"] = {"docs": len(phase6), "chars": sum(len(t) for t in phase6)}

# --- FINAL STATS ---
print(f"\n{'='*60}")
with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
    total_file_chars = len(f.read())

final_stats = {
    "timestamp": datetime.now().isoformat(),
    "this_run_documents": total_new_docs,
    "this_run_characters": total_new_chars,
    "total_file_characters": total_file_chars,
    "total_file_bytes": os.path.getsize(OUTPUT_FILE),
    "sources": stats
}
with open(STATS_FILE, 'w', encoding='utf-8') as f:
    json.dump(final_stats, f, indent=2, ensure_ascii=False)

print(f"FINAL: {total_new_docs} new docs, {total_new_chars:,} new chars")
print(f"TOTAL FILE: {total_file_chars:,} chars, {os.path.getsize(OUTPUT_FILE):,} bytes")
for k,v in stats.items():
    print(f"  {k}: {v['docs']} docs, {v['chars']:,} chars")
print(f"Done at {datetime.now().strftime('%H:%M:%S')}")
