#!/usr/bin/env python3
"""
Hindi scraper - Round 3 with proper User-Agent and mixed strategies.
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

# IMPORTANT: Wikimedia requires proper User-Agent with contact info
UA = "HindiLMA/1.0 (academic research project; contact: lma-hindi@example.org)"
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
        r = S.get(url, params=params, timeout=15)
        if r.status_code == 200:
            return r.json()
        elif r.status_code == 429:
            print(f"    Rate limited, waiting 5s...")
            time.sleep(5)
            r = S.get(url, params=params, timeout=15)
            if r.status_code == 200: return r.json()
    except: pass
    return None

def get_html(url):
    try:
        r = S.get(url, timeout=15)
        if r.status_code == 200: return r.text
    except: pass
    return None

def fetch_extracts(api_url, titles):
    """Fetch plaintext extracts for titles from MediaWiki API."""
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
        time.sleep(0.5)  # Be polite
    return results

print(f"Hindi Scraper Round 3 - {datetime.now().strftime('%H:%M:%S')}")
print(f"Using UA: {UA}")
all_texts = []
stats = {}

# ============================================================
# 1. Wikipedia allpages - diverse starting points
# ============================================================
print("\n[1/6] Wikipedia allpages enumeration...")
api = "https://hi.wikipedia.org/w/api.php"
starts = [
    "अ","आ","इ","उ","ए","ऐ","ओ","औ",
    "क","ख","ग","घ","च","छ","ज","झ",
    "ट","ठ","ड","ढ","त","थ","द","ध","न",
    "प","फ","ब","भ","म","य","र","ल","व","श","ष","स","ह",
    "भारत","राज","नगर","जिला","विद्या","संस्","प्रा","महा",
    "गाँव","नदी","पर्वत","देश","राष्ट्र","विश्व","समा","जन",
]
wp_allp = []
seen_titles = set()

for st in starts:
    if len(wp_allp) >= 600:
        break
    data = get_json(api, {
        "action": "query", "list": "allpages",
        "apfrom": st, "aplimit": 50, "apnamespace": 0, "format": "json"
    })
    if not data or "query" not in data:
        time.sleep(1)
        continue
    titles = [p["title"] for p in data["query"].get("allpages",[]) if p["title"] not in seen_titles]
    seen_titles.update(titles)
    wp_allp.extend(fetch_extracts(api, titles))
    if len(wp_allp) % 100 < 50:
        print(f"  Progress: {len(wp_allp)} articles")

print(f"  => {len(wp_allp)} articles, {sum(len(t) for t in wp_allp):,} chars")
all_texts.extend(wp_allp)
stats["wp_allpages"] = {"docs": len(wp_allp), "chars": sum(len(t) for t in wp_allp)}

# ============================================================
# 2. Wikipedia search
# ============================================================
print("\n[2/6] Wikipedia search...")
terms = [
    "भारत इतिहास","भारत भूगोल","हिन्दी साहित्य","विज्ञान प्रौद्योगिकी",
    "गणित","जीव विज्ञान","भौतिकी","रसायन शास्त्र","कम्प्यूटर विज्ञान",
    "क्रिकेट","हॉकी","फुटबॉल","कबड्डी","ओलम्पिक",
    "संगीत राग","शास्त्रीय नृत्य","चित्रकला","वास्तुकला",
    "राजनीति लोकतंत्र","अर्थशास्त्र","संविधान न्यायालय",
    "शिक्षा विश्वविद्यालय","चिकित्सा रोग","पर्यावरण प्रदूषण",
    "अंतरिक्ष ग्रह","हिन्दू धर्म","इस्लाम","बौद्ध धर्म","जैन धर्म","सिख धर्म",
    "महाभारत","रामायण वाल्मीकि","वेद उपनिषद","पुराण",
    "मुगल साम्राज्य","मराठा","राजपूत","दिल्ली सल्तनत",
    "स्वतंत्रता संग्राम","गांधी","नेहरू","सुभाष",
    "उत्तर प्रदेश","राजस्थान","मध्य प्रदेश","बिहार","महाराष्ट्र",
    "गुजरात","पंजाब","हरियाणा","छत्तीसगढ़","झारखंड",
    "दिल्ली","मुम्बई","कोलकाता","चेन्नई","बंगलौर",
    "गंगा नदी","यमुना","ब्रह्मपुत्र","नर्मदा","गोदावरी",
    "हिमालय","विंध्य","अरावली","सतपुड़ा",
    "रेलवे भारतीय","वायुसेना","सेना नौसेना",
    "कृषि सिंचाई","उद्योग कारखाना","व्यापार निर्यात",
    "लोकसभा राज्यसभा","चुनाव मतदान",
    "सिनेमा बॉलीवुड","टेलीविजन","रेडियो मीडिया",
    "कविता कवि","उपन्यासकार","नाटक रंगमंच","पत्रकारिता",
    "आयुर्वेद योग","प्राणायाम ध्यान",
    "कम्प्यूटर इंटरनेट","मोबाइल फ़ोन","सॉफ्टवेयर",
    "जलवायु मौसम","वर्षा बाढ़","सूखा भूकम्प",
]
wp_search = []
for term in terms:
    data = get_json(api, {"action":"query","list":"search","srsearch":term,"srlimit":20,"srnamespace":0,"format":"json"})
    if not data or "query" not in data:
        time.sleep(1)
        continue
    titles = [r["title"] for r in data["query"].get("search",[]) if r["title"] not in seen_titles]
    seen_titles.update(titles)
    if titles:
        wp_search.extend(fetch_extracts(api, titles))
    if len(wp_search) % 100 < 20:
        print(f"  Progress: {len(wp_search)} articles")

print(f"  => {len(wp_search)} articles, {sum(len(t) for t in wp_search):,} chars")
all_texts.extend(wp_search)
stats["wp_search"] = {"docs": len(wp_search), "chars": sum(len(t) for t in wp_search)}

# ============================================================
# 3. Wikipedia categories with continuation
# ============================================================
print("\n[3/6] Wikipedia categories (with continue)...")
cats = [
    "श्रेणी:भारत के राज्य","श्रेणी:भारत के नगर","श्रेणी:भारतीय शहर",
    "श्रेणी:भारत के जिले","श्रेणी:भारतीय व्यक्तित्व",
    "श्रेणी:हिन्दी फ़िल्में","श्रेणी:भारतीय अभिनेता","श्रेणी:भारतीय अभिनेत्री",
    "श्रेणी:भारतीय लेखक","श्रेणी:हिन्दी कवि","श्रेणी:हिन्दी उपन्यासकार",
    "श्रेणी:हिन्दू देवी-देवता","श्रेणी:भारतीय त्योहार",
    "श्रेणी:भारत के राष्ट्रीय उद्यान","श्रेणी:भारत की नदियाँ",
    "श्रेणी:भारतीय राजनीतिज्ञ","श्रेणी:भारत के प्रधानमन्त्री",
    "श्रेणी:क्रिकेट खिलाड़ी","श्रेणी:ओलम्पिक में भारत",
    "श्रेणी:भारतीय वैज्ञानिक","श्रेणी:भारतीय गणितज्ञ",
    "श्रेणी:संस्कृत ग्रन्थ","श्रेणी:हिन्दी साहित्य",
    "श्रेणी:विश्व धरोहर स्थल","श्रेणी:भारतीय स्थापत्य",
]
wp_cats = []
for cat in cats:
    cm_continue = None
    for _ in range(2):  # 2 pages per category = 100 articles max
        params = {
            "action":"query","list":"categorymembers","cmtitle":cat,
            "cmlimit":50,"cmtype":"page","format":"json"
        }
        if cm_continue:
            params["cmcontinue"] = cm_continue
        data = get_json(api, params)
        if not data or "query" not in data:
            break
        titles = [m["title"] for m in data["query"].get("categorymembers",[]) if m["title"] not in seen_titles]
        seen_titles.update(titles)
        if titles:
            wp_cats.extend(fetch_extracts(api, titles))
        cm_continue = data.get("continue",{}).get("cmcontinue")
        if not cm_continue:
            break

print(f"  => {len(wp_cats)} articles, {sum(len(t) for t in wp_cats):,} chars")
all_texts.extend(wp_cats)
stats["wp_categories"] = {"docs": len(wp_cats), "chars": sum(len(t) for t in wp_cats)}

# ============================================================
# 4. Wikipedia REST API (random articles - different rate limit)
# ============================================================
print("\n[4/6] Wikipedia REST API (random summaries + full articles)...")
rest_texts = []
for i in range(100):
    try:
        r = S.get("https://hi.wikipedia.org/api/rest_v1/page/random/summary", timeout=10)
        if r.status_code != 200:
            time.sleep(1)
            continue
        data = r.json()
        title = data.get("title", "")
        # Get full article via action API
        full = get_json(api, {"action":"query","titles":title,"prop":"extracts","explaintext":"true","format":"json"})
        if full and "query" in full:
            for pid, p in full["query"].get("pages",{}).items():
                if pid != "-1":
                    t = clean(p.get("extract",""))
                    if valid(t) and title not in seen_titles:
                        rest_texts.append(t)
                        seen_titles.add(title)
        time.sleep(0.3)
    except:
        time.sleep(1)
    if (i+1) % 25 == 0:
        print(f"  Progress: {i+1}/100 random, got {len(rest_texts)} valid")

print(f"  => {len(rest_texts)} articles, {sum(len(t) for t in rest_texts):,} chars")
all_texts.extend(rest_texts)
stats["wp_rest_random"] = {"docs": len(rest_texts), "chars": sum(len(t) for t in rest_texts)}

# ============================================================
# 5. Hindi Wikisource
# ============================================================
print("\n[5/6] Hindi Wikisource...")
ws_api = "https://hi.wikisource.org/w/api.php"
ws_starts = ["अ","आ","क","ख","ग","च","ज","त","द","न","प","ब","भ","म","र","ल","व","श","स","ह"]
ws_texts = []
for st in ws_starts:
    data = get_json(ws_api, {"action":"query","list":"allpages","apfrom":st,"aplimit":50,"apnamespace":0,"format":"json"})
    if not data or "query" not in data:
        time.sleep(1)
        continue
    titles = [p["title"] for p in data["query"].get("allpages",[])]
    ws_texts.extend(fetch_extracts(ws_api, titles))

print(f"  => {len(ws_texts)} pages, {sum(len(t) for t in ws_texts):,} chars")
all_texts.extend(ws_texts)
stats["wikisource"] = {"docs": len(ws_texts), "chars": sum(len(t) for t in ws_texts)}

# ============================================================
# 6. News sites (NBT, Jagran)
# ============================================================
print("\n[6/6] Hindi news sites...")
news_texts = []

# NavBharat Times
nbt_base = "https://navbharattimes.indiatimes.com"
try:
    html = get_html(nbt_base)
    if html:
        soup = BeautifulSoup(html, 'lxml')
        links = set()
        for a in soup.find_all('a', href=True):
            h = a['href']
            if '/articleshow/' in h:
                if h.startswith('/'): h = nbt_base + h
                if 'navbharattimes' in h: links.add(h)

        # Also try section pages
        for sec in ['/india/','/world/','/business/','/sports/','/entertainment/']:
            sec_html = get_html(nbt_base + sec)
            if sec_html:
                sec_soup = BeautifulSoup(sec_html, 'lxml')
                for a in sec_soup.find_all('a', href=True):
                    h = a['href']
                    if '/articleshow/' in h:
                        if h.startswith('/'): h = nbt_base + h
                        if 'navbharattimes' in h: links.add(h)
                time.sleep(0.2)

        print(f"  NBT: found {len(links)} article links")
        for link in list(links)[:120]:
            html = get_html(link)
            if not html: continue
            soup = BeautifulSoup(html, 'lxml')
            text = ""
            for sel in ['div._3WlLe','div.ga-headlines','div.Normal','article']:
                el = soup.select_one(sel)
                if el:
                    text = clean(el.get_text())
                    break
            if not text:
                paras = soup.find_all('p')
                text = clean(' '.join(p.get_text() for p in paras))
            if valid(text):
                news_texts.append(text)
            time.sleep(0.2)
        print(f"  NBT: got {len(news_texts)} articles")
except Exception as e:
    print(f"  NBT failed: {e}")

# Amarujala
try:
    html = get_html("https://www.amarujala.com/india-news")
    if html:
        soup = BeautifulSoup(html, 'lxml')
        links = set()
        for a in soup.find_all('a', href=True):
            h = a['href']
            if h.startswith('/') and any(x in h for x in ['/india-news/','/world/','/education/','/business/']):
                links.add("https://www.amarujala.com" + h)
            elif 'amarujala.com' in h:
                links.add(h)

        print(f"  Amarujala: found {len(links)} links")
        for link in list(links)[:60]:
            html = get_html(link)
            if not html: continue
            soup = BeautifulSoup(html, 'lxml')
            content = soup.find('div', class_='story-content') or soup.find('article') or soup.find('div', class_='article-desc')
            if content:
                text = clean(content.get_text())
                if valid(text):
                    news_texts.append(text)
            time.sleep(0.2)
except Exception as e:
    print(f"  Amarujala failed: {e}")

print(f"  => {len(news_texts)} news articles, {sum(len(t) for t in news_texts):,} chars")
all_texts.extend(news_texts)
stats["news_sites"] = {"docs": len(news_texts), "chars": sum(len(t) for t in news_texts)}

# ============================================================
# WRITE OUTPUT
# ============================================================
print(f"\n{'='*60}")
print("WRITING OUTPUT...")

with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
    for t in all_texts:
        f.write(t + "\n\n")

# Final stats
with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
    total_chars = len(f.read())

new_chars = sum(len(t) for t in all_texts)
final_stats = {
    "timestamp": datetime.now().isoformat(),
    "round3_documents": len(all_texts),
    "round3_characters": new_chars,
    "total_file_characters": total_chars,
    "total_file_bytes": os.path.getsize(OUTPUT_FILE),
    "sources": stats
}

with open(STATS_FILE, 'w', encoding='utf-8') as f:
    json.dump(final_stats, f, indent=2, ensure_ascii=False)

print(f"\nFINAL RESULTS:")
print(f"  Round 3 new docs: {len(all_texts)}")
print(f"  Round 3 new chars: {new_chars:,}")
print(f"  Total file chars: {total_chars:,}")
print(f"  Total file bytes: {os.path.getsize(OUTPUT_FILE):,}")
print(f"\nBreakdown:")
for k, v in stats.items():
    print(f"  {k}: {v['docs']} docs, {v['chars']:,} chars")
print(f"\nDone at {datetime.now().strftime('%H:%M:%S')}")
