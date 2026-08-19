#!/usr/bin/env python3
"""
Explore AI4Bharat website and HuggingFace org for Hindi and Bhojpuri text resources.
Saves a report to scripts/available_datasets_report.json
"""

import requests
import json
import os
import sys
import re
import time
from urllib.parse import urljoin, urlparse
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research)"}
TIMEOUT = 30
REPORT_PATH = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'scripts' / 'available_datasets_report.json')
HINDI_RAW = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'raw')
BHOJPURI_RAW = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'bhojpuri' / 'data' / 'raw')

os.makedirs(HINDI_RAW, exist_ok=True)
os.makedirs(BHOJPURI_RAW, exist_ok=True)

all_datasets = []


def safe_get(url, **kwargs):
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, **kwargs)
        r.raise_for_status()
        return r
    except Exception as e:
        print(f"  [WARN] Failed to fetch {url}: {e}")
        return None


def detect_lang(text):
    text_lower = text.lower()
    has_hindi = any(k in text_lower for k in [
        'hindi', ' hi ', '"hi"', "'hi'", 'hin', 'devanagari', 'indic',
        'samanantar', 'sangraha', 'anudesh', 'shrutilipi', 'indiccorp'
    ])
    has_bhojpuri = any(k in text_lower for k in [
        'bhojpuri', 'bho', '"bho"', "'bho'"
    ])
    return has_hindi, has_bhojpuri


# ============================================================
# SECTION 1: Scrape AI4Bharat website
# ============================================================
print("\n" + "="*60)
print("SECTION 1: Scraping AI4Bharat Website")
print("="*60)

ai4bharat_urls = [
    "https://ai4bharat.iitm.ac.in/",
    "https://ai4bharat.iitm.ac.in/datasets",
    "https://indicnlp.ai4bharat.org/",
    "https://indicnlp.ai4bharat.org/corpora/",
    "https://indicnlp.ai4bharat.org/indic-corp/",
]

web_datasets = {}

for url in ai4bharat_urls:
    print(f"\nFetching: {url}")
    r = safe_get(url)
    if r is None:
        continue
    text = r.text

    # find all hrefs
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', text)
    # find direct download links
    download_links = [h for h in hrefs if any(ext in h.lower() for ext in
                      ['.txt', '.zip', '.gz', '.tar', '.csv', '.tsv', '.json',
                       'download', 'corpus', 'data'])]

    print(f"  Found {len(hrefs)} links, {len(download_links)} potential data links")

    for link in download_links[:30]:
        abs_link = urljoin(url, link) if not link.startswith('http') else link
        has_hi, has_bho = detect_lang(link)
        # Also check surrounding context in page
        link_context = ""
        idx = text.find(link)
        if idx != -1:
            link_context = text[max(0, idx-100):idx+200]
        ctx_hi, ctx_bho = detect_lang(link_context)
        has_hi = has_hi or ctx_hi
        has_bho = has_bho or ctx_bho
        print(f"    LINK: {abs_link[:100]}  hi={has_hi} bho={has_bho}")
        key = abs_link
        if key not in web_datasets:
            web_datasets[key] = {
                "id": abs_link,
                "source": "ai4bharat_web",
                "has_hindi": has_hi,
                "has_bhojpuri": has_bho,
                "description": link_context.strip()[:200],
                "size": "unknown"
            }

    # Look for dataset names/mentions
    dataset_mentions = re.findall(
        r'(IndicCorp|Sangraha|Samanantar|Anudesh|Shrutilipi|IndicSUPERB|'
        r'IndicNLP|Aksharantar|Bhojpuri|Naamapadam|AI4Bharat[- ]\w+)',
        text, re.IGNORECASE
    )
    if dataset_mentions:
        unique_mentions = list(set(dataset_mentions))
        print(f"  Dataset mentions: {unique_mentions[:15]}")

print(f"\nFound {len(web_datasets)} potential web data links")


# ============================================================
# SECTION 2: HuggingFace AI4Bharat org
# ============================================================
print("\n" + "="*60)
print("SECTION 2: HuggingFace AI4Bharat Org")
print("="*60)

hf_url = "https://huggingface.co/api/datasets?author=ai4bharat&limit=100"
print(f"Fetching: {hf_url}")
r = safe_get(hf_url)
hf_ai4bharat = []
if r:
    try:
        hf_ai4bharat = r.json()
        print(f"Found {len(hf_ai4bharat)} datasets from ai4bharat org")
    except Exception as e:
        print(f"  [WARN] Could not parse JSON: {e}")

for ds in hf_ai4bharat:
    ds_id = ds.get('id', '')
    desc = ds.get('description', '') or ''
    tags = ds.get('tags', []) or []
    tags_str = ' '.join(str(t) for t in tags)
    combined = f"{ds_id} {desc} {tags_str}".lower()

    has_hi = any(k in combined for k in [
        'hindi', ' hi ', '"hi"', 'hin', 'devanagari', 'indiccorp',
        'samanantar', 'sangraha', '-hi-', '_hi_', 'hi-'
    ])
    has_bho = any(k in combined for k in ['bhojpuri', 'bho', '"bho"'])

    # Also check if 'hi' appears in language tags
    lang_tags = [t for t in tags if isinstance(t, str) and t.startswith('language:')]
    if 'language:hi' in lang_tags or 'language:hin' in lang_tags:
        has_hi = True
    if 'language:bho' in lang_tags:
        has_bho = True

    print(f"  {ds_id:60s} hi={has_hi} bho={has_bho} | {desc[:60]}")

    entry = {
        "id": ds_id,
        "source": "huggingface_ai4bharat",
        "has_hindi": has_hi,
        "has_bhojpuri": has_bho,
        "description": desc[:200],
        "tags": tags[:10],
        "size": ds.get('cardData', {}).get('dataset_info', {}) if isinstance(ds.get('cardData'), dict) else "unknown"
    }
    all_datasets.append(entry)

print(f"\nTotal from ai4bharat HF org: {len(hf_ai4bharat)}")
hindi_ds = [d for d in all_datasets if d['has_hindi'] and d['source'] == 'huggingface_ai4bharat']
bho_ds = [d for d in all_datasets if d['has_bhojpuri'] and d['source'] == 'huggingface_ai4bharat']
print(f"  With Hindi: {len(hindi_ds)}")
print(f"  With Bhojpuri: {len(bho_ds)}")


# ============================================================
# SECTION 3: Other HuggingFace orgs
# ============================================================
print("\n" + "="*60)
print("SECTION 3: Other HuggingFace Orgs")
print("="*60)

other_queries = [
    ("https://huggingface.co/api/datasets?author=cfilt&limit=50", "IIT Bombay cfilt"),
    ("https://huggingface.co/api/datasets?search=bhojpuri&limit=50", "bhojpuri search"),
    ("https://huggingface.co/api/datasets?search=hindi+corpus&limit=50", "hindi corpus search"),
    ("https://huggingface.co/api/datasets?search=indicnlp&limit=50", "indicnlp search"),
    ("https://huggingface.co/api/datasets?search=indic+language&limit=50", "indic language search"),
]

for url, label in other_queries:
    print(f"\nFetching [{label}]: {url}")
    r = safe_get(url)
    if r is None:
        continue
    try:
        ds_list = r.json()
    except Exception as e:
        print(f"  [WARN] JSON parse error: {e}")
        continue

    print(f"  Got {len(ds_list)} results")
    for ds in ds_list:
        ds_id = ds.get('id', '')
        desc = ds.get('description', '') or ''
        tags = ds.get('tags', []) or []
        tags_str = ' '.join(str(t) for t in tags)
        combined = f"{ds_id} {desc} {tags_str}".lower()

        has_hi = any(k in combined for k in [
            'hindi', ' hi ', '"hi"', 'hin', 'devanagari', 'indiccorp',
            'samanantar', 'sangraha', '-hi-', '_hi_',
        ])
        has_bho = any(k in combined for k in ['bhojpuri', 'bho', '"bho"'])

        lang_tags = [t for t in tags if isinstance(t, str) and t.startswith('language:')]
        if 'language:hi' in lang_tags or 'language:hin' in lang_tags:
            has_hi = True
        if 'language:bho' in lang_tags:
            has_bho = True

        if has_hi or has_bho:
            print(f"    MATCH: {ds_id:55s} hi={has_hi} bho={has_bho} | {desc[:50]}")

        # avoid duplicates
        existing_ids = {d['id'] for d in all_datasets}
        if ds_id not in existing_ids:
            all_datasets.append({
                "id": ds_id,
                "source": f"huggingface_{label.replace(' ', '_')}",
                "has_hindi": has_hi,
                "has_bhojpuri": has_bho,
                "description": desc[:200],
                "tags": tags[:10],
                "size": "unknown"
            })


# ============================================================
# SECTION 4: Add web datasets to report
# ============================================================
print("\n" + "="*60)
print("SECTION 4: Merging web datasets")
print("="*60)

for k, v in web_datasets.items():
    existing_ids = {d['id'] for d in all_datasets}
    if v['id'] not in existing_ids:
        all_datasets.append(v)

print(f"Total datasets in report: {len(all_datasets)}")
hindi_total = [d for d in all_datasets if d['has_hindi']]
bho_total = [d for d in all_datasets if d['has_bhojpuri']]
print(f"  With Hindi: {len(hindi_total)}")
print(f"  With Bhojpuri: {len(bho_total)}")


# ============================================================
# SECTION 5: Attempt downloads of key datasets
# ============================================================
print("\n" + "="*60)
print("SECTION 5: Attempting downloads of key datasets")
print("="*60)

# Key known datasets to try downloading
download_targets = [
    # Hindi datasets
    {
        "name": "ai4bharat_sangraha_hi",
        "hf_id": "ai4bharat/sangraha",
        "lang": "hindi",
        "urls": [
            "https://huggingface.co/datasets/ai4bharat/sangraha/resolve/main/README.md",
        ]
    },
    {
        "name": "ai4bharat_indiccorp_hi",
        "hf_id": "ai4bharat/IndicCorp",
        "lang": "hindi",
        "urls": [
            "https://huggingface.co/datasets/ai4bharat/IndicCorp/resolve/main/README.md",
        ]
    },
    {
        "name": "cfilt_iitb_en_hi",
        "hf_id": "cfilt/iitb-english-hindi",
        "lang": "hindi",
        "urls": [
            "https://huggingface.co/datasets/cfilt/iitb-english-hindi/resolve/main/README.md",
        ]
    },
]

download_results = []
for target in download_targets:
    print(f"\n  Checking: {target['hf_id']}")
    # First check dataset card via API
    card_url = f"https://huggingface.co/api/datasets/{target['hf_id']}"
    r = safe_get(card_url)
    if r:
        try:
            info = r.json()
            desc = info.get('cardData', {})
            tags = info.get('tags', [])
            downloads = info.get('downloads', 0)
            likes = info.get('likes', 0)
            print(f"    Found: downloads={downloads}, likes={likes}, tags={tags[:5]}")
            download_results.append({
                "id": target['hf_id'],
                "downloads": downloads,
                "likes": likes,
                "lang": target['lang'],
                "tags": tags[:10]
            })
        except Exception as e:
            print(f"    [WARN] {e}")

    # Try README
    for url in target['urls']:
        r = safe_get(url)
        if r:
            print(f"    README accessible at {url}")
            lang_dir = HINDI_RAW if target['lang'] == 'hindi' else BHOJPURI_RAW
            fname = f"{target['name']}_README.md"
            fpath = os.path.join(lang_dir, fname)
            if not os.path.exists(fpath):
                with open(fpath, 'w', encoding='utf-8') as f:
                    f.write(r.text)
                print(f"    Saved README to {fpath}")
            else:
                print(f"    README already exists at {fpath}")
        time.sleep(0.5)


# ============================================================
# SECTION 6: Try downloading actual text files from known sources
# ============================================================
print("\n" + "="*60)
print("SECTION 6: Attempting text file downloads")
print("="*60)

# Try IndicNLP corpus direct downloads
indicnlp_urls = [
    # IndicNLP website corpora
    ("https://indicnlp.ai4bharat.org/corpora/", "indicnlp_corpora_page"),
    ("https://storage.googleapis.com/ai4bharat-public-indic-nlp-data/indicnlp-corpus/indicnlp_corpus.zip", "indicnlp_corpus_zip"),
]

for url, name in indicnlp_urls:
    print(f"\n  Trying: {url}")
    r = safe_get(url, stream=True, allow_redirects=True)
    if r:
        ctype = r.headers.get('Content-Type', '')
        clen = r.headers.get('Content-Length', 'unknown')
        print(f"    Content-Type: {ctype}, Size: {clen} bytes")

        if 'html' in ctype.lower():
            # Parse for download links
            text = r.text
            dl_links = re.findall(r'href=["\']([^"\']*(?:\.txt|\.gz|\.zip|\.tar)[^"\']*)["\']', text)
            print(f"    Found {len(dl_links)} file download links on page")
            for lnk in dl_links[:10]:
                abs_lnk = urljoin(url, lnk) if not lnk.startswith('http') else lnk
                print(f"      {abs_lnk}")
        elif any(ext in url for ext in ['.zip', '.gz', '.tar', '.txt']):
            # Try to download small files (< 100MB)
            if clen != 'unknown' and int(clen) > 100_000_000:
                print(f"    [SKIP] File too large ({clen} bytes)")
            else:
                fname = os.path.basename(urlparse(url).path)
                fpath = os.path.join(HINDI_RAW, fname)
                if os.path.exists(fpath):
                    print(f"    Already exists: {fpath}")
                else:
                    print(f"    Downloading to {fpath}...")
                    content = b''
                    for chunk in r.iter_content(chunk_size=8192):
                        content += chunk
                        if len(content) > 100_000_000:
                            print("    [ABORT] Too large, stopping")
                            break
                    else:
                        with open(fpath, 'wb') as f:
                            f.write(content)
                        print(f"    Saved {len(content)} bytes to {fpath}")
    time.sleep(0.5)


# Also try the HuggingFace datasets viewer API for small datasets
print("\n--- Trying HF dataset viewer API for small Bhojpuri datasets ---")
bho_hf_datasets = [
    "ai4bharat/sangraha",  # might have bho split
    "uonlp/CulturaX",     # might have bho
]

# Check the splits available in sangraha
for ds_id in ["ai4bharat/sangraha"]:
    splits_url = f"https://datasets-server.huggingface.co/splits?dataset={ds_id}"
    print(f"\n  Checking splits for {ds_id}: {splits_url}")
    r = safe_get(splits_url)
    if r:
        try:
            data = r.json()
            splits = data.get('splits', [])
            print(f"  Available splits ({len(splits)}):")
            for s in splits[:20]:
                config = s.get('config', '')
                split = s.get('split', '')
                has_hi = 'hi' in config.lower() or 'hin' in config.lower() or 'hindi' in config.lower()
                has_bho = 'bho' in config.lower() or 'bhojpuri' in config.lower()
                if has_hi or has_bho:
                    print(f"    *** {config}/{split}  hi={has_hi} bho={has_bho}")
                else:
                    print(f"    {config}/{split}")
        except Exception as e:
            print(f"  [WARN] {e}")
    time.sleep(0.5)

# Check parquet files for sangraha Hindi
print("\n--- Checking parquet file list for sangraha Hindi ---")
parquet_url = "https://huggingface.co/api/datasets/ai4bharat/sangraha/parquet/hi"
r = safe_get(parquet_url)
if r:
    try:
        data = r.json()
        print(f"  Parquet files for sangraha/hi: {json.dumps(data)[:300]}")
    except:
        print(f"  Response: {r.text[:200]}")

# ============================================================
# SECTION 7: Final summary & save report
# ============================================================
print("\n" + "="*60)
print("SECTION 7: Final Summary")
print("="*60)

# Deduplicate
seen_ids = set()
unique_datasets = []
for d in all_datasets:
    if d['id'] not in seen_ids:
        seen_ids.add(d['id'])
        unique_datasets.append(d)

hindi_ds = [d for d in unique_datasets if d['has_hindi']]
bho_ds = [d for d in unique_datasets if d['has_bhojpuri']]

print(f"\nTotal unique datasets found: {len(unique_datasets)}")
print(f"  Datasets with Hindi:     {len(hindi_ds)}")
print(f"  Datasets with Bhojpuri: {len(bho_ds)}")

print("\nHindi datasets:")
for d in hindi_ds:
    print(f"  - {d['id']} [{d['source']}]")

print("\nBhojpuri datasets:")
for d in bho_ds:
    print(f"  - {d['id']} [{d['source']}]")

# Save report
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
report = {
    "generated_at": "2026-08-14",
    "total_datasets": len(unique_datasets),
    "hindi_count": len(hindi_ds),
    "bhojpuri_count": len(bho_ds),
    "datasets": unique_datasets
}

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"\nReport saved to: {REPORT_PATH}")
print("\nDone.")
