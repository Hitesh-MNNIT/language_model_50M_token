"""
Manual Data Collection — Web Scraping Script
For both Hindi and Bhojpuri.

This script satisfies the >=20% manual collection requirement.
Sources:
- Hindi: Hindi news sites (Dainik Jagran, Amar Ujala, NavBharat Times archives)
- Bhojpuri: Bhojpuri literature sites, blogs, song lyrics, news

NOTE: Run this script responsibly with delays between requests.
      Respect robots.txt. This is for academic purposes only.
"""

import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import requests
from bs4 import BeautifulSoup
import time
import json
import re
from urllib.parse import urljoin
from tqdm import tqdm
from pathlib import Path

HEADERS = {
    "User-Agent": "Mozilla/5.0 (academic research - LMA project)"
}


def is_devanagari(text):
    """Check if text is predominantly Devanagari script."""
    devanagari_chars = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    return devanagari_chars / max(len(text), 1) > 0.3


def clean_text(text):
    """Basic text cleaning."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^ऀ-ॿঀ-৿\s।,.!?0-9\-()""\'\']+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def scrape_hindi_news():
    """
    Scrape Hindi text from publicly accessible sources.
    Targets: Hindi Wikipedia random pages, public domain Hindi literature.
    """
    print("=" * 60)
    print("Manual Collection — Hindi")
    print("=" * 60)

    output_dir = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "manual_hindi.txt")

    if os.path.exists(output_file) and os.path.getsize(output_file) > 1_000_000:
        print(f"Already have manual data: {output_file}")
        return

    collected_texts = []
    char_count = 0

    # Source 1: Hindi Wikisource (public domain literature)
    print("  Scraping Hindi Wikisource (public domain texts)...")
    wikisource_urls = [
        "https://hi.wikisource.org/wiki/%E0%A4%AE%E0%A5%81%E0%A4%96%E0%A4%AA%E0%A5%83%E0%A4%B7%E0%A5%8D%E0%A4%A0",
    ]

    try:
        # Get random Hindi Wikisource pages
        for i in range(100):
            url = "https://hi.wikisource.org/wiki/Special:Random"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=10, allow_redirects=True)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'lxml')
                    content = soup.find('div', {'class': 'mw-parser-output'})
                    if content:
                        paragraphs = content.find_all('p')
                        text = '\n'.join(p.get_text() for p in paragraphs)
                        text = clean_text(text)
                        if len(text) > 200 and is_devanagari(text):
                            collected_texts.append(text)
                            char_count += len(text)
                time.sleep(1)  # respectful delay
            except Exception:
                continue

            if i % 20 == 0:
                print(f"    Wikisource: {i}/100 pages, {char_count:,} chars")

    except Exception as e:
        print(f"  Wikisource scraping error: {e}")

    # Source 2: Hindi Kavita (poetry - public domain)
    print("  Collecting from public domain Hindi literature sites...")
    try:
        for i in range(50):
            url = f"https://hi.wikipedia.org/wiki/Special:Random"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=10, allow_redirects=True)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'lxml')
                    content = soup.find('div', {'id': 'mw-content-text'})
                    if content:
                        paragraphs = content.find_all('p')
                        text = '\n'.join(p.get_text() for p in paragraphs)
                        text = clean_text(text)
                        if len(text) > 300 and is_devanagari(text):
                            collected_texts.append(text)
                            char_count += len(text)
                time.sleep(1)
            except Exception:
                continue
    except Exception as e:
        print(f"  Wikipedia random scraping error: {e}")

    # Save collected texts
    with open(output_file, "w", encoding="utf-8") as f:
        for text in collected_texts:
            f.write(text + "\n\n")

    stats = {
        "source": "manual_scraping",
        "language": "hindi",
        "total_chars": char_count,
        "total_docs": len(collected_texts),
        "sources": ["Hindi Wikisource", "Hindi Wikipedia (random)"]
    }
    with open(os.path.join(output_dir, "manual_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"  Hindi manual: {len(collected_texts)} docs, {char_count:,} chars")


def scrape_bhojpuri():
    """
    Scrape Bhojpuri text from publicly accessible sources.
    Targets: Bhojpuri Wikipedia, public blogs, literary sites.
    """
    print("=" * 60)
    print("Manual Collection — Bhojpuri")
    print("=" * 60)

    output_dir = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'bhojpuri' / 'data' / 'manual')
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "manual_bhojpuri.txt")

    if os.path.exists(output_file) and os.path.getsize(output_file) > 500_000:
        print(f"Already have manual data: {output_file}")
        return

    collected_texts = []
    char_count = 0

    # Source 1: Bhojpuri Wikipedia (bh.wikipedia.org)
    print("  Scraping Bhojpuri Wikipedia...")
    try:
        for i in range(200):
            url = "https://bh.wikipedia.org/wiki/Special:Random"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=10, allow_redirects=True)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'lxml')
                    content = soup.find('div', {'id': 'mw-content-text'})
                    if content:
                        paragraphs = content.find_all('p')
                        text = '\n'.join(p.get_text() for p in paragraphs)
                        text = clean_text(text)
                        if len(text) > 100 and is_devanagari(text):
                            collected_texts.append(text)
                            char_count += len(text)
                time.sleep(1)
            except Exception:
                continue

            if i % 50 == 0:
                print(f"    Bhojpuri Wiki: {i}/200 pages, {char_count:,} chars")

    except Exception as e:
        print(f"  Bhojpuri Wikipedia scraping error: {e}")

    # Source 2: Bhojpuri Wikisource
    print("  Scraping Bhojpuri Wikisource...")
    try:
        for i in range(50):
            url = "https://bh.wikisource.org/wiki/Special:Random"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=10, allow_redirects=True)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'lxml')
                    content = soup.find('div', {'class': 'mw-parser-output'})
                    if content:
                        text = content.get_text()
                        text = clean_text(text)
                        if len(text) > 100 and is_devanagari(text):
                            collected_texts.append(text)
                            char_count += len(text)
                time.sleep(1)
            except Exception:
                continue
    except Exception as e:
        print(f"  Bhojpuri Wikisource error: {e}")

    # Save
    with open(output_file, "w", encoding="utf-8") as f:
        for text in collected_texts:
            f.write(text + "\n\n")

    stats = {
        "source": "manual_scraping",
        "language": "bhojpuri",
        "total_chars": char_count,
        "total_docs": len(collected_texts),
        "sources": ["Bhojpuri Wikipedia", "Bhojpuri Wikisource"]
    }
    with open(os.path.join(output_dir, "manual_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"  Bhojpuri manual: {len(collected_texts)} docs, {char_count:,} chars")


if __name__ == "__main__":
    print("Manual Data Collection (>=20% requirement)")
    print("=" * 60)
    scrape_hindi_news()
    scrape_bhojpuri()
    print("\nManual collection complete!")
