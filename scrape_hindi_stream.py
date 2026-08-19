#!/usr/bin/env python3
"""
Stream-download and parse Hindi Wikipedia dump to get 500 articles.
Uses streaming bz2 decompression - stops download once we have enough articles.
"""

import sys
import os
import json
import time
import re
import bz2
import requests
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0"
HEADERS = {"User-Agent": USER_AGENT}
TIMEOUT = 60

HINDI_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_extra.txt')
HINDI_STATS = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_extra_stats.json')
DUMP_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'dumps')


def is_devanagari_ratio(text, threshold=0.30):
    if not text:
        return False
    devanagari_count = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    total_chars = sum(1 for ch in text if not ch.isspace())
    if total_chars == 0:
        return False
    return (devanagari_count / total_chars) >= threshold


def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def strip_wikitext(wikitext):
    if not wikitext:
        return ""
    text = re.sub(r'\{\{[^}]*\}\}', '', wikitext)
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'\[\[(?:Category|श्रेणी|वर्ग):[^\]]*\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[[^|\]]*\|([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[\[([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[https?://[^\]]*\]', '', text)
    text = re.sub(r'\[\[(?:File|Image|चित्र|फ़ाइल):[^\]]*\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r"'{2,5}", '', text)
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', '', text)
    text = re.sub(r'<[^>]+/?>', '', text)
    text = re.sub(r'==+\s*([^=]+?)\s*==+', r'\n\1\n', text)
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def stream_parse_wiki_dump(url, target=500):
    """Stream-download and parse a Wikipedia dump file, stopping after target articles."""
    print(f"  Streaming: {url}")
    articles = []
    page_count = 0

    try:
        resp = requests.get(url, headers=HEADERS, timeout=300, stream=True)
        resp.raise_for_status()
        total_size = int(resp.headers.get('content-length', 0))
        print(f"  Total file size: {total_size/(1024*1024):.1f} MB")

        decompressor = bz2.BZ2Decompressor()
        buffer = ""
        downloaded = 0
        in_text = False
        current_text = []
        ns = "0"

        for chunk in resp.iter_content(chunk_size=64*1024):  # 64KB chunks
            downloaded += len(chunk)

            try:
                decompressed = decompressor.decompress(chunk).decode('utf-8', errors='replace')
            except EOFError:
                # BZ2 stream ended - might be multi-stream
                decompressor = bz2.BZ2Decompressor()
                try:
                    decompressed = decompressor.decompress(chunk).decode('utf-8', errors='replace')
                except:
                    continue
            except:
                continue

            buffer += decompressed

            # Process complete lines
            while '\n' in buffer:
                line, buffer = buffer.split('\n', 1)

                # Track namespace
                if '<ns>' in line:
                    match = re.search(r'<ns>(\d+)</ns>', line)
                    if match:
                        ns = match.group(1)

                if '<page>' in line:
                    page_count += 1
                    ns = "0"  # Reset

                if '<text' in line:
                    match = re.search(r'<text[^>]*>(.*?)(?:</text>)?', line)
                    if match:
                        content = match.group(1)
                        if '</text>' in line:
                            if ns == "0":
                                plain = strip_wikitext(content)
                                plain = clean_text(plain)
                                if len(plain) >= 50 and is_devanagari_ratio(plain):
                                    articles.append(plain)
                                    if len(articles) % 50 == 0:
                                        print(f"    Progress: {len(articles)} articles ({page_count} pages, {downloaded/(1024*1024):.1f} MB downloaded)")
                        else:
                            in_text = True
                            current_text = [content]
                elif in_text:
                    if '</text>' in line:
                        current_text.append(line.split('</text>')[0])
                        in_text = False
                        if ns == "0":
                            full_text = '\n'.join(current_text)
                            plain = strip_wikitext(full_text)
                            plain = clean_text(plain)
                            if len(plain) >= 50 and is_devanagari_ratio(plain):
                                articles.append(plain)
                                if len(articles) % 50 == 0:
                                    print(f"    Progress: {len(articles)} articles ({page_count} pages, {downloaded/(1024*1024):.1f} MB downloaded)")
                        current_text = []
                    else:
                        current_text.append(line)

            if len(articles) >= target:
                print(f"    Reached target! {len(articles)} articles from {downloaded/(1024*1024):.1f} MB")
                resp.close()
                break

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()

    print(f"  Final: {len(articles)} articles from {page_count} pages")
    return articles


def main():
    print("=" * 60)
    print("HINDI WIKIPEDIA STREAMING DUMP PARSE")
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    os.makedirs(os.path.dirname(HINDI_OUT), exist_ok=True)

    # Stream Hindi Wikipedia dump
    url = "https://dumps.wikimedia.org/hiwiki/20260801/hiwiki-20260801-pages-articles.xml.bz2"
    hi_articles = stream_parse_wiki_dump(url, target=500)

    # Save
    hindi_text = "\n\n".join(hi_articles)
    with open(HINDI_OUT, 'w', encoding='utf-8') as f:
        f.write(hindi_text)

    hi_stats = {
        "total_articles": len(hi_articles),
        "sources": ["hi.wikipedia.org (dump stream)"],
        "total_chars": len(hindi_text),
        "total_words": len(hindi_text.split()),
        "scrape_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "filters": {"min_devanagari_ratio": 0.30, "min_length_chars": 50}
    }
    with open(HINDI_STATS, 'w', encoding='utf-8') as f:
        json.dump(hi_stats, f, indent=2, ensure_ascii=False)

    print(f"\n  SAVED: {len(hi_articles)} articles, {len(hindi_text):,} chars")
    print(f"  -> {HINDI_OUT}")
    print(f"\n  Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("DONE!")


if __name__ == "__main__":
    main()
