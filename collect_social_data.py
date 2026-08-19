#!/usr/bin/env python3
"""
Collect Hindi and Bhojpuri text from Twitter/social media via HuggingFace datasets
and web scraping.
"""

import os
import sys
import json
import time
import unicodedata
import re

# Set cache dirs BEFORE any HF imports
os.environ['HF_HOME'] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ['HF_DATASETS_CACHE'] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')
os.environ['TRANSFORMERS_CACHE'] = str(Path(__file__).resolve().parents[1] / '.hf_cache')

# Add pylibs to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))

# Now import HF
from datasets import load_dataset
import requests
from bs4 import BeautifulSoup
from pathlib import Path

# Output paths
HINDI_SOCIAL_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_social.txt')
BHOJPURI_SOCIAL_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_bhojpuri_social.txt')
HINDI_STATS_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_social_stats.json')
BHOJPURI_STATS_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_social_stats.json')

# Ensure output dirs exist
for path in [HINDI_SOCIAL_OUT, BHOJPURI_SOCIAL_OUT, HINDI_STATS_OUT, BHOJPURI_STATS_OUT]:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def devanagari_ratio(text):
    """Return fraction of characters that are Devanagari."""
    if not text:
        return 0.0
    deva = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    return deva / len(text)


def is_valid(text, min_len=20, min_deva_ratio=0.30):
    """Check if text passes quality filters."""
    text = text.strip()
    if len(text) < min_len:
        return False
    if devanagari_ratio(text) < min_deva_ratio:
        return False
    return True


def clean_text(text):
    """Basic cleaning: normalize whitespace, strip URLs."""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def try_load_dataset(name, config=None, split="train", streaming=True, text_fields=None,
                     lang_filter=None, max_samples=2000):
    """Attempt to load a dataset; return list of text strings or empty list on failure."""
    texts = []
    try:
        print(f"  Trying dataset: {name}" + (f" [{config}]" if config else "") + " ...", flush=True)
        kwargs = {"split": split, "streaming": streaming, "trust_remote_code": False}
        if config:
            ds = load_dataset(name, config, **kwargs)
        else:
            ds = load_dataset(name, **kwargs)

        count = 0
        for ex in ds:
            if count >= max_samples:
                break

            # Try to extract text from known fields
            text = None
            candidate_fields = text_fields or ['text', 'tweet', 'sentence', 'content',
                                                'review', 'comment', 'body', 'message']
            for field in candidate_fields:
                if field in ex and ex[field]:
                    text = str(ex[field])
                    break

            if text is None:
                # Try first string-valued field
                for k, v in ex.items():
                    if isinstance(v, str) and v.strip():
                        text = v
                        break

            if text is None:
                continue

            # Optional language filter
            if lang_filter:
                lang_val = ex.get('language', ex.get('lang', ex.get('label', '')))
                if isinstance(lang_val, str) and lang_filter.lower() not in lang_val.lower():
                    continue

            text = clean_text(text)
            if is_valid(text):
                texts.append(text)
                count += 1

        print(f"    -> Got {len(texts)} valid texts from {name}", flush=True)
    except Exception as e:
        print(f"    -> FAILED: {e}", flush=True)

    return texts


def scrape_hindi_quora(max_pages=5):
    """Scrape Hindi text from hindi.quora.com"""
    texts = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'hi,en;q=0.9',
    }

    urls = [
        'https://hindi.quora.com/',
        'https://hindi.quora.com/sitemap',
    ]

    topic_urls = [
        'https://hindi.quora.com/topic/%E0%A4%AD%E0%A4%BE%E0%A4%B0%E0%A4%A4',  # Bharat
        'https://hindi.quora.com/topic/%E0%A4%B9%E0%A4%BF%E0%A4%82%E0%A4%A6%E0%A5%80',  # Hindi
        'https://hindi.quora.com/topic/%E0%A4%B0%E0%A4%BE%E0%A4%9C%E0%A4%A8%E0%A5%80%E0%A4%A4%E0%A4%BF',  # Politics
    ]

    all_urls = urls + topic_urls

    print(f"  Scraping Quora Hindi pages...", flush=True)
    for url in all_urls[:max_pages]:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                # Extract text blocks
                for tag in soup.find_all(['p', 'span', 'div', 'h1', 'h2', 'h3']):
                    text = tag.get_text(separator=' ', strip=True)
                    text = clean_text(text)
                    if is_valid(text):
                        texts.append(text)
                print(f"    -> {url}: got {len(texts)} so far", flush=True)
            else:
                print(f"    -> {url}: HTTP {resp.status_code}", flush=True)
            time.sleep(2)
        except Exception as e:
            print(f"    -> {url}: ERROR {e}", flush=True)

    # Deduplicate
    seen = set()
    unique = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    print(f"  Quora scrape: {len(unique)} unique valid texts", flush=True)
    return unique


def scrape_reddit_hindi():
    """Try to scrape Hindi subreddits via old.reddit.com"""
    texts = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (compatible; research-bot/1.0)',
        'Accept-Language': 'hi,en;q=0.9',
    }

    subreddits = ['r/hindi', 'r/india', 'r/bollywood', 'r/Cricket']
    base = 'https://old.reddit.com'

    print(f"  Trying Reddit Hindi content...", flush=True)
    for sub in subreddits[:2]:
        try:
            url = f"{base}/{sub}/?limit=25"
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                for tag in soup.find_all(['p', 'title', 'a']):
                    text = tag.get_text(separator=' ', strip=True)
                    text = clean_text(text)
                    if is_valid(text):
                        texts.append(text)
            print(f"    -> {sub}: {len(texts)} texts so far", flush=True)
            time.sleep(3)
        except Exception as e:
            print(f"    -> {sub}: ERROR {e}", flush=True)

    seen = set()
    unique = [t for t in texts if not (seen.add(t) if t not in seen else True)]
    print(f"  Reddit Hindi: {len(unique)} unique valid texts", flush=True)
    return unique


def main():
    hindi_texts = []
    bhojpuri_texts = []

    hindi_sources = {}
    bhojpuri_sources = {}

    # ----------------------------------------------------------------
    # HINDI DATASETS
    # ----------------------------------------------------------------
    print("\n=== HINDI DATASETS ===", flush=True)

    # 1. Cardiff NLP tweet_sentiment_multilingual hindi
    t = try_load_dataset(
        "cardiffnlp/tweet_sentiment_multilingual", config="hindi",
        split="train", streaming=True,
        text_fields=["text"],
        max_samples=2000
    )
    if t:
        hindi_sources['cardiffnlp_tweet_sentiment_hindi_train'] = len(t)
        hindi_texts.extend(t)

    # Also try test/validation splits for cardiffnlp
    for sp in ["test", "validation"]:
        t2 = try_load_dataset(
            "cardiffnlp/tweet_sentiment_multilingual", config="hindi",
            split=sp, streaming=True,
            text_fields=["text"],
            max_samples=500
        )
        if t2:
            hindi_sources[f'cardiffnlp_tweet_sentiment_hindi_{sp}'] = len(t2)
            hindi_texts.extend(t2)

    # 2. ai4bharat IndicSentiment - filter Hindi
    t = try_load_dataset(
        "ai4bharat/IndicSentiment", config=None,
        split="train", streaming=True,
        text_fields=["sentence", "text", "review"],
        lang_filter="hi",
        max_samples=2000
    )
    if t:
        hindi_sources['ai4bharat_IndicSentiment_train'] = len(t)
        hindi_texts.extend(t)

    # Try with explicit hi config
    t = try_load_dataset(
        "ai4bharat/IndicSentiment", config="hi",
        split="train", streaming=True,
        text_fields=["sentence", "text", "review"],
        max_samples=2000
    )
    if t:
        hindi_sources['ai4bharat_IndicSentiment_hi_train'] = len(t)
        hindi_texts.extend(t)

    # 3. FnD/HindiTweets
    t = try_load_dataset(
        "FnD/HindiTweets",
        split="train", streaming=True,
        text_fields=["text", "tweet"],
        max_samples=2000
    )
    if t:
        hindi_sources['FnD_HindiTweets'] = len(t)
        hindi_texts.extend(t)

    # 4. linkanjarad Hindi_Tweets_Sentiment
    t = try_load_dataset(
        "linkanjarad/Hindi_Tweets_Sentiment",
        split="train", streaming=True,
        text_fields=["text", "tweet"],
        max_samples=2000
    )
    if t:
        hindi_sources['linkanjarad_Hindi_Tweets_Sentiment'] = len(t)
        hindi_texts.extend(t)

    # 5. Other Hindi tweet datasets
    other_hindi_datasets = [
        ("Bhanu1776/Hindi_Tweets_Sentiment_Analysis", None, ["text", "tweet"]),
        ("ankit-vaidya/hindi_tweets", None, ["text", "tweet"]),
        ("ShreyaR/HindiTwitterSentiment", None, ["text", "tweet"]),
        ("hmomin/hindi-tweets", None, ["text"]),
        ("papluca/language-identification", None, ["text"]),  # filter hi
        ("Helsinki-NLP/opus_books", "hi-en", ["translation"]),
        ("cfilt/iitb-english-hindi", None, ["translation"]),
    ]
    for ds_name, cfg, fields in other_hindi_datasets:
        t = try_load_dataset(
            ds_name, config=cfg,
            split="train", streaming=True,
            text_fields=fields,
            max_samples=1000
        )
        if t:
            key = ds_name.replace('/', '_')
            hindi_sources[key] = len(t)
            hindi_texts.extend(t)

    # ----------------------------------------------------------------
    # HINDI WEB SCRAPING
    # ----------------------------------------------------------------
    print("\n=== HINDI WEB SCRAPING ===", flush=True)

    quora_texts = scrape_hindi_quora()
    if quora_texts:
        hindi_sources['quora_hindi'] = len(quora_texts)
        hindi_texts.extend(quora_texts)

    reddit_texts = scrape_reddit_hindi()
    if reddit_texts:
        hindi_sources['reddit_hindi'] = len(reddit_texts)
        hindi_texts.extend(reddit_texts)

    # ----------------------------------------------------------------
    # BHOJPURI DATASETS
    # ----------------------------------------------------------------
    print("\n=== BHOJPURI DATASETS ===", flush=True)

    bhojpuri_dataset_list = [
        ("FnD/BhojpuriTweets", None, ["text", "tweet"]),
        ("ai4bharat/IndicSentiment", "bho", ["sentence", "text"]),
        ("Bhojpuri/bhojpuri-tweets", None, ["text"]),
        ("bhojpuri_tweets", None, ["text"]),
        ("hmomin/bhojpuri-tweets", None, ["text"]),
    ]
    for ds_name, cfg, fields in bhojpuri_dataset_list:
        t = try_load_dataset(
            ds_name, config=cfg,
            split="train", streaming=True,
            text_fields=fields,
            max_samples=2000
        )
        if t:
            key = ds_name.replace('/', '_') + (f"_{cfg}" if cfg else "")
            bhojpuri_sources[key] = len(t)
            bhojpuri_texts.extend(t)

    # ----------------------------------------------------------------
    # DEDUPLICATE AND WRITE
    # ----------------------------------------------------------------
    print("\n=== DEDUPLICATION & SAVING ===", flush=True)

    # Hindi
    seen = set()
    hindi_unique = []
    for t in hindi_texts:
        if t not in seen:
            seen.add(t)
            hindi_unique.append(t)

    print(f"Hindi: {len(hindi_texts)} total -> {len(hindi_unique)} unique", flush=True)

    with open(HINDI_SOCIAL_OUT, 'w', encoding='utf-8') as f:
        for line in hindi_unique:
            f.write(line + '\n')

    hindi_stats = {
        "total_before_dedup": len(hindi_texts),
        "total_unique": len(hindi_unique),
        "sources": hindi_sources,
        "output_file": HINDI_SOCIAL_OUT
    }
    with open(HINDI_STATS_OUT, 'w', encoding='utf-8') as f:
        json.dump(hindi_stats, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(hindi_unique)} Hindi texts to {HINDI_SOCIAL_OUT}", flush=True)
    print(f"Stats saved to {HINDI_STATS_OUT}", flush=True)

    # Bhojpuri
    seen = set()
    bhojpuri_unique = []
    for t in bhojpuri_texts:
        if t not in seen:
            seen.add(t)
            bhojpuri_unique.append(t)

    print(f"Bhojpuri: {len(bhojpuri_texts)} total -> {len(bhojpuri_unique)} unique", flush=True)

    with open(BHOJPURI_SOCIAL_OUT, 'w', encoding='utf-8') as f:
        for line in bhojpuri_unique:
            f.write(line + '\n')

    bhojpuri_stats = {
        "total_before_dedup": len(bhojpuri_texts),
        "total_unique": len(bhojpuri_unique),
        "sources": bhojpuri_sources,
        "output_file": BHOJPURI_SOCIAL_OUT
    }
    with open(BHOJPURI_STATS_OUT, 'w', encoding='utf-8') as f:
        json.dump(bhojpuri_stats, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(bhojpuri_unique)} Bhojpuri texts to {BHOJPURI_SOCIAL_OUT}", flush=True)
    print(f"Stats saved to {BHOJPURI_STATS_OUT}", flush=True)

    # ----------------------------------------------------------------
    # FINAL REPORT
    # ----------------------------------------------------------------
    print("\n" + "="*60, flush=True)
    print("FINAL REPORT", flush=True)
    print("="*60, flush=True)
    print(f"Hindi unique social texts:    {len(hindi_unique)}", flush=True)
    print(f"Bhojpuri unique social texts: {len(bhojpuri_unique)}", flush=True)
    print("\nHindi sources:", flush=True)
    for k, v in hindi_sources.items():
        print(f"  {k}: {v}", flush=True)
    print("\nBhojpuri sources:", flush=True)
    for k, v in bhojpuri_sources.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == '__main__':
    main()
