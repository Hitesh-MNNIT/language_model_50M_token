#!/usr/bin/env python3
"""
Collect Hindi and Bhojpuri text from HuggingFace datasets and web scraping.
Version 2 - with corrected dataset list and language filtering.
"""

import os
import sys
import json
import time
import re

# Set cache dirs BEFORE any HF imports
os.environ['HF_HOME'] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ['HF_DATASETS_CACHE'] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')
os.environ['TRANSFORMERS_CACHE'] = str(Path(__file__).resolve().parents[1] / '.hf_cache')

# Add pylibs to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))

from datasets import load_dataset
import requests
from bs4 import BeautifulSoup
from pathlib import Path

# Output paths
HINDI_SOCIAL_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_hindi_social.txt')
BHOJPURI_SOCIAL_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_bhojpuri_social.txt')
HINDI_STATS_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual' / 'manual_social_stats.json')
BHOJPURI_STATS_OUT = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual' / 'manual_social_stats.json')

for path in [HINDI_SOCIAL_OUT, BHOJPURI_SOCIAL_OUT, HINDI_STATS_OUT, BHOJPURI_STATS_OUT]:
    os.makedirs(os.path.dirname(path), exist_ok=True)


# ----------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------

def devanagari_ratio(text):
    if not text:
        return 0.0
    deva = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    return deva / len(text)


def is_valid(text, min_len=20, min_deva_ratio=0.30):
    text = text.strip()
    if len(text) < min_len:
        return False
    if devanagari_ratio(text) < min_deva_ratio:
        return False
    return True


def clean_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def try_load_dataset(name, config=None, split="train", streaming=True,
                     text_fields=None, lang_field=None, lang_value=None,
                     max_samples=2000):
    """Load dataset, extract and filter text. Returns list of strings."""
    texts = []
    try:
        print(f"  Trying: {name}" + (f" [{config}]" if config else "") + f" split={split} ...", flush=True)
        kwargs = {"split": split, "streaming": streaming, "trust_remote_code": False}
        if config:
            ds = load_dataset(name, config, **kwargs)
        else:
            ds = load_dataset(name, **kwargs)

        candidate_fields = text_fields or ['text', 'tweet', 'sentence', 'content',
                                            'review', 'comment', 'body', 'message',
                                            'translation', 'answer', 'question']
        count = 0
        skipped_lang = 0
        for ex in ds:
            if count >= max_samples:
                break

            # Language filter
            if lang_field and lang_value:
                val = ex.get(lang_field, '')
                if isinstance(val, str) and lang_value.lower() not in val.lower():
                    skipped_lang += 1
                    continue

            # Extract text
            text = None
            for field in candidate_fields:
                if field in ex and ex[field]:
                    v = ex[field]
                    if isinstance(v, str):
                        text = v
                        break
                    elif isinstance(v, dict):
                        # translation dict: e.g. {"hi": "...", "en": "..."}
                        if 'hi' in v:
                            text = v['hi']
                            break

            if text is None:
                for k, v in ex.items():
                    if isinstance(v, str) and v.strip():
                        text = v
                        break

            if not text:
                continue

            text = clean_text(text)
            if is_valid(text):
                texts.append(text)
                count += 1

        if skipped_lang:
            print(f"    (skipped {skipped_lang} non-{lang_value} rows)", flush=True)
        print(f"    -> {len(texts)} valid texts", flush=True)
    except Exception as e:
        print(f"    -> FAILED: {e}", flush=True)

    return texts


# ----------------------------------------------------------------
# WEB SCRAPING
# ----------------------------------------------------------------

def scrape_reddit_hindi():
    """Scrape Hindi text from old.reddit.com subreddits."""
    texts = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    }
    subs = ['r/hindi', 'r/india', 'r/bollywood', 'r/Cricket', 'r/hinduism',
            'r/Bollyhoodmovies', 'r/indiadiscussion']
    print("  Scraping Reddit...", flush=True)
    for sub in subs:
        try:
            url = f"https://old.reddit.com/{sub}/?limit=50"
            resp = requests.get(url, headers=headers, timeout=15)
            before = len(texts)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                for tag in soup.find_all(['p', 'title', 'a', 'li']):
                    text = clean_text(tag.get_text(separator=' ', strip=True))
                    if is_valid(text):
                        texts.append(text)
            print(f"    {sub}: +{len(texts)-before} texts (status {resp.status_code})", flush=True)
            time.sleep(2)
        except Exception as e:
            print(f"    {sub}: ERROR {e}", flush=True)

    seen = set()
    unique = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    print(f"  Reddit: {len(unique)} unique valid texts", flush=True)
    return unique


def scrape_bhojpuri_web():
    """Try to scrape Bhojpuri text from web sources."""
    texts = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    }
    urls = [
        'https://www.bhojpuriya.com/',
        'https://www.bhojpurigaane.com/',
        'https://old.reddit.com/r/Bhojpuri/',
        'https://old.reddit.com/r/bhojpuri/',
    ]
    print("  Scraping Bhojpuri web sources...", flush=True)
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            before = len(texts)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                for tag in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'a', 'span']):
                    text = clean_text(tag.get_text(separator=' ', strip=True))
                    if is_valid(text, min_len=15):
                        texts.append(text)
            print(f"    {url[:60]}: +{len(texts)-before} (status {resp.status_code})", flush=True)
            time.sleep(2)
        except Exception as e:
            print(f"    {url[:60]}: ERROR {e}", flush=True)

    seen = set()
    unique = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    print(f"  Bhojpuri web: {len(unique)} unique valid texts", flush=True)
    return unique


# ----------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------

def main():
    hindi_texts = []
    bhojpuri_texts = []
    hindi_sources = {}
    bhojpuri_sources = {}

    # ============================================================
    # HINDI DATASETS
    # ============================================================
    print("\n=== HINDI TWEET / SOCIAL MEDIA DATASETS ===", flush=True)

    # 1. sumanpaudel1997/hindi_tweet_sampled_dataset
    t = try_load_dataset("sumanpaudel1997/hindi_tweet_sampled_dataset",
                         text_fields=["text", "tweet"], max_samples=3000)
    if t:
        hindi_sources['sumanpaudel_hindi_tweet'] = len(t)
        hindi_texts.extend(t)

    # 2. Abhishek4896/hindi-english-code-mixed-tweets-sentiment
    t = try_load_dataset("Abhishek4896/hindi-english-code-mixed-tweets-sentiment",
                         text_fields=["text", "tweet"], max_samples=2000)
    if t:
        hindi_sources['abhishek_hindi_eng_codemixed'] = len(t)
        hindi_texts.extend(t)

    # 3. necrosyth/hindi-social-media-hostility-detection
    t = try_load_dataset("necrosyth/hindi-social-media-hostility-detection",
                         text_fields=["text", "tweet", "sentence"], max_samples=2000)
    if t:
        hindi_sources['necrosyth_hindi_social'] = len(t)
        hindi_texts.extend(t)

    # 4. papluca/language-identification filtered to Hindi
    t = try_load_dataset("papluca/language-identification",
                         text_fields=["text"],
                         lang_field="labels", lang_value="hi",
                         max_samples=2000)
    if t:
        hindi_sources['papluca_langid_hi'] = len(t)
        hindi_texts.extend(t)

    # 5. cfilt/iitb-english-hindi (translation, extract Hindi side)
    t = try_load_dataset("cfilt/iitb-english-hindi",
                         text_fields=["translation"],
                         max_samples=2000)
    if t:
        hindi_sources['cfilt_iitb_hindi'] = len(t)
        hindi_texts.extend(t)

    # 6. Try cardiffnlp via different method
    for split in ["train", "test", "validation"]:
        t = try_load_dataset("cardiffnlp/tweet_sentiment_multilingual", config="hindi",
                             split=split, streaming=True,
                             text_fields=["text"], max_samples=1000)
        if t:
            hindi_sources[f'cardiffnlp_hindi_{split}'] = len(t)
            hindi_texts.extend(t)

    # 7. ai4bharat IndicSentiment
    for cfg in ["hi", None]:
        t = try_load_dataset("ai4bharat/IndicSentiment", config=cfg,
                             text_fields=["sentence", "text", "review"],
                             lang_field="language", lang_value="hi",
                             max_samples=2000)
        if t:
            key = f'ai4bharat_IndicSentiment_{"hi" if cfg else "auto"}'
            hindi_sources[key] = len(t)
            hindi_texts.extend(t)

    # 8. More Hindi datasets from search
    extra_hindi = [
        ("FnD/HindiTweets", None, ["text", "tweet"]),
        ("linkanjarad/Hindi_Tweets_Sentiment", None, ["text", "tweet"]),
        ("Bhanu1776/Hindi_Tweets_Sentiment_Analysis", None, ["text", "tweet"]),
        ("ankit-vaidya/hindi_tweets", None, ["text", "tweet"]),
        ("ShreyaR/HindiTwitterSentiment", None, ["text", "tweet"]),
        ("hmomin/hindi-tweets", None, ["text"]),
        ("goru19/indian-hate-speech", None, ["tweet", "text"]),
        ("mohammedtk/hindiSentiment", None, ["text"]),
        ("Sachin/Hindi", None, ["text"]),
        ("Hindi/hindi", None, ["text"]),
        ("kdave/hindi_discourse", None, ["text", "sentence"]),
        ("HASOC/hasoc2021_hindi", None, ["text", "tweet"]),
        ("Ankit-AP/hindi-tweet-offensive-detection", None, ["text", "tweet"]),
    ]
    for ds_name, cfg, fields in extra_hindi:
        t = try_load_dataset(ds_name, config=cfg, text_fields=fields, max_samples=1000)
        if t:
            key = ds_name.replace('/', '_') + (f"_{cfg}" if cfg else "")
            hindi_sources[key] = len(t)
            hindi_texts.extend(t)

    # ============================================================
    # HINDI WEB SCRAPING
    # ============================================================
    print("\n=== HINDI WEB SCRAPING ===", flush=True)
    reddit_texts = scrape_reddit_hindi()
    if reddit_texts:
        hindi_sources['reddit_hindi'] = len(reddit_texts)
        hindi_texts.extend(reddit_texts)

    # ============================================================
    # BHOJPURI DATASETS
    # ============================================================
    print("\n=== BHOJPURI DATASETS ===", flush=True)

    bhojpuri_datasets = [
        ("FnD/BhojpuriTweets", None, ["text", "tweet"]),
        ("Harsit/xnli2.0_bhojpuri", None, ["premise", "hypothesis", "sentence1", "sentence2", "text"]),
        ("Harsit/xnli2.0_train_bhojpuri", None, ["premise", "hypothesis", "sentence1", "sentence2"]),
        ("ankur02/bhojpuri", None, ["text", "sentence", "source"]),
        ("SatyamDev/alpaca_data_cleaned_bhojpuri", None, ["instruction", "output", "input", "text"]),
        ("saillab/alpaca_bhojpuri_taco", None, ["instruction", "output", "input", "text"]),
        ("saillab/alpaca-bhojpuri-cleaned", None, ["instruction", "output", "input", "text"]),
        ("KonthouKabiAI/bhojpuri-lr-v3", None, ["text", "sentence"]),
        ("pksx01/alpaca_bhojpuri_instruction", None, ["instruction", "output", "input"]),
        ("nilayshenai/English-Bhojpuri_Translation_Dataset", None, ["bhojpuri", "target", "text"]),
        ("ai4bharat/Rural_Women_Bhojpuri", None, ["text", "sentence", "transcription"]),
        ("ojhasatwik/bhojpuri_commentry_ipl", None, ["text", "sentence", "commentary"]),
        ("kumarmanishiiit/bhojpuri", None, ["text", "sentence"]),
        ("kumarmanishiiit/bhojpuri_synthetic_dataset", None, ["text", "output", "instruction"]),
        ("1rsh/translate-bhojpuri-hi-karya", None, ["text", "source", "target", "bhojpuri"]),
    ]

    for ds_name, cfg, fields in bhojpuri_datasets:
        t = try_load_dataset(ds_name, config=cfg, text_fields=fields, max_samples=2000)
        if t:
            key = ds_name.replace('/', '_') + (f"_{cfg}" if cfg else "")
            bhojpuri_sources[key] = len(t)
            bhojpuri_texts.extend(t)

    # Also try AI4Bharat IndicSentiment bho config
    t = try_load_dataset("ai4bharat/IndicSentiment", config="bho",
                         text_fields=["sentence", "text"], max_samples=2000)
    if t:
        bhojpuri_sources['ai4bharat_IndicSentiment_bho'] = len(t)
        bhojpuri_texts.extend(t)

    # ============================================================
    # BHOJPURI WEB SCRAPING
    # ============================================================
    print("\n=== BHOJPURI WEB SCRAPING ===", flush=True)
    bhoj_web = scrape_bhojpuri_web()
    if bhoj_web:
        bhojpuri_sources['bhojpuri_web'] = len(bhoj_web)
        bhojpuri_texts.extend(bhoj_web)

    # ============================================================
    # DEDUPLICATE AND WRITE
    # ============================================================
    print("\n=== DEDUPLICATION & SAVING ===", flush=True)

    def dedup_and_write(texts, out_path, label):
        seen = set()
        unique = []
        for t in texts:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        print(f"{label}: {len(texts)} total -> {len(unique)} unique", flush=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            for line in unique:
                f.write(line.replace('\n', ' ') + '\n')
        return unique

    hindi_unique = dedup_and_write(hindi_texts, HINDI_SOCIAL_OUT, "Hindi")
    bhojpuri_unique = dedup_and_write(bhojpuri_texts, BHOJPURI_SOCIAL_OUT, "Bhojpuri")

    # Stats
    hindi_stats = {
        "total_before_dedup": len(hindi_texts),
        "total_unique": len(hindi_unique),
        "sources": hindi_sources,
        "output_file": HINDI_SOCIAL_OUT,
        "filter": ">30% Devanagari, min 20 chars"
    }
    with open(HINDI_STATS_OUT, 'w', encoding='utf-8') as f:
        json.dump(hindi_stats, f, ensure_ascii=False, indent=2)

    bhojpuri_stats = {
        "total_before_dedup": len(bhojpuri_texts),
        "total_unique": len(bhojpuri_unique),
        "sources": bhojpuri_sources,
        "output_file": BHOJPURI_SOCIAL_OUT,
        "filter": ">30% Devanagari, min 20 chars"
    }
    with open(BHOJPURI_STATS_OUT, 'w', encoding='utf-8') as f:
        json.dump(bhojpuri_stats, f, ensure_ascii=False, indent=2)

    print(f"\nSaved Hindi  -> {HINDI_SOCIAL_OUT}", flush=True)
    print(f"Saved Bhojpuri -> {BHOJPURI_SOCIAL_OUT}", flush=True)
    print(f"Hindi stats  -> {HINDI_STATS_OUT}", flush=True)
    print(f"Bhojpuri stats -> {BHOJPURI_STATS_OUT}", flush=True)

    # ============================================================
    # FINAL REPORT
    # ============================================================
    print("\n" + "="*60, flush=True)
    print("FINAL REPORT", flush=True)
    print("="*60, flush=True)
    print(f"Hindi unique social texts:    {len(hindi_unique)}", flush=True)
    print(f"Bhojpuri unique social texts: {len(bhojpuri_unique)}", flush=True)

    print("\nHindi sources:", flush=True)
    for k, v in sorted(hindi_sources.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}", flush=True)

    print("\nBhojpuri sources:", flush=True)
    for k, v in sorted(bhojpuri_sources.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}", flush=True)


if __name__ == '__main__':
    main()
