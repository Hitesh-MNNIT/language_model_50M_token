#!/usr/bin/env python3
"""
Scrape Hindi NPTEL/IIT/IISc lecture transcripts from YouTube.
Focuses exclusively on NPTEL (National Programme on Technology Enhanced Learning) content.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import time
import random
import hashlib
import json
import requests
from urllib.parse import quote_plus
from youtube_transcript_api import YouTubeTranscriptApi
from tqdm import tqdm
from pathlib import Path

# Configuration
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "manual_hindi_nptel.txt")
STATS_FILE = os.path.join(OUTPUT_DIR, "manual_nptel_stats.json")
MIN_TRANSCRIPT_LENGTH = 500  # minimum chars to keep
RATE_LIMIT_MIN = 0.8
RATE_LIMIT_MAX = 1.5
DEVANAGARI_THRESHOLD = 0.40  # at least 40% Devanagari characters

# Patterns to clean from auto-generated captions
CLEANUP_PATTERNS = [
    r'\[संगीत\]', r'\[हँसी\]', r'\[ताली\]', r'\[तालियां\]',
    r'\[music\]', r'\[Music\]', r'\[MUSIC\]',
    r'\[laughter\]', r'\[Laughter\]', r'\[applause\]', r'\[Applause\]',
    r'\[हंसी\]', r'\[शोर\]', r'\[चुप्पी\]', r'\[अंत\]',
    r'\[वीडियो प्लेबैक\]', r'\[विज्ञापन\]',
    r'\[__\]', r'\[\s*\]',
    r'\[अश्रव्य\]', r'\[inaudible\]',
    r'\[प्रोफेसर\]', r'\[छात्र\]',
]


def is_hindi(text):
    """Check if text is predominantly Hindi (Devanagari script >= 40%)."""
    if not text:
        return False
    devanagari_count = sum(1 for c in text if 'ऀ' <= c <= 'ॿ')
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return False
    return (devanagari_count / total_alpha) >= DEVANAGARI_THRESHOLD


def clean_transcript(text):
    """Remove auto-generated artifacts from transcript."""
    for pattern in CLEANUP_PATTERNS:
        text = re.sub(pattern, '', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


def get_video_ids_from_search(query, max_results=100):
    """Get video IDs from YouTube search results page."""
    video_ids = set()
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'hi-IN,hi;q=0.9,en;q=0.8',
    }

    url = f"https://www.youtube.com/results?search_query={quote_plus(query)}&sp=EgIQAQ%253D%253D"
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            ids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', resp.text)
            video_ids.update(ids[:max_results])
    except Exception as e:
        print(f"  Search error for '{query}': {e}")

    return list(video_ids)


def get_video_ids_from_channel(channel_url, max_results=200):
    """Get video IDs from a YouTube channel's videos page."""
    video_ids = set()
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'hi-IN,hi;q=0.9,en;q=0.8',
    }

    videos_url = channel_url.rstrip('/') + '/videos'
    try:
        resp = requests.get(videos_url, headers=headers, timeout=30)
        if resp.status_code == 200:
            ids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', resp.text)
            video_ids.update(ids[:max_results])
    except Exception as e:
        print(f"  Channel error for '{channel_url}': {e}")

    return list(video_ids)


def get_video_ids_from_playlist(playlist_id, max_results=200):
    """Get video IDs from a YouTube playlist."""
    video_ids = set()
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'hi-IN,hi;q=0.9,en;q=0.8',
    }

    url = f"https://www.youtube.com/playlist?list={playlist_id}"
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            ids = re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', resp.text)
            video_ids.update(ids[:max_results])
    except Exception as e:
        print(f"  Playlist error for '{playlist_id}': {e}")

    return list(video_ids)


def fetch_transcript(video_id):
    """Fetch Hindi transcript for a video. Returns cleaned text or None."""
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=['hi'])
        full_text = ' '.join([entry['text'] for entry in transcript])
        full_text = clean_transcript(full_text)

        if len(full_text) < MIN_TRANSCRIPT_LENGTH:
            return None

        if not is_hindi(full_text):
            return None

        return full_text
    except Exception:
        return None


def collect_nptel_video_ids():
    """Collect video IDs specifically from NPTEL/IIT/IISc sources."""
    all_video_ids = set()

    # === NPTEL-specific search queries ===
    search_queries = [
        # Direct NPTEL queries
        "NPTEL Hindi",
        "NPTEL हिंदी",
        "NPTEL Hindi lecture",
        "NPTEL lecture Hindi medium",
        "NPTEL Hindi transcript",
        "NPTEL हिंदी माध्यम",
        "NPTEL course Hindi",
        "NPTEL IIT Hindi",

        # NPTEL subject-wise Hindi
        "NPTEL computer science Hindi",
        "NPTEL physics Hindi",
        "NPTEL mathematics Hindi",
        "NPTEL mechanical engineering Hindi",
        "NPTEL electrical engineering Hindi",
        "NPTEL chemistry Hindi",
        "NPTEL civil engineering Hindi",
        "NPTEL electronics Hindi",
        "NPTEL chemical engineering Hindi",
        "NPTEL aerospace Hindi",
        "NPTEL biotechnology Hindi",
        "NPTEL management Hindi",
        "NPTEL humanities Hindi",
        "NPTEL economics Hindi",
        "NPTEL data structures Hindi",
        "NPTEL algorithms Hindi",
        "NPTEL operating systems Hindi",
        "NPTEL database Hindi",
        "NPTEL networking Hindi",
        "NPTEL machine learning Hindi",
        "NPTEL artificial intelligence Hindi",
        "NPTEL digital electronics Hindi",
        "NPTEL signals systems Hindi",
        "NPTEL control systems Hindi",
        "NPTEL thermodynamics Hindi",
        "NPTEL fluid mechanics Hindi",
        "NPTEL strength materials Hindi",
        "NPTEL manufacturing Hindi",
        "NPTEL organic chemistry Hindi",
        "NPTEL quantum mechanics Hindi",
        "NPTEL linear algebra Hindi",
        "NPTEL probability statistics Hindi",
        "NPTEL discrete mathematics Hindi",
        "NPTEL engineering drawing Hindi",
        "NPTEL environmental engineering Hindi",
        "NPTEL structural analysis Hindi",
        "NPTEL power systems Hindi",
        "NPTEL microprocessor Hindi",
        "NPTEL compiler design Hindi",
        "NPTEL software engineering Hindi",

        # IIT lecture queries
        "IIT lecture Hindi",
        "IIT Delhi lecture Hindi",
        "IIT Bombay lecture Hindi",
        "IIT Kanpur lecture Hindi",
        "IIT Madras lecture Hindi",
        "IIT Kharagpur lecture Hindi",
        "IIT Roorkee lecture Hindi",
        "IIT Guwahati lecture Hindi",
        "IIT BHU lecture Hindi",
        "IIT Hyderabad lecture Hindi",
        "IIT Patna lecture Hindi",
        "IIT Indore lecture Hindi",
        "IIT Jodhpur lecture Hindi",

        # IISc queries
        "IISc lecture Hindi",
        "IISc Bangalore lecture Hindi",
        "Indian Institute of Science Hindi",

        # NPTEL in Devanagari searches
        "एनपीटीईएल हिंदी",
        "एनपीटीईएल व्याख्यान",
        "आईआईटी व्याख्यान हिंदी",
        "आईआईटी दिल्ली हिंदी",
        "आईआईटी बॉम्बे हिंदी",
        "आईआईटी कानपुर हिंदी",

        # NPTEL + specific topics (Hindi)
        "NPTEL programming Hindi",
        "NPTEL C programming Hindi",
        "NPTEL Python Hindi",
        "NPTEL Java Hindi",
        "NPTEL web technology Hindi",
        "NPTEL cloud computing Hindi",
        "NPTEL Internet of Things Hindi",
        "NPTEL cyber security Hindi",
        "NPTEL blockchain Hindi",
        "NPTEL deep learning Hindi",
        "NPTEL natural language processing Hindi",
        "NPTEL image processing Hindi",
        "NPTEL embedded systems Hindi",
        "NPTEL VLSI Hindi",
        "NPTEL communication systems Hindi",
        "NPTEL antenna Hindi",
        "NPTEL electromagnetic Hindi",
        "NPTEL heat transfer Hindi",
        "NPTEL IC engine Hindi",
        "NPTEL robotics Hindi",
        "NPTEL mechatronics Hindi",
        "NPTEL industrial engineering Hindi",
        "NPTEL operations research Hindi",
        "NPTEL engineering mechanics Hindi",
        "NPTEL surveying Hindi",
        "NPTEL concrete technology Hindi",
        "NPTEL soil mechanics Hindi",
        "NPTEL water resources Hindi",
        "NPTEL transportation engineering Hindi",
        "NPTEL mining engineering Hindi",
        "NPTEL metallurgy Hindi",
        "NPTEL polymer Hindi",
        "NPTEL nanotechnology Hindi",
        "NPTEL nuclear engineering Hindi",
        "NPTEL renewable energy Hindi",
        "NPTEL project management Hindi",
        "NPTEL financial management Hindi",
        "NPTEL marketing Hindi",
        "NPTEL organizational behavior Hindi",
        "NPTEL psychology Hindi",
        "NPTEL sociology Hindi",
        "NPTEL philosophy Hindi",
        "NPTEL political science Hindi",
        "NPTEL English Hindi",

        # Swayam NPTEL
        "Swayam NPTEL Hindi",
        "Swayam Hindi course",
        "Swayam IIT Hindi",
        "स्वयं एनपीटीईएल हिंदी",

        # NPTEL specific course titles
        "NPTEL introduction programming Hindi",
        "NPTEL engineering mathematics Hindi",
        "NPTEL basic electronics Hindi",
        "NPTEL analog circuits Hindi",
        "NPTEL digital circuits Hindi",
        "NPTEL microcontroller Hindi",
        "NPTEL computer architecture Hindi",
        "NPTEL theory computation Hindi",
        "NPTEL computer networks Hindi",
        "NPTEL information security Hindi",
        "NPTEL software testing Hindi",
        "NPTEL object oriented programming Hindi",
        "NPTEL design analysis algorithms Hindi",

        # IIT professors in Hindi
        "IIT professor Hindi lecture",
        "IIT faculty Hindi",
        "प्रोफेसर आईआईटी हिंदी",
        "engineering lecture Hindi IIT",
        "technical lecture Hindi IIT",
        "science lecture Hindi IIT",

        # Long-form searches
        "NPTEL full course Hindi",
        "NPTEL complete course Hindi",
        "NPTEL week 1 Hindi",
        "NPTEL module 1 Hindi",
        "NPTEL assignment Hindi",

        # NPTEL in combination with common tech terms in Hindi
        "कंप्यूटर विज्ञान NPTEL",
        "भौतिक विज्ञान NPTEL",
        "रसायन विज्ञान NPTEL",
        "गणित NPTEL",
        "इंजीनियरिंग NPTEL हिंदी",
        "प्रौद्योगिकी NPTEL हिंदी",
        "यांत्रिकी NPTEL हिंदी",
        "विद्युत NPTEL हिंदी",
    ]

    # === NPTEL/IIT YouTube Channels ===
    channel_urls = [
        "https://www.youtube.com/@npabortel",
        "https://www.youtube.com/@naborptelhrd",
        "https://www.youtube.com/@nptel",
        "https://www.youtube.com/@NPTELHindi",
        "https://www.youtube.com/@npabortelhindimedium",
        "https://www.youtube.com/@iaborit-delhi",
        "https://www.youtube.com/@iaborit-bombay",
        "https://www.youtube.com/@iaborit-kanpur",
        "https://www.youtube.com/@iaborit-madras",
        "https://www.youtube.com/@IITKharagpurOfficial",
        "https://www.youtube.com/@iaborit-roorkee",
        "https://www.youtube.com/@IITGuwahati",
        "https://www.youtube.com/@IIScBangalore",
        "https://www.youtube.com/@IITBHU",
        "https://www.youtube.com/@nptelhrd",
        "https://www.youtube.com/@NPTELNOCIITMadras",
        "https://www.youtube.com/@IITDelhiOfficial",
        "https://www.youtube.com/@IITBOMBAY",
        "https://www.youtube.com/@IITKanpurOfficial",
        "https://www.youtube.com/@SwayamOfficial",
        "https://www.youtube.com/@SwayamNPTEL",
    ]

    # === Known NPTEL playlists (that may have Hindi content) ===
    # These are some popular NPTEL playlists
    playlist_ids = [
        # NPTEL Hindi medium courses (known playlists)
        "PLbRMhDVUMngcvYlbaSRVJDuUzBUFTmox8",  # NPTEL Hindi
        "PLbRMhDVUMnge06TQJnGcNqm_MBhsYINFD",  # NPTEL engineering Hindi
        "PLOzRYVm0a65dFOEkJH4sE7t-D9Sh_crGe",  # NPTEL CS
        "PLbMVogVj5nJQu5qwm-HmJgjmeGhsErvXD",  # IIT math
    ]

    print("=" * 60)
    print("NPTEL HINDI TRANSCRIPT SCRAPER")
    print("=" * 60)

    # Phase 1: Search queries
    print("\n" + "=" * 60)
    print("PHASE 1: Collecting video IDs from NPTEL search queries")
    print(f"({len(search_queries)} queries)")
    print("=" * 60)

    for query in tqdm(search_queries, desc="Search queries"):
        ids = get_video_ids_from_search(query)
        before = len(all_video_ids)
        all_video_ids.update(ids)
        new = len(all_video_ids) - before
        if new > 0:
            tqdm.write(f"  '{query}': +{new} new IDs (total: {len(all_video_ids)})")
        time.sleep(random.uniform(1.0, 2.0))

    print(f"\nAfter search queries: {len(all_video_ids)} unique video IDs")

    # Phase 2: Channels
    print("\n" + "=" * 60)
    print("PHASE 2: Collecting video IDs from NPTEL/IIT channels")
    print("=" * 60)

    for url in tqdm(channel_urls, desc="Channels"):
        ids = get_video_ids_from_channel(url)
        before = len(all_video_ids)
        all_video_ids.update(ids)
        new = len(all_video_ids) - before
        if new > 0:
            tqdm.write(f"  '{url}': +{new} new IDs (total: {len(all_video_ids)})")
        time.sleep(random.uniform(1.5, 3.0))

    print(f"\nAfter channels: {len(all_video_ids)} unique video IDs")

    # Phase 3: Playlists
    print("\n" + "=" * 60)
    print("PHASE 3: Collecting video IDs from NPTEL playlists")
    print("=" * 60)

    for playlist_id in tqdm(playlist_ids, desc="Playlists"):
        ids = get_video_ids_from_playlist(playlist_id)
        before = len(all_video_ids)
        all_video_ids.update(ids)
        new = len(all_video_ids) - before
        if new > 0:
            tqdm.write(f"  Playlist '{playlist_id}': +{new} new IDs (total: {len(all_video_ids)})")
        time.sleep(random.uniform(1.5, 3.0))

    print(f"\nTotal unique video IDs collected: {len(all_video_ids)}")
    return list(all_video_ids)


def main():
    """Main scraping function."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load previously processed video IDs to avoid duplicates
    processed_ids_file = os.path.join(OUTPUT_DIR, ".nptel_processed_ids.json")
    processed_ids = set()
    if os.path.exists(processed_ids_file):
        with open(processed_ids_file, 'r') as f:
            processed_ids = set(json.load(f))
        print(f"Loaded {len(processed_ids)} previously processed video IDs")

    # Check existing output
    existing_text_size = 0
    if os.path.exists(OUTPUT_FILE):
        existing_text_size = os.path.getsize(OUTPUT_FILE)
        if existing_text_size > 0:
            print(f"Existing output file found: {existing_text_size / (1024*1024):.2f} MB")

    # Collect video IDs
    print("\nCollecting NPTEL video IDs...")
    video_ids = collect_nptel_video_ids()

    if not video_ids:
        print("ERROR: No video IDs collected. Check network connectivity.")
        return

    # Filter out already processed IDs
    new_video_ids = [vid for vid in video_ids if vid not in processed_ids]
    print(f"\nNew videos to process: {len(new_video_ids)} (skipping {len(video_ids) - len(new_video_ids)} already processed)")

    if not new_video_ids:
        print("All videos already processed. Nothing to do.")
        return

    # Shuffle to avoid hammering same channel
    random.shuffle(new_video_ids)

    print(f"\n{'=' * 60}")
    print(f"PHASE 4: Fetching Hindi transcripts for {len(new_video_ids)} videos")
    print(f"{'=' * 60}")

    # Track statistics
    total_processed = 0
    successful = 0
    failed_no_hindi = 0
    total_chars = existing_text_size
    seen_hashes = set()

    # Open file for appending
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for video_id in tqdm(new_video_ids, desc="Fetching transcripts"):
            total_processed += 1
            processed_ids.add(video_id)

            transcript_text = fetch_transcript(video_id)

            if transcript_text is None:
                failed_no_hindi += 1
            else:
                # Deduplication check
                text_hash = hashlib.md5(transcript_text.encode()).hexdigest()
                if text_hash in seen_hashes:
                    continue
                seen_hashes.add(text_hash)

                # Write transcript
                f.write(transcript_text + "\n\n")
                f.flush()
                successful += 1
                total_chars += len(transcript_text)

                if successful % 10 == 0:
                    size_mb = total_chars / (1024 * 1024)
                    tqdm.write(f"  Progress: {successful} transcripts saved, "
                             f"{size_mb:.2f} MB total, "
                             f"{total_processed}/{len(new_video_ids)} processed")

            # Save processed IDs periodically
            if total_processed % 100 == 0:
                with open(processed_ids_file, 'w') as pf:
                    json.dump(list(processed_ids), pf)

            # Rate limiting
            time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

    # Save processed IDs
    with open(processed_ids_file, 'w') as pf:
        json.dump(list(processed_ids), pf)

    # Final stats
    file_size = os.path.getsize(OUTPUT_FILE) if os.path.exists(OUTPUT_FILE) else 0
    stats = {
        "videos_processed": total_processed,
        "transcripts_saved": successful,
        "failed_no_hindi_transcript": failed_no_hindi,
        "success_rate_pct": round(successful / max(total_processed, 1) * 100, 1),
        "output_file": OUTPUT_FILE,
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 2),
        "total_chars": total_chars,
    }

    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"NPTEL SCRAPING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Videos processed:          {total_processed}")
    print(f"Hindi transcripts saved:   {successful}")
    print(f"Failed (no Hindi caption): {failed_no_hindi}")
    print(f"Success rate:              {stats['success_rate_pct']}%")
    print(f"Output file:               {OUTPUT_FILE}")
    print(f"File size:                 {stats['file_size_mb']} MB")
    print(f"Total characters:          {total_chars:,}")


if __name__ == "__main__":
    main()
