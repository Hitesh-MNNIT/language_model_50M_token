#!/usr/bin/env python3
"""
Scrape Hindi YouTube transcripts for NLP training data.
Targets educational channels, news, and lectures in Hindi.

Uses longer delays and exponential backoff to avoid IP blocks.
Supports resuming from where it left off.
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import time
import json
import random
import hashlib
import requests
from urllib.parse import quote_plus
from youtube_transcript_api import YouTubeTranscriptApi
from tqdm import tqdm
from pathlib import Path

# Configuration
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "manual_hindi_youtube_lectures.txt")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, ".youtube_scrape_progress.json")
VIDEO_IDS_FILE = os.path.join(OUTPUT_DIR, ".youtube_video_ids.json")
MIN_TRANSCRIPT_LENGTH = 500  # minimum chars to keep
RATE_LIMIT_MIN = 2.0  # seconds between requests (conservative)
RATE_LIMIT_MAX = 4.0
DEVANAGARI_THRESHOLD = 0.3  # at least 30% Devanagari characters

# Patterns to clean from auto-generated captions
CLEANUP_PATTERNS = [
    r'\[संगीत\]', r'\[हँसी\]', r'\[ताली\]', r'\[तालियां\]',
    r'\[music\]', r'\[Music\]', r'\[MUSIC\]',
    r'\[laughter\]', r'\[Laughter\]', r'\[applause\]', r'\[Applause\]',
    r'\[हंसी\]', r'\[शोर\]', r'\[चुप्पी\]', r'\[अंत\]',
    r'\[वीडियो प्लेबैक\]', r'\[विज्ञापन\]',
    r'\[__\]', r'\[\s*\]',
]


def is_hindi(text):
    """Check if text is predominantly Hindi (Devanagari script)."""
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


def create_api_instance():
    """Create a YouTubeTranscriptApi instance with custom session."""
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'hi-IN,hi;q=0.9,en-US;q=0.8,en;q=0.7',
    })
    return YouTubeTranscriptApi(http_client=session)


def fetch_transcript(api, video_id, max_retries=3):
    """Fetch Hindi transcript for a video with retry logic. Returns cleaned text or None."""
    for attempt in range(max_retries):
        try:
            transcript = api.fetch(video_id, languages=['hi'])
            full_text = ' '.join([entry.text for entry in transcript])
            full_text = clean_transcript(full_text)

            if len(full_text) < MIN_TRANSCRIPT_LENGTH:
                return None

            if not is_hindi(full_text):
                return None

            return full_text
        except Exception as e:
            error_name = type(e).__name__
            if 'IpBlocked' in error_name or 'RequestBlocked' in error_name:
                # IP blocked - wait longer
                wait_time = 30 * (2 ** attempt)  # 30s, 60s, 120s
                print(f"\n  IP BLOCKED on {video_id}, waiting {wait_time}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait_time)
                continue
            elif 'TooManyRequests' in error_name:
                wait_time = 60 * (2 ** attempt)
                print(f"\n  RATE LIMITED on {video_id}, waiting {wait_time}s")
                time.sleep(wait_time)
                continue
            else:
                # Other errors (NoTranscriptFound, TranscriptsDisabled, etc.) - skip
                return None
    return None


def collect_all_video_ids():
    """Collect video IDs from multiple sources."""
    # Check for cached video IDs
    if os.path.exists(VIDEO_IDS_FILE):
        with open(VIDEO_IDS_FILE, 'r') as f:
            cached = json.load(f)
        print(f"Loaded {len(cached)} cached video IDs from previous run")
        return cached

    all_video_ids = set()

    # Search queries - Hindi educational content
    search_queries = [
        # UPSC/Exam Prep
        "UPSC preparation Hindi lecture",
        "UPSC Indian history Hindi",
        "UPSC Indian polity Hindi lecture",
        "UPSC Indian geography Hindi",
        "UPSC Indian economy Hindi lecture",
        "UPSC environment ecology Hindi",
        "UPSC science technology Hindi",
        "UPSC current affairs Hindi 2024",
        "UPSC current affairs Hindi 2025",
        "UPSC ethics Hindi lecture",
        "IAS preparation Hindi full lecture",
        "SSC exam preparation Hindi",
        "bank exam preparation Hindi",
        "railway exam Hindi preparation",

        # Indian History in Hindi
        "भारतीय इतिहास lecture",
        "प्राचीन भारत का इतिहास",
        "मध्यकालीन भारत इतिहास",
        "आधुनिक भारत का इतिहास",
        "भारत का स्वतंत्रता संग्राम",
        "मुगल साम्राज्य इतिहास हिंदी",
        "मराठा साम्राज्य हिंदी",

        # Indian Polity
        "भारतीय संविधान हिंदी",
        "Indian polity Hindi lecture full",
        "भारतीय राजव्यवस्था",
        "fundamental rights Hindi",
        "संसद भारत Hindi",
        "न्यायपालिका भारत Hindi lecture",

        # Geography
        "भारत का भूगोल Hindi lecture",
        "Indian geography Hindi full",
        "world geography Hindi",
        "भौतिक भूगोल Hindi",
        "जलवायु भारत Hindi",

        # Economics
        "भारतीय अर्थव्यवस्था Hindi lecture",
        "Indian economy Hindi full",
        "economics Hindi lecture",
        "बजट 2024 Hindi analysis",
        "RBI monetary policy Hindi",

        # Science
        "physics Hindi lecture class 12",
        "chemistry Hindi lecture",
        "biology Hindi lecture full",
        "science Hindi lecture UPSC",
        "विज्ञान हिंदी lecture",
        "physics wallah Hindi lecture",
        "organic chemistry Hindi",
        "thermodynamics Hindi",

        # Mathematics
        "mathematics Hindi lecture",
        "गणित Hindi class 12",
        "calculus Hindi lecture",
        "algebra Hindi lecture",
        "statistics Hindi lecture",

        # Current Affairs / News
        "current affairs Hindi today",
        "daily current affairs Hindi",
        "international relations Hindi",
        "भारत विदेश नीति Hindi",
        "world news analysis Hindi",

        # Hindi Literature
        "Hindi literature lecture",
        "हिंदी साहित्य lecture",
        "प्रेमचंद कहानी",
        "हिंदी कविता व्याख्या",
        "हिंदी उपन्यास विश्लेषण",
        "सूर्यकांत त्रिपाठी निराला",
        "महादेवी वर्मा",
        "हिंदी साहित्य का इतिहास",

        # Philosophy / Ethics
        "दर्शनशास्त्र Hindi lecture",
        "ethics Hindi UPSC",
        "Indian philosophy Hindi",
        "western philosophy Hindi",
        "तर्कशास्त्र Hindi",

        # Law
        "Indian law Hindi lecture",
        "भारतीय दंड संहिता Hindi",
        "संविधान संशोधन Hindi",
        "PIL Hindi lecture",

        # Technology
        "computer science Hindi",
        "programming Hindi tutorial",
        "artificial intelligence Hindi",
        "machine learning Hindi",
        "data science Hindi tutorial",
        "cyber security Hindi",

        # Environment
        "environment Hindi UPSC",
        "पर्यावरण Hindi lecture",
        "climate change Hindi",
        "जैव विविधता Hindi",
        "प्रदूषण Hindi lecture",

        # Sociology
        "sociology Hindi UPSC",
        "समाजशास्त्र Hindi",
        "Indian society Hindi",
        "भारतीय समाज Hindi lecture",

        # Psychology
        "psychology Hindi lecture",
        "मनोविज्ञान Hindi",

        # Drishti IAS specific
        "Drishti IAS Hindi lecture",
        "Drishti IAS polity",
        "Drishti IAS history",
        "Drishti IAS geography",
        "Drishti IAS economy",
        "Drishti IAS science",

        # StudyIQ specific
        "StudyIQ Hindi lecture",
        "StudyIQ UPSC Hindi",
        "StudyIQ current affairs",

        # Sansad TV / Rajya Sabha TV
        "Sansad TV discussion Hindi",
        "Rajya Sabha TV debate Hindi",
        "parliamentary debate Hindi",
        "संसद टीवी चर्चा",

        # General knowledge
        "general knowledge Hindi",
        "सामान्य ज्ञान Hindi",
        "GK Hindi full lecture",

        # Long lectures
        "complete course Hindi UPSC",
        "full lecture Hindi history",
        "marathon class Hindi",
        "revision class Hindi UPSC",

        # Additional educational
        "Hindi medium lecture UPSC",
        "NCERT Hindi explanation",
        "class 11 Hindi lecture",
        "class 12 Hindi lecture",
        "BA Hindi lecture",
        "MA Hindi lecture",
        "NET Hindi preparation",
        "UGC NET Hindi",

        # Additional queries for more coverage
        "भारतीय राजनीति Hindi",
        "भारत का भूगोल complete",
        "modern India Hindi lecture",
        "ancient India Hindi lecture",
        "medieval India Hindi",
        "Indian freedom struggle Hindi",
        "विश्व इतिहास Hindi",
        "world history Hindi lecture",
        "भारतीय कला संस्कृति",
        "Indian art culture Hindi",
        "Hindi debate competition",
        "हिंदी वाद विवाद",
        "Hindi speech competition",
        "motivational speech Hindi",
        "प्रेरक भाषण हिंदी",
        "TED talks Hindi",
        "science documentary Hindi",
        "विज्ञान documentary Hindi",
        "history documentary Hindi",
        "इतिहास documentary Hindi",
        "Bharat ka samvidhan",
        "loksabha debate Hindi",
        "rajyasabha discussion",
        "budget session Hindi",
        "Indian parliament session Hindi",
    ]

    # Channel URLs
    channel_urls = [
        "https://www.youtube.com/@DrishtiIASHindi",
        "https://www.youtube.com/@StudyIQEducation",
        "https://www.youtube.com/@UnacademyIAS",
        "https://www.youtube.com/@KhanAcademyHindi",
        "https://www.youtube.com/@PhysicsWallah",
        "https://www.youtube.com/@NDTVIndia",
        "https://www.youtube.com/@SansadTV",
        "https://www.youtube.com/@ABPNews",
        "https://www.youtube.com/@BBCHindi",
        "https://www.youtube.com/@HindiTutorialsPoint",
        "https://www.youtube.com/@DrishtiIAS",
        "https://www.youtube.com/@Unacademy",
        "https://www.youtube.com/@PWHindiMedium",
        "https://www.youtube.com/@DWHindi",
        "https://www.youtube.com/@IndiaTV",
        "https://www.youtube.com/@ZeeNews",
        "https://www.youtube.com/@AajTak",
        "https://www.youtube.com/@republic",
        "https://www.youtube.com/@AdityaNathChannel",
        "https://www.youtube.com/@ByjusExamPrep",
    ]

    print("=" * 60)
    print("PHASE 1: Collecting video IDs from search queries")
    print("=" * 60)

    for query in tqdm(search_queries, desc="Search queries"):
        ids = get_video_ids_from_search(query)
        before = len(all_video_ids)
        all_video_ids.update(ids)
        new = len(all_video_ids) - before
        if new > 0:
            tqdm.write(f"  '{query}': +{new} new IDs (total: {len(all_video_ids)})")
        time.sleep(random.uniform(2.0, 4.0))  # Longer delay between searches

    print(f"\nAfter search queries: {len(all_video_ids)} unique video IDs")

    print("\n" + "=" * 60)
    print("PHASE 2: Collecting video IDs from channels")
    print("=" * 60)

    for url in tqdm(channel_urls, desc="Channels"):
        ids = get_video_ids_from_channel(url)
        before = len(all_video_ids)
        all_video_ids.update(ids)
        new = len(all_video_ids) - before
        if new > 0:
            tqdm.write(f"  '{url}': +{new} new IDs (total: {len(all_video_ids)})")
        time.sleep(random.uniform(3.0, 5.0))  # Longer delay between channels

    video_list = list(all_video_ids)
    print(f"\nTotal unique video IDs collected: {len(video_list)}")

    # Save video IDs for resuming
    with open(VIDEO_IDS_FILE, 'w') as f:
        json.dump(video_list, f)
    print(f"Saved video IDs to {VIDEO_IDS_FILE}")

    return video_list


def load_progress():
    """Load progress from previous run."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {"processed_ids": [], "successful": 0, "failed": 0}


def save_progress(progress):
    """Save progress for resuming."""
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)


def main():
    """Main scraping function."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load progress
    progress = load_progress()
    processed_set = set(progress.get("processed_ids", []))
    successful = progress.get("successful", 0)
    failed = progress.get("failed", 0)

    # Check existing output
    existing_size = 0
    if os.path.exists(OUTPUT_FILE):
        existing_size = os.path.getsize(OUTPUT_FILE)
        print(f"Resuming: existing output = {existing_size / (1024*1024):.1f} MB")
        print(f"  Previously processed: {len(processed_set)} videos")
        print(f"  Previously successful: {successful}")

    # Collect video IDs
    print("\nCollecting video IDs...")
    video_ids = collect_all_video_ids()

    if not video_ids:
        print("ERROR: No video IDs collected. Check network connectivity.")
        return

    # Filter out already processed
    remaining_ids = [vid for vid in video_ids if vid not in processed_set]
    print(f"\nRemaining to process: {len(remaining_ids)} videos")

    # Shuffle to avoid hammering same channel
    random.shuffle(remaining_ids)

    print(f"\n{'=' * 60}")
    print(f"PHASE 3: Fetching transcripts for {len(remaining_ids)} videos")
    print(f"{'=' * 60}")

    # Create API instance
    api = create_api_instance()

    # Track statistics
    total_chars = existing_size
    seen_hashes = set()
    consecutive_blocks = 0
    MAX_CONSECUTIVE_BLOCKS = 5

    # Open file for appending
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for i, video_id in enumerate(tqdm(remaining_ids, desc="Fetching transcripts")):
            transcript_text = fetch_transcript(api, video_id)

            if transcript_text is None:
                failed += 1
                # Check if we're getting blocked repeatedly
                # (fetch_transcript returns None for blocks too after retries)
            else:
                consecutive_blocks = 0
                # Deduplication check
                text_hash = hashlib.md5(transcript_text.encode()).hexdigest()
                if text_hash not in seen_hashes:
                    seen_hashes.add(text_hash)
                    f.write(transcript_text + "\n\n")
                    f.flush()  # Ensure data is written
                    successful += 1
                    total_chars += len(transcript_text)

            # Track progress
            processed_set.add(video_id)

            # Save progress every 50 videos
            if (i + 1) % 50 == 0:
                progress["processed_ids"] = list(processed_set)
                progress["successful"] = successful
                progress["failed"] = failed
                save_progress(progress)
                size_mb = total_chars / (1024 * 1024)
                tqdm.write(f"  [{i+1}/{len(remaining_ids)}] "
                         f"Saved: {successful} transcripts, "
                         f"{size_mb:.1f} MB total")

            # Rate limiting - be conservative
            time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

    # Final save
    progress["processed_ids"] = list(processed_set)
    progress["successful"] = successful
    progress["failed"] = failed
    save_progress(progress)

    # Final stats
    file_size = os.path.getsize(OUTPUT_FILE) if os.path.exists(OUTPUT_FILE) else 0
    print(f"\n{'=' * 60}")
    print(f"SCRAPING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Total videos processed: {len(processed_set)}")
    print(f"Transcripts saved:      {successful}")
    print(f"Failed/skipped:         {failed}")
    print(f"Success rate:           {successful/max(len(processed_set),1)*100:.1f}%")
    print(f"Output file:            {OUTPUT_FILE}")
    print(f"File size:              {file_size / (1024*1024):.2f} MB")
    print(f"Total characters:       {total_chars:,}")


if __name__ == "__main__":
    main()
