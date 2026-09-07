#!/usr/bin/env python3
"""
Part 4: Merge all collected data into final output files with stats.
"""
import os
import json
from pathlib import Path

HINDI_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'manual')
BHOJPURI_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'bhojpuri' / 'data' / 'manual')

def count_docs(text):
    """Count documents (separated by double newlines)."""
    if not text.strip():
        return 0
    return len([d for d in text.split("\n\n") if d.strip()])

def main():
    print("=" * 60)
    print("Merging collected data into final files")
    print("=" * 60)

    # === HINDI ===
    hindi_parts = []
    hindi_sources = []

    wiki_file = os.path.join(HINDI_DIR, "hindi_wikipedia.txt")
    ws_file = os.path.join(HINDI_DIR, "hindi_wikisource.txt")

    if os.path.exists(wiki_file):
        with open(wiki_file, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        if text:
            hindi_parts.append(text)
            hindi_sources.append({"name": "Hindi Wikipedia", "url": "https://hi.wikipedia.org",
                                  "docs": count_docs(text)})
            print(f"  Hindi Wikipedia: {count_docs(text)} docs, {len(text):,} chars")

    if os.path.exists(ws_file):
        with open(ws_file, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        if text:
            hindi_parts.append(text)
            hindi_sources.append({"name": "Hindi Wikisource", "url": "https://hi.wikisource.org",
                                  "docs": count_docs(text)})
            print(f"  Hindi Wikisource: {count_docs(text)} docs, {len(text):,} chars")

    # Write final Hindi output
    final_hindi = "\n\n".join(hindi_parts)
    output_file = os.path.join(HINDI_DIR, "manual_hindi.txt")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_hindi)

    hindi_stats = {
        "total_chars": len(final_hindi),
        "total_docs": count_docs(final_hindi),
        "sources": hindi_sources
    }
    stats_file = os.path.join(HINDI_DIR, "manual_stats.json")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(hindi_stats, f, ensure_ascii=False, indent=2)

    print(f"\n  HINDI TOTAL: {hindi_stats['total_docs']} docs, {hindi_stats['total_chars']:,} chars")
    print(f"  Saved: {output_file}")

    # === BHOJPURI ===
    bh_file = os.path.join(BHOJPURI_DIR, "manual_bhojpuri.txt")
    bh_stats_file = os.path.join(BHOJPURI_DIR, "manual_stats.json")

    if os.path.exists(bh_file):
        with open(bh_file, 'r', encoding='utf-8') as f:
            bh_text = f.read().strip()
        bh_docs = count_docs(bh_text)
        print(f"\n  BHOJPURI TOTAL: {bh_docs} docs, {len(bh_text):,} chars")
        print(f"  File: {bh_file}")

        # Stats already written by scrape_bhojpuri.py, but refresh
        if os.path.exists(bh_stats_file):
            with open(bh_stats_file, 'r', encoding='utf-8') as f:
                bh_stats = json.load(f)
            print(f"  Stats: {json.dumps(bh_stats, indent=2)}")
    else:
        print("\n  BHOJPURI: No data file found!")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
