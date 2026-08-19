import os
import sys
import time

# Set environment variables BEFORE any HuggingFace imports
os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ["HF_DATASETS_CACHE"] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')

# Add pylibs to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))

from datasets import load_dataset
from pathlib import Path

OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'raw')
MAX_BYTES_PER_SOURCE = 2 * 1024 * 1024 * 1024  # 2GB cap per source
MIN_CHARS = 50  # minimum document length
PROGRESS_INTERVAL = 10000

results = {}

# Source 1: Hindi Wikipedia
print("=" * 60)
print("SOURCE 1: wikimedia/wikipedia (20231101.hi)")
print("=" * 60)
try:
    ds = load_dataset("wikimedia/wikipedia", "20231101.hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "wikipedia_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            text = example.get("text", "")
            if len(text) < MIN_CHARS:
                continue
            
            line = text.strip() + "\n\n"
            line_bytes = len(line.encode("utf-8"))
            
            if total_bytes + line_bytes > MAX_BYTES_PER_SOURCE:
                print(f"  Reached 2GB cap at doc {i}")
                break
            
            f.write(line)
            total_chars += len(text)
            total_bytes += line_bytes
            total_docs += 1
            
            if total_docs % PROGRESS_INTERVAL == 0:
                print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    
    results["wikipedia_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["wikipedia_hi"] = {"error": str(e)}

# Source 2: ai4bharat/sangraha
print("\n" + "=" * 60)
print("SOURCE 2: ai4bharat/sangraha (verified_hi)")
print("=" * 60)
try:
    ds = load_dataset("ai4bharat/sangraha", "verified_hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "sangraha_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            # Try common field names for text
            text = example.get("text", "") or example.get("content", "") or example.get("sentence", "")
            if len(text) < MIN_CHARS:
                continue
            
            line = text.strip() + "\n\n"
            line_bytes = len(line.encode("utf-8"))
            
            if total_bytes + line_bytes > MAX_BYTES_PER_SOURCE:
                print(f"  Reached 2GB cap at doc {i}")
                break
            
            f.write(line)
            total_chars += len(text)
            total_bytes += line_bytes
            total_docs += 1
            
            if total_docs % PROGRESS_INTERVAL == 0:
                print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    
    results["sangraha_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["sangraha_hi"] = {"error": str(e)}

# Source 3: cc100 (Hindi)
print("\n" + "=" * 60)
print("SOURCE 3: cc100 (hi)")
print("=" * 60)
try:
    ds = load_dataset("cc100", lang="hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "cc100_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            text = example.get("text", "")
            if len(text) < MIN_CHARS:
                continue
            
            line = text.strip() + "\n\n"
            line_bytes = len(line.encode("utf-8"))
            
            if total_bytes + line_bytes > MAX_BYTES_PER_SOURCE:
                print(f"  Reached 2GB cap at doc {i}")
                break
            
            f.write(line)
            total_chars += len(text)
            total_bytes += line_bytes
            total_docs += 1
            
            if total_docs % PROGRESS_INTERVAL == 0:
                print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    
    results["cc100_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["cc100_hi"] = {"error": str(e)}

# Final summary
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
grand_total_chars = 0
grand_total_docs = 0
grand_total_bytes = 0
for source, info in results.items():
    if "error" in info:
        print(f"  {source}: FAILED - {info['error']}")
    else:
        print(f"  {source}: {info['docs']:,} docs, {info['chars']:,} chars, {info['bytes'] / (1024**2):.1f} MB")
        grand_total_chars += info["chars"]
        grand_total_docs += info["docs"]
        grand_total_bytes += info["bytes"]

print(f"\n  GRAND TOTAL: {grand_total_docs:,} docs, {grand_total_chars:,} chars, {grand_total_bytes / (1024**3):.2f} GB")
print(f"  Estimated tokens (~4 chars/token for Hindi): ~{grand_total_chars // 4:,} tokens")
