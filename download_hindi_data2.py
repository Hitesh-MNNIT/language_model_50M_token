import os
import sys
import time

# Set environment variables BEFORE any HuggingFace imports
os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / '.hf_cache')
os.environ["HF_DATASETS_CACHE"] = str(Path(__file__).resolve().parents[1] / '.hf_cache' / 'datasets')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylibs'))

from datasets import load_dataset
from pathlib import Path

OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / 'lma-project' / 'hindi' / 'data' / 'raw')
MAX_BYTES_PER_SOURCE = 2 * 1024 * 1024 * 1024  # 2GB cap
MIN_CHARS = 50
PROGRESS_INTERVAL = 10000

results = {}

# Source 2 fix: ai4bharat/sangraha with 'verified' config, filter for Hindi
print("=" * 60)
print("SOURCE 2: ai4bharat/sangraha (verified, Hindi subset)")
print("=" * 60)
try:
    ds = load_dataset("ai4bharat/sangraha", "verified", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "sangraha_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    skipped_lang = 0
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            # Check if there's a language field and filter for Hindi
            lang = example.get("language", "") or example.get("lang", "") or ""
            if lang and lang not in ("hi", "hin", "hindi"):
                skipped_lang += 1
                if skipped_lang % 100000 == 0:
                    print(f"  Skipped {skipped_lang} non-Hindi docs so far (at row {i})")
                continue
            
            text = example.get("text", "") or example.get("content", "") or example.get("sentence", "")
            if len(text) < MIN_CHARS:
                continue
            
            line = text.strip() + "\n\n"
            line_bytes = len(line.encode("utf-8"))
            
            if total_bytes + line_bytes > MAX_BYTES_PER_SOURCE:
                print(f"  Reached 2GB cap at row {i}")
                break
            
            f.write(line)
            total_chars += len(text)
            total_bytes += line_bytes
            total_docs += 1
            
            if total_docs % PROGRESS_INTERVAL == 0:
                print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB (row {i})")
    
    results["sangraha_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()
    results["sangraha_hi"] = {"error": str(e)}

# Source 3 alternative: Try oscar/OSCAR-2301 or statmt/cc100
print("\n" + "=" * 60)
print("SOURCE 3: oscar-corpus/OSCAR-2301 (hi)")
print("=" * 60)
try:
    ds = load_dataset("oscar-corpus/OSCAR-2301", language="hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "oscar_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            text = example.get("text", "") or example.get("content", "")
            if len(text) < MIN_CHARS:
                continue
            
            line = text.strip() + "\n\n"
            line_bytes = len(line.encode("utf-8"))
            
            if total_bytes + line_bytes > MAX_BYTES_PER_SOURCE:
                print(f"  Reached 2GB cap at row {i}")
                break
            
            f.write(line)
            total_chars += len(text)
            total_bytes += line_bytes
            total_docs += 1
            
            if total_docs % PROGRESS_INTERVAL == 0:
                print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    
    results["oscar_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED with OSCAR: {e}")
    results["oscar_hi"] = {"error": str(e)}
    
    # Fallback: Try CulturaX Hindi
    print("\n  Trying fallback: uonlp/CulturaX (hi)")
    try:
        ds = load_dataset("uonlp/CulturaX", "hi", split="train", streaming=True)
        outpath = os.path.join(OUTPUT_DIR, "culturax_hi.txt")
        total_chars = 0
        total_docs = 0
        total_bytes = 0
        
        with open(outpath, "w", encoding="utf-8") as f:
            for i, example in enumerate(ds):
                text = example.get("text", "") or example.get("content", "")
                if len(text) < MIN_CHARS:
                    continue
                
                line = text.strip() + "\n\n"
                line_bytes = len(line.encode("utf-8"))
                
                if total_bytes + line_bytes > MAX_BYTES_PER_SOURCE:
                    print(f"  Reached 2GB cap at row {i}")
                    break
                
                f.write(line)
                total_chars += len(text)
                total_bytes += line_bytes
                total_docs += 1
                
                if total_docs % PROGRESS_INTERVAL == 0:
                    print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
        
        results["culturax_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
        print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
        print(f"  Saved to: {outpath}")

    except Exception as e2:
        print(f"  FAILED with CulturaX: {e2}")
        results["culturax_hi"] = {"error": str(e2)}

# Source 4: Try Hindi portion of mc4
print("\n" + "=" * 60)
print("SOURCE 4: mc4 (hi)")
print("=" * 60)
try:
    ds = load_dataset("mc4", "hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "mc4_hi.txt")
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
                print(f"  Reached 2GB cap at row {i}")
                break
            
            f.write(line)
            total_chars += len(text)
            total_bytes += line_bytes
            total_docs += 1
            
            if total_docs % PROGRESS_INTERVAL == 0:
                print(f"  Progress: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    
    results["mc4_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["mc4_hi"] = {"error": str(e)}

# Final summary
print("\n" + "=" * 60)
print("FINAL SUMMARY (Round 2)")
print("=" * 60)
grand_total_chars = 0
grand_total_docs = 0
grand_total_bytes = 0
for source, info in results.items():
    if "error" in info:
        print(f"  {source}: FAILED - {info['error'][:100]}")
    else:
        print(f"  {source}: {info['docs']:,} docs, {info['chars']:,} chars, {info['bytes'] / (1024**2):.1f} MB")
        grand_total_chars += info["chars"]
        grand_total_docs += info["docs"]
        grand_total_bytes += info["bytes"]

# Add wikipedia from round 1
wiki_bytes = 604.3 * 1024 * 1024
wiki_chars = 253188983
wiki_docs = 160161
grand_total_chars += wiki_chars
grand_total_docs += wiki_docs
grand_total_bytes += wiki_bytes

print(f"\n  + wikipedia_hi (from round 1): {wiki_docs:,} docs, {wiki_chars:,} chars, 604.3 MB")
print(f"\n  GRAND TOTAL: {grand_total_docs:,} docs, {grand_total_chars:,} chars, {grand_total_bytes / (1024**3):.2f} GB")
print(f"  Estimated tokens (~4 chars/token for Hindi): ~{grand_total_chars // 4:,} tokens")
