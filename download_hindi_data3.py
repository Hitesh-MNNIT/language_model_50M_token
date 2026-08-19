import os
import sys
import time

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

# Source 2 fix: sangraha with split="hin"
print("=" * 60)
print("SOURCE 2: ai4bharat/sangraha (verified, split=hin)")
print("=" * 60)
try:
    ds = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "sangraha_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    # Peek at first example to find text field
    first = True
    text_field = "text"
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            if first:
                print(f"  Fields: {list(example.keys())}")
                # Find the right text field
                for field in ["text", "content", "sentence", "document"]:
                    if field in example:
                        text_field = field
                        break
                print(f"  Using text field: {text_field}")
                first = False
            
            text = example.get(text_field, "")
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
    
    results["sangraha_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()
    results["sangraha_hi"] = {"error": str(e)}

# Source 3: Try allenai/c4 with Hindi config
print("\n" + "=" * 60)
print("SOURCE 3: allenai/c4 (hi)")
print("=" * 60)
try:
    ds = load_dataset("allenai/c4", "hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "c4_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    first = True
    text_field = "text"
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            if first:
                print(f"  Fields: {list(example.keys())}")
                first = False
            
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
    
    results["c4_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["c4_hi"] = {"error": str(e)}

# Source 4: Try Hindi news or Indic NLP datasets
print("\n" + "=" * 60)
print("SOURCE 4: ai4bharat/IndicParaphrase (hi)")
print("=" * 60)
try:
    ds = load_dataset("ai4bharat/IndicParaphrase", "hi", split="train", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "indicparaphrase_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    first = True
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            if first:
                print(f"  Fields: {list(example.keys())}")
                first = False
            
            # Try multiple text fields
            text = example.get("text", "") or example.get("input", "") or example.get("sentence", "")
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
    
    results["indicparaphrase_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["indicparaphrase_hi"] = {"error": str(e)}

# Source 5: Hindi portion of MADLAD-400
print("\n" + "=" * 60)
print("SOURCE 5: allenai/MADLAD-400 (hi, clean)")
print("=" * 60)
try:
    ds = load_dataset("allenai/MADLAD-400", "hi", split="clean", streaming=True)
    outpath = os.path.join(OUTPUT_DIR, "madlad400_hi.txt")
    total_chars = 0
    total_docs = 0
    total_bytes = 0
    
    first = True
    
    with open(outpath, "w", encoding="utf-8") as f:
        for i, example in enumerate(ds):
            if first:
                print(f"  Fields: {list(example.keys())}")
                first = False
            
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
    
    results["madlad400_hi"] = {"docs": total_docs, "chars": total_chars, "bytes": total_bytes}
    print(f"  DONE: {total_docs} docs, {total_chars:,} chars, {total_bytes / (1024**2):.1f} MB")
    print(f"  Saved to: {outpath}")

except Exception as e:
    print(f"  FAILED: {e}")
    results["madlad400_hi"] = {"error": str(e)}

# Final summary
print("\n" + "=" * 60)
print("FINAL SUMMARY (Round 3)")
print("=" * 60)
grand_total_chars = 0
grand_total_docs = 0
grand_total_bytes = 0
for source, info in results.items():
    if "error" in info:
        print(f"  {source}: FAILED - {info['error'][:120]}")
    else:
        print(f"  {source}: {info['docs']:,} docs, {info['chars']:,} chars, {info['bytes'] / (1024**2):.1f} MB")
        grand_total_chars += info["chars"]
        grand_total_docs += info["docs"]
        grand_total_bytes += info["bytes"]

# Add wikipedia from round 1
wiki_chars = 253188983
wiki_docs = 160161
wiki_bytes = 604.3 * 1024 * 1024
grand_total_chars += wiki_chars
grand_total_docs += wiki_docs
grand_total_bytes += wiki_bytes

print(f"\n  + wikipedia_hi (from round 1): {wiki_docs:,} docs, {wiki_chars:,} chars, 604.3 MB")
print(f"\n  GRAND TOTAL (all rounds): {grand_total_docs:,} docs, {grand_total_chars:,} chars, {grand_total_bytes / (1024**3):.2f} GB")
print(f"  Estimated tokens (~4 chars/token for Hindi): ~{grand_total_chars // 4:,} tokens")
