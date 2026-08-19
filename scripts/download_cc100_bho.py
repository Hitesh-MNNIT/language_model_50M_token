"""
Decompress CC-100 Bhojpuri from the downloaded .xz file.
Run after: wget https://data.statmt.org/cc-100/bho.txt.xz -O cc100_bho.txt.xz
"""
import sys, os, lzma
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

RAW_DIR = "/local/mnt/workspace/khitesh/MS/lma-project/bhojpuri/data/raw"
XZ_FILE = os.path.join(RAW_DIR, "cc100_bho.txt.xz")
OUT_FILE = os.path.join(RAW_DIR, "cc100_bho.txt")

print(f"Decompressing {XZ_FILE} ...")
written = 0
with lzma.open(XZ_FILE, "rt", encoding="utf-8") as fin, \
     open(OUT_FILE, "w", encoding="utf-8") as fout:
    for line in fin:
        fout.write(line)
        written += 1
        if written % 500_000 == 0:
            print(f"  {written:,} lines written...")

print(f"\nDone. Wrote {written:,} lines to {OUT_FILE}")
print(f"File size: {os.path.getsize(OUT_FILE) / 1e6:.1f} MB")
