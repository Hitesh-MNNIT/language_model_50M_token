#!/usr/bin/env python3
"""
Dictionary + rule based Hindi → Bhojpuri document translation.
Uses:
  1. hindwidictionary.txt  — parsed into Hindi_word → Bhojpuri_word lookup
  2. scraped_jogira_dictionary.txt — additional word pairs (format: "भोज_word - हिंदी_word")
  3. Rule substitutions from hindi_to_bhojpuri.py

Parallel: uses multiprocessing.Pool to process 1GB file in chunks.

Output: bhojpuri/data/synth/synth_dict_<stem>.txt

Usage:
    python3 scripts/dict_translate_hindi_bhojpuri.py \
        --input hindi/data/raw/fineweb2_hi.txt \
        --workers 8 \
        --max-docs 500000
"""

import sys, os, re, json, hashlib, unicodedata, argparse, time
import multiprocessing as mp
from pathlib import Path

sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

BASE     = Path("/local/mnt/workspace/khitesh/MS/lma-project")
OUT_DIR  = BASE / "bhojpuri/data/synth"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DICT_HINDWI = BASE / "bhojpuri/data/manual/scraped_hindwidictionary.txt"
DICT_JOGIRA = BASE / "bhojpuri/data/manual/scraped_jogira_dictionary.txt"

DEVANAGARI_LO = 0x0900
DEVANAGARI_HI = 0x097F
MIN_CHARS     = 40
MIN_DEVA      = 0.35
CHUNK_DOCS    = 5000   # docs per worker chunk


# ── dictionary parsing ────────────────────────────────────────────────────────

def parse_hindwi_dict(path):
    """
    Parse hindwidictionary.txt.
    Format (alternating lines):
        Bhojpuri_word  Hindi_meaning_or_equivalent
        Hindi_meaning_or_equivalent          (duplicate — skip)
    Returns: dict {hindi_word: bhojpuri_word}
    """
    mapping = {}
    if not path.exists():
        return mapping

    with open(path, encoding="utf-8", errors="replace") as fh:
        prev_had_bho = False
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            bho_word = parts[0].strip(".,;:।")
            hindi_part = parts[1].strip()

            # Check if first word looks like a Bhojpuri headword
            # (short, single Devanagari token, not a full sentence)
            if (len(bho_word) <= 8
                    and all(DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI
                            or c in ' ्ं ँ ः' for c in bho_word)
                    and len(bho_word) >= 2):
                # Parse Hindi equivalents — comma/space separated
                hindi_words = re.split(r'[,،،،।\s]+', hindi_part)
                for hw in hindi_words:
                    hw = hw.strip(".,;:()।—-'\"")
                    # Keep only short single-word Hindi equivalents
                    if (2 <= len(hw) <= 10
                            and ' ' not in hw
                            and any(DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI
                                    for c in hw)):
                        mapping[hw] = bho_word

    print(f"  hindwi dict: {len(mapping):,} Hindi→Bhojpuri pairs")
    return mapping


def parse_jogira_dict(path):
    """
    Parse jogira dictionary entries.
    Format: "भोजपुरी_शब्द - हिंदी_अर्थ"
    Returns: dict {hindi_word: bhojpuri_word}
    """
    mapping = {}
    if not path.exists():
        return mapping

    pattern = re.compile(
        r'^([^\-–]+?)\s*[-–]\s*(.+)$'
    )
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            m = pattern.match(line)
            if not m:
                continue
            bho_word = m.group(1).strip()
            hindi_part = m.group(2).strip()

            # Both parts must be short single-word Devanagari
            if (1 <= len(bho_word) <= 12 and ' ' not in bho_word
                    and any(DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI for c in bho_word)):
                # Split hindi part by comma/space to get multiple equivalents
                hindi_words = re.split(r'[,،،।\s/]+', hindi_part)
                for hw in hindi_words:
                    hw = hw.strip(".,;:()।—-'\"")
                    if (2 <= len(hw) <= 12
                            and ' ' not in hw
                            and any(DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI for c in hw)):
                        mapping[hw] = bho_word

    print(f"  jogira dict: {len(mapping):,} Hindi→Bhojpuri pairs")
    return mapping


# ── substitution rules (same as hindi_to_bhojpuri.py, condensed) ─────────────

RAW_RULES = [
    (r'\bमुझे\b','हमके'),(r'\bमेरा\b','हमार'),(r'\bमेरी\b','हमार'),
    (r'\bमेरे\b','हमार'),(r'\bमैंने\b','हम'),(r'\bमैं\b','हम'),
    (r'\bहमारा\b','हमार'),(r'\bहमारी\b','हमार'),(r'\bहमारे\b','हमार'),
    (r'\bतुम्हें\b','रउवा के'),(r'\bतुम्हारा\b','रउआर'),
    (r'\bतुम्हारी\b','रउआर'),(r'\bतुम\b','रउवा'),(r'\bआप\b','रउवा'),
    (r'\bउसे\b','ओकरा'),(r'\bउसका\b','ओकर'),(r'\bउसकी\b','ओकर'),
    (r'\bउसके\b','ओकर'),(r'\bउसने\b','ओकरा'),(r'\bउस\b','ओह'),
    (r'\bवह\b','ऊ'),(r'\bवो\b','ऊ'),(r'\bउनका\b','उनकर'),
    (r'\bउनकी\b','उनकर'),(r'\bउनके\b','उनकर'),(r'\bवे\b','ऊ लोग'),
    (r'\bइसे\b','एकरा'),(r'\bइसका\b','एकर'),(r'\bइसकी\b','एकर'),
    (r'\bइसके\b','एकर'),(r'\bइसने\b','एकरा'),(r'\bइस\b','एह'),
    (r'\bयह\b','ई'),(r'\bये\b','ई सब'),
    (r'\bनहीं है\b','नइखे'),(r'\bनहीं हैं\b','नइखन'),
    (r'\bनहीं था\b','नइखे रहे'),(r'\bनहीं थी\b','नइखे रहली'),
    (r'\bहैं\b','बाड़ें'),(r'\bहै\b','बा'),
    (r'\bथी\b','रहली'),(r'\bथे\b','रहन'),(r'\bथा\b','रहे'),
    (r'\bहोगा\b','होई'),(r'\bहोगी\b','होई'),(r'\bहोंगे\b','होइहन'),
    (r'\bहो गया\b','हो गइल'),(r'\bहो गई\b','हो गइल'),
    (r'\bहो गए\b','हो गइलन'),
    (r'\bकर रहा है\b','करत बा'),(r'\bकर रही है\b','करत बिया'),
    (r'\bकर रहे हैं\b','करत बाड़न'),
    (r'\bकर रहा था\b','करत रहे'),(r'\bकर रही थी\b','करत रहली'),
    (r'\bआया\b','आइल'),(r'\bआई\b','आइल'),(r'\bआए\b','आइलन'),
    (r'\bगया\b','गइल'),(r'\bगई\b','गइल'),(r'\bगए\b','गइलन'),
    (r'\bकिया\b','कइल'),(r'\bकिए\b','कइलन'),
    (r'\bदिया\b','देलन'),(r'\bलिया\b','लेलस'),
    (r'\bकहा\b','कहलन'),(r'\bदेखा\b','देखलन'),
    (r'\bमिला\b','मिलल'),(r'\bचला\b','चलल'),
    (r'\bखाया\b','खइल'),(r'\bहुआ\b','भइल'),
    (r'\bहुई\b','भइल'),(r'\bहुए\b','भइलन'),
    (r'\bकरता है\b','करेला'),(r'\bकरती है\b','करेले'),
    (r'\bकरते हैं\b','करेलन'),
    (r'\bजाता है\b','जाला'),(r'\bजाती है\b','जाले'),
    (r'\bआता है\b','आवेला'),(r'\bआती है\b','आवेले'),
    (r'\bचाहिए\b','चाहीं'),(r'\bचाहता\b','चाहेला'),
    (r'\bनहीं\b','ना'),(r'\bमत\b','जनि'),
    (r'\bक्या\b','का'),(r'\bकैसे\b','कइसे'),(r'\bकैसा\b','कइसन'),
    (r'\bक्यों\b','काहे'),(r'\bकितना\b','केतना'),
    (r'\bकितनी\b','केतना'),(r'\bकितने\b','केतना'),
    (r'\bकौन\b','के'),(r'\bकौन सा\b','कवन'),
    (r'\bयहाँ\b','ईहाँ'),(r'\bयहां\b','ईहाँ'),
    (r'\bवहाँ\b','ऊहाँ'),(r'\bवहां\b','ऊहाँ'),
    (r'\bअभी\b','अबहीं'),(r'\bफिर\b','फेर'),
    (r'\bबहुत\b','बहुते'),(r'\bज्यादा\b','जादे'),
    (r'\bसभी\b','सगरे'),(r'\bकभी\b','कबो'),
    (r'\bसिर्फ\b','सिरिफ'),
    (r'\bलेकिन\b','बाकिर'),(r'\bपरंतु\b','बाकिर'),
    (r'\bमगर\b','बाकिर'),(r'\bकिंतु\b','बाकिर'),
    (r'\bइसलिए\b','एही से'),(r'\bक्योंकि\b','काहेकि'),
    (r'\bताकि\b','जेहसे'),(r'\bयदि\b','जदि'),(r'\bतो\b','त'),
    (r'\bऔर\b','आ'),(r'\bतथा\b','आ'),(r'\bएवं\b','आ'),
    (r'\bके लिए\b','खातिर'),(r'\bके साथ\b','के संगे'),
    (r'\bके पहले\b','के पहिले'),(r'\bसे पहले\b','से पहिले'),
    (r'\bके पास\b','के लगे'),
    (r'\bअच्छा\b','नीक'),(r'\bअच्छी\b','नीक'),(r'\bअच्छे\b','नीक'),
    (r'\bबुरा\b','खराब'),(r'\bबड़ा\b','बड़'),
    (r'\bबड़ी\b','बड़'),(r'\bबड़े\b','बड़'),
    (r'\bछोटा\b','छोट'),(r'\bछोटी\b','छोट'),(r'\bछोटे\b','छोट'),
    (r'\bपुराना\b','पुरान'),(r'\bपुरानी\b','पुरान'),
    (r'\bदो\b','दू'),
]
COMPILED_RULES = [(re.compile(p), r) for p, r in RAW_RULES]


def deva_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text
               if DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI) / len(text)


def md5(text):
    return hashlib.md5(unicodedata.normalize("NFC", text).encode()).hexdigest()


def apply_dict(text, word_map):
    """Replace Hindi words with Bhojpuri equivalents using word boundary matching."""
    for hindi_word, bho_word in word_map.items():
        text = re.sub(r'\b' + re.escape(hindi_word) + r'\b', bho_word, text)
    return text


def apply_rules(text):
    for pat, repl in COMPILED_RULES:
        text = pat.sub(repl, text)
    return text


def translate_doc(doc, word_map):
    """Full translation pipeline for one document."""
    text = unicodedata.normalize("NFC", doc)
    text = apply_rules(text)        # grammar rules first
    text = apply_dict(text, word_map)  # then dictionary substitutions
    return text


# ── worker function (runs in subprocess) ─────────────────────────────────────

def worker_translate(args):
    """Translate a chunk of docs. Returns list of translated strings."""
    chunk, word_map = args
    results = []
    for doc in chunk:
        try:
            translated = translate_doc(doc, word_map)
            if translated and len(translated) >= MIN_CHARS:
                results.append(translated)
        except Exception:
            pass
    return results


# ── doc reader ────────────────────────────────────────────────────────────────

def read_docs_iter(path, max_docs):
    """Yield docs from paragraph-separated file."""
    buf = []
    count = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                buf.append(line.strip())
            else:
                if buf:
                    doc = unicodedata.normalize("NFC", " ".join(buf))
                    buf = []
                    if len(doc) >= MIN_CHARS and deva_ratio(doc) >= MIN_DEVA:
                        yield doc
                        count += 1
                        if count >= max_docs:
                            return
        if buf:
            doc = unicodedata.normalize("NFC", " ".join(buf))
            if len(doc) >= MIN_CHARS and deva_ratio(doc) >= MIN_DEVA:
                yield doc


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",
                        default="hindi/data/raw/fineweb2_hi.txt",
                        help="Input Hindi raw file (relative to lma-project/)")
    parser.add_argument("--max-docs", type=int, default=500000)
    parser.add_argument("--workers", type=int,
                        default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    input_path = BASE / args.input
    stem = input_path.stem[:30]
    out_file  = Path(args.output) if args.output else OUT_DIR / f"synth_dict_{stem}.txt"
    ckpt_file = out_file.with_suffix(".ckpt.json")

    print("=" * 60)
    print("Dict+Rule Translation — Hindi → Bhojpuri (Parallel)")
    print("=" * 60)
    print(f"  Input   : {input_path.name}  ({input_path.stat().st_size/1e9:.2f} GB)")
    print(f"  Output  : {out_file}")
    print(f"  Workers : {args.workers}")
    print(f"  Max docs: {args.max_docs:,}")

    # Load dictionaries
    print("\n[1] Building Hindi→Bhojpuri dictionary...")
    word_map = {}
    word_map.update(parse_hindwi_dict(DICT_HINDWI))
    word_map.update(parse_jogira_dict(DICT_JOGIRA))
    # Remove very short or trivial mappings (single chars)
    word_map = {k: v for k, v in word_map.items() if len(k) >= 2 and len(v) >= 2}
    print(f"  Combined dict: {len(word_map):,} pairs")

    # Show sample
    sample = list(word_map.items())[:10]
    print(f"  Sample: {sample}")

    # Resume
    docs_done, kept = 0, 0
    if ckpt_file.exists():
        ckpt = json.load(open(ckpt_file))
        docs_done = ckpt.get("docs_done", 0)
        kept = ckpt.get("kept", 0)
        print(f"\n  Resuming from {docs_done:,} docs done, {kept:,} kept")

    # Stream docs
    print(f"\n[2] Translating up to {args.max_docs:,} docs with {args.workers} workers...")
    t0 = time.time()

    seen = set()
    mode = "a" if docs_done > 0 else "w"
    out_fh = open(out_file, mode, encoding="utf-8")

    # Build chunks for the pool
    pool = mp.Pool(processes=args.workers)
    pending = []
    total_read = 0
    chunk = []

    for doc in read_docs_iter(input_path, args.max_docs):
        total_read += 1
        if total_read <= docs_done:
            continue  # skip already done

        chunk.append(doc)
        if len(chunk) >= CHUNK_DOCS:
            pending.append(pool.apply_async(worker_translate, ((chunk, word_map),)))
            chunk = []

        # Collect results when enough pending
        while len(pending) >= args.workers * 2:
            result = pending.pop(0).get()
            for trans in result:
                h = md5(trans)
                if h not in seen:
                    seen.add(h)
                    out_fh.write(trans + "\n\n")
                    kept += 1
            docs_done += CHUNK_DOCS
            if docs_done % 50000 == 0:
                elapsed = time.time() - t0
                rate = docs_done / elapsed
                print(f"  {docs_done:,} docs | {kept:,} kept | "
                      f"{rate:.0f} docs/s | {out_file.stat().st_size/1e6:.0f} MB")
                json.dump({"docs_done": docs_done, "kept": kept},
                          open(ckpt_file, "w"))

    # Flush remaining chunk
    if chunk:
        pending.append(pool.apply_async(worker_translate, ((chunk, word_map),)))

    # Collect all remaining
    for fut in pending:
        result = fut.get()
        for trans in result:
            h = md5(trans)
            if h not in seen:
                seen.add(h)
                out_fh.write(trans + "\n\n")
                kept += 1
        docs_done += len(chunk)

    pool.close()
    pool.join()
    out_fh.close()

    json.dump({"docs_done": docs_done, "kept": kept}, open(ckpt_file, "w"))

    size_mb  = out_file.stat().st_size / 1e6
    est_tok  = out_file.stat().st_size / 11.4 / 1e6
    elapsed  = time.time() - t0

    print(f"\n{'=' * 60}")
    print(f"DONE  ({elapsed:.0f}s)")
    print(f"  Total read         : {total_read:,}")
    print(f"  Unique saved       : {kept:,}")
    print(f"  Output             : {out_file}")
    print(f"  File size          : {size_mb:.1f} MB")
    print(f"  Est. tokens (MS)   : {est_tok:.1f}M")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
