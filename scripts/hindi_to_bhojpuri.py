#!/usr/bin/env python3
"""
Rule-based Hindi → Bhojpuri synthetic data generator.

Strategy:
- Apply systematic morphological + lexical substitutions from Hindi to Bhojpuri
- Source: Hindi train.txt (3 GB)
- Output: bhojpuri/data/synth/synth_hindi_to_bhojpuri.txt

Key linguistic rules (Hindi → Bhojpuri):
  Copula:     है → बा, हैं → बाड़ें, था → रहे, थी → रहली, थे → रहन
  Future:     गा → ी, गी → ी, गे → ीं (approximate)
  Postpos:    को → के/का, ने → (drop/रहे), से → से (keep)
  Common:     नहीं → ना, क्या → का, यहाँ → ईहाँ, वहाँ → ऊहाँ
              कहाँ → कहाँ, कब → कब, कैसे → कइसे, क्यों → काहे
              आना → आवल, जाना → जाइल, खाना → खाइल, करना → कइल
              देना → देइल, लेना → लेइल, होना → होइल
              यह → ई, वह → ऊ, ये → ई सब, वे → ऊ सब
              मैं → हम, मुझे → हमके, हमारा → हमार, हमारी → हमार
              तुम → रउवा/तू, तुम्हारा → रउआर, आप → रउवा
              उसे → ओकरा, उसका → ओकर, उनका → उनकर
              इसे → एकरा, इसका → एकर
              बहुत → बहुते/खूब, अब → अब, फिर → फेर
              लेकिन → बाकिर, परंतु → बाकिर, मगर → बाकिर
              और → आ/अउर, भी → भी, तो → त
              के लिए → खातिर, के साथ → के संगे
              अच्छा → नीक, बुरा → खराब, बड़ा → बड़
              घर → घर, पानी → पानी, खाना → खाना
"""

import os
import sys
import re
import hashlib
import unicodedata
import random
from pathlib import Path

sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

# ── paths ─────────────────────────────────────────────────────────────────────
BASE = Path("/local/mnt/workspace/khitesh/MS/lma-project")
HINDI_TRAIN = BASE / "hindi/data/processed/train.txt"
OUT_DIR = BASE / "bhojpuri/data/synth"
OUT_FILE = OUT_DIR / "synth_hindi_to_bhojpuri.txt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── substitution rules (order matters — longest match first) ──────────────────
# Each entry: (pattern, replacement) — applied via re.sub
RULES = [
    # ---------- Pronouns ----------
    (r'\bमुझको\b', 'हमके'),
    (r'\bमुझे\b', 'हमके'),
    (r'\bमेरा\b', 'हमार'),
    (r'\bमेरी\b', 'हमार'),
    (r'\bमेरे\b', 'हमार'),
    (r'\bमैंने\b', 'हम'),
    (r'\bमैं\b', 'हम'),
    (r'\bहमारा\b', 'हमार'),
    (r'\bहमारी\b', 'हमार'),
    (r'\bहमारे\b', 'हमार'),
    (r'\bतुमको\b', 'रउवा के'),
    (r'\bतुम्हें\b', 'रउवा के'),
    (r'\bतुम्हारा\b', 'रउआर'),
    (r'\bतुम्हारी\b', 'रउआर'),
    (r'\bतुम्हारे\b', 'रउआर'),
    (r'\bतुम\b', 'रउवा'),
    (r'\bआपको\b', 'रउवा के'),
    (r'\bआपका\b', 'रउआर'),
    (r'\bआपकी\b', 'रउआर'),
    (r'\bआपके\b', 'रउआर'),
    (r'\bआप\b', 'रउवा'),
    (r'\bउसको\b', 'ओकरा के'),
    (r'\bउसे\b', 'ओकरा'),
    (r'\bउसका\b', 'ओकर'),
    (r'\bउसकी\b', 'ओकर'),
    (r'\bउसके\b', 'ओकर'),
    (r'\bउसने\b', 'ओकरा'),
    (r'\bउसमें\b', 'ओकरा में'),
    (r'\bउस\b', 'ओह'),
    (r'\bवह\b', 'ऊ'),
    (r'\bवो\b', 'ऊ'),
    (r'\bउन्हें\b', 'उनके'),
    (r'\bउनको\b', 'उनके'),
    (r'\bउनका\b', 'उनकर'),
    (r'\bउनकी\b', 'उनकर'),
    (r'\bउनके\b', 'उनकर'),
    (r'\bउन्होंने\b', 'उन लोग'),
    (r'\bवे\b', 'ऊ लोग'),
    (r'\bइसको\b', 'एकरा के'),
    (r'\bइसे\b', 'एकरा'),
    (r'\bइसका\b', 'एकर'),
    (r'\bइसकी\b', 'एकर'),
    (r'\bइसके\b', 'एकर'),
    (r'\bइसने\b', 'एकरा'),
    (r'\bइसमें\b', 'एकरा में'),
    (r'\bइस\b', 'एह'),
    (r'\bयह\b', 'ई'),
    (r'\bये\b', 'ई सब'),
    (r'\bइन्हें\b', 'इनके'),
    (r'\bइनको\b', 'इनके'),
    (r'\bइनका\b', 'इनकर'),

    # ---------- Copula & auxiliaries ----------
    (r'\bनहीं है\b', 'नइखे'),
    (r'\bनहीं हैं\b', 'नइखन'),
    (r'\bनहीं था\b', 'नइखे रहे'),
    (r'\bनहीं थी\b', 'नइखे रहली'),
    (r'\bनहीं थे\b', 'नइखन रहे'),
    (r'\bहैं\b', 'बाड़ें'),
    (r'\bहै\b', 'बा'),
    (r'\bथीं\b', 'रहलीं'),
    (r'\bथी\b', 'रहली'),
    (r'\bथे\b', 'रहन'),
    (r'\bथा\b', 'रहे'),
    (r'\bहोगा\b', 'होई'),
    (r'\bहोगी\b', 'होई'),
    (r'\bहोंगे\b', 'होइहन'),
    (r'\bहो गया\b', 'हो गइल'),
    (r'\bहो गई\b', 'हो गइल'),
    (r'\bहो गए\b', 'हो गइलन'),
    (r'\bहो जाता\b', 'हो जाला'),
    (r'\bहो जाती\b', 'हो जाले'),
    (r'\bकर रहा है\b', 'करत बा'),
    (r'\bकर रही है\b', 'करत बिया'),
    (r'\bकर रहे हैं\b', 'करत बाड़न'),
    (r'\bकर रहा था\b', 'करत रहे'),
    (r'\bकर रही थी\b', 'करत रहली'),

    # ---------- Common verb conversions ----------
    (r'\bआया\b', 'आइल'),
    (r'\bआई\b', 'आइल'),
    (r'\bआए\b', 'आइलन'),
    (r'\bगया\b', 'गइल'),
    (r'\bगई\b', 'गइल'),
    (r'\bगए\b', 'गइलन'),
    (r'\bकिया\b', 'कइल'),
    (r'\bकी\b', 'कइल'),
    (r'\bकिए\b', 'कइलन'),
    (r'\bदिया\b', 'देलन'),
    (r'\bदी\b', 'देलस'),
    (r'\bलिया\b', 'लेलस'),
    (r'\bली\b', 'लेलस'),
    (r'\bकहा\b', 'कहलन'),
    (r'\bकही\b', 'कहलस'),
    (r'\bदेखा\b', 'देखलन'),
    (r'\bमिला\b', 'मिलल'),
    (r'\bमिली\b', 'मिलल'),
    (r'\bचला\b', 'चलल'),
    (r'\bचली\b', 'चलल'),
    (r'\bबोला\b', 'बोलल'),
    (r'\bबोली\b', 'बोलल'),
    (r'\bखाया\b', 'खइल'),
    (r'\bखाई\b', 'खइल'),
    (r'\bपिया\b', 'पिअल'),
    (r'\bसोया\b', 'सुतल'),
    (r'\bसोई\b', 'सुतल'),
    (r'\bजागा\b', 'जागल'),
    (r'\bहुआ\b', 'भइल'),
    (r'\bहुई\b', 'भइल'),
    (r'\bहुए\b', 'भइलन'),
    (r'\bकरता है\b', 'करेला'),
    (r'\bकरती है\b', 'करेले'),
    (r'\bकरते हैं\b', 'करेलन'),
    (r'\bजाता है\b', 'जाला'),
    (r'\bजाती है\b', 'जाले'),
    (r'\bजाते हैं\b', 'जालन'),
    (r'\bआता है\b', 'आवेला'),
    (r'\bआती है\b', 'आवेले'),
    (r'\bआते हैं\b', 'आवेलन'),
    (r'\bकरना\b', 'कइल'),
    (r'\bजाना\b', 'जाइल'),
    (r'\bआना\b', 'आइल'),
    (r'\bखाना\b', 'खाना'),
    (r'\bपीना\b', 'पियल'),
    (r'\bसोना\b', 'सुतल'),
    (r'\bदेना\b', 'देइल'),
    (r'\bलेना\b', 'लेइल'),
    (r'\bबताना\b', 'बतावल'),
    (r'\bसुनना\b', 'सुनल'),
    (r'\bचाहिए\b', 'चाहीं'),
    (r'\bचाहता\b', 'चाहेला'),
    (r'\bचाहती\b', 'चाहेले'),
    (r'\bचाहते\b', 'चाहेलन'),
    (r'\bसकता है\b', 'सकेला'),
    (r'\bसकती है\b', 'सकेले'),
    (r'\bसकते हैं\b', 'सकेलन'),

    # ---------- Negation ----------
    (r'\bनहीं\b', 'ना'),
    (r'\bमत\b', 'जनि'),
    (r'\bन\b', 'ना'),

    # ---------- Question words ----------
    (r'\bक्या\b', 'का'),
    (r'\bकैसे\b', 'कइसे'),
    (r'\bकैसा\b', 'कइसन'),
    (r'\bकैसी\b', 'कइसन'),
    (r'\bकहाँ\b', 'कहाँ'),
    (r'\bकब\b', 'कब'),
    (r'\bक्यों\b', 'काहे'),
    (r'\bकितना\b', 'केतना'),
    (r'\bकितनी\b', 'केतना'),
    (r'\bकितने\b', 'केतना'),
    (r'\bकौन\b', 'के'),
    (r'\bकौनसा\b', 'कवन'),
    (r'\bकौनसी\b', 'कवन'),
    (r'\bकौन सा\b', 'कवन'),

    # ---------- Demonstratives / adverbs ----------
    (r'\bयहाँ\b', 'ईहाँ'),
    (r'\bयहां\b', 'ईहाँ'),
    (r'\bवहाँ\b', 'ऊहाँ'),
    (r'\bवहां\b', 'ऊहाँ'),
    (r'\bअभी\b', 'अबहीं'),
    (r'\bअब\b', 'अब'),
    (r'\bफिर\b', 'फेर'),
    (r'\bतब\b', 'तब'),
    (r'\bजब\b', 'जब'),
    (r'\bजहाँ\b', 'जहाँ'),
    (r'\bबहुत\b', 'बहुते'),
    (r'\bज्यादा\b', 'जादे'),
    (r'\bकम\b', 'कम'),
    (r'\bसब\b', 'सब'),
    (r'\bसभी\b', 'सगरे'),
    (r'\bहमेशा\b', 'हमेशा'),
    (r'\bकभी\b', 'कबो'),
    (r'\bकभी नहीं\b', 'कबो ना'),
    (r'\bशायद\b', 'शायद'),
    (r'\bजरूर\b', 'जरूर'),
    (r'\bसिर्फ\b', 'सिरिफ'),
    (r'\bकेवल\b', 'केवल'),
    (r'\bभी\b', 'भी'),

    # ---------- Conjunctions / postpositions ----------
    (r'\bलेकिन\b', 'बाकिर'),
    (r'\bपरंतु\b', 'बाकिर'),
    (r'\bमगर\b', 'बाकिर'),
    (r'\bकिंतु\b', 'बाकिर'),
    (r'\bइसलिए\b', 'एही से'),
    (r'\bक्योंकि\b', 'काहेकि'),
    (r'\bताकि\b', 'जेहसे'),
    (r'\bअगर\b', 'अगर'),
    (r'\bयदि\b', 'जदि'),
    (r'\bतो\b', 'त'),
    (r'\bऔर\b', 'आ'),
    (r'\bतथा\b', 'आ'),
    (r'\bएवं\b', 'आ'),
    (r'\bके लिए\b', 'खातिर'),
    (r'\bके साथ\b', 'के संगे'),
    (r'\bके बाद\b', 'के बाद'),
    (r'\bके पहले\b', 'के पहिले'),
    (r'\bसे पहले\b', 'से पहिले'),
    (r'\bके ऊपर\b', 'के ऊपर'),
    (r'\bके नीचे\b', 'के नीचे'),
    (r'\bके अंदर\b', 'के भीतर'),
    (r'\bके बाहर\b', 'के बाहर'),
    (r'\bके पास\b', 'के लगे'),

    # ---------- Common adjectives ----------
    (r'\bअच्छा\b', 'नीक'),
    (r'\bअच्छी\b', 'नीक'),
    (r'\bअच्छे\b', 'नीक'),
    (r'\bबुरा\b', 'खराब'),
    (r'\bबुरी\b', 'खराब'),
    (r'\bबड़ा\b', 'बड़'),
    (r'\bबड़ी\b', 'बड़'),
    (r'\bबड़े\b', 'बड़'),
    (r'\bछोटा\b', 'छोट'),
    (r'\bछोटी\b', 'छोट'),
    (r'\bछोटे\b', 'छोट'),
    (r'\bनया\b', 'नया'),
    (r'\bनई\b', 'नया'),
    (r'\bनए\b', 'नया'),
    (r'\bपुराना\b', 'पुरान'),
    (r'\bपुरानी\b', 'पुरान'),
    (r'\bपुराने\b', 'पुरान'),

    # ---------- Numbers (spoken form) ----------
    (r'\bएक\b', 'एक'),
    (r'\bदो\b', 'दू'),
    (r'\bतीन\b', 'तीन'),
    (r'\bचार\b', 'चार'),
    (r'\bपाँच\b', 'पाँच'),
    (r'\bछह\b', 'छह'),
    (r'\bसात\b', 'सात'),
    (r'\bआठ\b', 'आठ'),
    (r'\bनौ\b', 'नौ'),
    (r'\bदस\b', 'दस'),
]

# Compile all patterns once
COMPILED = [(re.compile(pat), repl) for pat, repl in RULES]

DEVANAGARI_LO, DEVANAGARI_HI = 0x0900, 0x097F
MIN_CHARS = 40
MIN_DEVA_RATIO = 0.35


def devanagari_ratio(text):
    total = len(text)
    if total == 0:
        return 0.0
    return sum(1 for c in text if DEVANAGARI_LO <= ord(c) <= DEVANAGARI_HI) / total


def convert(text):
    """Apply all substitution rules to convert Hindi text to approximate Bhojpuri."""
    for pat, repl in COMPILED:
        text = pat.sub(repl, text)
    return text


def md5(text):
    return hashlib.md5(unicodedata.normalize("NFC", text).encode()).hexdigest()


def process():
    print("=" * 60)
    print("Hindi → Bhojpuri synthetic data generator")
    print("=" * 60)

    if not HINDI_TRAIN.exists():
        print(f"ERROR: {HINDI_TRAIN} not found")
        return

    seen = set()
    kept = 0
    skipped_short = 0
    skipped_deva = 0
    skipped_dup = 0
    total_read = 0

    out = open(OUT_FILE, "w", encoding="utf-8")

    with open(HINDI_TRAIN, "r", encoding="utf-8", errors="replace") as fh:
        buf = []
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                buf.append(line.strip())
            else:
                if buf:
                    doc = " ".join(buf)
                    buf = []
                    total_read += 1

                    if len(doc) < MIN_CHARS:
                        skipped_short += 1
                        continue
                    if devanagari_ratio(doc) < MIN_DEVA_RATIO:
                        skipped_deva += 1
                        continue

                    converted = convert(unicodedata.normalize("NFC", doc))

                    h = md5(converted)
                    if h in seen:
                        skipped_dup += 1
                        continue
                    seen.add(h)

                    out.write(converted + "\n\n")
                    kept += 1

                    if kept % 100_000 == 0:
                        print(f"  … {kept:,} docs converted")

        # flush last buffer
        if buf:
            doc = " ".join(buf)
            total_read += 1
            if len(doc) >= MIN_CHARS and devanagari_ratio(doc) >= MIN_DEVA_RATIO:
                converted = convert(unicodedata.normalize("NFC", doc))
                h = md5(converted)
                if h not in seen:
                    seen.add(h)
                    out.write(converted + "\n\n")
                    kept += 1

    out.close()
    size_mb = OUT_FILE.stat().st_size / (1024 * 1024)
    est_tokens = OUT_FILE.stat().st_size / 11.4 / 1e6

    print(f"\n{'=' * 60}")
    print(f"DONE")
    print(f"  Total docs read    : {total_read:,}")
    print(f"  Skipped short      : {skipped_short:,}")
    print(f"  Skipped low Deva   : {skipped_deva:,}")
    print(f"  Skipped duplicate  : {skipped_dup:,}")
    print(f"  Converted & saved  : {kept:,}")
    print(f"  Output file        : {OUT_FILE}")
    print(f"  File size          : {size_mb:.1f} MB")
    print(f"  Est. tokens (MS)   : {est_tokens:.1f}M")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    process()
