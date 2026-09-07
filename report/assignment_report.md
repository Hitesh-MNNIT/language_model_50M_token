# Phase 1 Assignment Report
**Course:** Language Models and Agents — Monsoon 2026  
**Author:** Khitesh  
**Date:** August 2026  
**Branch:** phase-1

---

## 1. Language Selection & Justification

| Model | Language | ISO 639-3 | Script | Resource Level | Vocab Size |
|-------|----------|-----------|--------|----------------|------------|
| **H** | Hindi | hin | Devanagari (U+0900–U+097F) | Higher-resource | 32,000 |
| **L** | Bhojpuri | bho | Devanagari (U+0900–U+097F) | Lower-resource | 16,000 |

**Hindi (Model H):** ~600M speakers, abundant public-domain text (Wikipedia, news, government), rich morphology (postpositions, inflections) that exercises BPE meaningfully.

**Bhojpuri (Model L):** Approved low-resource language, ~50M speakers but very limited digital text. Shares Devanagari script with Hindi, enabling a controlled comparison — differences in tokenizer quality are attributable to *data quantity* alone, not script complexity.

---

## 2. Raw Data Statistics

### 2.1 Hindi — Raw Sources

| File | Size |
|------|------|
| fineweb_edu_hindi.txt | 4.8 GB |
| hindi_fineweb2_40b.txt | 2.1 GB |
| c4_hi.txt | 2.0 GB |
| sangraha_hi.txt | 2.0 GB |
| sangraha_unverified_hi.txt | 1.0 GB |
| fineweb2_hi.txt | 1.0 GB |
| wikipedia_hi.txt | 605 MB |
| baarat_hindi_pretrain.txt | 501 MB |
| hindi_text_corpus.txt | 501 MB |
| simple_stories_hindi.txt | 501 MB |
| mc4_hindi_cleaned.txt | 500 MB |
| iitb_hindi.txt | 298 MB |
| hindi_summarization.txt | 261 MB |
| tinystories_hindi.txt | 188 MB |
| hindi_alpaca_gemma.txt | 100 MB |
| hindi_discourse.txt | 368 KB |
| hindi_instruct.txt | 453 KB |
| hindi_story_news.txt | 507 KB |
| sentiment_hindi.txt | 513 KB |

**Manual sources (≥20% requirement):**

| File | Size | Category |
|------|------|----------|
| manual_hindi_wikidump.txt | 151 MB | Wikipedia |
| manual_hindi_govt2.txt | 83 MB | Government |
| manual_hindi_govt.txt | 81 MB | Government |
| manual_hindi_newspaper.txt | 15 MB | News |
| manual_hindi_extra.txt | 13 MB | Mixed |
| manual_hindi_pib.txt | 11 MB | Press releases |
| manual_hindi_aesthetics.txt | 9.7 MB | Literature |
| manual_hindi_upsc.txt | 4.7 MB | Education |
| manual_hindi_edu.txt | 4.9 MB | Education |
| manual_hindi_bhaskar.txt | 6.0 MB | News |
| manual_hindi_news.txt | 3.4 MB | News |
| manual_hindi_upsc_deep.txt | 3.2 MB | Education |
| manual_hindi_jagran.txt | 3.8 MB | News |
| manual_hindi_literature.txt | 2.0 MB | Literature |
| manual_hindi_livehindustan.txt | 2.3 MB | News |
| manual_hindi_social.txt | 2.1 MB | Social |
| manual_hindi_court.txt | 1.9 MB | Legal |
| manual_hindi_kavitakosh.txt | 1.9 MB | Poetry |
| manual_hindi_poetry.txt | 1.4 MB | Poetry |
| manual_hindi_wikisource.txt | 1.3 MB | Literature |
| manual_hindi_patrika.txt | 598 KB | News |
| hindi_wikipedia.txt | 113 KB | Wikipedia |

### 2.2 Bhojpuri — Raw Sources (Cell 7 output)

**Downloaded data: 11 files, 411,949,150 chars, 348,982 docs**

| File | Characters | Docs |
|------|-----------|------|
| bhojpuri_saillab.txt | 172,950,321 | 181,065 |
| madlad_bho.txt | 51,034,226 | 1 |
| bhojpuri_alpaca_satyamdev.txt | 36,951,997 | 93,707 |
| fineweb2_bho.txt | 36,519,350 | 1 |
| bhojpuri_corpus_satyam.txt | 92,400,212 | 1 |
| wikipedia_bh.txt | 6,233,123 | 45,042 |
| glot500_bih_deva.txt | 4,842,263 | 29,161 |
| kumarmanish_bho.txt | 9,331,524 | 1 |
| bhojpuri_xnli.txt | 779,280 | 1 |
| bhojpuri_translation.txt | 840,405 | 1 |
| bhojpuri_karya.txt | 66,449 | 1 |

**Manual data: 3 files, 5,824,565 chars, 1,976 docs**

| File | Characters | Docs |
|------|-----------|------|
| manual_bhojpuri_extra.txt | 2,979,532 | 1,524 |
| manual_bhojpuri_social.txt | 2,593,559 | 1 |
| manual_bhojpuri.txt | 251,474 | 451 |

**Total Bhojpuri raw: 417,773,715 chars, 350,958 docs**

---

## 3. Preprocessing Pipeline

### 3.1 Pipeline Steps (Cell 10 output)

```
Pipeline steps:
  1. normalize_unicode()      -- NFC normalization + zero-width cleanup
  2. is_devanagari_dominant() -- Script filtering (threshold=0.4)
  3. quality_filter()         -- Min length + repetition + alpha ratio
  4. compute_hash()           -- MD5-based deduplication
  5. Train/Val/Test split     -- 98/1/1 with seed=42
```

### 3.2 Preprocessing Sanity Check (Cell 11 output)

```
Original:   'नमस्ते  दुनिया।'
Normalized: 'नमस्ते  दुनिया।'
NFC form same: True

Hindi text is Devanagari-dominant: True
English text is Devanagari-dominant: False
Mixed text is Devanagari-dominant: False

Short text passes quality filter: False
Repetitive text passes quality filter: False
Good text passes quality filter: False
```

### 3.3 Hindi Preprocessing Results (Cell 12 output)

```
Hindi preprocessing already done — skipping (train.txt exists).
  train.txt : 3.17 GB
  Docs          : 840,359
  Train/Val/Test: 823,553 / 8,403 / 8,403
```

| Metric | Value |
|--------|-------|
| Total documents | 840,359 |
| Total characters | 2,556,234,919 |
| Estimated tokens (corpus_stats) | 730,352,834 |
| — Manual tokens est. | 100,012,707 (13.7%) |
| — Auto tokens est. | 630,340,126 (86.3%) |
| Projected tokens — Metaspace | **~579M** (@ fertility 4.413) |
| Projected tokens — ByteLevel | ~1,582M (@ fertility 1.616) |
| train.txt size | 3.17 GB |
| Train / Val / Test | 823,553 / 8,403 / 8,403 |

### 3.4 Bhojpuri Preprocessing Results (Cell 13 output)

```
Bhojpuri preprocessing already done — skipping (train.txt exists).
  train.txt : 0.76 GB
  Docs          : 517,257
  Train/Val/Test: 506,911 / 5,172 / 5,174
```

| Metric | Value |
|--------|-------|
| Total raw docs | 799,428 |
| Skipped (too short) | 83,125 |
| Skipped (wrong script) | 137,531 |
| Skipped (top-word freq) | 34 |
| Deduplicated | 61,481 |
| Unique docs kept | 517,257 |
| Total characters | 330,652,646 |
| Estimated tokens (@ 3.5 c/t) | 94,472,185 |
| Projected tokens — Metaspace | **~86M** (@ fertility 3.826) |
| Projected tokens — ByteLevel | ~202M (@ fertility 1.734) |
| train.txt size | 0.76 GB |
| Train / Val / Test | 506,911 / 5,172 / 5,174 |

---

## 4. Tokenizer Training

### 4.1 Algorithm

BPE (Byte-Pair Encoding) trained from scratch using the HuggingFace `tokenizers` Rust backend. Two modes trained for comparison:

| Mode | Pre-tokenizer | Unit | Decoder |
|------|--------------|------|---------|
| **ByteLevel** | UTF-8 bytes (256-byte alphabet) | byte | ByteLevelDecoder |
| **Metaspace** | Unicode characters, `▁` space marker | char | MetaspaceDecoder |

### 4.2 Configuration

| Parameter | Hindi | Bhojpuri |
|-----------|-------|----------|
| Vocab size | 32,000 | 16,000 |
| Min pair frequency | 2 | 2 |
| Special tokens | `[PAD]` `[UNK]` `[BOS]` `[EOS]` | `[PAD]` `[UNK]` `[BOS]` `[EOS]` |
| Training data | `hindi/data/processed/train.txt` | `bhojpuri/data/processed/train.txt` |
| Output dirs | `hindi/tokenizer/bytelevel/` `hindi/tokenizer/metaspace/` | `bhojpuri/tokenizer/bytelevel/` `bhojpuri/tokenizer/metaspace/` |

### 4.3 Training Output

Each language is trained twice — once per mode — and saved into separate subdirectories:

```
hindi/tokenizer/
  bytelevel/
    tokenizer_hindi.json
    tokenizer_stats_hindi.json
  metaspace/
    tokenizer_hindi.json
    tokenizer_stats_hindi.json

bhojpuri/tokenizer/
  bytelevel/
    tokenizer_bhojpuri.json
    tokenizer_stats_bhojpuri.json
  metaspace/
    tokenizer_bhojpuri.json
    tokenizer_stats_bhojpuri.json
```

**Cell 17 output (Hindi — both modes already trained):**
```
Hindi tokenizers already exist — skipping training.
  bytelevel : hindi/tokenizer/bytelevel/tokenizer_hindi.json
  metaspace : hindi/tokenizer/metaspace/tokenizer_hindi.json
  Loaded metaspace tokenizer — vocab: 32,000
```

**Cell 18 output (Bhojpuri — both modes already trained):**
```
Bhojpuri tokenizers already exist — skipping training.
  bytelevel : bhojpuri/tokenizer/bytelevel/tokenizer_bhojpuri.json
  metaspace : bhojpuri/tokenizer/metaspace/tokenizer_bhojpuri.json
  Loaded metaspace tokenizer — vocab: 16,000
```

---

## 5. Tokenizer Evaluation

### 5.1 Hindi Metaspace Stats (Cell 20 output)

```
TOKENIZER STATS — HINDI [metaspace]:
  Backend:             HuggingFace tokenizers (Rust)
  Mode:                metaspace
  Vocab size:          32,000
  Avg chars/token:     4.413
  Unknown token rate:  0.0000%
  Total test tokens:   101,238
  Top 5 tokens:        ['▁के', '▁की', '▁में', '▁को', '▁और']

Tokenization examples:
  Text:   एक आयताकार आकार की नोटबुक और एक वर्गाकार आकार की नोटबुक का क्षेत्रफल...
  Tokens (39): ['▁एक', '▁आयताकार', '▁आकार', '▁की', '▁नोटबुक', '▁और', '▁एक', ...]
```

### 5.2 Bhojpuri Metaspace Stats (Cell 21 output)

```
TOKENIZER STATS — BHOJPURI [metaspace]:
  Backend:             HuggingFace tokenizers (Rust)
  Mode:                metaspace
  Vocab size:          16,000
  Avg chars/token:     3.826
  Unknown token rate:  0.0000%
  Total test tokens:   139,196
  Top 5 tokens:        ['▁के', '▁', '▁में', '▁आ', '▁से']

Tokenization examples:
  Text:   कपूरथला के कुल शहरी जनसंख्या 98,9,916 बा।
  Tokens (35): ['▁कपूर', 'थ', '▁', 'ूर', 'थ', 'ला', '▁के', '▁कुल', ...]
```

### 5.3 Tokenizer Statistics Comparison Table (Cell 24 output)

```
Metric                              Hindi                Bhojpuri
---------------------------------------------------------------------------
Vocabulary Size                     32,000               16,000
Avg Chars/Token (Fertility)         4.413                3.826
Unknown Token Rate                  0.0000%              0.0000%
Total Test Tokens                   101,238              139,196
Total Test Characters               435,188              527,729
```

---

## 6. Tokenization Examples (Cell 23 output)

### Hindi (Metaspace)

| # | Input | Tokens | Chars/Token |
|---|-------|--------|-------------|
| 1 | भारत एक लोकतांत्रिक गणराज्य है। | `▁भारत` `▁एक` `▁लोकतांत्रिक` `▁गणराज्य` `▁है।` (5) | 6.20 |
| 2 | हिंदी भारत की राजभाषा है और देश में सबसे अधिक बोली जाती है। | 13 tokens | 4.54 |
| 3 | आज मौसम बहुत अच्छा है और आसमान साफ है। | 9 tokens | 4.22 |
| 4 | विज्ञान और प्रौद्योगिकी ने मानव जीवन को बदल दिया है। | 10 tokens | 5.20 |
| 5 | शिक्षा सबसे शक्तिशाली हथियार है जिसे आप दुनिया बदलने के लिए उपयोग कर सकते हैं। | 15 tokens | 5.20 |

### Bhojpuri (Metaspace)

| # | Input | Tokens | Chars/Token |
|---|-------|--------|-------------|
| 1 | भोजपुरी एगो भाषा ह जे भारत में बोलल जाला। | `▁भोजपुरी` `▁एगो` `▁भाषा` `▁ह` `▁जे` `▁भारत` `▁में` `▁बोलल` `▁जाला।` (9) | 4.56 |
| 2 | हमनी के गाँव में बड़ा मजा आवेला। | 7 tokens | 4.57 |
| 3 | आज बहुत गरमी बा, पानी पियो। | 8 tokens | 3.38 |
| 4 | ई कहानी बहुत पुरान बा, दादा सुनवले रहन। | 9 tokens | 4.33 |
| 5 | भोजपुरी लोकगीत में जीवन के हर रंग देखाई देला। | 9 tokens | 5.00 |

---

## 7. Tokenizer Quality Metrics — All 4 Variants (Cell 28 output)

### 7.1 Summary Table

| Metric | Hindi ByteLevel | Hindi Metaspace | Bhojpuri ByteLevel | Bhojpuri Metaspace |
|--------|:--------------:|:---------------:|:------------------:|:-----------------:|
| Vocab size | 32,000 | 32,000 | 16,000 | 16,000 |
| **Fertility (chars/token)** | **1.616** | **4.398** | **1.734** | **3.804** |
| Avg decoded token len | 1.62 c | 3.47 c | 1.73 c | 3.05 c |
| Vocab utilization | 2,545 / 32K (8.0%) | 7,159 / 32K (22.4%) | 8,691 / 16K (54.3%) | 12,664 / 16K (79.2%) |
| Entropy ratio | 0.600 | 0.754 | 0.562 | 0.808 |
| Unknown token rate | 0.000% | 0.000% | 0.000% | 0.000% |
| **Recommended** | | **✓** | | **✓** |

### 7.2 Vocabulary Utilization — Explanation

**Vocab utilization** = fraction of trained vocabulary tokens that appear at least once in the evaluation data:

```
utilization = unique tokens seen in eval data / total vocab size
```

**Example (Hindi Metaspace):**
```
32,000 vocab slots trained
7,159 unique tokens appear in eval set
→ 22.4% utilization (24,841 slots never appear in eval)
```

**Why it differs between BPE modes:**

| Mode | Utilization | Reason |
|------|:-----------:|--------|
| Hindi ByteLevel | 8.0% | Operates on raw UTF-8 bytes; Devanagari chars = 3 bytes each, so merges are byte-level and most word-level tokens never appear in the small eval set |
| Hindi Metaspace | 22.4% | Works at Unicode character level with `▁` word-boundary prefix; tokens are linguistically meaningful but 32K is oversized for eval diversity |
| Bhojpuri ByteLevel | 54.3% | Smaller 16K vocab, same byte-level approach but fewer slots to fill |
| Bhojpuri Metaspace | 79.2% | Best utilization — 16K vocab well-matched to Bhojpuri's lexical diversity |

**What Metaspace (`▁`) does:** adds a special prefix `▁` (U+2581) to the start of each word so word boundaries are preserved after tokenization:
```
"भोजपुरी भाषा" → ["▁भोजपुरी", "▁भाषा"]
```
This means `भाषा` (mid-sentence) and `▁भाषा` (word-start) are different vocab entries, which lowers utilization slightly but enables lossless reconstruction of original spacing.

**Why Hindi utilization (22.4%) is lower than Bhojpuri (79.2%):**
- Hindi vocab is 32K vs Bhojpuri 16K — twice as many slots to fill
- The eval set is the same size for both, so Hindi has fewer tokens per slot
- A 16K–24K vocab would raise Hindi utilization to ~35–50%, which is healthier

**Impact on model training:** Low utilization means many embedding rows in the model's token embedding table receive little to no gradient updates during training, wasting parameters. This is acceptable for Hindi (high-resource, common tokens dominate), but confirms 32K may be slightly oversized for the eval set size used here.

### 7.3 Hindi Metaspace — Full Report

```
============================================================
  HINDI [metaspace] — Quality  (n=2,000 docs)
============================================================
  Fertility (chars/token)  : 4.398
  Avg decoded token length : 3.47 chars
  Vocab utilization        : 7,159 / 32,000  (22.4%)
  Entropy ratio            : 0.754  (9.65/12.81 bits)

  Token length distribution:
     1c :   5.8%  ██
     2c :  31.1%  ███████████████
     3c :  21.7%  ██████████
     4c :  17.8%  ████████
     5c :  10.4%  █████
     6c :   6.4%  ███
     7c :   3.8%  █
     8c :   1.8%
     9c :   0.7%
    10c :   0.2%

  Top 10 tokens:
    'के'     7,280      'की'    6,692
    'में'    4,568      'को'    3,314
    'का'     3,243      'है।'   3,104
    'और'     2,887      'से'    2,718
    'कुल'    2,242      'एक'    2,144
```

### 7.4 Hindi ByteLevel — Full Report

```
============================================================
  HINDI [bytelevel] — Quality  (n=2,000 docs)
============================================================
  Fertility (chars/token)  : 1.616
  Avg decoded token length : 1.62 chars
  Vocab utilization        : 2,545 / 32,000  (8.0%)
  Entropy ratio            : 0.600  (6.79/11.31 bits)

  Token length distribution:
     1c :  54.8%  ███████████████████████████
     2c :  32.6%  ████████████████
     3c :   9.1%  ████
     4c :   3.2%  █

  Top 10 tokens (byte sequences, not readable):
    'ा'  41,069    'े'  31,674    ' क' 31,044
    '्'  27,344    'ि'  27,196    'ी'  21,247
    ' ह' 14,300    'ो'  11,764    'र'  10,288
    'त'   9,569
```

### 7.5 Bhojpuri Metaspace — Full Report

```
============================================================
  BHOJPURI [metaspace] — Quality  (n=2,000 docs)
============================================================
  Fertility (chars/token)  : 3.804
  Avg decoded token length : 3.05 chars
  Vocab utilization        : 12,664 / 16,000  (79.2%)
  Entropy ratio            : 0.808  (11.01/13.63 bits)

  Token length distribution:
     1c :  14.4%  ███████
     2c :  28.6%  ██████████████
     3c :  20.0%  ██████████
     4c :  13.7%  ██████
     5c :   8.6%  ████
     6c :   4.3%  ██
     7c :   2.2%  █

  Top 10 tokens:
    'के'  15,969    ''    12,899    'में'  5,156
    'आ'    3,674    'से'   3,500    ','    2,095
    'कि'   1,642    'पर'   1,449    'का'   1,179
    '.'    1,164
```

### 7.6 Bhojpuri ByteLevel — Full Report

```
============================================================
  BHOJPURI [bytelevel] — Quality  (n=2,000 docs)
============================================================
  Fertility (chars/token)  : 1.734
  Avg decoded token length : 1.73 chars
  Vocab utilization        : 8,691 / 16,000  (54.3%)
  Entropy ratio            : 0.562  (7.35/13.09 bits)

  Token length distribution:
     1c :  56.8%  ████████████████████████████
     2c :  28.5%  ██████████████
     3c :   8.1%  ████
     4c :   4.0%  ██

  Top 10 tokens (byte sequences):
    'ा'  59,403    'े'  42,776    'ि'  25,548
    '्'  25,061    ' क' 24,428    'ी'  16,889
    'र'  16,494    'ो'  13,738    'ल'  10,965
    ' स' 10,604
```

---

## 8. Interactive Encode/Decode Test (Cell 30 output)

```
==============================================================
  HINDI  [metaspace]  vocab=32,000
==============================================================
  Input   : नमस्ते, मेरा नाम राहुल है।
  Tokens  : ['▁नमस्ते', ',', '▁मेरा', '▁नाम', '▁राहुल', '▁है।']
  IDs     : [20144, 11, 1746, 591, 1925, 192]
  Decoded : नमस्ते, मेरा नाम राहुल है।
  #tokens : 6

  Input   : भारत एक विविधताओं से भरा देश है।
  Tokens  : ['▁भारत', '▁एक', '▁विविध', 'ताओं', '▁से', '▁भरा', '▁देश', '▁है।']
  IDs     : [520, 209, 6168, 879, 168, 3681, 535, 192]
  Decoded : भारत एक विविधताओं से भरा देश है।
  #tokens : 8

  Input   : सरकार ने नई नीति की घोषणा की।
  Tokens  : ['▁सरकार', '▁ने', '▁नई', '▁नीति', '▁की', '▁घोषणा', '▁की।']
  IDs     : [515, 199, 958, 2914, 160, 2201, 1704]
  Decoded : सरकार ने नई नीति की घोषणा की।
  #tokens : 7
```

Round-trip decode is exact — no information loss.

---

## 9. Phase 1 Complete Summary (Cell 26 output)

### 9.1 Language & Data Overview

| Attribute | Hindi (Model H) | Bhojpuri (Model L) |
|-----------|----------------|--------------------|
| ISO Code | hin | bho |
| Script | Devanagari | Devanagari |
| Resource Level | Higher | Lower |
| Target Vocab Size | 32,000 | 16,000 |

### 9.2 Preprocessed Corpus Statistics

| Metric | Hindi | Bhojpuri |
|--------|-------|----------|
| Clean documents | 840,359 | 517,257 |
| Total characters | 2,556,234,919 | 330,652,646 |
| train.txt size | 3.17 GB | 0.76 GB |
| Train / Val / Test | 823,553 / 8,403 / 8,403 | 506,911 / 5,172 / 5,174 |
| **Tokens — Metaspace** | **~579M** | **~86M** |
| Tokens — ByteLevel | ~1,582M | ~202M |
| Manual chars | 350,044,477 (13.7%) | 5,824,565 (1.8%) |
| Manual tokens est. | ~100M | ~1.7M |

### 9.3 Tokenizer Summary (Metaspace — recommended)

| Metric | Hindi | Bhojpuri |
|--------|-------|----------|
| Algorithm | BPE (Metaspace) | BPE (Metaspace) |
| Vocabulary size | 32,000 | 16,000 |
| Fertility (chars/token) | 4.413 | 3.826 |
| Vocab utilization | 22.4% | 79.2% |
| Unknown token rate | 0.000% | 0.000% |
| Special tokens | `[PAD]` `[UNK]` `[BOS]` `[EOS]` | `[PAD]` `[UNK]` `[BOS]` `[EOS]` |

---

## 10. Key Observations

1. **Metaspace is the right choice for Devanagari** — fertility 4.4 vs 1.6 for ByteLevel. ByteLevel wastes 2 merge operations per character (1 Devanagari char = 3 UTF-8 bytes), consuming merge budget on byte reconstruction instead of linguistic subwords.

2. **Metaspace top tokens are linguistically correct** — `के`, `की`, `में`, `को`, `और` are exactly the highest-frequency Hindi postpositions. The tokenizer has learned grammar-aligned subwords.

3. **Zero unknown tokens on held-out test data** — both tokenizers achieve 0.000% UNK rate, confirming full vocabulary coverage.

4. **Bhojpuri vocabulary utilization is much higher** (79.2% vs 22.4% for Hindi Metaspace) — smaller vocab (16K) relative to similar token diversity means more of the vocabulary is actually used, resulting in a more efficient tokenizer for low-resource data.

5. **Entropy ratio confirms Metaspace quality** — Hindi Metaspace 0.754 vs ByteLevel 0.600; Bhojpuri Metaspace 0.808 vs ByteLevel 0.562. Higher entropy ratio = more uniform token usage = better vocabulary utilization.

6. **Hindi has 7.7× more data than Bhojpuri** — 2.56B chars vs 330M chars, consistent with the higher/lower resource distinction.

---

## 11. Artifacts

| Artifact | Path | Size / Notes |
|----------|------|-------------|
| Hindi preprocessed train | `hindi/data/processed/train.txt` | 3.17 GB |
| Hindi preprocessed val | `hindi/data/processed/val.txt` | — |
| Hindi preprocessed test | `hindi/data/processed/test.txt` | — |
| Hindi corpus stats | `hindi/data/processed/corpus_stats.json` | 840,359 docs |
| Hindi tokenizer (Metaspace) | `hindi/tokenizer/metaspace/tokenizer_hindi.json` | **Recommended** |
| Hindi tokenizer (ByteLevel) | `hindi/tokenizer/bytelevel/tokenizer_hindi.json` | Baseline |
| Hindi tok stats (Metaspace) | `hindi/tokenizer/metaspace/tokenizer_stats_hindi.json` | fertility=4.413 |
| Hindi tok stats (ByteLevel) | `hindi/tokenizer/bytelevel/tokenizer_stats_hindi.json` | fertility=1.616 |
| Bhojpuri preprocessed train | `bhojpuri/data/processed/train.txt` | 0.76 GB |
| Bhojpuri corpus stats | `bhojpuri/data/processed/corpus_stats.json` | 517,257 docs |
| Bhojpuri tokenizer (Metaspace) | `bhojpuri/tokenizer/metaspace/tokenizer_bhojpuri.json` | **Recommended** |
| Bhojpuri tokenizer (ByteLevel) | `bhojpuri/tokenizer/bytelevel/tokenizer_bhojpuri.json` | Baseline |
| Bhojpuri tok stats (Metaspace) | `bhojpuri/tokenizer/metaspace/tokenizer_stats_bhojpuri.json` | fertility=3.826 |
| Bhojpuri tok stats (ByteLevel) | `bhojpuri/tokenizer/bytelevel/tokenizer_stats_bhojpuri.json` | fertility=1.734 |
| Preprocessing QA log | `report/QA.md` | Detailed per-file breakdown |
| Token frequency plot | `report/token_frequency_distribution.png` | Top-50 tokens |
| Corpus size plot | `report/corpus_size_comparison.png` | Downloaded vs manual |
| Tokenizer quality plot | `report/tokenizer_quality_comparison.png` | Fertility comparison |
| Main notebook | `phase1_pipeline.ipynb` | 30 cells |
