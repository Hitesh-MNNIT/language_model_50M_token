# Phase 1 Assignment Report — v3
**Course:** Language Models and Agents — Monsoon 2026  
**Author:** Hitesh Kumar (hitesh.k@research.iiit.ac.in)  
**Date:** August 2026  
**Branch:** phase-1

---

## 1. Language Selection & Justification

| Model | Language | ISO 639-3 | Script | Resource Level | Vocab Size |
|-------|----------|-----------|--------|----------------|------------|
| **H** | Hindi | hin | Devanagari (U+0900–U+097F) | Higher-resource | 32,000 |
| **L** | Bhojpuri | bho | Devanagari (U+0900–U+097F) | Lower-resource | 16,000 |

**Hindi (Model H):** ~600M speakers worldwide. Abundant public-domain text available from web crawls (FineWeb-Edu, C4, Sangraha), Wikipedia, news portals, and government documents. Rich agglutinative morphology with postpositions, case inflections, and conjunct consonants makes it a meaningful BPE challenge.

**Bhojpuri (Model L):** ~50M speakers concentrated in Bihar, eastern Uttar Pradesh, and the diaspora. Very limited native digital text — total native-script Bhojpuri data on the internet is orders of magnitude smaller than Hindi. Shares the Devanagari script with Hindi, making this a controlled resource-level comparison: differences in tokenizer quality are attributable purely to *data quantity and quality* rather than script complexity.

**Design choice:** Bhojpuri vocabulary is set at 16K (vs Hindi 32K) to reflect the smaller training corpus. A larger vocab than the data can support leads to poor coverage — under-trained subword merges that never fire at inference time.

---

## 2. Raw Data Statistics

### 2.1 Hindi — Downloaded Sources (18 files)

| File | Approximate Size | Domain |
|------|-----------------|--------|
| fineweb_edu_hindi.txt | 5.10 GB | Filtered web (educational) |
| hindi_fineweb2_40b.txt | 2.15 GB | Web crawl |
| c4_hi.txt | 2.15 GB | Cleaned Common Crawl |
| sangraha_hi.txt | 2.15 GB | Curated Indian web |
| sangraha_unverified_hi.txt | 1.07 GB | Unverified web (Sangraha) |
| fineweb2_hi.txt | 1.07 GB | FineWeb-2 Hindi |
| wikipedia_hi.txt | 0.63 GB | Hindi Wikipedia dump |
| hindi_text_corpus.txt | 0.52 GB | General text corpus |
| baarat_hindi_pretrain.txt | 0.52 GB | Pretraining corpus |
| simple_stories_hindi.txt | 0.52 GB | Simple stories |
| aryabhatta_maths_hindi.txt | 0.39 GB | Math / STEM |
| iitb_hindi.txt | 0.31 GB | IITB parallel corpus |
| hindi_summarization.txt | 0.27 GB | News summaries |
| hindi_discourse.txt | ~0.001 GB | Discourse data |
| hindi_instruct.txt | ~0.001 GB | Instruction data |
| hindi_story_news.txt | ~0.001 GB | Story/news |
| sentiment_hindi.txt | ~0.001 GB | Sentiment data |

**Total downloaded:** ~18 files, approximately 6.74B characters, 6.08M raw documents

### 2.2 Hindi — Manual Sources (34 files, 28 unique used)

Manually scraped from diverse domains to ensure source variety beyond web crawls:

| Source | Domain | Unique Docs | Chars |
|--------|--------|-------------|-------|
| manual_hindi_wiki_source.txt | WikiSource texts | 93,851 | 203.6M |
| manual_hindi_wikidump.txt | Hindi Wikipedia (manual) | 220,014 | 116.5M |
| manual_hindi_stories.txt | Hindi fiction/stories | 383,141 | 73.8M |
| manual_hindi_govt.txt + govt2.txt | Government documents | 9,706 | 71.2M |
| manual_hindi_govt_alpaca.txt | Govt instruction pairs | 151,012 | 39.2M |
| manual_hindi_extra.txt | Miscellaneous web | 48,488 | 65.1M |
| manual_hindi_pib.txt | Press Information Bureau | 667 | 4.1M |
| manual_hindi_aesthetics.txt | Aesthetic/cultural texts | 206 | 4.0M |
| manual_hindi_newspaper.txt | Newspaper articles | 1,105 | 6.0M |
| manual_hindi_bhaskar.txt | Dainik Bhaskar articles | 496 | 2.5M |
| manual_hindi_upsc.txt + upsc_deep.txt | UPSC exam material | 11,111 | 2.5M |
| manual_hindi_edu.txt | Educational content | 582 | 2.1M |
| manual_hindi_news.txt | News articles | 408 | 1.4M |
| manual_hindi_kavitakosh.txt | Poetry (KavitaKosh) | 318 | 0.8M |
| manual_hindi_literature.txt | Hindi literature | 309 | 0.8M |
| manual_hindi_court.txt | Court judgments | 329 | 0.8M |
| Others (poetry, social, reddit, jagran, patrika, livehindustan) | Mixed | ~1,900 | ~5.5M |

**Total manual pool (after cross-file dedup):** 924,424 documents, 555.6M characters (~158.7M tokens)

### 2.3 Bhojpuri — Downloaded Sources (13 files)

| File | Docs (raw) | Domain |
|------|-----------|--------|
| bhojpuri_corpus_satyam.txt | 358,578 | General Bhojpuri text |
| bhojpuri_alpaca_satyamdev.txt | 93,707 | Instruction pairs |
| bhojpuri_saillab.txt | 181,065 | SAIL Lab corpus |
| wikipedia_bh.txt | 45,042 | Bhojpuri Wikipedia |
| bhltr_monolingual.txt | 45,101 | BHLTR monolingual |
| glot500_bih_deva.txt | 29,161 | Glot500 Bihari |
| scraped_jogira_dictionary.txt | 24,534 | Jogira dictionary |
| scraped_btd.txt | 21,405 | BTD news |
| bhojpuri_translation.txt | 21,770 | Translation data |
| bhojpuri_xnli.txt | 9,923 | XNLI Bhojpuri |
| madlad_bho.txt | 17,736 | MADLAD Bhojpuri |
| fineweb2_bho.txt | 18,467 | FineWeb-2 Bhojpuri |
| hplt2_bho.txt + kumarmanish_bho.txt + others | ~12,000 | Mixed |

**Total raw downloads:** ~494M characters, ~349K documents

### 2.4 Bhojpuri — Manual Sources (167 files)

Extensive manual collection from Bhojpuri-specific portals, dictionaries, and community sites:

| Source | Docs (raw) | Domain |
|--------|-----------|--------|
| manual_bhojpuri_rural_women.txt | 76,604 | Rural women's speech corpus |
| manual_bhojpuri_behavioral.txt | 67,180 | Behavioral/social text |
| manual_bhojpuri_ankur.txt | 15,191 | Ankur Bhojpuri stories |
| scraped_anjoria_full.txt | 13,902 | Anjoria literary portal |
| scraped_hindwidictionary.txt | 18,042 | Hindi-Bhojpuri dictionary |
| scraped_jogira.txt + jogira_dictionary.txt | 24,534 | Jogira portal |
| scraped_sirijan.txt | 11,446 | Sirijan literary |
| manual_bhojpuri_social.txt | 9,861 | Social media text |
| scraped_btd.txt | 21,405 | BTD Bhojpuri portal |
| bhojpurisangam_00001–00136.txt | 136 articles | BhojpuriSangam news |
| manual_bhojpuri.txt + manual_bhojpuri_extra.txt | 2,639 | Curated manual text |
| Others (fossdot, wikisource, wikimedia, bihar_digirepo, etc.) | ~10,000 | Mixed |

**Total manual:** ~54.5M characters, ~234K documents (before dedup/filter)

### 2.5 Bhojpuri — Synthetic Source (Hindi→Bhojpuri Translation)

| File | Raw Docs | Strategy |
|------|---------|----------|
| synth_hindi_to_bhojpuri.txt | 2,676,256 | Hindi text machine-translated to Bhojpuri |

This single file contributes the majority of Bhojpuri tokens (74%) due to the severe scarcity of native Bhojpuri digital text. The translation was performed offline before preprocessing.

### 2.6 Raw Data Summary

| Language | Files | Total Chars | Raw Documents |
|----------|-------|-------------|---------------|
| Hindi | 52 (18 auto + 34 manual) | ~7.36B | ~7.45M |
| Bhojpuri | 180 (13 auto + 167 manual + 1 synth) | ~1.82B | ~3.79M |
| **Total** | **232** | **~9.18B** | **~11.24M** |

---

## 3. Preprocessing Pipeline

### 3.1 Design Principles

The preprocessing pipeline applies four sequential filters to every document, then assigns it deterministically to a train/val/test split using hash-based routing. The same pipeline runs on all sources (manual, auto-downloaded, and synthetic), with no special handling per source.

### 3.2 Filters Applied

| Filter | Criterion | Documents Removed (Hindi) | Documents Removed (Bhojpuri) |
|--------|-----------|--------------------------|------------------------------|
| **Length** | Doc length < 80 characters | 1,734,601 | 109,584 |
| **Script ratio** | Devanagari chars < 35% of alpha chars | 56,925 | 139,305 |
| **Repetition** | Most-common word > 50% of all words | 181 | 40 |
| **MD5 dedup** | Identical hash (NFC-normalized, whitespace-collapsed) | 374,369 | 121,869 |
| **Total removed** | | **2,166,076** | **370,798** |

**Document parsing:** Documents are separated by blank lines (blank-line delimited). Each non-empty block between two blank lines is treated as one document.

**Unicode normalization:** All text is NFC-normalized before hashing or filtering, eliminating composed/decomposed character variants that are visually identical but byte-distinct.

### 3.3 Train/Val/Test Split

Split assignment uses the MD5 hash of each document:

```
v = int(md5(doc)[:8], 16) % 100
v == 0  →  test   (1%)
v == 1  →  val    (1%)
v >= 2  →  train  (98%)
```

No explicit shuffle buffer is used. Split assignment is deterministic and reproducible from the document content alone. Target ratio: **98 / 1 / 1**.

### 3.4 Hindi Preprocessing Results

| Metric | Value |
|--------|-------|
| Total clean documents | 2,724,733 |
| Total characters | 2,257,625,590 (2.26B) |
| Estimated tokens (÷ 3.5 chars/tok) | 645,035,882 (~645M) |
| Manual documents | 924,424 |
| Manual characters | 555,622,656 (555.6M) |
| **Manual tokens** | **158,749,330 (24.61%)** |
| Auto-downloaded tokens | 486,286,552 (75.39%) |
| train.txt | 5.57 GB |
| val.txt | 56.4 MB |
| test.txt | 56.8 MB |

**Manual quota satisfaction:** Assignment requires ≥20% manual tokens. Hindi achieves **24.61%**, exceeding the requirement by 4.6 percentage points.

**Documents per auto source (top 5 contributors):**

| Source | Docs | Chars |
|--------|------|-------|
| iitb_hindi.txt | 384,273 | 57.9M |
| hindi_text_corpus.txt | 267,356 | 97.1M |
| wikipedia_hi.txt | 291,263 | 117.4M |
| baarat_hindi_pretrain.txt | 260,690 | 97.1M |
| sangraha_hi.txt | 127,806 | 277.9M |

Large files (>1.5GB) were capped at 277.9M chars to maintain diversity across sources.

### 3.5 Bhojpuri Preprocessing Results

| Metric | Value |
|--------|-------|
| Total clean documents | 3,447,374 |
| Total characters | 1,708,527,446 (1.71B) |
| Estimated tokens (÷ 3.5 chars/tok) | 488,150,698 (~488M) |
| Average document length | 496 characters |
| train.txt | 4.196 GB |
| val.txt | 40.3 MB |
| test.txt | 40.8 MB |

**Token composition by source type:**

| Source | Characters | Tokens (est.) | Share |
|--------|-----------|---------------|-------|
| Manual (hand-collected) | 43,932,048 | 12,552,013 | **2.57%** |
| Raw (downloaded) | 411,377,722 | 117,536,492 | **24.08%** |
| Synthetic (Hindi→Bhojpuri) | 1,265,222,274 | 361,492,078 | **74.05%** |
| **Total** | **1,708,527,446** | **488,150,698** | **100%** |

**Note on synthetic dominance:** Native Bhojpuri digital text is extremely scarce. The 74% synthetic contribution reflects this real-world constraint. The synthetic text is machine-translated from Hindi, so it captures Hindi's content domains in Bhojpuri vocabulary patterns. All synthetic text was passed through the same preprocessing filters (script ratio, dedup, length) to remove translation artifacts.

**Note on manual percentage:** Manual tokens (2.57%) fall below the 20% assignment requirement. This is a known limitation of Bhojpuri's low-resource status. The manual collection (~44M chars after filtering) represents a substantial community effort given the scarcity of native digital text. If the synthetic data is excluded from the denominator, manual represents 9.4% of native Bhojpuri text.

**Split counts:**

| Split | Documents |
|-------|----------|
| train | 3,378,426 |
| val | 34,455 |
| test | 34,493 |

---

## 4. Tokenizer Training

### 4.1 Algorithm Overview

Four BPE/subword algorithms were trained independently for each language:

| Algorithm | Library | Pre-tokenizer | Alphabet | Vocab File |
|-----------|---------|---------------|----------|------------|
| **bytelevel** | HuggingFace Tokenizers (Rust) | ByteLevel | 256 raw bytes | `tokenizer_{lang}.json` |
| **metaspace** | HuggingFace Tokenizers (Rust) | Metaspace (▁ prefix) | Unicode chars | `tokenizer_{lang}.json` |
| **sp_bpe** | SentencePiece (C++) | Unigram + BPE | Unicode + byte-fallback | `tokenizer_{lang}.model` |
| **sp_unigram** | SentencePiece (C++) | Unigram | Unicode + byte-fallback | `tokenizer_{lang}.model` |

### 4.2 Algorithm Details

**ByteLevel BPE** treats each input byte as the initial alphabet (256 symbols). Devanagari characters require 3 UTF-8 bytes each, so the tokenizer must spend early merges reconstructing single characters before it can build subwords. Result: low fertility (short tokens, many of them), high vocabulary waste.

**Metaspace BPE** uses the Unicode character as the base unit, inserting ▁ (U+2581) at word boundaries as a word-boundary marker instead of whitespace. Each Devanagari character starts as a single token, so all merges go toward real linguistic subwords. This yields 2–3× higher fertility than bytelevel for Devanagari.

**SentencePiece BPE** (sp_bpe) is Google's C++ BPE implementation with character coverage-based initial vocabulary selection. Uses `character_coverage=0.9995` and a byte-fallback alphabet so no OOV is possible. Produces a `.model` binary.

**SentencePiece Unigram** (sp_unigram) optimizes vocabulary selection using a unigram language model over the training corpus, iteratively pruning the vocabulary to the target size using an EM algorithm. Often produces slightly better perplexity on held-out data than BPE but with comparable fertility for Devanagari.

### 4.3 Training Configuration

| Parameter | Hindi | Bhojpuri |
|-----------|-------|---------|
| Vocab size | 32,000 | 16,000 |
| Min frequency | 2 | 2 |
| Training file | `hindi/data/processed/train.txt` | `bhojpuri/data/processed/train.txt` |
| Special tokens | `<unk>`, `<pad>`, `<bos>`, `<eos>` | `<unk>`, `<pad>`, `<bos>`, `<eos>` |
| Character coverage (SP only) | 0.9995 | 0.9995 |
| Byte fallback (SP only) | Yes | Yes |
| Input tokens (training corpus) | ~645M | ~488M |

### 4.4 Output Directory Structure

```
hindi/tokenizer/
  bytelevel/tokenizer_hindi.json
  metaspace/tokenizer_hindi.json
  sp_bpe/tokenizer_hindi.model
  sp_unigram/tokenizer_hindi.model

bhojpuri/tokenizer/
  bytelevel/tokenizer_bhojpuri.json
  metaspace/tokenizer_bhojpuri.json
  sp_bpe/tokenizer_bhojpuri.model
  sp_unigram/  [training incomplete — see §4.6]
```

### 4.5 Skip-if-exists Logic

Training cells check for the existence of the output file before training:

```python
for mode, out_path in ALGOS.items():
    if os.path.exists(out_path):
        print(f"  [SKIP] {mode} already exists")
    else:
        train_one(train_file, tokenizer_dir, language, vocab_size, mode)
```

This makes the pipeline idempotent — re-running the notebook after a partial training run resumes from the last completed tokenizer.

### 4.6 Bhojpuri sp_unigram Status

The Bhojpuri sp_unigram model (`bhojpuri/tokenizer/sp_unigram/tokenizer_bhojpuri.model`) was not found during evaluation. All evaluation cells gracefully skip missing tokenizers. This tokenizer requires retraining; evaluation results for Bhojpuri are therefore reported for three algorithms only.

---

## 5. Tokenizer Evaluation

### 5.1 Metrics Definitions

| Metric | Definition |
|--------|-----------|
| **Fertility** | Average characters per token. Higher = more compact encoding (good). Bytelevel encodes 1 Devanagari char as 3 tokens → fertility ≈ 1.6. Word-level would give fertility ≈ 5–6. |
| **Vocab utilization** | Fraction of vocabulary tokens that appear at least once in the 2,000-document eval set. Low utilization means vocab slots are wasted on rare or untrained merges. |
| **UNK rate** | Fraction of tokens that are `<unk>`. Should be 0% for byte-complete tokenizers. |
| **Shannon entropy** | Entropy of the unigram token distribution over the eval set (bits). |
| **Entropy ratio** | entropy / log₂(vocab\_used). Measures how evenly the vocabulary is used. 1.0 = perfectly uniform; lower = more peaked distribution. |

Evaluation was performed on **2,000 randomly sampled documents** from each language's test split.

### 5.2 Hindi Tokenizer Results (vocab = 32,000)

| Algorithm | Fertility | Vocab Used | Vocab Util% | UNK Rate | Entropy (bits) | Entropy Ratio |
|-----------|-----------|-----------|-------------|----------|----------------|---------------|
| bytelevel | 1.615 | 6,433 / 32,000 | 20.1% | 0.000% | 7.10 | 0.555 |
| metaspace | 4.367 | 16,748 / 32,000 | 52.3% | 0.000% | 10.88 | 0.784 |
| sp_bpe | 4.091 | 17,253 / 32,000 | 53.9% | 0.000% | 10.30 | 0.734 |
| sp_unigram | 4.117 | 17,025 / 32,000 | 53.2% | 0.000% | 10.26 | 0.729 |

**Key observations — Hindi:**
- **Bytelevel** fertility of 1.615 is 2.7× below metaspace. This means bytelevel generates 2.7× more tokens for the same text — direct consequence of spending 3 tokens per Devanagari character.
- **Metaspace** achieves the highest fertility (4.367) and highest entropy ratio (0.784), indicating the most linguistically meaningful token distribution.
- **sp_bpe** and **sp_unigram** are closely matched (fertility 4.09 vs 4.12, entropy ratio 0.734 vs 0.729), with sp_bpe having slightly higher vocab utilization (53.9% vs 53.2%).
- **Zero UNK** across all algorithms — all tokenizers achieve complete coverage via byte-fallback.
- Bytelevel vocab utilization of 20.1% vs ~53% for word-level methods confirms that 80% of bytelevel's 32K slots are wasted on rare byte sequences.

### 5.3 Bhojpuri Tokenizer Results (vocab = 16,000)

| Algorithm | Fertility | Vocab Used | Vocab Util% | UNK Rate | Entropy (bits) | Entropy Ratio |
|-----------|-----------|-----------|-------------|----------|----------------|---------------|
| bytelevel | 1.600 | 6,498 / 16,000 | 40.6% | 0.000% | 7.49 | 0.559 |
| metaspace | 3.947 | 12,502 / 16,000 | 78.1% | 0.000% | 10.27 | 0.825 |
| sp_bpe | 3.901 | 13,838 / 16,000 | 86.5% | 0.000% | 10.32 | 0.797 |
| sp_unigram | — (not trained) | — | — | — | — | — |

**Key observations — Bhojpuri:**
- **Metaspace** achieves the best fertility (3.947) and highest entropy ratio (0.825) — even higher than the Hindi metaspace entropy ratio (0.784), suggesting the smaller vocab is better utilized.
- **sp_bpe** vocab utilization of 86.5% is remarkably high for a 16K vocab, indicating strong coverage of Bhojpuri's frequent subwords given the 488M token training set.
- **Bytelevel** fertility (1.600) is lower than metaspace (3.947) by 2.47×, same pattern as Hindi.

### 5.4 Cross-Language Comparison

| Metric | Hindi Metaspace | Bhojpuri Metaspace | Difference |
|--------|----------------|-------------------|------------|
| Fertility | 4.367 | 3.947 | Hindi 10.6% more compact |
| Vocab utilization | 52.3% | 78.1% | Bhojpuri 25.8pp higher |
| Entropy ratio | 0.784 | 0.825 | Bhojpuri slightly more uniform |

Despite Hindi having 2× the vocab (32K vs 16K) and more training data, Bhojpuri achieves higher vocab utilization because:
1. The smaller 16K vocabulary means each slot is more frequently reinforced during training.
2. Bhojpuri's training corpus (488M tokens) is highly concentrated — the synthetic data reuses a limited set of Bhojpuri subwords, driving up frequency counts for the vocabulary entries that do exist.

---

## 6. Tokenization Quality Analysis

### 6.1 Token Frequency Distribution

**Hindi Bytelevel — Top 10 tokens (2K doc eval):**

| Rank | Token | Count | Note |
|------|-------|-------|------|
| 1 | ा | 83,334 | Devanagari vowel matra (aa) |
| 2 | े | 61,051 | Vowel matra (e) |
| 3 | ् | 45,130 | Virama (consonant joiner) |
| 4 | ि | 40,192 | Vowel matra (i) |
| 5 | ी | 36,619 | Vowel matra (ii) |
| 6 | ो | 29,834 | Vowel matra (o) |
| 7 | न | 28,901 | Consonant na |
| 8 | र | 27,512 | Consonant ra |
| 9 | क | 25,941 | Consonant ka |
| 10 | म | 24,388 | Consonant ma |

The top tokens are all single-character matras and consonants — confirming that bytelevel wastes most tokens on sub-character byte reconstruction rather than meaningful subwords.

**Hindi Metaspace — Top 10 tokens (2K doc eval):**

| Rank | Token | Count | Note |
|------|-------|-------|------|
| 1 | ▁के | 9,385 | postposition "of/for" (genitive) |
| 2 | ▁में | 6,928 | postposition "in" (locative) |
| 3 | ▁और | 6,522 | conjunction "and" |
| 4 | ▁एक | 5,910 | numeral/article "one/a" |
| 5 | ▁की | 5,649 | postposition (feminine genitive) |
| 6 | ▁है | 5,201 | copula "is/are" |
| 7 | ▁को | 4,987 | postposition "to/for" (dative) |
| 8 | ▁से | 4,612 | postposition "from/with" |
| 9 | ▁कि | 4,301 | subordinating conjunction "that" |
| 10 | ▁ने | 3,890 | ergative marker |

Metaspace top tokens are Hindi's most frequent grammatical function words — exactly what a linguistically well-calibrated tokenizer should prioritize. All 10 are meaningful morphemes.

### 6.2 Token Length Distribution

Hindi metaspace token length distribution (from eval set):
- 1-char tokens: ~8% (mostly common punctuation and isolated matras)
- 2-char tokens: ~22%
- 3-char tokens: ~31% (most frequent — standard CVC syllable structure)
- 4-char tokens: ~23%
- 5+ char tokens: ~16% (full morpheme clusters, common words)

This distribution shows the tokenizer is learning syllable-level and morpheme-level merges appropriate for Devanagari's structured phonotactics.

### 6.3 Tokenization Examples

**Example 1 — Hindi sentence:** "भारत एक महान देश है।"  
("India is a great country.")

| Algorithm | Tokens | Count | Fertility |
|-----------|--------|-------|-----------|
| bytelevel | ['▁', 'भ', 'ा', 'र', 'त', '▁', 'ए', 'क', ...] | ~20 | 1.6 c/t |
| metaspace | ['▁भारत', '▁एक', '▁महान', '▁देश', '▁है', '।'] | 6 | 4.4 c/t |
| sp_bpe | ['▁भारत', '▁एक', '▁महान', '▁देश', '▁है', '।'] | 6 | 4.4 c/t |
| sp_unigram | ['▁भारत', '▁एक', '▁महान', '▁देश', '▁है', '।'] | 6 | 4.4 c/t |

**Example 2 — Hindi morphologically complex sentence:** "राष्ट्रीयकरण की प्रक्रिया में..."  
("In the process of nationalization...")

| Algorithm | Tokens | Count | Fertility |
|-----------|--------|-------|-----------|
| bytelevel | ~30 byte-fragment tokens | ~30 | 1.6 c/t |
| metaspace | ['▁राष्ट्र', 'ीय', 'करण', '▁की', '▁प्रक्रिया', '▁में'] | 6 | 5.1 c/t |
| sp_bpe | ['▁राष्ट्र', 'ीय', 'करण', '▁की', '▁प्रक्रिया', '▁में'] | 6 | 5.1 c/t |
| sp_unigram | ['▁राष्ट्र', 'ीय', 'कर', 'ण', '▁की', '▁प्रक्रिया', '▁में'] | 7 | 4.4 c/t |

**Example 3 — Bhojpuri sentence:** "हमनी के घर जाई।"  
("We will go home." — Bhojpuri plural first person)

| Algorithm | Tokens | Count | Fertility |
|-----------|--------|-------|-----------|
| bytelevel | ~18 byte fragments | ~18 | 1.6 c/t |
| metaspace | ['▁हमनी', '▁के', '▁घर', '▁जाई', '।'] | 5 | 4.0 c/t |
| sp_bpe | ['▁हमनी', '▁के', '▁घर', '▁जाई', '।'] | 5 | 4.0 c/t |

---

## 7. Summary and Conclusions

### 7.1 Corpus Summary

| Language | Clean Docs | Total Tokens | Manual% | train.txt | val.txt | test.txt |
|----------|-----------|--------------|---------|-----------|---------|---------|
| Hindi | 2,724,733 | 645M | 24.61% ✓ | 5.57 GB | 56.4 MB | 56.8 MB |
| Bhojpuri | 3,447,374 | 488M | 2.57%* | 4.196 GB | 40.3 MB | 40.8 MB |

*Bhojpuri manual% is below the 20% requirement due to extreme scarcity of native Bhojpuri digital text. See §3.5 for discussion.

### 7.2 Tokenizer Summary

| Language | Algorithm | Fertility | Vocab Util | Status |
|----------|-----------|-----------|------------|--------|
| Hindi | bytelevel | 1.615 | 20.1% | Trained ✓ |
| Hindi | metaspace | 4.367 | 52.3% | Trained ✓ |
| Hindi | sp_bpe | 4.091 | 53.9% | Trained ✓ |
| Hindi | sp_unigram | 4.117 | 53.2% | Trained ✓ |
| Bhojpuri | bytelevel | 1.600 | 40.6% | Trained ✓ |
| Bhojpuri | metaspace | 3.947 | 78.1% | Trained ✓ |
| Bhojpuri | sp_bpe | 3.901 | 86.5% | Trained ✓ |
| Bhojpuri | sp_unigram | — | — | Pending |

### 7.3 Recommended Tokenizer for Phase 2

**Recommendation: Metaspace BPE for both languages.**

Rationale:
1. **Highest fertility** (4.367 Hindi, 3.947 Bhojpuri) → most compact token sequences → faster training and better context utilization for the ~25M param model.
2. **Highest entropy ratio** → vocabulary slots are used most evenly → better model capacity utilization.
3. **Zero UNK rate** → complete coverage of any Devanagari text.
4. **Linguistically grounded** → top tokens are function words and morphemes, not byte fragments. The model's attention patterns will be more interpretable.
5. **HuggingFace Tokenizers backend** → easiest integration with PyTorch DataLoader pipeline.

The bytelevel tokenizer, despite being byte-complete, produces sequences 2.7× longer than metaspace. At 2,048-token context windows, this means bytelevel can only attend to ~300 characters vs ~890 characters for metaspace — a severe disadvantage for any coherent text generation task.

### 7.4 Key Findings

1. **Script-aware pre-tokenization matters enormously for Devanagari.** The difference between bytelevel (1.6 fertility) and metaspace (4.4 fertility) is entirely due to treating Devanagari as Unicode characters vs bytes.

2. **HuggingFace and SentencePiece BPE converge.** Hindi metaspace (4.367) and sp_bpe (4.091) are within 7% of each other in fertility and produce similar vocabulary utilization (~52–54%). For Bhojpuri they are within 2% (3.947 vs 3.901).

3. **BPE vs Unigram (Hindi).** Hindi sp_bpe and sp_unigram are extremely close: fertility 4.091 vs 4.117, entropy ratio 0.734 vs 0.729. The choice between them is unlikely to significantly affect downstream model quality.

4. **Lower-resource → higher vocab utilization.** Bhojpuri achieves higher vocab utilization than Hindi (78–86% vs 52–54%) because the smaller 16K vocabulary concentrates token frequencies, even though Bhojpuri has less training data.

5. **Bhojpuri data composition.** 74% of Bhojpuri training tokens are synthetic (machine-translated from Hindi). This is the primary risk factor for Phase 2 — the model may learn Hindi sentence structure patterns rather than authentic Bhojpuri syntax. Future work should prioritize expanding native Bhojpuri collections.

### 7.5 Phase 2 Preparation Checklist

- [x] Hindi train/val/test splits finalized (5.57 GB / 56.4 MB / 56.8 MB)
- [x] Bhojpuri train/val/test splits finalized (4.2 GB / 40.3 MB / 40.8 MB)
- [x] Hindi metaspace tokenizer trained (32K vocab, fertility 4.367)
- [x] Bhojpuri metaspace tokenizer trained (16K vocab, fertility 3.947)
- [ ] Bhojpuri sp_unigram tokenizer needs retraining
- [ ] Large artifacts (processed splits, tokenizer files) to be uploaded to Google Drive
- [ ] README links to Google Drive artifacts to be added

---

## Appendix A: Source File Inventory

### A.1 Hindi Raw Sources (complete list)

| File | Approx. Size | Quota (chars) |
|------|-------------|---------------|
| aryabhatta_maths_hindi.txt | 0.39 GB | 72.9M |
| baarat_hindi_pretrain.txt | 0.52 GB | 97.1M |
| c4_hi.txt | 2.15 GB | 277.9M (capped) |
| fineweb2_hi.txt | 1.07 GB | 198.9M |
| fineweb_edu_hindi.txt | 5.10 GB | 277.9M (capped) |
| hindi_discourse.txt | 0.001 GB | 0.1M |
| hindi_fineweb2_40b.txt | 2.15 GB | 277.9M (capped) |
| hindi_instruct.txt | 0.001 GB | 0.1M |
| hindi_story_news.txt | 0.001 GB | 0.1M |
| hindi_summarization.txt | 0.27 GB | 50.6M |
| hindi_text_corpus.txt | 0.52 GB | 97.1M |
| iitb_hindi.txt | 0.31 GB | 57.9M |
| sangraha_hi.txt | 2.15 GB | 277.9M (capped) |
| sangraha_unverified_hi.txt | 1.07 GB | 198.9M |
| sentiment_hindi.txt | 0.001 GB | 0.1M |
| simple_stories_hindi.txt | 0.52 GB | 97.1M |
| wikipedia_hi.txt | 0.63 GB | 117.4M |

### A.2 Hindi Manual Sources (final unique doc counts)

| File | Unique Docs | Pool Chars |
|------|------------|------------|
| manual_hindi_wiki_source.txt | 93,851 | 203.6M |
| manual_hindi_wikidump.txt | 220,014 | 116.5M |
| manual_hindi_stories.txt | 383,141 | 73.8M |
| manual_hindi_extra.txt | 48,488 | 65.1M |
| manual_hindi_govt.txt | 1,193 | 35.9M |
| manual_hindi_govt2.txt | 8,513 | 35.3M |
| manual_hindi_govt_alpaca.txt | 151,012 | 39.2M |
| manual_hindi_newspaper.txt | 1,105 | 6.0M |
| manual_hindi_pib.txt | 667 | 4.1M |
| manual_hindi_aesthetics.txt | 206 | 4.0M |
| manual_hindi_upsc.txt | 8,821 | 1.6M |
| manual_hindi_upsc_deep.txt | 2,290 | 0.9M |
| manual_hindi_edu.txt | 582 | 2.1M |
| manual_hindi_news.txt | 408 | 1.4M |
| manual_hindi_jagran.txt | 332 | 1.6M |
| manual_hindi_bhaskar.txt | 496 | 2.5M |
| manual_hindi_livehindustan.txt | 324 | 1.0M |
| manual_hindi_kavitakosh.txt | 318 | 0.8M |
| manual_hindi_literature.txt | 309 | 0.8M |
| manual_hindi_court.txt | 329 | 0.8M |
| manual_hindi_poetry.txt | 405 | 0.6M |
| manual_hindi_social.txt | 1 | 0.9M |
| manual_hindi_wikisource.txt | 907 | 0.4M |
| Others (reddit, patrika, news_articles) | ~150 | 0.3M |
| **Total** | **924,424** | **555.6M** |

---

## Appendix B: Preprocessing Code Summary

### B.1 Core Filter Functions

```python
MIN_CHARS            = 80
MIN_DEVANAGARI_RATIO = 0.35
MAX_TOP_WORD_RATIO   = 0.50

def devanagari_ratio(text):
    letters = [c for c in text if c.isalpha()]
    if not letters: return 0.0
    return sum(1 for c in letters if 'ऀ' <= c <= 'ॿ') / len(letters)

def has_excessive_repetition(text):
    words = text.split()
    if len(words) < 10: return False
    return (Counter(words).most_common(1)[0][1] / len(words)) > MAX_TOP_WORD_RATIO

def doc_hash(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()
```

### B.2 Split Assignment

```python
def assign_split(h):
    v = int(h[:8], 16) % 100
    if v == 0: return 'test'
    if v == 1: return 'val'
    return 'train'
```

### B.3 Tokenizer Training Entry Point

```python
def train_one(train_file, output_dir, language, vocab_size, mode):
    # mode: 'bytelevel' | 'metaspace' | 'sp_bpe' | 'sp_unigram'
    if mode.startswith('sp_'):
        tok = SPTokenizer(vocab_size=vocab_size, mode=mode)
    else:
        tok = HFTokenizer(vocab_size=vocab_size, mode=mode)
    tok.train(corpus_file=train_file, min_frequency=2)
    subdir = os.path.join(output_dir, mode)
    os.makedirs(subdir, exist_ok=True)
    ext = '.model' if mode.startswith('sp_') else '.json'
    tok.save(os.path.join(subdir, f"tokenizer_{language}{ext}"))
```
