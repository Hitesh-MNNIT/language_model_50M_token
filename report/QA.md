# Viva Q&A — Language Models and Agents (Monsoon 2026)

> Living document. Updated as each phase progresses.

---

## Phase 1: Data Collection, Preprocessing & Tokenization

---

### Q1. What is tokenization and why is it needed?

**Answer:** Tokenization converts raw text into a sequence of integer IDs that a neural network can process. A Transformer model operates on numbers, not characters or words. Tokenization defines the "atoms" the model sees:

```
"भारत एक देश है" → ["भारत", "एक", "देश", "है"] → [547, 23, 891, 12]
```

Each integer is mapped to a learned dense vector via the embedding layer. Without tokenization, the model has no way to ingest text.

---

### Q2. What are the different methods/approaches to tokenization?

| Method | How it works | Pros | Cons |
|--------|-------------|------|------|
| **Character-level** | Each character is a token | Zero OOV, tiny vocab | Very long sequences, poor semantics |
| **Word-level** | Each whitespace-separated word is a token | Semantically meaningful | Huge vocab, can't handle unseen words |
| **BPE (Byte-Pair Encoding)** | Iteratively merges most frequent character pairs | Balanced vocab, handles morphology | Greedy — not always linguistically optimal |
| **WordPiece** | Like BPE but uses likelihood-based merges | Used in BERT | Slightly more complex training |
| **Unigram (SentencePiece)** | Starts with large vocab, prunes by likelihood | Probabilistic, multiple segmentations | Slower training |
| **Byte-level BPE** | Operates on raw bytes instead of Unicode chars | No UNK possible (GPT-2 style) | Tokens can be partial bytes, less interpretable |

**We chose BPE** because it balances vocabulary efficiency with morphological awareness for Devanagari.

---

### Q3. How does BPE work step-by-step?

1. **Initialize** — start with all unique characters in the corpus as the base vocabulary
2. **Count** — find the most frequent adjacent pair of tokens across the corpus
3. **Merge** — create a new token by combining that pair; replace all occurrences
4. **Repeat** — continue until the vocabulary reaches the target size

**Example for Hindi:**
```
Initial:  क, ा, र, ण → corpus has "कारण" split as [क, ा, र, ण]
Merge 1:  "क"+"ा" → "का" (most frequent pair)  → [का, र, ण]
Merge 2:  "र"+"ण" → "रण" → [का, रण]
Merge 3:  "का"+"रण" → "कारण" → [कारण]  (if frequent enough)
```

The final vocabulary contains a mix of characters, subwords, and full words depending on frequency.

---

### Q4. What is your tokenizer pipeline? (the 4 stages)

| Stage | Purpose | Our implementation |
|-------|---------|-------------------|
| **Normalizer** | Standardize text before any splitting | NFC normalization + whitespace collapse + strip |
| **Pre-tokenizer** | Break text into initial "words" | WhitespaceSplit + Punctuation split |
| **Model (BPE)** | Split words into subword tokens | Iterative pair merging up to vocab size |
| **Post-processor** | Add structural tokens | Wraps output with `[BOS] ... [EOS]` |

---

### Q5. What are special tokens and why do you need them?

| Token | Purpose |
|-------|---------|
| `[PAD]` | Padding — makes all sequences in a batch the same length (Transformers process fixed-length tensors) |
| `[UNK]` | Unknown — fallback for characters never seen during training |
| `[BOS]` | Beginning of Sequence — signals the model to start generating |
| `[EOS]` | End of Sequence — signals the model to stop generating |

These give the model structural information beyond just the language content.

---

### Q6. Why different vocab sizes for Hindi (32K) and Bhojpuri (16K)?

- **Hindi** has a large corpus (~500M+ tokens). A 32K vocabulary is well-supported — most tokens will appear frequently enough to learn good embeddings.
- **Bhojpuri** has a smaller corpus (low-resource). A 32K vocabulary would contain many tokens seen only once or twice — the model can't learn meaningful embeddings for those. 16K keeps the vocabulary dense and well-trained.

**Rule of thumb:** vocab_size should scale with corpus size. Too large → sparse, undertrained embeddings. Too small → poor compression, long sequences.

---

### Q7. What is "fertility" and why does it matter?

**Fertility** = average number of characters per token (chars/token).

- Higher fertility → better compression → fewer tokens per sentence → model sees more context in its fixed window
- Lower fertility → poor compression → the model wastes capacity encoding redundant subword boundaries

**Example:**
- If "लोकतांत्रिक" (11 chars) → 2 tokens: fertility = 5.5 (good)
- If same word → 6 tokens: fertility = 1.83 (poor — almost character-level)

Hindi with 32K vocab typically achieves better fertility than Bhojpuri with 16K because BPE had more data to learn longer merges.

---

### Q8. What is the unknown token rate and what causes it?

**UNK rate** = fraction of tokens in test data that map to `[UNK]`.

**Causes:**
- Characters in test data that never appeared in training data
- Characters that appeared too rarely (below `min_frequency=2`)
- Non-Devanagari characters that slipped past preprocessing

**Ideal:** near zero. A well-trained BPE with sufficient data should have <0.01% UNK rate.

---

### Q9. Why is BPE good for Hindi/Devanagari specifically?

1. **Agglutinative morphology** — Hindi attaches postpositions and suffixes ("लड़कों", "लड़कियों", "लड़कों के लिए"). BPE discovers these boundaries naturally because shared stems/suffixes become their own tokens.

2. **No case distinction** — Devanagari has no uppercase/lowercase, so we skip lowercasing. The tokenizer works directly on the characters as-is.

3. **Combining characters (matras)** — vowel signs like ा, ि, ी attach to consonants. NFC normalization ensures canonical ordering so "क"+"ा" is always stored the same way. Without this, BPE would learn duplicate tokens.

4. **Shared script** — both Hindi and Bhojpuri use Devanagari (U+0900–U+097F), letting us compare tokenizer quality purely based on data quantity, not script complexity.

---

### Q10. What is NFC normalization and why is it critical for Devanagari?

**NFC (Canonical Decomposition followed by Canonical Composition)** is a Unicode normalization form.

**Problem:** The same visible character can have multiple binary representations:
- "का" could be stored as: single precomposed codepoint, OR "क" + combining "ा"
- Without normalization, BPE treats these as different sequences → duplicate tokens, wasted vocabulary

**Solution:** NFC ensures every character is in its canonical composed form. All equivalent representations collapse to one. This is applied BEFORE tokenizer training.

---

### Q11. What is the Devanagari script filter and why threshold=40%?

We remove any document where less than 40% of its characters fall in the Devanagari Unicode block (U+0900–U+097F).

**Why:**
- Web-scraped data often contains mixed-language content (English headers, URLs, code snippets)
- We want a predominantly Hindi/Bhojpuri vocabulary, not one polluted with English subwords
- 40% threshold (not 100%) because valid Hindi text contains digits, punctuation, and occasional English words

---

### Q12. What is hash-based deduplication and why MD5?

**Method:** Normalize whitespace in each document → compute MD5 hash → if hash seen before, discard.

**Why deduplicate:**
- Web corpora have massive duplication (templates, boilerplate, copy-paste)
- Duplicates bias the tokenizer toward memorizing specific texts rather than learning general patterns
- Duplicates waste training compute and can cause overfitting

**Why MD5:** Fast, 128-bit, sufficient for collision-free dedup at our scale. Not used for security — just fingerprinting.

---

### Q13. What is the train/val/test split and why 98/1/1?

- **98% train** — maximizes data for tokenizer and model training
- **1% validation** — for monitoring training progress (loss, perplexity)
- **1% test** — held-out final evaluation (never seen during training)

**Why not 80/10/10?** With large corpora (millions of documents), even 1% gives tens of thousands of evaluation examples — more than sufficient for statistical significance. The model benefits more from extra training data.

**Seed=42** ensures reproducibility — same split every time the pipeline runs.

---

### Q14. How does tokenization connect to the Transformer model (Phase 2)?

```
Text → Tokenizer → Token IDs → Embedding Layer → Transformer Blocks → Output Logits → Softmax → Next Token Prediction
```

1. **Embedding matrix** is shaped `[vocab_size × d_model]`. Hindi's 32K vocab → 32000 rows.
2. **Output layer** predicts probability over the SAME vocabulary. The model's task is: given tokens 1..N, predict token N+1.
3. **Sequence length** — better tokenization = fewer tokens = model can attend over more text within its context window.
4. **Vocabulary quality** directly impacts what the model can express and how efficiently.

---

### Q15. Why train tokenizer from scratch instead of using a pretrained one?

**Assignment constraint:** No pretrained models or tokenizers allowed.

**But also good reasons:**
- Pretrained tokenizers (like GPT-4's) are optimized for English. They would split Hindi words into inefficient byte-level pieces.
- A Hindi-trained BPE knows that "कार्यक्रम" is common and can be one token, rather than splitting it into 6+ pieces.
- Language-specific tokenizers give dramatically better fertility and lower UNK rates.

---

### Q16. What is the quality filter and what does it catch?

Three checks (from `preprocess.py`):

| Check | Threshold | What it catches |
|-------|-----------|-----------------|
| Minimum length | <100 chars | Fragments, navigation text, stubs |
| Word repetition | >50% single-word frequency | Spam, auto-generated filler ("हाँ हाँ हाँ...") |
| Alphabetic ratio | <50% alphabetic chars | Tables of numbers, URLs, code |

---

### Q17. Why is the HuggingFace `tokenizers` library used (not sentencepiece)?

- **Speed:** Written in Rust, extremely fast training even on large corpora
- **Flexibility:** Modular pipeline (normalizer, pre-tokenizer, model, post-processor)
- **BPE support:** Native BPE with configurable special tokens
- **Assignment-legal:** We're TRAINING our own tokenizer, not loading a pretrained one. The library is just a tool, like PyTorch.

---

### Q18. What would happen if you used a too-large vocabulary for Bhojpuri?

With limited data and a 32K vocab:
- Many tokens would appear only 1-2 times in training
- Their embeddings would be essentially random (not enough gradient updates)
- The model would have a large embedding table but most of it is noise
- Generalization suffers — the model memorizes rare tokens rather than learning patterns
- Higher UNK rate on test data is also possible if rare tokens get split differently

---

### Q19. How do you evaluate if a tokenizer is "good"?

| Metric | Good sign | Bad sign |
|--------|-----------|----------|
| Fertility (chars/token) | High (3-5 for Hindi) | Low (<2, near character-level) |
| UNK rate | ~0% | >0.1% |
| Token frequency distribution | Smooth, no extreme long tail | Many tokens used only once |
| Linguistic splits | Morphologically meaningful ("लोक" + "तांत्रिक") | Arbitrary byte splits |
| Vocabulary utilization | Most tokens used regularly | Large dead vocabulary |

---

### Q20. What's the difference between your preprocessing and the tokenizer's normalizer?

| | Preprocessing (preprocess.py) | Tokenizer normalizer |
|---|---|---|
| **When** | Before tokenizer training | At tokenization time (inference too) |
| **Scope** | Document-level (filter/dedup/split) | Per-string normalization |
| **Actions** | NFC, script filter, quality filter, dedup, split | NFC, whitespace collapse, strip |
| **Purpose** | Curate a clean training corpus | Ensure consistent input to BPE at inference |

The tokenizer normalizer REPEATS NFC because at inference time you can't guarantee the input was preprocessed.

---

## Deep Dive: Tokenization Algorithms — BPE, SentencePiece, Unigram

---

### Q24. What exactly is a "tokenizer" in the context of language models?

A **tokenizer** is a function that maps raw text → sequence of token IDs, and back. It has two jobs:

1. **Encode:** text string → list of integers (for model input)
2. **Decode:** list of integers → text string (for model output)

A tokenizer consists of:
- A **vocabulary** — a fixed mapping from subword strings to integer IDs
- An **algorithm** — the rules for segmenting text into vocabulary items
- A **training procedure** — how the vocabulary is learned from data

The tokenizer is NOT part of the neural network. It's a fixed preprocessing step trained once, then frozen. The model never updates it.

---

### Q25. What is BPE (Byte-Pair Encoding) — full explanation?

**Origin:** Compression algorithm from 1994 (Philip Gage), adapted for NLP by Sennrich et al. (2016).

**Core idea:** Start with characters, iteratively merge the most frequent pair.

**Training algorithm:**
```
1. Split all words in corpus into characters: "कारण" → [क, ा, र, ण]
2. Count all adjacent pairs across entire corpus
3. Find most frequent pair (e.g., "क"+"ा" appears 50,000 times)
4. Merge: create new token "का", replace all occurrences
5. Repeat steps 2-4 until vocab reaches target size (32K or 16K)
```

**At inference (encoding):**
- Apply learned merges in priority order (most frequent first)
- If a word can't be fully merged, fall back to character/byte tokens
- Unknown characters → `[UNK]`

**Key property:** BPE is **greedy and deterministic** — given the same vocabulary, the same text always produces the same tokens.

**What we use:** HuggingFace `tokenizers` library (Rust-backed) with `models.BPE` + `trainers.BpeTrainer`.

---

### Q26. What is SentencePiece?

**SentencePiece** (Kudo & Richardson, 2018) is a **library/framework** that can implement multiple algorithms (BPE or Unigram). It's NOT an algorithm itself.

**Key difference from standard BPE:**
- Treats the input as a **raw byte stream** — no pre-tokenization step needed
- Treats whitespace as a regular character (replaces it with ▁ "lower one eighth block")
- Language-agnostic — doesn't depend on whitespace for word boundaries

**How it works:**
```
Input:  "भारत एक देश है"
Step 1: Replace spaces with ▁: "▁भारत▁एक▁देश▁है"
Step 2: Apply BPE or Unigram on this raw stream
Output: ["▁भारत", "▁एक", "▁देश", "▁है"]
```

**Important:** SentencePiece wraps two possible algorithms:
- `--model_type=bpe` → standard BPE (same logic as above)
- `--model_type=unigram` → Unigram LM (see next question)

---

### Q27. What is the Unigram algorithm?

**Unigram Language Model** (Kudo, 2018) — a **probabilistic** tokenization method.

**Key difference from BPE:** Instead of building UP from characters (bottom-up merging), Unigram starts with a LARGE vocabulary and prunes DOWN.

**Training algorithm:**
```
1. Start with a huge initial vocabulary (all substrings up to length N, or all frequent subwords)
   — typically 1M+ candidates
2. Assign probability to each token using EM (Expectation-Maximization)
3. For each token, compute how much the overall corpus likelihood drops if we remove it
4. Remove the 10-20% of tokens whose removal hurts least
5. Repeat until vocab reaches target size
```

**At inference (encoding):**
- Uses the **Viterbi algorithm** to find the most probable segmentation
- Can also sample different segmentations (useful for training data augmentation)

**Key property:** Unigram is **probabilistic** — the same text CAN have multiple valid segmentations, ranked by likelihood. This enables subword regularization (BPE-dropout equivalent).

---

### Q28. Comparison table: BPE vs SentencePiece vs Unigram

| Aspect | BPE | SentencePiece (BPE mode) | Unigram |
|--------|-----|--------------------------|---------|
| **Direction** | Bottom-up (merge chars) | Bottom-up (merge bytes) | Top-down (prune vocab) |
| **Deterministic?** | Yes (greedy) | Yes (greedy) | Deterministic (Viterbi) but CAN sample |
| **Pre-tokenization** | Needs whitespace/punctuation split | Not needed (raw bytes) | Not needed (raw bytes) |
| **Training speed** | Fast (linear merges) | Fast | Slower (EM iterations) |
| **Subword regularization** | Only via BPE-dropout | Only via BPE-dropout | Native (sampling segmentations) |
| **OOV handling** | Falls back to characters/UNK | Falls back to bytes (no UNK) | Falls back to characters |
| **Used by** | GPT-2/3/4, RoBERTa, our project | T5, mBART, ALBERT, LLaMA | XLNet, ALBERT (SentencePiece unigram mode) |
| **Vocabulary quality** | Frequency-driven | Frequency-driven | Likelihood-driven |

---

### Q29. Advantages and disadvantages of each method

#### BPE

| Advantages | Disadvantages |
|-----------|---------------|
| Simple to understand and implement | Greedy — may miss globally optimal segmentation |
| Fast training (O(N × vocab_size) merges) | Deterministic — no built-in data augmentation |
| Handles rare words by splitting into known subwords | Depends on pre-tokenization (whitespace splitting) |
| Well-tested at scale (GPT-4 uses BPE) | Can produce linguistically meaningless splits |
| Predictable behavior — same input → same output | Frequency-driven, not linguistically informed |
| Good compression for frequent patterns | Merge order is rigid — early mistakes propagate |

#### SentencePiece (as a framework)

| Advantages | Disadvantages |
|-----------|---------------|
| Language-agnostic (no whitespace assumption) | Adds ▁ prefix tokens which need handling |
| Works on raw bytes — truly no UNK possible | Slightly harder to interpret tokens visually |
| Single tool for multiple algorithms (BPE/Unigram) | Protobuf-based model files (less portable) |
| Built-in normalization (NFKC) | Less modular than HuggingFace tokenizers |
| Used by most multilingual models (mBART, T5) | C++ library — harder to customize |
| Handles non-whitespace languages (Chinese, Japanese) | Byte-fallback can produce very short tokens |

#### Unigram

| Advantages | Disadvantages |
|-----------|---------------|
| Probabilistic — can sample multiple segmentations | Slower training (EM + pruning iterations) |
| Subword regularization improves model robustness | More complex to implement from scratch |
| Likelihood-based → more linguistically motivated splits | Viterbi decoding adds inference overhead |
| Better vocabulary utilization (fewer dead tokens) | Less intuitive than BPE's simple merge logic |
| Top-down approach avoids early merge mistakes | Initial vocabulary selection affects final quality |
| Better theoretical grounding | Less commonly used alone (usually via SentencePiece) |

---

### Q30. Which is best for Hindi and Bhojpuri? Why did we choose BPE?

**Our choice: BPE (via HuggingFace `tokenizers` library)**

**Why BPE works well for Hindi/Bhojpuri:**

1. **Devanagari morphology is captured by frequency-based merging:**
   - Common postpositions (में, के, को, से) become single tokens
   - Verb suffixes (ता, ती, ते, ना) merge naturally
   - Word stems shared across inflections get their own tokens
   - "कारण", "कार्यक्रम", "कार्यालय" → BPE learns "कार" as a common prefix

2. **Pre-tokenization on whitespace is valid for Devanagari:**
   - Unlike Chinese/Japanese, Hindi uses spaces between words
   - WhitespaceSplit is linguistically correct for Hindi
   - SentencePiece's language-agnostic approach isn't needed here

3. **Deterministic encoding is simpler for a course project:**
   - Same input always → same tokens
   - Easier to debug, evaluate, and explain in viva
   - Unigram's sampling adds complexity without clear benefit for our scale

4. **Fast training on large corpus:**
   - Hindi has ~500M tokens — BPE trains in minutes
   - Unigram's EM iterations would be slower on this scale

5. **Assignment compatibility:**
   - HuggingFace `tokenizers` is explicitly permitted (training from scratch)
   - BPE is the most well-documented algorithm for this library

**When would Unigram/SentencePiece be better?**

| Scenario | Better choice | Why |
|----------|---------------|-----|
| Multilingual model (Hindi + English + Chinese) | SentencePiece | No whitespace assumption needed |
| Very low-resource (< 1M tokens) | Unigram | Better vocab utilization, less dead tokens |
| Training data augmentation needed | Unigram | Native subword sampling |
| Non-whitespace language (Chinese, Thai) | SentencePiece | Can't rely on space-based pre-tokenization |
| Production system needing robustness | Unigram + BPE-dropout | Regularization prevents overfitting to specific tokenizations |

---

### Q31. What is BPE-dropout and why might it matter?

**BPE-dropout** (Provilkov et al., 2020): During TRAINING only, randomly skip some BPE merges with probability p.

```
Normal BPE:    "कारण" → ["कारण"]           (single token if frequent)
BPE-dropout:   "कारण" → ["का", "रण"]       (some merges skipped)
               "कारण" → ["क", "ा", "रण"]   (more merges skipped)
```

**Why it helps:**
- Exposes the model to multiple segmentations of the same word
- Prevents overfitting to a single tokenization
- Makes the model more robust to rare words (it's seen partial forms)

**We don't use it** because: (a) adds training complexity, (b) standard BPE with sufficient data already has low UNK rate, (c) keeping it simple for the course project.

---

### Q32. What is the relationship between vocab size, fertility, and model performance?

```
Larger vocab → more tokens are full words → higher fertility → shorter sequences
            → BUT: embedding matrix is larger → more parameters → needs more data

Smaller vocab → more character-level splits → lower fertility → longer sequences
            → BUT: embedding matrix is smaller → fewer parameters → works with less data
```

**The sweet spot depends on corpus size:**

| Corpus size | Recommended vocab | Rationale |
|-------------|-------------------|-----------|
| <10M tokens | 4K-8K | Avoid sparse embeddings |
| 10M-100M tokens | 8K-16K | Our Bhojpuri range |
| 100M-1B tokens | 16K-32K | Our Hindi range |
| 1B+ tokens | 32K-64K | GPT-2 used 50K |
| 10B+ tokens | 64K-128K | LLaMA uses 32K, GPT-4 uses 100K |

**For our project:**
- Hindi (large corpus) → 32K vocab → ~3-4 chars/token fertility
- Bhojpuri (small corpus) → 16K vocab → ~2-3 chars/token fertility

---

### Q33. How does tokenization affect the model's ability to learn Hindi grammar?

The tokenizer determines what "units" the model sees. This directly affects what patterns it can learn:

**Good tokenization (BPE with sufficient data):**
```
"लड़कों ने किताबें पढ़ीं" → ["लड़कों", "ने", "किताबें", "पढ़ीं"]
```
- Model sees "ने" as a unit → can learn it marks the ergative case
- Model sees "लड़कों" as a unit → associates it with plural masculine
- Model sees "पढ़ीं" as a unit → learns feminine plural past tense

**Poor tokenization (too small vocab):**
```
"लड़कों ने किताबें पढ़ीं" → ["ल", "ड़", "को", "ं", "ने", "कि", "ता", "बें", "प", "ढ़", "ीं"]
```
- Model must learn that "ल"+"ड़"+"को"+"ं" together means "boys"
- Much harder — needs longer attention spans to capture the same grammar
- Wastes model capacity on reconstructing words instead of learning syntax

**This is why fertility matters** — it's not just compression, it's about whether the model's attention mechanism can "see" grammatically meaningful units.

---

### Q34. What is "subword regularization" and how is it different from BPE-dropout?

Both expose the model to multiple segmentations, but they differ in mechanism:

| | BPE-dropout | Subword regularization (Unigram) |
|---|---|---|
| **Algorithm** | Randomly skip BPE merges | Sample from Unigram's probability distribution |
| **Distribution** | Uniform random (skip with prob p) | Likelihood-weighted (more probable segs more likely) |
| **Underlying model** | Still BPE | Requires Unigram tokenizer |
| **Control** | Single parameter p | Temperature parameter for sharpness |
| **Tokenizer change** | No (same BPE vocab, just random at training) | Yes (needs Unigram-trained vocab) |

**Both achieve the same goal:** prevent the model from memorizing a single "correct" tokenization.

---

### Q35. Why NOT use a character-level approach for Devanagari?

Devanagari has ~100 unique characters (consonants + vowels + matras + digits + punctuation). A character-level tokenizer would:

**Pros:**
- Zero vocabulary training needed
- Zero UNK tokens
- ~100 vocab size → tiny embedding matrix

**Cons (and why we rejected it):**
- "भारत" (5 chars visible, but up to 7+ Unicode codepoints) → 7 tokens instead of 1
- Sequences become 5-10x longer → quadratic attention cost in Transformers (O(n²))
- Model must learn to compose characters into meaningful units → wastes layers on spelling
- Context window covers ~5-10x less text → model can't learn long-range dependencies
- All research shows subword models massively outperform character models on same compute budget

**Exception:** Character models CAN work if you use very deep architectures with special designs (like Canine, ByT5), but these need much more compute than our 25M-param budget allows.

---

### Q36. Practical: how would you explain your tokenizer to an examiner in 2 minutes?

> "We train a BPE tokenizer from scratch on our preprocessed Hindi/Bhojpuri corpus using the HuggingFace tokenizers library. BPE starts with individual Devanagari characters as the initial vocabulary, then iteratively merges the most frequent adjacent pairs until we reach 32K tokens for Hindi and 16K for Bhojpuri. The smaller vocab for Bhojpuri is deliberate — with less training data, a large vocabulary would have too many rarely-seen tokens.
>
> Before BPE training, we normalize all text to NFC form — critical for Devanagari because combining matras can have multiple Unicode representations. We pre-tokenize on whitespace and punctuation, which is valid since Hindi uses spaces between words.
>
> The result: common words like 'भारत', 'में', 'है' become single tokens; rare words get split into meaningful subword pieces. We measure quality via fertility (characters per token — higher is better) and unknown rate (fraction mapped to [UNK] — lower is better). We add four special tokens: [PAD] for batching, [UNK] for unknown characters, [BOS] and [EOS] for sequence boundaries."

---

## Layman's Explanation: Tokenization, BPE, SentencePiece, Unigram

> This section explains everything in plain Hindi-English (Hinglish) style — no jargon, just analogies.

---

### Q37. Tokenization kya hota hai? (ELI5 — Explain Like I'm 5)

**Analogy: LEGO blocks**

Imagine you want to describe a building to someone who only understands LEGO pieces. You can't hand them the whole building — you have to break it into known pieces they can work with.

**Tokenization is exactly that:**
- The "building" = your Hindi sentence
- The "LEGO pieces" = tokens (the fixed set of pieces the model knows)
- The "person" = the neural network

```
Your sentence:  "मैं स्कूल जा रहा हूँ"
After tokenization: ["मैं", "स्कूल", "जा", "रहा", "हूँ"]
What model sees:    [42, 1567, 89, 234, 156]
```

The model is like a calculator — it only understands numbers. Tokenization is the dictionary that converts words/pieces into numbers and back.

---

### Q38. BPE kya hai? Simple analogy

**Analogy: WhatsApp shortcuts**

Think about how you text on WhatsApp. Over time, your keyboard learns:
- You type "gm" → it suggests "Good morning"
- You type "brb" → it suggests "Be right back"

Your keyboard learned SHORTCUTS for things you type frequently.

**BPE does the same thing:**
1. Start: every letter is separate: म, ै, ं (like typing letter by letter)
2. Notice "म"+"ै" always appear together → merge into "मै"
3. Notice "मै"+"ं" always appear together → merge into "मैं"
4. Now "मैं" is one piece instead of 3 letters

**The more data you have, the more shortcuts BPE learns.** Common words become single tokens. Rare words get broken into smaller known pieces.

**Real example:**
```
Common word:  "है" → stays as one token (seen millions of times)
Medium word:  "लोकतांत्रिक" → maybe ["लोक", "तांत्र", "िक"] (3 pieces)
Rare word:    "विश्वव्यापीकरण" → maybe ["विश्व", "व्या", "पी", "करण"] (4 pieces)
```

---

### Q39. SentencePiece kya hai? Simple analogy

**Analogy: Universal remote control**

- BPE is like a TV remote that works only with Samsung TVs (needs spaces between words)
- SentencePiece is like a universal remote — works with ANY TV (any language, any script)

**Key difference in simple terms:**

BPE says: "First split on spaces, THEN learn subwords within each word."
SentencePiece says: "I don't care about spaces. I treat EVERYTHING — including spaces — as just characters. I'll figure out the boundaries myself."

**Why does this matter?**
- For Hindi: spaces exist between words → BPE works fine
- For Chinese/Japanese: NO spaces between words → BPE can't do step 1 → SentencePiece needed
- For mixed text: "Hello भाई" → SentencePiece handles it cleanly as one stream

**SentencePiece is a toolbox, not an algorithm.** Inside it, you can run either BPE or Unigram.

---

### Q40. Unigram kya hai? Simple analogy

**Analogy: Carving a statue**

- **BPE** = building with LEGO (start small, keep adding pieces until big)
- **Unigram** = carving a marble statue (start with everything, keep chipping away until beautiful)

**In simple terms:**
1. Start with a HUGE dictionary — every possible piece of every word (maybe 1 million entries)
2. Ask: "If I remove this piece, how much does my ability to write Hindi get hurt?"
3. Remove the pieces that hurt the least
4. Keep removing until you're left with exactly 32K (or 16K) best pieces

**The difference:**
- BPE builds the vocabulary from bottom-up (characters → bigger pieces)
- Unigram builds from top-down (everything → only the best pieces)

**Bonus feature:** Unigram can say "this word can be split 3 different ways, all are okay" and randomly pick one during training. This is like showing the model the same word dressed differently each time — makes it more robust.

---

### Q41. Advantages/Disadvantages in simple terms

#### BPE — The Practical Choice

| Good (simple terms) | Bad (simple terms) |
|---|---|
| Simple — easy to understand and explain in viva | Greedy — once it makes a merge, it never undoes it (like writing in pen) |
| Fast — trains in minutes on large data | Only one way to split a word — no flexibility |
| Predictable — same input always gives same output | Needs spaces in text (won't work for Chinese alone) |
| Battle-tested — ChatGPT/GPT-4 uses it | Sometimes makes weird splits that don't make linguistic sense |

#### SentencePiece — The Universal Choice

| Good (simple terms) | Bad (simple terms) |
|---|---|
| Works on ANY language, even without spaces | Adds a weird "▁" symbol for spaces (minor annoyance) |
| No preprocessing needed — give it raw text | Slightly harder to debug/inspect |
| Google uses it for all their multilingual models | More of a "black box" feeling |
| Never produces UNK — can always fall back to bytes | Model files are in protobuf format (less readable) |

#### Unigram — The Smart Choice

| Good (simple terms) | Bad (simple terms) |
|---|---|
| Smarter vocabulary — removes useless tokens | Slower to train (needs multiple passes over data) |
| Can split same word multiple ways (improves model) | Harder to explain in a viva (probability, Viterbi, EM...) |
| Better use of vocabulary budget (no wasted tokens) | More complex to implement from scratch |
| Theoretically more principled | Rarely used alone — always inside SentencePiece |

---

### Q42. Hindi/Bhojpuri ke liye kya best hai aur kyun?

**Short answer: BPE best hai humare project ke liye.**

**Kyun? Simple reasons:**

1. **Hindi mein spaces hain** — Unlike Chinese, Hindi words are separated by spaces. BPE's "split on spaces first" approach works perfectly. No need for SentencePiece's "universal" approach.

2. **Morphology capture hoti hai:**
   ```
   "खेलना", "खेलता", "खेलती", "खेले", "खेलो"
        ↓
   BPE learns: "खेल" is a stem, "ना/ता/ती/े/ो" are suffixes
   ```
   The model then understands: "खेल" = play, and the suffixes change tense/gender/number.

3. **Bhojpuri low-resource hai:**
   - Unigram would be theoretically better for small data (smarter pruning)
   - But the difference is marginal at our scale
   - BPE is simpler to implement, debug, and explain

4. **Matras (vowel signs) naturally merge:**
   ```
   क + ा → का (BPE merges this almost immediately because it's so common)
   क + ि → कि
   क + ू → कू
   ```
   BPE's frequency-based approach handles Devanagari's combining characters perfectly.

5. **Postpositions become single tokens:**
   ```
   "में", "को", "से", "के", "पर" → all become individual tokens
   ```
   These are the most frequent words in Hindi — BPE gives them their own IDs immediately.

---

### Q43. Real example: same sentence through all 3 methods

**Input:** "भारत में कई भाषाएँ बोली जाती हैं"

#### BPE (what we use):
```
["भारत", "में", "कई", "भाषा", "एँ", "बोली", "जाती", "हैं"]
 ↓ 8 tokens — good compression
```

#### SentencePiece (BPE mode):
```
["▁भारत", "▁में", "▁कई", "▁भाषा", "एँ", "▁बोली", "▁जाती", "▁हैं"]
 ↓ 8 tokens — same splits, but with ▁ prefix marking word starts
```

#### Unigram:
```
["भारत", "में", "कई", "भाषाएँ", "बोली", "जाती", "हैं"]
 ↓ 7 tokens — might keep "भाषाएँ" as one piece if likelihood says so
```

**Observation:** For Hindi, all three give similar results. The differences show up more in:
- Very rare words (Unigram handles them smarter)
- Non-whitespace languages (SentencePiece wins)
- Training speed (BPE wins)

---

### Q44. One-line summary for viva

| Method | One-liner |
|--------|-----------|
| **Tokenizer** | "Text ko numbers mein convert karne ka dictionary system" |
| **BPE** | "Frequent letter pairs ko merge karte jao — WhatsApp keyboard ki tarah shortcuts bante hain" |
| **SentencePiece** | "Universal remote — kisi bhi language pe bina spaces ke bhi kaam kare" |
| **Unigram** | "Marble se statue carve karna — sab se shuru karo, bekar cheezein hatao" |
| **Why BPE for Hindi** | "Hindi mein spaces hain, morphology frequency-based hai, simple + fast + battle-tested" |

---

## Deep Dive: Vocabulary Size & Its Impact on Performance

---

### Q45. Vocab size kya hota hai? (Layman explanation)

**Analogy: Dictionary size**

Imagine you're writing a Hindi exam. The examiner gives you a dictionary to use:
- **Small dictionary (1K words):** You know very few words. For "लोकतांत्रिक", you'd have to spell it out letter by letter — "ल-ो-क-तां-त्र-ि-क". Slow and clumsy.
- **Medium dictionary (16K words):** Most common words are there. "लोकतांत्रिक" might split into "लोक" + "तांत्रिक". Decent.
- **Large dictionary (32K words):** "लोकतांत्रिक" is one entry. Fast lookup.
- **Huge dictionary (100K words):** Every word including rare ones. BUT now the dictionary is so big you can't remember where things are — and many pages are empty because those words never appeared.

**Vocab size = how many unique "pieces" (tokens) your model knows.**

---

### Q46. How does vocab size physically exist in the model?

The vocab size determines the **embedding matrix** — the single biggest lookup table in your model:

```
Embedding Matrix shape: [vocab_size × d_model]

Hindi:    [32,000 × 512] = 16.4M parameters (just for embeddings!)
Bhojpuri: [16,000 × 512] =  8.2M parameters

Total model budget: ~25M parameters
```

**So vocab size directly eats into your parameter budget:**
- Larger vocab → bigger embedding table → fewer parameters left for Transformer layers
- Smaller vocab → smaller embedding table → more parameters available for learning patterns

For a 25M parameter model, choosing 32K vs 16K vocab is a significant architectural decision.

---

### Q47. How does vocab size impact TOKENIZATION quality?

| Vocab Size | What happens to text | Example: "भारत एक लोकतांत्रिक गणराज्य है" |
|------------|---------------------|---------------------------------------------|
| **500** (tiny) | Almost character-level | ["भ", "ा", "र", "त", " ", "ए", "क", " ", "ल", "ो", "क", "त", "ां", "त्र", "ि", "क", ...] → ~25 tokens |
| **8K** (small) | Subword heavy | ["भारत", "एक", "लोक", "तांत्र", "िक", "गण", "राज्य", "है"] → ~8 tokens |
| **32K** (our Hindi) | Most words whole | ["भारत", "एक", "लोकतांत्रिक", "गणराज्य", "है"] → ~5 tokens |
| **100K** (huge) | Everything is one token | ["भारत", "एक", "लोकतांत्रिक", "गणराज्य", "है"] → ~5 tokens (same, but many unused slots) |

**Key insight:** Beyond a point, increasing vocab doesn't help compression — it just wastes embedding space on rare tokens.

---

### Q48. How does vocab size impact MODEL PERFORMANCE?

#### Impact on Perplexity (how "confused" the model is):

```
Too small vocab (1K):
  → Very long sequences (many tokens per sentence)
  → Model must predict more tokens → more chances to be wrong
  → Higher perplexity
  → Generation is slow (many steps per word)

Sweet spot (16K-32K for our data):
  → Good compression
  → Model predicts meaningful units
  → Lower perplexity
  → Generation produces coherent words

Too large vocab (100K with small data):
  → Many tokens seen only 1-2 times during training
  → Embeddings for rare tokens are random noise
  → Model is uncertain when it encounters these tokens
  → Higher perplexity on rare words
  → Wasted parameters that could've been Transformer layers
```

#### Impact on Generation Quality:

| Vocab Size | Generation behavior |
|---|---|
| Too small | "भ-ा-र-त म-ें ब-ह-ु-त..." — character soup, slow, may not form valid words |
| Right size | "भारत में बहुत सारी भाषाएँ बोली जाती हैं।" — fluent, coherent |
| Too large | Might generate very rare/obscure words it hasn't learned well — "विश्वव्यापीकरणात्मक..." (outputs tokens it barely saw) |

---

### Q49. The fertility connection — why chars/token matters

**Fertility = average characters per token**

```
Hindi (32K vocab):   ~3-4 chars/token
Bhojpuri (16K vocab): ~2-3 chars/token
```

**What this means in practice:**

A sentence with 100 characters:
- Hindi: 100/3.5 ≈ **28 tokens** → model processes 28 steps
- Bhojpuri: 100/2.5 ≈ **40 tokens** → model processes 40 steps

**Why Hindi's higher fertility is better:**
1. **Shorter sequences** → fits more text in context window → learns longer patterns
2. **Fewer prediction steps** → less chance of error accumulation during generation
3. **Better compression** → each token carries more meaning → more efficient attention
4. **Faster training** → fewer tokens to process per document

**Why Bhojpuri's fertility is lower:**
- Less training data → BPE learned fewer merges → words split into smaller pieces
- 16K vocab has fewer "slots" → can't store as many full words
- This is EXPECTED and CORRECT — it matches the available data

---

### Q50. The tradeoff visualized

```
        ┌─────────────────────────────────────────────────┐
        │         VOCAB SIZE TRADEOFF                      │
        │                                                  │
        │   Too Small          Sweet Spot       Too Large  │
        │   ◄──────────────────────┼───────────────────►   │
        │                          │                       │
Fertility│  Low (1-2)         Good (3-5)       Same (plateau)
        │                          │                       │
Sequence │  Very long          Short            Same       │
Length   │                          │                       │
        │                          │                       │
Embedding│  Tiny               Moderate         HUGE       │
Cost     │                          │                       │
        │                          │                       │
OOV/UNK │  Zero (char-level)  Near-zero        Near-zero  │
Rate     │                          │                       │
        │                          │                       │
Rare     │  None               Few              MANY       │
Tokens   │  (everything seen)  (all well-trained) (mostly noise)
        │                          │                       │
Model    │  High               LOW              Medium-High│
Perplexity│ (too fragmented)   (sweet spot)     (sparse embeddings)
        └─────────────────────────────────────────────────┘
```

---

### Q51. Why exactly 32K for Hindi and 16K for Bhojpuri?

**Hindi (32K):**
- Corpus: ~500M+ tokens of text
- At 32K vocab: most tokens appear 1000+ times → well-trained embeddings
- Covers: all common words + frequent subwords + morphological suffixes
- Fertility: ~3-4 chars/token → good compression
- If we used 16K: would lose coverage of less-common but important words → more splitting → lower fertility

**Bhojpuri (16K):**
- Corpus: much smaller (low-resource, maybe 10-50M tokens)
- At 16K vocab: tokens appear enough times to learn decent embeddings
- If we used 32K: half the vocabulary would have tokens seen <5 times → garbage embeddings
- 16K keeps every token "well-trained" → better generalization

**Rule of thumb:**
```
Minimum token frequency should be ~100-1000 for good embeddings.
If corpus_size / vocab_size < 100, your vocab is too big.

Hindi:   500M / 32K = 15,000 average occurrences per token ✓ (very good)
Bhojpuri: 30M / 16K = 1,875 average occurrences per token ✓ (acceptable)
Bhojpuri: 30M / 32K = 937 average occurrences per token ✗ (too sparse)
```

---

### Q52. What happens to the model if you get vocab size WRONG?

#### Case 1: Vocab too small for Hindi (say 4K instead of 32K)

```
Problem: "लोकतांत्रिक" → ["ल", "ो", "क", "त", "ां", "त्र", "ि", "क"] (8 tokens)

Consequences:
- Sequences are 3-4x longer → training is 3-4x slower
- Context window: instead of seeing 512 "words", model sees 512 "characters"
  → can't learn sentence-level grammar
- Perplexity: HIGH (hard to predict individual characters)
- Generation: SLOW (8 steps to produce one word)
- Quality: characters might not combine into valid words
```

#### Case 2: Vocab too large for Bhojpuri (say 64K instead of 16K)

```
Problem: Half the vocabulary tokens appeared <5 times in training

Consequences:
- Embedding matrix: [64K × 512] = 33M parameters → BIGGER than entire model budget!
- Most embeddings are near-random (not enough training signal)
- When the model encounters a rare token at inference, it's confused
- Wastes parameters: could've had 2 more Transformer layers instead
- Perplexity: HIGH on rare tokens, okay on common tokens
- Generation: might output tokens that don't make sense together
```

#### Case 3: Just right (our choices)

```
Hindi 32K:    Well-compressed, good fertility, embeddings well-trained
Bhojpuri 16K: Appropriate for data size, no wasted capacity, solid coverage
```

---

### Q53. Vocab size and attention mechanism — the hidden connection

The Transformer's self-attention has complexity O(n²) where n = sequence length.

```
Hindi sentence (100 chars):
  With 32K vocab → ~28 tokens → attention cost: 28² = 784 operations
  With  4K vocab → ~50 tokens → attention cost: 50² = 2500 operations (3.2x more!)

Bhojpuri sentence (100 chars):
  With 16K vocab → ~40 tokens → attention cost: 40² = 1600 operations
  With 32K vocab → ~35 tokens → attention cost: 35² = 1225 operations (not much gain)
  BUT embedding cost increases: 32K vs 16K → 2x embedding parameters
```

**So there's a compute tradeoff:**
- Larger vocab → shorter sequences → cheaper attention → BUT more embedding parameters
- Smaller vocab → longer sequences → expensive attention → BUT smaller embeddings

For a **25M parameter model with limited data**, the sweet spot favors moderate vocabulary.

---

### Q54. Summary table for viva

| Question | Hindi (32K) | Bhojpuri (16K) |
|----------|-------------|----------------|
| Why this size? | Large corpus supports it | Small corpus can't support larger |
| Fertility | ~3-4 chars/token | ~2-3 chars/token |
| Embedding cost | 32K × 512 = 16.4M params | 16K × 512 = 8.2M params |
| Avg token frequency | ~15K occurrences | ~1.8K occurrences |
| Common words | Most are single tokens | Many need 2-3 pieces |
| UNK rate | Near zero | Near zero |
| Sequence length (for 200-char text) | ~55 tokens | ~75 tokens |
| Attention cost ratio | Lower (shorter seqs) | Higher (longer seqs) |
| Generation speed | Faster (fewer steps/word) | Slower (more steps/word) |

**One-liner for viva:** "Vocab size is how many unique pieces the model knows. Too small → long sequences, slow, can't see full words. Too large → wasted parameters on rarely-seen tokens. We pick 32K/16K to match our corpus sizes — every token appears enough to learn a good embedding."

---

## BPE Algorithm — Complete Walkthrough from 10 Simple Sentences

---

### Q55. The corpus: 10 simple Hindi sentences

Let's take this tiny corpus and run BPE by hand:

```
1. राम अच्छा है
2. सीता अच्छी है
3. राम घर जाता है
4. सीता घर जाती है
5. राम का घर बड़ा है
6. सीता का घर छोटा है
7. राम खाना खाता है
8. सीता खाना खाती है
9. राम अच्छा खाना बनाता है
10. सीता अच्छा खाना बनाती है
```

---

### Q56. Step 0 — Split everything into characters (initial vocabulary)

First, split every word into individual characters (this is our starting vocabulary):

```
राम     → र ा म
अच्छा   → अ च ् छ ा
अच्छी   → अ च ् छ ी
है      → ह ै
सीता    → स ी त ा
घर      → घ र
जाता    → ज ा त ा
जाती    → ज ा त ी
का      → क ा
बड़ा    → ब ड ़ ा
छोटा    → छ ो ट ा
खाना    → ख ा न ा
खाता    → ख ा त ा
खाती    → ख ा त ी
बनाता   → ब न ा त ा
बनाती   → ब न ा त ी
```

**Initial vocabulary (all unique characters):**
```
{ र, ा, म, अ, च, ्, छ, ी, ह, ै, स, त, घ, ज, क, ब, ड, ़, ो, ट, ख, न }
= 22 unique characters
```

---

### Q57. Step 1 — Count all adjacent pairs

Count how many times each character pair appears across the ENTIRE corpus:

```
Pair        Count   (where it appears)
─────────────────────────────────────────────
त + ा        9     (जाता, खाता, बनाता, सीता — multiple sentences)
ा + त        5     (जाता, खाता, बनाता — in the middle of words)
ख + ा        4     (खाना×4 + खाता×2 + खाती×2 = appears in sentences 7-10)
ह + ै        10    (है appears in ALL 10 sentences)
र + ा        4     (राम×5 sentences)
... (many more pairs)
```

**Most frequent pair: "ह" + "ै" = 10 times** (because "है" is in every sentence)

---

### Q58. Step 1 — First merge: ह + ै → है

**Merge:** Replace all "ह ै" with new token "है"

```
Before: ह ै (2 tokens)
After:  है (1 token)
```

**Updated vocabulary:** { र, ा, म, अ, च, ्, छ, ी, **है**, स, त, घ, ज, क, ब, ड, ़, ो, ट, ख, न } = 22 + 1 = **23 tokens**

**Corpus is now:**
```
1. र ा म   अ च ् छ ा   है
2. स ी त ा   अ च ् छ ी   है
3. र ा म   घ र   ज ा त ा   है
4. स ी त ा   घ र   ज ा त ी   है
...
```

---

### Q59. Step 2 — Recount pairs, merge next most frequent

**New counts (after first merge):**
```
Pair        Count
─────────────────
त + ा        9    ← WINNER
ा + म        5
र + ा        5
... 
```

**Merge:** "त" + "ा" → "ता"

**Updated vocabulary:** 24 tokens (added "ता")

**Corpus now:**
```
1. र ा म   अ च ् छ ा   है
2. स ी ता   अ च ् छ ी   है
3. र ा म   घ र   ज ा ता   है
4. स ी ता   घ र   ज ा त ी   है     ← "जाती" = ज ा त ी (NOT "ता" because it's त+ी here)
5. र ा म   क ा   घ र   ब ड ़ ा   है
7. र ा म   ख ा न ा   ख ा ता   है
...
```

**Important:** "ता" only merges where "त" is followed by "ा", not "त"+"ी" (that's a different pair).

---

### Q60. Step 3 — Next merge: र + ा → रा

**Counts after step 2:**
```
Pair        Count
─────────────────
र + ा        5    ← (from राम appearing 5 times)
ख + ा        4
ज + ा        4
...
```

**Merge:** "र" + "ा" → "रा"

**Vocabulary:** 25 tokens

**Corpus now:**
```
1. रा म   अ च ् छ ा   है
2. स ी ता   अ च ् छ ी   है
3. रा म   घ र   ज ा ता   है
...
```

---

### Q61. Steps 4-10 — Continuing merges

| Step | Merge | New token | Why (frequency) |
|------|-------|-----------|-----------------|
| 4 | ज + ा → जा | जा | "जाता/जाती" in 2 sentences |
| 5 | ख + ा → खा | खा | "खाना/खाता/खाती" in 4 sentences |
| 6 | रा + म → राम | राम | "राम" in 5 sentences |
| 7 | अ + च → अच | अच | "अच्छा/अच्छी" in 4 sentences |
| 8 | अच + ् → अच् | अच् | continuing the cluster |
| 9 | अच् + छ → अच्छ | अच्छ | |
| 10 | अच्छ + ा → अच्छा | अच्छा | "अच्छा" in 3 sentences |
| 11 | स + ी → सी | सी | "सीता" in 5 sentences |
| 12 | सी + ता → सीता | सीता | full word! |
| 13 | खा + ना → खाना | खाना | "खाना" in 4 sentences |
| 14 | खा + ता → खाता | खाता | "खाता" in 2 sentences |
| 15 | खा + त → खात | खात | for "खाती" |
| 16 | जा + ता → जाता | जाता | full word! |
| 17 | क + ा → का | का | "का" in 2 sentences |
| 18 | घ + र → घर | घर | "घर" in 4 sentences |

---

### Q62. After 18 merges — what does the corpus look like?

```
1. राम   अच्छा   है
2. सीता   अच्छ ी   है
3. राम   घर   जाता   है
4. सीता   घर   जा त ी   है
5. राम   का   घर   ब ड ़ ा   है
6. सीता   का   घर   छ ो ट ा   है
7. राम   खाना   खाता   है
8. सीता   खाना   खात ी   है
9. राम   अच्छा   खाना   ब न ा ता   है
10. सीता   अच्छा   खाना   ब न ा त ी   है
```

**Observations:**
- Common words ("राम", "सीता", "है", "घर", "खाना", "जाता", "खाता", "का") → single tokens
- Less common words ("बड़ा", "छोटा", "बनाता") → still partially split
- Feminine forms ("जाती", "खाती", "बनाती") → split as stem + "ी" (because masculine "ता" was more frequent and merged first)

---

### Q63. Key insights from this walkthrough

**1. Frequency drives everything:**
- "है" merged first (10 occurrences) — most common word
- "राम" and "सीता" merged early (5 occurrences each)
- "बड़ा" still split (appeared only once)

**2. BPE discovers morphology:**
```
खाना  → "खा" + "ना"   (eat + infinitive marker)
खाता  → "खा" + "ता"   (eat + masculine present)
खाती  → "खा" + "ती"   (eat + feminine present)
          ↑ shared stem!
```
BPE learned that "खा" is a reusable piece — this is EXACTLY what morphological analysis would tell you.

**3. Masculine forms merge before feminine:**
- "ता" (masculine) appears more often → merges first
- "ती" (feminine) merges later or stays as "त" + "ी"
- This is because our corpus has equal male/female sentences, but "ता" also appears in "जाता", "खाता", "बनाता" — 3 different words

**4. Common postpositions become single tokens:**
- "का", "है" → single tokens immediately
- In real Hindi corpus: "में", "को", "से", "के", "पर" would all become early single tokens

**5. Rare words degrade gracefully:**
- "बनाती" → "ब" + "न" + "ा" + "त" + "ी" (rare word, still represented)
- Never becomes [UNK] — BPE can always fall back to characters

---

### Q64. How encoding works AFTER training (at inference time)

Once BPE is trained (merges are learned), encoding a NEW sentence uses the merge list in order:

**New sentence:** "राम अच्छा खाना खाता है"

```
Start:    र ा म   अ च ् छ ा   ख ा न ा   ख ा त ा   ह ै

Apply merge 1 (ह+ै→है):
          र ा म   अ च ् छ ा   ख ा न ा   ख ा त ा   है

Apply merge 2 (त+ा→ता):
          र ा म   अ च ् छ ा   ख ा न ा   ख ा ता   है

Apply merge 3 (र+ा→रा):
          रा म   अ च ् छ ा   ख ा न ा   ख ा ता   है

Apply merge 5 (ख+ा→खा):
          रा म   अ च ् छ ा   खा न ा   खा ता   है

Apply merge 6 (रा+म→राम):
          राम   अ च ् छ ा   खा न ा   खा ता   है

Apply merge 10 (अच्छ+ा→अच्छा):
          राम   अच्छा   खा न ा   खा ता   है

Apply merge 13 (खा+ना→खाना):
          राम   अच्छा   खाना   खा ता   है

Apply merge 14 (खा+ता→खाता):
          राम   अच्छा   खाना   खाता   है

DONE! Final: ["राम", "अच्छा", "खाना", "खाता", "है"] → 5 tokens
```

---

### Q65. What about a word BPE has NEVER seen?

**New word:** "पकाता" (cooks) — never in our 10-sentence corpus

```
Start:    प क ा त ा

Apply merge 2 (त+ा→ता):
          प क ा ता

No more applicable merges! (प, क were never merged with anything)

Final: ["प", "क", "ा", "ता"] → 4 tokens
```

**Notice:** BPE still uses "ता" (a known suffix) — it recognizes the masculine present tense marker even in an unseen word! The model can then learn: "anything ending in ता is probably masculine present tense."

---

### Q66. Complete merge table — your "vocabulary file"

This is what gets saved to `hindi/tokenizer/tokenizer_hindi.json`:

```json
{
  "merges": [
    "ह ै",       // merge 1: priority 1 (applied first)
    "त ा",       // merge 2
    "र ा",       // merge 3
    "ज ा",       // merge 4
    "ख ा",       // merge 5
    "रा म",      // merge 6
    "अ च",       // merge 7
    "अच ्",      // merge 8
    "अच् छ",    // merge 9
    "अच्छ ा",   // merge 10
    "स ी",       // merge 11
    "सी ता",     // merge 12
    "खा ना",     // merge 13
    "खा ता",     // merge 14
    "जा ता",     // merge 16
    "क ा",       // merge 17
    "घ र",       // merge 18
    // ... up to 32,000 tokens for Hindi
  ],
  "vocab": {
    "[PAD]": 0, "[UNK]": 1, "[BOS]": 2, "[EOS]": 3,
    "र": 4, "ा": 5, "म": 6, "अ": 7, ...  // base characters
    "है": 26, "ता": 27, "रा": 28, ...      // merged tokens
    "राम": 35, "सीता": 36, "खाना": 37, ... // full words
  }
}
```

---

### Q67. Summary: BPE in one picture

```
TRAINING (learn the merges):
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Corpus → Split to chars → Count pairs → Merge top pair → Repeat
                              ↑                              │
                              └──────────────────────────────┘
                              (until vocab_size reached)

OUTPUT: ordered list of merges + final vocabulary


INFERENCE (use the merges):
━━━━━━━━━━━━━━━━━━━━━━━━━━━
New text → Split to chars → Apply merges in order → Token IDs
                                                        │
                                                        ↓
                                               Feed to model
```

**Key point:** Training is SLOW (scan entire corpus repeatedly). Inference is FAST (just apply merge rules in order).

---

### Q68. Why this matters for your viva — one paragraph answer

> "BPE works by starting with individual characters and repeatedly merging the most frequent adjacent pair. I showed this with 10 Hindi sentences: 'है' merged first because it appears everywhere, then common suffixes like 'ता' merged, then full words like 'राम' and 'सीता'. After just 18 merges, most common words became single tokens while rare words stayed split but still representable. The key insight is that BPE automatically discovers Hindi morphology — it learns that 'खा' is a stem shared between 'खाना', 'खाता', 'खाती' without any linguistic rules. This is why it's perfect for Hindi: the frequency-based merging naturally captures postpositions, verb stems, and suffixes."

---

## General / Cross-Phase Questions

---

### Q21. Why two separate models? Why not one multilingual model?

**Assignment requirement** — each language must be fully independent (no shared data, tokenizer, vocabulary, or weights).

**Pedagogical reason:** Forces you to understand how data quantity affects every aspect — vocabulary quality, perplexity, generation fluency. A multilingual model would mask these differences via cross-lingual transfer.

---

### Q22. Why both languages use Devanagari?

**Controlled comparison.** When both languages share the same script:
- Preprocessing logic is identical
- Differences in tokenizer quality are purely due to DATA QUANTITY, not script complexity
- Directly comparable fertility, UNK rates, and generation quality

---

### Q23. What is a decoder-only Transformer? (Preview for Phase 2)

A decoder-only model (like GPT) uses:
- **Causal (masked) self-attention** — each token can only attend to previous tokens
- **Autoregressive generation** — predicts one token at a time, left to right
- No encoder — trained purely on language modeling (predict next token)

This is what your tokenized text feeds into in Phase 2.

---

*Last updated: Phase 1 — Tokenization deep-dive added (16 Aug 2026)*

---

## Bhojpuri Preprocessing — Run Log (18 Aug 2026)

### Script
`lma-project/bhojpuri/preprocess_bhojpuri.py`
Settings: `MIN_CHARS=30`, `MIN_DEVANAGARI=0.25`, `MAX_TOP_WORD=0.50`, `SEED=42`, split `98/1/1`

### Source Files (14 files, 883 MB total)

| File | Size | Raw docs | Kept | Strategy |
|---|---|---|---|---|
| bhojpuri_alpaca_satyamdev.txt | 88.8 MB | 93,707 | 90,533 | paragraph |
| bhojpuri_corpus_satyam.txt | 223.6 MB | 358,578 | 312,461 | line |
| bhojpuri_karya.txt | 0.2 MB | 2,249 | 94 | paragraph |
| bhojpuri_saillab.txt | 295.1 MB | 181,065 | 41,571 | paragraph |
| bhojpuri_translation.txt | 2.0 MB | 21,770 | 814 | paragraph |
| bhojpuri_xnli.txt | 1.9 MB | 9,923 | 5,955 | paragraph |
| fineweb2_bho.txt | 88.1 MB | 18,467 | 14,086 | line |
| glot500_bih_deva.txt | 11.7 MB | 29,161 | 17,633 | paragraph |
| kumarmanish_bho.txt | 22.6 MB | 9,230 | 600 | line |
| madlad_bho.txt | 119.5 MB | 17,736 | 13,614 | line |
| wikipedia_bh.txt | 14.4 MB | 45,042 | 10,907 | paragraph |
| manual_bhojpuri.txt | 0.6 MB | 1,115 | 824 | line |
| manual_bhojpuri_extra.txt | 6.8 MB | 1,524 | 622 | paragraph |
| manual_bhojpuri_social.txt | 6.3 MB | 9,861 | 7,543 | paragraph |

### Filtering Summary

| Stage | Count |
|---|---|
| Total raw docs | 799,428 |
| Skipped (too short) | 83,125 |
| Skipped (non-Devanagari) | 137,531 |
| Skipped (repetitive) | 34 |
| Removed (duplicates) | 61,481 |
| **Kept unique** | **517,257** |

### Output Splits

| Split | Docs | Chars |
|---|---|---|
| train.txt | 506,911 | 325,012,891 |
| val.txt | 5,172 | 2,703,922 |
| test.txt | 5,174 | 2,935,833 |
| **Total** | **517,257** | **330,652,646** |

Estimated tokens (at 3.5 chars/token): **~94.5M tokens**

### Notes
- Low-resource language — only 883 MB raw vs 17 GB for Hindi
- `bhojpuri_corpus_satyam.txt` uses line-level splitting (dense format, no paragraph breaks)
- `bhojpuri_karya.txt` has very low pass rate (94/2249 = 4%) — mostly non-Devanagari content
- Manual data: 824 + 622 + 7,543 = **8,989 docs** (~1.7% of total — below 20% target)
- ~94.5M tokens is below the 500M target; Bhojpuri is a genuinely low-resource language

---

*Last updated: Phase 1 — Bhojpuri preprocessing run added (18 Aug 2026)*
