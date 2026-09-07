# Evaluation Metrics — In-Detail Worked Examples

**Language Models and Agents (Monsoon 2026)**
All metric functions live in `scripts/evaluate.py`.
Every example is computed by hand so every line of the function is visible.

---

## Table of Contents

1. [Perplexity (PPL)](#1-perplexity-ppl)
2. [Bits-per-Byte (BPB)](#2-bits-per-byte-bpb)
3. [BLEU-4](#3-bleu-4)
4. [chrF](#4-chrf)
5. [ROUGE-L](#5-rouge-l)
6. [Distinct-n](#6-distinct-n)
7. [Repetition Rate](#7-repetition-rate)
8. [Attention Entropy](#8-attention-entropy)
9. [Mean Attention Distance](#9-mean-attention-distance)
10. [All Metrics Together — One Mini Run](#10-all-metrics-together--one-mini-run)

---

## 1. Perplexity (PPL)

### Function

```python
def compute_perplexity(model, val_loader, device, max_batches=200):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches: break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            total += loss.item()
            n += 1
    return math.exp(total / max(n, 1))
```

### What it measures

How "surprised" the model is by the validation set on average.
`loss` here is cross-entropy in **nats** (natural log base).
`PPL = exp(mean CE loss)` — lower is better.

### Manual calculation

Say we run 3 batches and the model returns these CE losses:

```
batch 0: loss = 6.00
batch 1: loss = 5.80
batch 2: loss = 6.20

mean CE = (6.00 + 5.80 + 6.20) / 3
        = 18.00 / 3
        = 6.000 nats

PPL = exp(6.000)
    = e^6.000
    = 403.4
```

### Intuition

- `PPL = V` means the model is as confused as random guessing over vocabulary of size V.
  - Random on vocab=32000 → PPL = 32,000
  - Random on vocab=16000 → PPL = 16,000
- `PPL = 1` would be a perfect model (zero loss).
- At our CPU 500-step checkpoint: `PPL = exp(6.9912) = 1086.99`
- Expected after full Colab training: `PPL ≈ 30–80`

### Why PPL is vocabulary-dependent

If Model H (vocab=32K) and Model L (vocab=16K) both score PPL=200, Model L is actually doing worse in absolute terms — it only had 16K options per step, not 32K. This is why BPB is used for cross-model comparison.

---

## 2. Bits-per-Byte (BPB)

### Function

```python
def compute_bpb(model, val_loader, tokenizer, device, max_batches=200):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches: break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            total += loss.item()
            n += 1
    avg_ce_nats = total / max(n, 1)
    fertility = 4.091 if tokenizer.vocab_size == 32000 else 3.901
    avg_bytes_per_token = fertility * 3.0
    return avg_ce_nats * math.log2(math.e) / avg_bytes_per_token
```

### What it measures

Information content the model needs per **byte** of raw text.
Normalises PPL by tokenizer fertility so different-vocab models are comparable.
`BPB < 1.0` means the model compresses better than a naive byte-level baseline.

### Three constants explained

**`math.log2(math.e) = log₂(e) ≈ 1.4427`**
Converts from nats (natural log) to bits (log base 2):
```
1 nat = log₂(e) bits = 1.4427 bits
```

**`fertility = 4.091` (Hindi) / `3.901` (Bhojpuri)**
Average number of Unicode characters per token in the respective sp_bpe tokenizer.
Measured empirically on the training corpus.
Example: the word "भारत" (4 chars) might tokenize to 1 token → fertility contribution = 4.

**`avg_bytes_per_token = fertility × 3.0`**
Each Devanagari character uses exactly 3 UTF-8 bytes (Unicode block U+0900–U+097F, all 3-byte encodings).
```
Hindi:    4.091 chars/token × 3 bytes/char = 12.273 bytes/token
Bhojpuri: 3.901 chars/token × 3 bytes/char = 11.703 bytes/token
```

### Manual calculation

Using Hindi model, `avg_ce_nats = 6.9912` (our CPU run):

```
fertility          = 4.091
bytes_per_token    = 4.091 × 3.0 = 12.273

BPB = avg_ce_nats × log₂(e) / bytes_per_token
    = 6.9912 × 1.4427 / 12.273
    = 10.083 / 12.273
    = 0.8218
```

### Comparison table

| avg_ce | PPL | BPB | Interpretation |
|--------|-----|-----|----------------|
| 10.37 (random init, 32K vocab) | 32,000 | 1.218 | Worse than byte-level |
| 6.99 (500 steps, CPU) | 1,087 | 0.822 | Better than byte-level |
| 4.00 (expected ~10K steps) | 54.6 | 0.470 | Good compression |
| 2.50 (well-trained) | 12.2 | 0.294 | Excellent compression |

BPB = 1.0 is the "random byte model" boundary — crossing below it means the model has learned real structure.

---

## 3. BLEU-4

### Function

```python
def compute_bleu(references, hypotheses, max_n=4):
    clipped = collections.Counter()
    hyp_total, ref_total = 0, 0

    for ref, hyp in zip(references, hypotheses):
        r = ref.split()
        h = hyp.split()
        hyp_total += len(h)
        ref_total += len(r)
        for n in range(1, max_n + 1):
            rc = collections.Counter(_ngrams(r, n))
            hc = collections.Counter(_ngrams(h, n))
            for gram, cnt in hc.items():
                clipped[n] += min(cnt, rc.get(gram, 0))

    bp = 1.0 if hyp_total >= ref_total else math.exp(1 - ref_total / hyp_total)
    log_bleu = 0.0
    for n in range(1, max_n + 1):
        denom = sum(len(_ngrams(h.split(), n)) for h in hypotheses)
        if denom == 0 or clipped[n] == 0:
            return 0.0
        log_bleu += math.log(clipped[n] / denom) / max_n
    return bp * math.exp(log_bleu) * 100.0
```

### Helper

```python
def _ngrams(seq, n):
    return [tuple(seq[i:i+n]) for i in range(len(seq) - n + 1)]
```

### What it measures

How many n-grams (up to 4-grams) in the hypothesis appear in the reference, with clipping to prevent gaming by repetition.
Range: 0–100. Higher is better.

### Manual calculation — one reference, one hypothesis

```
reference = "the cat sat on the mat"
hypothesis = "the cat sat on a mat"

r = ["the","cat","sat","on","the","mat"]   len=6
h = ["the","cat","sat","on","a","mat"]     len=6
```

**Unigrams (n=1):**
```
rc = {the:2, cat:1, sat:1, on:1, mat:1}
hc = {the:1, cat:1, sat:1, on:1, a:1, mat:1}

clipped matches:
  "the": min(hc[the]=1, rc[the]=2) = 1
  "cat": min(1, 1) = 1
  "sat": min(1, 1) = 1
  "on":  min(1, 1) = 1
  "a":   min(1, rc.get("a",0)=0) = 0   ← "a" not in reference
  "mat": min(1, 1) = 1

clipped[1] = 1+1+1+1+0+1 = 5
denom[1]   = len(h) = 6
precision_1 = 5/6 = 0.833
```

**Bigrams (n=2):**
```
r_bigrams = [(the,cat),(cat,sat),(sat,on),(on,the),(the,mat)]
h_bigrams = [(the,cat),(cat,sat),(sat,on),(on,a),(a,mat)]

rc = {(the,cat):1,(cat,sat):1,(sat,on):1,(on,the):1,(the,mat):1}
hc = {(the,cat):1,(cat,sat):1,(sat,on):1,(on,a):1,(a,mat):1}

clipped matches:
  (the,cat): min(1,1) = 1
  (cat,sat): min(1,1) = 1
  (sat,on):  min(1,1) = 1
  (on,a):    min(1,0) = 0   ← not in reference
  (a,mat):   min(1,0) = 0   ← not in reference

clipped[2] = 3
denom[2]   = len(h)-1 = 5
precision_2 = 3/5 = 0.600
```

**Trigrams (n=3):**
```
r_trigrams = [(the,cat,sat),(cat,sat,on),(sat,on,the),(on,the,mat)]
h_trigrams = [(the,cat,sat),(cat,sat,on),(sat,on,a),(on,a,mat)]

clipped matches:
  (the,cat,sat): 1
  (cat,sat,on):  1
  (sat,on,a):    0
  (on,a,mat):    0

clipped[3] = 2
denom[3]   = len(h)-2 = 4
precision_3 = 2/4 = 0.500
```

**4-grams (n=4):**
```
r_4grams = [(the,cat,sat,on),(cat,sat,on,the),(sat,on,the,mat)]
h_4grams = [(the,cat,sat,on),(cat,sat,on,a),(sat,on,a,mat)]

clipped matches:
  (the,cat,sat,on): 1
  (cat,sat,on,a):   0
  (sat,on,a,mat):   0

clipped[4] = 1
denom[4]   = len(h)-3 = 3
precision_4 = 1/3 = 0.333
```

**Brevity Penalty:**
```
hyp_total = 6,  ref_total = 6
BP = 1.0  (hypothesis not shorter than reference)
```

**Final BLEU-4:**
```
log_BLEU = (1/4) × [log(0.833) + log(0.600) + log(0.500) + log(0.333)]
         = (1/4) × [-0.183    + (-0.511)   + (-0.693)   + (-1.099)  ]
         = (1/4) × (-2.486)
         = -0.6215

BLEU-4 = BP × exp(log_BLEU) × 100
       = 1.0 × exp(-0.6215) × 100
       = 1.0 × 0.537 × 100
       = 53.7
```

### Why BLEU-4 = 0 in our generation evaluation

In open-ended generation, the hypothesis is a model continuation and the reference is the actual next sentence in the corpus — a single specific continuation out of infinite possibilities. Even a good model generating fluent Hindi will produce 0 matching 4-grams with one specific reference sentence. BLEU-4 is meaningful only when:
- Multiple references are available, or
- The task is constrained (translation, summarization)

Our BLEU-4 = 0.00 at 500 steps is expected and not a sign of bad generation.

---

## 4. chrF

### Function

```python
def compute_chrf(references, hypotheses, n=6, beta=2.0):
    total = 0.0
    for ref, hyp in zip(references, hypotheses):
        rc = set(_ngrams(list(ref), n))
        hc = set(_ngrams(list(hyp), n))
        if not rc or not hc: continue
        prec = len(rc & hc) / len(hc)
        rec  = len(rc & hc) / len(rc)
        if prec + rec == 0: continue
        f = (1 + beta**2) * prec * rec / (beta**2 * prec + rec)
        total += f
    return (total / len(references)) * 100.0
```

### What it measures

Overlap of **character 6-grams** between reference and hypothesis.
Uses F-score weighted toward recall (`beta=2` means recall counts 4× more than precision).
Range: 0–100. Better for morphologically rich scripts like Devanagari.

### Manual calculation

```
reference = "भारत"
hypothesis = "भारती"

Convert to character lists:
ref_chars = ['भ','ा','र','त']
hyp_chars = ['भ','ा','र','त','ी']
```

With `n=6`, both strings are shorter than 6 chars — no 6-grams exist, both sets are empty → function skips (`if not rc or not hc: continue`).

Use `n=2` for this short example:

```
ref 2-grams = set({('भ','ा'), ('ा','र'), ('र','त')})               ← 3 unique
hyp 2-grams = set({('भ','ा'), ('ा','र'), ('र','त'), ('त','ी')})    ← 4 unique

intersection = {('भ','ा'), ('ा','र'), ('र','त')}  ← 3 matching

precision = |intersection| / |hc| = 3 / 4 = 0.750
recall    = |intersection| / |rc| = 3 / 3 = 1.000

beta = 2.0,  beta² = 4.0

F = (1 + 4) × 0.750 × 1.000 / (4 × 0.750 + 1.000)
  = 5 × 0.750 / (3.000 + 1.000)
  = 3.750 / 4.000
  = 0.9375

chrF (single pair) = 0.9375 × 100 = 93.75
```

### Why recall-weighted (beta=2)?

In generation evaluation, recall = "how much of the reference does the hypothesis cover?". Precision = "how much of the hypothesis matches the reference?". We penalise missing reference content (low recall) more than generating extra content (low precision). A hypothesis that says more than the reference is less bad than one that says less.

### Why character n-grams for Devanagari?

Word "जाएगा" (future tense) partially matches "जाना" (infinitive) — they share the prefix "जा". Word-level BLEU gives 0 for this pair. Character 2-grams give credit for ('ज','ा') overlap. Morphological variants of the same root score non-zero on chrF but zero on BLEU.

---

## 5. ROUGE-L

### Functions

```python
def _lcs(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(2)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i%2][j] = dp[(i-1)%2][j-1]+1 if a[i-1]==b[j-1] \
                         else max(dp[(i-1)%2][j], dp[i%2][j-1])
    return dp[m%2][n]

def compute_rouge_l(references, hypotheses):
    total = 0.0
    for ref, hyp in zip(references, hypotheses):
        r, h = ref.split(), hyp.split()
        lcs = _lcs(r, h)
        if lcs == 0: continue
        p   = lcs / len(h)
        rec = lcs / len(r)
        f   = 2 * p * rec / (p + rec)
        total += f
    return (total / len(references)) * 100.0
```

### What it measures

Length of the **Longest Common Subsequence (LCS)** of words between reference and hypothesis.
Unlike BLEU which needs contiguous n-grams, LCS allows gaps — it finds the longest matching word sequence in order, even with other words in between.
Range: 0–100. Higher is better.

### LCS algorithm — the rolling 2-row DP

The `_lcs` function uses only 2 rows of the DP table at a time (`dp[0]` and `dp[1]`), alternating with `i%2`. This gives `O(n)` space instead of `O(m×n)`.

**Recurrence:**
```
dp[i][j] = dp[i-1][j-1] + 1   if a[i-1] == b[j-1]   (characters match)
           max(dp[i-1][j],      otherwise              (take best of skip-a or skip-b)
               dp[i][j-1])
```

### Manual LCS calculation

```
reference = ["the", "cat", "sat", "on", "the", "mat"]   → r (m=6)
hypothesis = ["a",   "cat", "sat", "on", "a",   "mat"]  → h (n=6)
```

Build DP table (showing full table for clarity):

```
        ""   a    cat  sat  on   a    mat
   ""  [ 0    0    0    0    0    0    0  ]
  the  [ 0    0    0    0    0    0    0  ]
  cat  [ 0    0    1    1    1    1    1  ]
  sat  [ 0    0    1    2    2    2    2  ]
  on   [ 0    0    1    2    3    3    3  ]
  the  [ 0    0    1    2    3    3    3  ]
  mat  [ 0    0    1    2    3    3    4  ]

LCS = dp[6][6] = 4
Matching subsequence: cat, sat, on, mat
```

The "rolling 2-row" version only keeps the current and previous row, saving memory.

**ROUGE-L F-score:**
```
lcs = 4
p   = lcs / len(h) = 4/6 = 0.667
rec = lcs / len(r) = 4/6 = 0.667

F = 2 × 0.667 × 0.667 / (0.667 + 0.667)
  = 2 × 0.445 / 1.334
  = 0.890 / 1.334
  = 0.667

ROUGE-L = 0.667 × 100 = 66.7
```

### BLEU vs ROUGE-L: key difference

BLEU requires contiguous n-grams. ROUGE-L allows gaps.

```
ref: "cat sat on mat"
hyp: "cat EXTRA sat WORDS on mat"

BLEU-2: (cat sat) matches, (sat on) matches, (on mat) matches → high score
        but (sat EXTRA) doesn't match, etc. → actually mixed score

ROUGE-L: LCS = [cat, sat, on, mat] = 4  (ignores the EXTRA/WORDS)
         P = 4/6 = 0.667,  R = 4/4 = 1.0  → F = 0.800
```

ROUGE-L is more lenient — it rewards getting the right content in the right order, even with noise in between.

---

## 6. Distinct-n

### Function

```python
def distinct_n(token_id_lists, n):
    all_ng = []
    for ids in token_id_lists:
        all_ng.extend(_ngrams(ids, n))
    if not all_ng:
        return 0.0
    return len(set(all_ng)) / len(all_ng)
```

### What it measures

Lexical diversity of generated text.
```
Distinct-n = unique n-grams / total n-grams   (across all generated sequences)
```
Range: 0 (every n-gram is the same) to 1 (every n-gram is unique).

### Manual calculation

Say the model generates 3 sequences of token IDs:

```
seq0 = [5, 10, 5, 10, 5]      ← very repetitive
seq1 = [3, 7, 2, 9, 1]        ← all unique
seq2 = [5, 7, 5, 11, 3]       ← mixed
```

**Distinct-1 (unigrams):**
```
all unigrams from seq0: [(5,),(10,),(5,),(10,),(5,)]         = 5 total
all unigrams from seq1: [(3,),(7,),(2,),(9,),(1,)]           = 5 total
all unigrams from seq2: [(5,),(7,),(5,),(11,),(3,)]          = 5 total

total n-grams = 15
unique = set({(5,),(10,),(3,),(7,),(2,),(9,),(1,),(11,)}) = 8 unique

Distinct-1 = 8/15 = 0.533
```

**Distinct-2 (bigrams):**
```
bigrams from seq0: [(5,10),(10,5),(5,10),(10,5)]     = 4 total, 2 unique
bigrams from seq1: [(3,7),(7,2),(2,9),(9,1)]          = 4 total, 4 unique
bigrams from seq2: [(5,7),(7,5),(5,11),(11,3)]        = 4 total, 4 unique

total = 12
unique = {(5,10),(10,5),(3,7),(7,2),(2,9),(9,1),(5,7),(7,5),(5,11),(11,3)} = 10

Distinct-2 = 10/12 = 0.833
```

### Interpreting the values

| Distinct-1 | Distinct-2 | Model state |
|------------|------------|-------------|
| < 0.1 | < 0.2 | Severe repetition — model stuck in loop |
| 0.1–0.3 | 0.3–0.5 | Undertrained — uses only frequent tokens |
| 0.5–0.8 | 0.8–1.0 | Healthy diversity |
| > 0.9 | ≈ 1.0 | High temperature or very diverse output |

From our CPU run at temp=0.5: Distinct-1=0.171, Distinct-2=0.533 — low diversity, typical of an undertrained model that repeats the most common tokens (like "एक", "के").

---

## 7. Repetition Rate

### Function

```python
def repetition_rate(token_ids, n=4):
    if len(token_ids) < n:
        return 0.0
    counts = collections.Counter(_ngrams(token_ids, n))
    repeated = sum(1 for c in counts.values() if c > 1)
    return repeated / len(counts) if counts else 0.0
```

### What it measures

```
rep_n = count(unique n-grams that appear more than once) / count(all unique n-grams)
```

Unlike Distinct-n (which measures ratio of unique to total), Repetition Rate measures what fraction of the **vocabulary of n-grams used** appears more than once.

### Manual calculation

```
token_ids = [5, 10, 3, 5, 10, 7, 5, 10, 3]    (n=4)

4-grams:
  (5,10,3,5)
  (10,3,5,10)
  (3,5,10,7)
  (5,10,7,5)
  (10,7,5,10)
  (7,5,10,3)

counts = {
  (5,10,3,5):  1,
  (10,3,5,10): 1,
  (3,5,10,7):  1,
  (5,10,7,5):  1,
  (10,7,5,10): 1,
  (7,5,10,3):  1,
}

repeated = 0   (none appear more than once)
rep_4    = 0 / 6 = 0.0
```

Now a more repetitive sequence:
```
token_ids = [5, 10, 3, 7, 5, 10, 3, 7, 5, 10, 3, 7]

4-grams:
  (5,10,3,7)  — appears 3 times
  (10,3,7,5)  — appears 2 times
  (3,7,5,10)  — appears 2 times
  (7,5,10,3)  — appears 2 times

counts = {(5,10,3,7):3, (10,3,7,5):2, (3,7,5,10):2, (7,5,10,3):2}
unique n-grams = 4
repeated (count > 1) = 4   (all four appear more than once)

rep_4 = 4/4 = 1.0   ← fully repetitive
```

### Distinct-n vs Repetition Rate

| Metric | Numerator | Denominator | Sensitive to |
|--------|-----------|-------------|-------------|
| Distinct-n | unique n-grams | **total** n-grams | How much of generated text is repeated |
| rep_n | unique n-grams with count>1 | **unique** n-grams | What fraction of the n-gram vocabulary repeats |

A short sequence with 10 tokens can have Distinct-4=1.0 (all 7 4-grams unique) but rep_4=0 as well. A long repetitive sequence will have low Distinct-4 AND high rep_4.

---

## 8. Attention Entropy

### Function

```python
def attention_entropy(attn_weights_list):
    n_layers = len(attn_weights_list)
    n_heads  = attn_weights_list[0].shape[1]
    result   = np.zeros((n_layers, n_heads))
    eps = 1e-9
    for li, attn in enumerate(attn_weights_list):
        a = attn.float().cpu().numpy()       # (B, h, T, T)
        h_vals = -(a * np.log(a + eps)).sum(axis=-1)   # (B, h, T)
        result[li] = h_vals.mean(axis=(0, 2))
    return result
```

### What it measures

Shannon entropy of the attention distribution per head per layer.

```
H(attn_row) = -Σ_j  a[i,j] × log(a[i,j])
```

- **High entropy** → attention is diffuse/uniform (attends everywhere equally)
- **Low entropy** → attention is sharp/focused (attends to one or two positions)
- Units: nats (natural log)

### Manual calculation

Using our toy example: token 2, head 0, attention weights = `[0.248, 0.504, 0.248]`

```
H = -( 0.248×log(0.248) + 0.504×log(0.504) + 0.248×log(0.248) )
  = -( 0.248×(-1.397)   + 0.504×(-0.686)   + 0.248×(-1.397)  )
  = -( -0.347            + (-0.345)          + (-0.347)        )
  = -( -1.039 )
  = 1.039 nats
```

Compare to:
```
Uniform over 3 positions: [0.333, 0.333, 0.333]
H = -(3 × 0.333 × log(0.333))
  = -(3 × 0.333 × (-1.099))
  = -(−1.099)
  = 1.099 nats   ← maximum entropy for T=3

Peaked: [0.98, 0.01, 0.01]
H = -(0.98×log(0.98) + 0.01×log(0.01) + 0.01×log(0.01))
  = -(0.98×(-0.020) + 0.01×(-4.605) + 0.01×(-4.605))
  = -(-0.020 - 0.046 - 0.046)
  = 0.112 nats   ← nearly zero — very sharp
```

### The `eps = 1e-9` term

`log(0)` is undefined (-inf). Future positions have attention weight exactly 0 after the causal mask. Without `eps`, `-0 × log(0)` = `0 × (-inf)` = NaN. Adding `eps=1e-9` makes it `-1e-9 × log(1e-9) = 1e-9 × 20.7 ≈ 2e-8` — negligibly small but defined.

### The `.mean(axis=(0, 2))` line

`h_vals` has shape `(B, h, T)` — entropy computed per batch item, per head, per query position.
`.mean(axis=(0,2))` averages over batch (axis 0) and query positions (axis 2), leaving shape `(h,)` — one entropy value per head.
This is then stored in `result[li]` — one row per layer, one column per head.

### Interpreting real values from our CPU run

```
Layer 2, Head 0: entropy = 1.043 nats   ← lowest, most focused
Layer 5, Head 0: entropy = 1.609 nats   ← highest, most diffuse
Max possible for T=50 query positions: log(50) ≈ 3.91 nats
```

At 500 steps all heads are still relatively high-entropy (1.0–1.6) — the model hasn't yet learned to focus sharply. After full training, expect some heads to drop to 0.1–0.5 nats (highly specialized).

---

## 9. Mean Attention Distance

### Function

```python
def mean_attention_distance(attn_weights_list):
    n_layers = len(attn_weights_list)
    n_heads  = attn_weights_list[0].shape[1]
    result   = np.zeros((n_layers, n_heads))
    for li, attn in enumerate(attn_weights_list):
        a    = attn.float().cpu().numpy()    # (B, h, T, T)
        T    = a.shape[-1]
        pos  = np.arange(T)
        dist = np.abs(pos[:, None] - pos[None, :])   # (T, T)
        weighted = (a * dist[None, None, :, :]).sum(axis=-1)   # (B, h, T)
        result[li] = weighted.mean(axis=(0, 2))
    return result
```

### What it measures

Average number of tokens between the query position and the key positions it attends to, weighted by attention weight.

```
dist[i, head] = Σ_j  attn[i,j] × |i - j|
```

- **Low distance** (1–3) → head focuses on nearby previous tokens (local context, bigrams)
- **High distance** (>10) → head focuses on tokens far back (long-range dependencies)

### Manual calculation

Token 2, head 0, attention = `[0.248, 0.504, 0.248]`:

```
positions = [0, 1, 2]
query position i=2

|i - j| for j=0,1,2:
  |2-0| = 2
  |2-1| = 1
  |2-2| = 0

weighted distance = 0.248×2 + 0.504×1 + 0.248×0
                  = 0.496   + 0.504   + 0.000
                  = 1.000
```

Token 2 in head 0 has a mean attention distance of 1.0 token.

Token 2, head 1, attention = `[0.121, 0.172, 0.707]`:

```
weighted distance = 0.121×2 + 0.172×1 + 0.707×0
                  = 0.242   + 0.172   + 0.000
                  = 0.414
```

Head 1 attends mostly to itself (distance 0) — mean distance is very short.

### The `dist = np.abs(pos[:,None] - pos[None,:])` line

```
pos = [0, 1, 2, ..., T-1]

pos[:,None] is column vector:         pos[None,:] is row vector:
[[0],                                 [[0, 1, 2, ..., T-1]]
 [1],
 [2],
 ...]

Broadcasting: pos[:,None] - pos[None,:] =
[[0-0, 0-1, 0-2, ...],
 [1-0, 1-1, 1-2, ...],
 [2-0, 2-1, 2-2, ...],
 ...]

np.abs gives:
[[0, 1, 2, 3, ...],
 [1, 0, 1, 2, ...],
 [2, 1, 0, 1, ...],
 [3, 2, 1, 0, ...],
 ...]
shape (T, T) — distance between every pair of positions
```

Then `a * dist[None,None,:,:]` multiplies the `(B,h,T,T)` attention weights by the `(1,1,T,T)` distance matrix (broadcasting over batch and head), giving `(B,h,T,T)` weighted distances. `.sum(axis=-1)` sums over keys → `(B,h,T)` mean distance per query position. `.mean(axis=(0,2))` averages over batch and positions → `(h,)` per head.

### Interpreting values from our CPU run

```
All heads: distance 2.2–3.2 tokens   ← all short-range at 500 steps
```

After full training, expect:
- Some heads specialise in distance 1–2 (previous-token focus)
- Some heads specialise in distance 20–50 (long-range syntax)
- Layer 0 tends more local; later layers tend more global

---

## 10. All Metrics Together — One Mini Run

Putting it all together with a tiny example:

```
model generates (token IDs, for 2 prompts):
  gen0 = [2, 482, 7193, 2041, 3]     ← "BOS भारत एक महान EOS"
  gen1 = [2, 1024, 389,  3]          ← "BOS हिंदी है EOS"

reference continuations (decoded):
  ref0 = "भारत एक महान देश"
  ref1 = "हिंदी भाषा"

decoded hypotheses (stripping BOS/EOS):
  hyp0 = "भारत एक महान"
  hyp1 = "हिंदी"
```

**PPL** (from val_loader, 3 batches):
```
losses = [6.0, 5.8, 6.2]
mean   = 6.0
PPL    = exp(6.0) = 403.4
```

**BPB** (Hindi):
```
BPB = 6.0 × 1.4427 / 12.273 = 0.705
```

**BLEU-4**:
```
hyp0 matches ref0: "भारत","एक","महान" all match; "देश" missing from hyp
hyp1 matches ref1: "हिंदी" matches; "भाषा" missing

1-gram: 4 matches / 4 total hyp words = 1.0
2-gram: (भारत,एक),(एक,महान) match from hyp0; none from hyp1 → 2/3 = 0.667
3-gram: (भारत,एक,महान) matches → 1/2 = 0.500
4-gram: hyp0 only 3 words, hyp1 only 1 → 0 4-grams → BLEU=0.0
```

**chrF** (n=2, beta=2):
```
hyp0 = "भारत एक महान"    ref0 = "भारत एक महान देश"
2-char grams of hyp0 largely appear in ref0 → high recall
chrF pair0 ≈ 0.85

hyp1 = "हिंदी"   ref1 = "हिंदी भाषा"
hyp1 fully contained in ref1 → precision=1.0, recall=0.5
F = 5×1.0×0.5/(4×1.0+0.5) = 2.5/4.5 = 0.556  → chrF pair1 = 55.6

mean chrF = (85.0 + 55.6) / 2 = 70.3
```

**ROUGE-L**:
```
hyp0 words: [भारत, एक, महान]
ref0 words: [भारत, एक, महान, देश]
LCS = 3 (भारत, एक, महान)
P=3/3=1.0, R=3/4=0.75, F=2×1.0×0.75/(1.75)=0.857

hyp1 words: [हिंदी]
ref1 words: [हिंदी, भाषा]
LCS = 1
P=1/1=1.0, R=1/2=0.5, F=2×1.0×0.5/1.5=0.667

mean ROUGE-L = (0.857 + 0.667)/2 × 100 = 76.2
```

**Distinct-1, Distinct-2** (on generated token IDs, ignoring BOS/EOS):
```
all tokens from gen0+gen1: [482, 7193, 2041, 1024, 389]
total unigrams = 5,  unique = 5
Distinct-1 = 5/5 = 1.0   (all unique — short sequences)

bigrams: (482,7193),(7193,2041),(1024,389)
total = 3, unique = 3
Distinct-2 = 1.0
```

**Rep-4** (on gen0 = [482,7193,2041]):
```
only 3 tokens → len < n=4 → returns 0.0
```

**Attention entropy** (from §8 calc): `1.039 nats` for token 2, head 0.

**Mean attention distance** (from §9 calc): `1.000` tokens for token 2, head 0.

---

### Summary Table

| Metric | Function | Range | Our CPU run (H) | Goal after full training |
|--------|----------|-------|----------------|------------------------|
| PPL | `compute_perplexity` | 1→∞ | 1086.99 | 30–80 |
| BPB | `compute_bpb` | 0→∞ | 0.8218 | 0.3–0.5 |
| BLEU-4 | `compute_bleu` | 0–100 | 0.00 | 5–20 (constrained tasks) |
| chrF | `compute_chrf` | 0–100 | 0.31 | 10–40 |
| ROUGE-L | `compute_rouge_l` | 0–100 | 4.06–5.60 | 15–40 |
| Distinct-1 | `distinct_n(...,1)` | 0–1 | 0.171 | 0.5–0.8 |
| Distinct-2 | `distinct_n(...,2)` | 0–1 | 0.533 | 0.8–1.0 |
| Rep-4 | `repetition_rate` | 0–1 | 0.002 | < 0.01 |
| Attn entropy | `attention_entropy` | 0→log(T) | ~1.51 nats | 0.3–1.5 (mixed) |
| Attn distance | `mean_attention_distance` | 0→T | ~2.7 tokens | 1–50 (mixed) |

---

## 11. Transformer Block — Every Internal Calculation in Detail

This section traces one token (`pos2`) through every arithmetic step inside a single `TransformerBlock`: LayerNorm → CausalSelfAttention → residual add → LayerNorm → FFN → residual add.

Same toy dimensions as §14 of `phase2_qa_2.md`:
- `d_model = 4`, `n_heads = 2`, `d_k = 2`, `T = 3`, `B = 1`
- `d_ff = 8` (FFN expansion = 2× for this toy; real model uses 4×)

---

### 11.1 Input to the Block

```
x (before block):
  pos0: [ 1.0,  0.0, -1.0,  0.5]
  pos1: [ 0.0,  1.0,  0.5, -0.5]
  pos2: [ 0.5, -0.5,  1.0,  1.0]   ← our focus token
shape: (1, 3, 4)
```

---

### 11.2 LayerNorm 1 (ln1) — Before Attention

LayerNorm operates independently on each token's 4-dim vector.
Formula: `y = γ ⊙ (x - μ) / √(σ² + ε) + β`

**Parameters (learned, initialised at γ=1, β=0):**
```
γ = [1.0, 1.0, 1.0, 1.0]
β = [0.0, 0.0, 0.0, 0.0]
ε = 1e-5
```

**For pos2 = [0.5, -0.5, 1.0, 1.0]:**

```
μ  = (0.5 + (-0.5) + 1.0 + 1.0) / 4
   = 2.0 / 4
   = 0.500

deviations: [0.5-0.5, -0.5-0.5, 1.0-0.5, 1.0-0.5]
           = [0.0,    -1.0,      0.5,      0.5]

σ² = (0.0² + (-1.0)² + 0.5² + 0.5²) / 4
   = (0.0 + 1.0 + 0.25 + 0.25) / 4
   = 1.5 / 4
   = 0.375

√(σ² + ε) = √(0.375 + 0.00001) ≈ √0.375 = 0.6124

x̂ = (x - μ) / √(σ²+ε)
   = [0.0/0.6124,  -1.0/0.6124,  0.5/0.6124,  0.5/0.6124]
   = [0.000,       -1.633,        0.816,        0.816]

y = γ ⊙ x̂ + β
  = [1×0.000+0,  1×(-1.633)+0,  1×0.816+0,  1×0.816+0]
  = [0.000,  -1.633,  0.816,  0.816]
```

**Sanity checks:**
```
mean(y) = (0.000 - 1.633 + 0.816 + 0.816) / 4 = -0.001/4 ≈ 0.0  ✓
std(y)  ≈ 1.0  ✓
```

**For pos0 = [1.0, 0.0, -1.0, 0.5]:**
```
μ  = (1.0+0.0-1.0+0.5)/4 = 0.5/4 = 0.125
σ² = ((0.875²+(-0.125)²+(-1.125)²+(0.375)²))/4
   = (0.766+0.016+1.266+0.141)/4 = 2.189/4 = 0.547
√σ² = 0.740
x̂_0 = (1.0-0.125)/0.740  = 1.182
x̂_1 = (0.0-0.125)/0.740  = -0.169
x̂_2 = (-1.0-0.125)/0.740 = -1.520
x̂_3 = (0.5-0.125)/0.740  = 0.507
ln1(pos0) = [1.182, -0.169, -1.520, 0.507]
```

**For pos1 = [0.0, 1.0, 0.5, -0.5]:**
```
μ  = (0.0+1.0+0.5-0.5)/4 = 1.0/4 = 0.250
deviations: [-0.25, 0.75, 0.25, -0.75]
σ² = (0.0625+0.5625+0.0625+0.5625)/4 = 1.25/4 = 0.3125
√σ² = 0.559
x̂  = [-0.447, 1.342, 0.447, -1.342]
ln1(pos1) = [-0.447, 1.342, 0.447, -1.342]
```

After ln1, all 3 tokens have mean≈0, std≈1 — this is what attention receives.

---

### 11.3 Q, K, V Projections (on ln1 output)

Using the toy W_q, W_k, W_v from §14 of phase2_qa_2.md.
W_q = identity → Q = ln1(x).
W_k swaps pairs → K.
W_v rotates → V.

```
Q = ln1(x):
  Q[pos0] = [ 1.182, -0.169, -1.520,  0.507]
  Q[pos1] = [-0.447,  1.342,  0.447, -1.342]
  Q[pos2] = [ 0.000, -1.633,  0.816,  0.816]   ← focus token

K = ln1(x) @ W_k.T   (W_k swaps 0↔1 and 2↔3):
  K[pos0] = [-0.169,  1.182,  0.507, -1.520]
  K[pos1] = [ 1.342, -0.447, -1.342,  0.447]
  K[pos2] = [-1.633,  0.000,  0.816,  0.816]

V = ln1(x) @ W_v.T   (W_v: new[0]=old[2], new[1]=old[3], new[2]=old[0], new[3]=old[1]):
  V[pos0] = [-1.520,  0.507,  1.182, -0.169]
  V[pos1] = [ 0.447, -1.342, -0.447,  1.342]
  V[pos2] = [ 0.816,  0.816,  0.000, -1.633]
```

---

### 11.4 Split into 2 Heads (d_k=2)

Head 0 uses dims 0–1, Head 1 uses dims 2–3:

```
Q_h0: pos0=[1.182,-0.169]  pos1=[-0.447,1.342]  pos2=[0.000,-1.633]
Q_h1: pos0=[-1.520,0.507]  pos1=[0.447,-1.342]  pos2=[0.816,0.816]

K_h0: pos0=[-0.169,1.182]  pos1=[1.342,-0.447]  pos2=[-1.633,0.000]
K_h1: pos0=[0.507,-1.520]  pos1=[-1.342,0.447]  pos2=[0.816,0.816]

V_h0: pos0=[-1.520,0.507]  pos1=[0.447,-1.342]  pos2=[0.816,0.816]
V_h1: pos0=[1.182,-0.169]  pos1=[-0.447,1.342]  pos2=[0.000,-1.633]
```

---

### 11.5 Attention Scores for Token 2

scale = √d_k = √2 = 1.414

**Head 0 — Q_h0[pos2] = [0.000, -1.633]:**
```
score(2→0) = (0.000×(-0.169) + (-1.633)×1.182) / 1.414
           = (0.000 - 1.930) / 1.414
           = -1.930 / 1.414
           = -1.365

score(2→1) = (0.000×1.342 + (-1.633)×(-0.447)) / 1.414
           = (0.000 + 0.730) / 1.414
           = 0.730 / 1.414
           = +0.516

score(2→2) = (0.000×(-1.633) + (-1.633)×0.000) / 1.414
           = 0.000 / 1.414
           = 0.000

raw scores h0 = [-1.365,  +0.516,  0.000]
```

**Causal mask — token 2 can see all 3 positions, no masking needed.**

**Softmax h0:**
```
exp(-1.365) = 0.255
exp(+0.516) = 1.675
exp( 0.000) = 1.000

sum = 0.255 + 1.675 + 1.000 = 2.930

attn_h0[pos2] = [0.255/2.930,  1.675/2.930,  1.000/2.930]
              = [0.087,         0.572,         0.341]
```

Token 2 in head 0 strongly attends to position 1 (0.572), moderately to itself (0.341), weakly to position 0 (0.087). Sums to 1.000 ✓

**Head 1 — Q_h1[pos2] = [0.816, 0.816]:**
```
score(2→0) = (0.816×0.507 + 0.816×(-1.520)) / 1.414
           = (0.414 - 1.240) / 1.414
           = -0.826 / 1.414
           = -0.584

score(2→1) = (0.816×(-1.342) + 0.816×0.447) / 1.414
           = (-1.095 + 0.365) / 1.414
           = -0.730 / 1.414
           = -0.516

score(2→2) = (0.816×0.816 + 0.816×0.816) / 1.414
           = (0.666 + 0.666) / 1.414
           = 1.332 / 1.414
           = +0.942

raw scores h1 = [-0.584,  -0.516,  +0.942]
```

**Softmax h1:**
```
exp(-0.584) = 0.558
exp(-0.516) = 0.597
exp(+0.942) = 2.565

sum = 0.558 + 0.597 + 2.565 = 3.720

attn_h1[pos2] = [0.150,  0.161,  0.690]
```

Head 1 attends most to itself (0.690) — a self-attention head pattern.

---

### 11.6 Weighted Value Sum for Token 2

**Head 0:**
```
V_h0: pos0=[-1.520, 0.507]  pos1=[0.447,-1.342]  pos2=[0.816,0.816]
attn_h0[pos2] = [0.087, 0.572, 0.341]

out_h0[pos2]:
  dim0 = 0.087×(-1.520) + 0.572×0.447  + 0.341×0.816
       = -0.132          + 0.256         + 0.278
       = +0.402

  dim1 = 0.087×0.507    + 0.572×(-1.342) + 0.341×0.816
       =  0.044          - 0.768           + 0.278
       = -0.446

out_h0[pos2] = [+0.402, -0.446]
```

**Head 1:**
```
V_h1: pos0=[1.182,-0.169]  pos1=[-0.447,1.342]  pos2=[0.000,-1.633]
attn_h1[pos2] = [0.150, 0.161, 0.690]

out_h1[pos2]:
  dim0 = 0.150×1.182  + 0.161×(-0.447) + 0.690×0.000
       = 0.177         - 0.072           + 0.000
       = +0.105

  dim1 = 0.150×(-0.169) + 0.161×1.342  + 0.690×(-1.633)
       = -0.025           + 0.216         - 1.127
       = -0.936

out_h1[pos2] = [+0.105, -0.936]
```

---

### 11.7 Concatenate Heads + Output Projection W_o

```
concat[pos2] = [out_h0, out_h1]
             = [+0.402, -0.446, +0.105, -0.936]
shape: (4,)   ← d_model=4

With W_o = identity (toy):
attn_out[pos2] = [+0.402, -0.446, +0.105, -0.936]
```

---

### 11.8 Residual Add 1 (Add & Norm — Add step)

```
x[pos2]        = [ 0.500, -0.500,  1.000,  1.000]   ← original input
attn_out[pos2] = [+0.402, -0.446, +0.105, -0.936]

x_after_attn[pos2] = x[pos2] + attn_out[pos2]
                   = [0.500+0.402, -0.500+(-0.446), 1.000+0.105, 1.000+(-0.936)]
                   = [+0.902,      -0.946,           +1.105,       +0.064]
```

The residual preserves the original representation while adding what attention contributed.

---

### 11.9 LayerNorm 2 (ln2) — Before FFN

**For pos2_after_attn = [0.902, -0.946, 1.105, 0.064]:**

```
μ  = (0.902 + (-0.946) + 1.105 + 0.064) / 4
   = 1.125 / 4
   = 0.281

deviations:
  0.902 - 0.281 =  0.621
 -0.946 - 0.281 = -1.227
  1.105 - 0.281 =  0.824
  0.064 - 0.281 = -0.217

σ² = (0.621² + (-1.227)² + 0.824² + (-0.217)²) / 4
   = (0.386  +  1.506   + 0.679  +  0.047  ) / 4
   = 2.618 / 4
   = 0.655

√(σ²+ε) = √0.655 = 0.809

x̂ = [0.621/0.809,  -1.227/0.809,  0.824/0.809,  -0.217/0.809]
   = [0.768,         -1.517,         1.019,         -0.268]

y = γ⊙x̂+β = [0.768, -1.517, 1.019, -0.268]   (γ=1, β=0)
```

---

### 11.10 Feed-Forward Network (FFN)

Using toy `d_ff = 8` (expand 4→8, contract 8→4).

**W1 shape: (8, 4) — toy values (first 4 rows of W1):**
```
W1 = [[ 1,  0,  0,  0],    ← extracts dim 0
      [ 0,  1,  0,  0],    ← extracts dim 1
      [ 0,  0,  1,  0],    ← extracts dim 2
      [ 0,  0,  0,  1],    ← extracts dim 3
      [ 1,  1,  0,  0],    ← sum of dims 0+1
      [ 0,  0,  1,  1],    ← sum of dims 2+3
      [ 1,  0,  1,  0],    ← sum of dims 0+2
      [ 0,  1,  0,  1]]    ← sum of dims 1+3
b1 = [0,0,0,0,0,0,0,0]
```

**Linear W1 step:**
```
ln2_out = [0.768, -1.517, 1.019, -0.268]

h = ln2_out @ W1.T + b1
  = [
      1×0.768+0×(-1.517)+0×1.019+0×(-0.268),   → 0.768
      0×0.768+1×(-1.517)+0×1.019+0×(-0.268),   → -1.517
      0×0.768+0×(-1.517)+1×1.019+0×(-0.268),   → 1.019
      0×0.768+0×(-1.517)+0×1.019+1×(-0.268),   → -0.268
      1×0.768+1×(-1.517)+0+0,                   → -0.749
      0+0+1×1.019+1×(-0.268),                   → 0.751
      1×0.768+0+1×1.019+0,                      → 1.787
      0+1×(-1.517)+0+1×(-0.268),                → -1.785
    ]

h = [0.768, -1.517, 1.019, -0.268, -0.749, 0.751, 1.787, -1.785]
```

**GELU activation — element by element:**

```
GELU(x) ≈ x × σ(1.702×x)   where σ is sigmoid

GELU(0.768):  σ(1.702×0.768)=σ(1.307)=0.787   → 0.768×0.787 = +0.604
GELU(-1.517): σ(1.702×-1.517)=σ(-2.581)=0.070 → -1.517×0.070 = -0.106
GELU(1.019):  σ(1.702×1.019)=σ(1.734)=0.850   → 1.019×0.850 = +0.866
GELU(-0.268): σ(1.702×-0.268)=σ(-0.456)=0.388 → -0.268×0.388 = -0.104
GELU(-0.749): σ(-1.274)=0.219                  → -0.749×0.219 = -0.164
GELU(0.751):  σ(1.278)=0.782                   → 0.751×0.782  = +0.587
GELU(1.787):  σ(3.041)=0.954                   → 1.787×0.954  = +1.705
GELU(-1.785): σ(-3.037)=0.046                  → -1.785×0.046 = -0.082

h_gelu = [+0.604, -0.106, +0.866, -0.104, -0.164, +0.587, +1.705, -0.082]
```

GELU suppresses large negatives (e.g. -1.517 → -0.106, kept 7% of magnitude) and passes large positives nearly unchanged (1.787 → 1.705, kept 95% of magnitude).

**Linear W2 step — contract 8→4:**
```
W2 = [[1,0,0,0,1,0,1,0],   ← collects dims 0,4,6
      [0,1,0,0,1,0,0,1],   ← collects dims 1,4,7
      [0,0,1,0,0,1,1,0],   ← collects dims 2,5,6
      [0,0,0,1,0,1,0,1]]   ← collects dims 3,5,7
b2 = [0,0,0,0]

ffn_out = h_gelu @ W2.T + b2

dim0 = 0.604×1 + (-0.106)×0 + 0.866×0 + (-0.104)×0
       + (-0.164)×1 + 0.587×0 + 1.705×1 + (-0.082)×0
     = 0.604 - 0.164 + 1.705
     = +2.145

dim1 = 0.604×0 + (-0.106)×1 + 0.866×0 + (-0.104)×0
       + (-0.164)×1 + 0.587×0 + 1.705×0 + (-0.082)×1
     = -0.106 - 0.164 - 0.082
     = -0.352

dim2 = 0.604×0 + (-0.106)×0 + 0.866×1 + (-0.104)×0
       + (-0.164)×0 + 0.587×1 + 1.705×1 + (-0.082)×0
     = 0.866 + 0.587 + 1.705
     = +3.158

dim3 = 0.604×0 + (-0.106)×0 + 0.866×0 + (-0.104)×1
       + (-0.164)×0 + 0.587×1 + 1.705×0 + (-0.082)×1
     = -0.104 + 0.587 - 0.082
     = +0.401

ffn_out[pos2] = [+2.145, -0.352, +3.158, +0.401]
```

---

### 11.11 Residual Add 2 (Add & Norm — Add step)

```
x_after_attn[pos2] = [+0.902, -0.946, +1.105, +0.064]   ← after first residual
ffn_out[pos2]      = [+2.145, -0.352, +3.158, +0.401]

x_out[pos2] = x_after_attn + ffn_out
            = [0.902+2.145,  -0.946+(-0.352),  1.105+3.158,  0.064+0.401]
            = [+3.047,       -1.298,             +4.263,       +0.465]
```

This is the block's output for token 2 — the residual stream after one full TransformerBlock.

---

### 11.12 Full Value Tracking — Token 2, Dim 0

Tracing just the first feature (dim 0) across every operation:

```
Stage                                    dim0 value
──────────────────────────────────────────────────────
Input x[pos2]                              0.500
After ln1 (normalised)                     0.000
After Q projection (W_q = I, dim0 of Q)   0.000
Attention weighted sum h0 dim0            +0.402
After W_o (identity)                      +0.402
After residual add 1:  0.500 + 0.402     +0.902
After ln2 (normalised)                    +0.768
After W1 (FFN expand, row0)               +0.768
After GELU                                +0.604
After W2 (FFN contract, collects 0,4,6)  +2.145
After residual add 2:  0.902 + 2.145     +3.047
──────────────────────────────────────────────────────
```

Key observations:
- LayerNorm pulled dim0 from 0.500 to 0.000 (mean-subtracted)
- Attention added +0.402 (picked up from attended positions)
- Residual preserved the 0.500 baseline → 0.902
- FFN expanded and amplified → contributed +2.145
- Final residual → 3.047 (substantial amplification by the FFN)

---

### 11.13 Full Value Tracking — All 4 Dims, Token 2

```
             dim0    dim1    dim2    dim3
─────────────────────────────────────────────────
Input          0.500  -0.500   1.000   1.000
After ln1      0.000  -1.633   0.816   0.816
After attn    +0.402  -0.446  +0.105  -0.936
Resid add 1   +0.902  -0.946  +1.105  +0.064
After ln2     +0.768  -1.517  +1.019  -0.268
After W1+GELU  see above 8-dim intermediate
After FFN out +2.145  -0.352  +3.158  +0.401
Resid add 2   +3.047  -1.298  +4.263  +0.465
─────────────────────────────────────────────────
```

---

### 11.14 All Tokens Through the Block (Head 0 Attention Matrix)

**Full attention weight matrix for head 0 (all query positions):**

First compute scores for pos0 and pos1 as well:

**pos0 — can only see itself (causal mask):**
```
Q_h0[pos0]=[1.182,-0.169]  K_h0[pos0]=[-0.169,1.182]
score(0→0) = (1.182×(-0.169)+(-0.169)×1.182)/1.414 = (-0.200-0.200)/1.414 = -0.283
mask 0→1 = -inf,  mask 0→2 = -inf
softmax([-0.283, -inf, -inf]) = [1.000, 0.000, 0.000]
```

**pos1 — can see pos0 and itself:**
```
Q_h0[pos1]=[-0.447,1.342]
score(1→0) = (-0.447×(-0.169)+1.342×1.182)/1.414 = (0.076+1.586)/1.414 = +1.175
score(1→1) = (-0.447×1.342+1.342×(-0.447))/1.414 = (-0.600-0.600)/1.414 = -0.849
mask 1→2 = -inf
softmax([+1.175, -0.849, -inf]):
  exp(1.175)=3.238, exp(-0.849)=0.428, exp(-inf)=0
  sum=3.666
  attn=[3.238/3.666, 0.428/3.666, 0.000] = [0.883, 0.117, 0.000]
```

**Full attention weight matrix — Head 0:**
```
              attends to:
              pos0    pos1    pos2
query pos0  [ 1.000   0.000   0.000 ]   ← forced to attend only to itself
query pos1  [ 0.883   0.117   0.000 ]   ← mostly attends to pos0
query pos2  [ 0.087   0.572   0.341 ]   ← mostly pos1, then self, then pos0
```

This is exactly what you see in the attention heatmap visualisation:
- Row = query token (who is looking)
- Column = key token (who is being looked at)
- Upper triangle = 0 always (causal mask)
- Each row sums to 1.0

---

## 12. Complete Call Graph — Every Function Called for One Token, One Block

This section shows the **exact Python call sequence** that produces the numbers in §11, from the outer training loop down to individual tensor operations. Every call is annotated with what it receives and returns.

---

### 12.1 Entry Point — `train()` in `scripts/train.py`

```python
# train.py line 158
_, loss = model(x, targets=y)   # triggers GPTLanguageModel.forward()
```

`model(x, targets=y)` is Python's `__call__` mechanism — PyTorch's `nn.Module.__call__`
wraps `forward()`, running registered hooks then calling:

```
GPTLanguageModel.forward(input_ids=x, targets=y)
```

---

### 12.2 `GPTLanguageModel.forward()` — `scripts/model.py:154`

```python
def forward(self, input_ids, targets=None):
    B, T = input_ids.shape          # (4, 256) on CPU run

    # ── Step 1: position indices ──────────────────────────────────────
    positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
    #   torch.arange(256) → tensor([0,1,2,...,255])  shape (256,)
    #   .unsqueeze(0)     → shape (1, 256)   broadcasts over batch

    # ── Step 2: embedding lookup ──────────────────────────────────────
    x = self.token_emb(input_ids) + self.pos_emb(positions)
    #   self.token_emb → nn.Embedding(32000, 384).__call__(input_ids)
    #     internally: F.embedding(input_ids, self.token_emb.weight)
    #     returns: (4, 256, 384)
    #   self.pos_emb   → nn.Embedding(256, 384).__call__(positions)
    #     internally: F.embedding(positions, self.pos_emb.weight)
    #     returns: (1, 256, 384)  broadcast-adds to (4, 256, 384)
    #   result x: (4, 256, 384)

    # ── Step 3: embedding dropout ─────────────────────────────────────
    x = self.emb_dropout(x)
    #   nn.Dropout(p=0.1).__call__(x)
    #   during training: zeroes ~10% of elements, scales rest by 1/0.9
    #   during eval:     identity (no-op)

    # ── Step 4: pass through each TransformerBlock ────────────────────
    for block in self.blocks:          # 7 blocks for Model H
        x = block(x)
        #   TransformerBlock.__call__(x) → TransformerBlock.forward(x)
        #   returns: (4, 256, 384)   same shape

    # ── Step 5: final LayerNorm ───────────────────────────────────────
    x = self.ln_final(x)
    #   nn.LayerNorm(384).__call__(x)
    #   normalises over last dim (384 features) per (b,t) position

    # ── Step 6: project to vocab ──────────────────────────────────────
    logits = self.lm_head(x)
    #   nn.Linear(384, 32000, bias=True).__call__(x)
    #   internally: F.linear(x, self.lm_head.weight, self.lm_head.bias)
    #             = x @ self.lm_head.weight.T + self.lm_head.bias
    #   weight IS token_emb.weight (tied) → same tensor object
    #   returns: (4, 256, 32000)

    # ── Step 7: compute loss if targets given ────────────────────────
    loss = None
    if targets is not None:
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),  # (4*256, 32000) = (1024, 32000)
            targets.view(-1),                  # (1024,)
            ignore_index=0,
        )
    #   F.cross_entropy internally calls:
    #     log_softmax(logits, dim=-1)           → log probabilities
    #     nll_loss(log_probs, targets)          → negative log likelihood
    #   ignore_index=0 masks pad token positions from gradient

    return logits, loss
```

---

### 12.3 `TransformerBlock.forward()` — `scripts/model.py:104`

Called 7 times (once per block) by `GPTLanguageModel.forward()`.

```python
def forward(self, x):
    # x shape: (B, T, d_model) = (4, 256, 384)

    # ── Attention sub-layer ───────────────────────────────────────────
    x = x + self.attn(self.ln1(x))
    #
    #   ① self.ln1(x)
    #      nn.LayerNorm(384).__call__(x)
    #      → torch.layer_norm(x, [384], weight=γ, bias=β, eps=1e-5)
    #      normalises each (b,t) slice across 384 features
    #      returns: (4, 256, 384)
    #
    #   ② self.attn(ln1_out)
    #      CausalSelfAttention.__call__(ln1_out)
    #      → CausalSelfAttention.forward(ln1_out)
    #      returns: (4, 256, 384)   [see §12.4]
    #
    #   ③ x + attn_out
    #      torch.Tensor.__add__  element-wise
    #      residual connection — preserves gradient highway
    #      returns: (4, 256, 384)

    # ── FFN sub-layer ─────────────────────────────────────────────────
    x = x + self.ffn(self.ln2(x))
    #
    #   ① self.ln2(x)
    #      nn.LayerNorm(384).__call__(x)   same as ln1 but applied to
    #      the post-attention residual stream
    #      returns: (4, 256, 384)
    #
    #   ② self.ffn(ln2_out)
    #      nn.Sequential.__call__(ln2_out)
    #      calls each child module in order:  [see §12.5]
    #        nn.Linear(384→1536)
    #        nn.GELU()
    #        nn.Linear(1536→384)
    #        nn.Dropout(0.1)
    #      returns: (4, 256, 384)
    #
    #   ③ x + ffn_out
    #      second residual connection
    #      returns: (4, 256, 384)

    return x
```

---

### 12.4 `CausalSelfAttention.forward()` — `scripts/model.py:46`

Called by `TransformerBlock.forward()` as `self.attn(ln1_out)`.

```python
def forward(self, x):
    B, T, C = x.shape   # (4, 256, 384)

    # ── Project to Q, K, V ───────────────────────────────────────────
    Q = self.W_q(x)
    #   nn.Linear(384, 384, bias=False).__call__(x)
    #   internally: F.linear(x, W_q.weight)
    #             = x @ W_q.weight.T
    #   (4,256,384) @ (384,384) → (4,256,384)

    K = self.W_k(x)   # same: (4,256,384)
    V = self.W_v(x)   # same: (4,256,384)

    # ── Reshape into h heads ─────────────────────────────────────────
    Q = Q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
    #   .view(4, 256, 6, 64)     reshape last dim: 384 → 6 heads × 64
    #   .transpose(1, 2)         swap T and h axes
    #   result: (4, 6, 256, 64)

    K = K.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
    #   (4, 6, 256, 64)

    V = V.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
    #   (4, 6, 256, 64)

    # ── Scaled dot-product scores ─────────────────────────────────────
    scale = math.sqrt(self.d_k)   # √64 = 8.0  (computed once at init)

    scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
    #   K.transpose(-2,-1): (4,6,256,64) → (4,6,64,256)
    #   torch.matmul(Q, K^T):
    #     (4,6,256,64) @ (4,6,64,256) → (4,6,256,256)
    #   / 8.0: element-wise divide
    #   result: (4, 6, 256, 256)
    #   scores[b,h,i,j] = Q[b,h,i,:] · K[b,h,j,:] / 8.0

    # ── Causal mask ───────────────────────────────────────────────────
    scores = scores + self.causal_mask[:, :, :T, :T]
    #   self.causal_mask: registered buffer, shape (1,1,256,256)
    #   [:,:,:T,:T] slices to (1,1,256,256) — same as T here
    #   broadcasts over (4,6,256,256)
    #   adds 0 to lower triangle, -inf to upper triangle
    #   result: future positions have score = -inf

    # ── Softmax ───────────────────────────────────────────────────────
    attn = F.softmax(scores, dim=-1)
    #   F.softmax(input, dim=-1)
    #   operates over last dim (key positions)
    #   exp(-inf) = 0.0  → future positions zeroed out
    #   each row sums to 1.0
    #   result: (4, 6, 256, 256)

    # ── Attention dropout ─────────────────────────────────────────────
    attn = self.attn_dropout(attn)
    #   nn.Dropout(p=0.1).__call__(attn)
    #   training: zero ~10% of attention weights, scale rest by 1/0.9
    #   eval: identity

    # ── Optionally store weights for analysis ─────────────────────────
    if self.return_attn:
        self.last_attn_weights = attn.detach().cpu()
        #   .detach(): cuts autograd graph — stored tensor has no grad_fn
        #   .cpu():    moves to CPU RAM regardless of training device

    # ── Weighted sum of values ────────────────────────────────────────
    out = torch.matmul(attn, V)
    #   (4,6,256,256) @ (4,6,256,64) → (4,6,256,64)
    #   out[b,h,i,:] = Σ_j  attn[b,h,i,j] × V[b,h,j,:]

    # ── Merge heads ───────────────────────────────────────────────────
    out = out.transpose(1, 2).contiguous().view(B, T, C)
    #   .transpose(1,2): (4,6,256,64) → (4,256,6,64)
    #   .contiguous():   ensure memory layout is contiguous after transpose
    #                    (transpose creates a non-contiguous view; view() requires contiguous)
    #   .view(4,256,384): merge head and d_k dims back: 6×64=384
    #   result: (4, 256, 384)

    # ── Output projection + residual dropout ─────────────────────────
    out = self.resid_dropout(self.W_o(out))
    #   self.W_o(out):
    #     nn.Linear(384,384,bias=False).__call__(out)
    #     = out @ W_o.weight.T
    #     (4,256,384) @ (384,384) → (4,256,384)
    #   self.resid_dropout(out):
    #     nn.Dropout(p=0.1).__call__(out)

    return out   # (4, 256, 384)
```

---

### 12.5 `FFN` — `nn.Sequential` in `scripts/model.py:97`

`self.ffn` is a `nn.Sequential` constructed in `TransformerBlock.__init__`:

```python
self.ffn = nn.Sequential(
    nn.Linear(d_model, d_ff),    # Linear(384, 1536)
    nn.GELU(),
    nn.Linear(d_ff, d_model),   # Linear(1536, 384)
    nn.Dropout(dropout),
)
```

`nn.Sequential.__call__(x)` calls each child in order:

```python
# ── Child 0: nn.Linear(384, 1536) ──────────────────────────────────
h = F.linear(ln2_out, W1.weight, W1.bias)
#   = ln2_out @ W1.weight.T + W1.bias
#   (4,256,384) @ (384,1536) → (4,256,1536)
#   W1.bias shape: (1536,) broadcast-added

# ── Child 1: nn.GELU() ─────────────────────────────────────────────
h = F.gelu(h)
#   F.gelu(input, approximate='none')
#   exact formula: x * Φ(x)  where Φ = standard normal CDF
#   PyTorch implementation uses: 0.5*x*(1 + torch.erf(x/√2))
#   element-wise, (4,256,1536) → (4,256,1536)

# ── Child 2: nn.Linear(1536, 384) ──────────────────────────────────
h = F.linear(h, W2.weight, W2.bias)
#   = h @ W2.weight.T + W2.bias
#   (4,256,1536) @ (1536,384) → (4,256,384)
#   W2.bias shape: (384,)

# ── Child 3: nn.Dropout(0.1) ───────────────────────────────────────
h = F.dropout(h, p=0.1, training=self.training)
#   self.training is True during train(), False during eval_val_loss()
#   (4,256,384) → (4,256,384)
```

---

### 12.6 Loss Computation — `F.cross_entropy`

Back in `GPTLanguageModel.forward()` after all blocks:

```python
loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),   # (B*T, V) = (1024, 32000)
    targets.view(-1),                   # (B*T,)   = (1024,)
    ignore_index=0,
)
```

Internally `F.cross_entropy` is equivalent to:

```python
# Step 1: log-softmax over vocab dim
log_probs = F.log_softmax(logits_2d, dim=-1)
#   log_probs[i, v] = logits[i,v] - log(Σ_u exp(logits[i,u]))
#   numerically stable: subtracts max(logits[i,:]) before exp

# Step 2: gather the log-prob of the true token
nll = -log_probs[range(N), targets_1d]
#   nll[i] = -log_probs[i, targets[i]]
#   = -log P(correct token | context)

# Step 3: mask out padding
mask = (targets_1d != 0)           # ignore_index=0
nll  = nll[mask]

# Step 4: mean
loss = nll.mean()
```

The returned scalar `loss` is the average negative log-probability of the correct next token across all non-pad positions in the batch.

---

### 12.7 `eval_val_loss()` — `scripts/train.py:80`

Called from the training loop every `val_every` steps.

```python
@torch.no_grad()
def eval_val_loss(model, val_loader, device, max_batches=50):
    model.eval()
    #   sets model.training = False on every nn.Module recursively
    #   effect: Dropout layers become identity, BatchNorm uses running stats
    #   (we have no BatchNorm; only Dropout is affected here)

    total, n = 0.0, 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        #   same GPTLanguageModel.forward() call as training
        #   but: no grad graph built (torch.no_grad context)
        #        Dropout layers are no-ops (model.eval() mode)
        total += loss.item()
        #   .item() extracts Python float from 0-dim tensor
        #   triggers CPU-GPU sync if on CUDA
        n += 1

    model.train()
    #   restores model.training = True on every nn.Module
    #   Dropout re-activates

    return total / max(n, 1)
    #   mean CE loss across up to 50 validation batches
```

`@torch.no_grad()` is a decorator that wraps the function in a `torch.no_grad()` context manager — equivalent to:
```python
with torch.no_grad():
    ...
```
Effect: PyTorch does not allocate the autograd computation graph (no `grad_fn` on any tensor). Saves ~30% memory and ~20% time vs a normal forward pass.

---

### 12.8 `get_lr()` — `scripts/train.py:38`

Called at every training step to set the learning rate.

```python
def get_lr(step, warmup_steps, max_steps, max_lr):
    min_lr = max_lr * 0.1               # 3e-4 * 0.1 = 3e-5

    # Phase 1: linear warmup
    if step < warmup_steps:
        return max_lr * step / max(warmup_steps, 1)
        #   step=0   → 0.0
        #   step=100 → 3e-4 * 100/2000 = 1.5e-5
        #   step=2000 → 3e-4  (peak)

    # Phase 3: after training ends
    if step >= max_steps:
        return min_lr                   # 3e-5 floor

    # Phase 2: cosine decay
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    #   step=2000:   progress = 0.0   → cos(0)   = 1  → lr = max_lr
    #   step=61000:  progress = 0.5   → cos(π/2) = 0  → lr = midpoint
    #   step=120000: progress = 1.0   → cos(π)   = -1 → lr = min_lr

    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
    #   = 3e-5 + 0.5 × 2.7e-4 × (1 + cos(π × progress))
```

Return value is then manually applied to all param groups:
```python
for pg in optimizer.param_groups:
    pg["lr"] = lr   # writes directly into optimizer state dict
```

---

### 12.9 `save_checkpoint()` and `load_checkpoint()` — `scripts/train.py:53`

**Save:**
```python
def save_checkpoint(model, optimizer, step, config, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"ckpt_step_{step:07d}.pt")
    torch.save({
        "model_state_dict":     model.state_dict(),
        #   returns OrderedDict of {param_name: tensor}
        #   e.g. {"token_emb.weight": tensor(32000,384), "blocks.0.attn.W_q.weight": tensor(384,384), ...}
        #   includes registered buffers like "blocks.0.attn.causal_mask"

        "optimizer_state_dict": optimizer.state_dict(),
        #   returns dict with:
        #     "state": {param_idx: {"step":int, "exp_avg":tensor, "exp_avg_sq":tensor}}
        #              exp_avg = m (first moment),  exp_avg_sq = v (second moment)
        #     "param_groups": [{lr, betas, eps, weight_decay, ...}]

        "step":   step,
        "config": vars(config),   # dataclass → plain dict
    }, path)
    #   torch.save uses pickle internally
    #   writes to .pt file (PyTorch convention — not a standard format)
    return path
```

**Load:**
```python
def load_checkpoint(path, model, optimizer):
    ckpt = torch.load(path, map_location="cpu")
    #   map_location="cpu": load all tensors onto CPU regardless of where
    #   they were saved (handles GPU-saved → CPU-resume case)

    model.load_state_dict(ckpt["model_state_dict"])
    #   copies each tensor from the checkpoint into model's parameters
    #   strict=True by default: names must match exactly

    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    #   restores m and v moment tensors for every parameter
    #   restores internal step counter for bias correction

    step = ckpt["step"]
    return step
    #   training loop starts at this step
    #   get_lr(step, ...) immediately gives the correct LR for that step
```

---

### 12.10 `LanguageModelDataset.__getitem__()` — `scripts/dataset.py:73`

Called by PyTorch's `DataLoader` to fetch one `(x, y)` pair.

```python
def __getitem__(self, idx):
    start = idx * self.seq_len
    #   idx=0 → start=0, idx=1 → start=256, idx=2 → start=512 ...

    chunk = self._buf[start : start + self.seq_len + 1]
    #   self._buf is array.array('l') — packed int64 token buffer
    #   slice returns a new array.array of length seq_len+1 = 257
    #   e.g. chunk = [2, 482, 7193, 2041, ..., 389, 3, 2, 1024, ...]
    #                  BOS  t1    t2    t3        tN EOS BOS next_doc

    x = torch.tensor(chunk[:-1], dtype=torch.long)
    #   chunk[:-1]: first 256 tokens   (positions 0..255)
    #   torch.tensor: converts array.array to LongTensor shape (256,)

    y = torch.tensor(chunk[1:],  dtype=torch.long)
    #   chunk[1:]:  last 256 tokens    (positions 1..256)
    #   y[t] = x[t+1] for all t → next-token prediction target

    return x, y   # each shape (256,)
```

The `DataLoader` collects `batch_size` of these pairs and stacks them:
```python
# DataLoader collation (default collate_fn):
x_batch = torch.stack([x0, x1, x2, x3])   # (4, 256) on CPU
y_batch = torch.stack([y0, y1, y2, y3])   # (4, 256)
```

---

### 12.11 Complete Call Stack — One Training Step

```
train()                                     train.py:142
  │
  ├── next(train_iter)                       DataLoader.__next__()
  │     └── LanguageModelDataset.__getitem__   dataset.py:73
  │           ├── array.array slice
  │           └── torch.tensor(chunk, dtype=torch.long)
  │
  ├── get_lr(step, ...)                      train.py:38
  │     └── math.cos(math.pi * progress)
  │
  ├── optimizer.zero_grad()                  AdamW.zero_grad()
  │     └── sets p.grad = None for all params
  │
  ├── model(x, targets=y)  ←─────────────── GPTLanguageModel.forward()  model.py:154
  │     │
  │     ├── torch.arange(T).unsqueeze(0)
  │     ├── self.token_emb(input_ids)        nn.Embedding.__call__()
  │     │     └── F.embedding(input, weight)
  │     ├── self.pos_emb(positions)          nn.Embedding.__call__()
  │     │     └── F.embedding(positions, weight)
  │     ├── self.emb_dropout(x)              nn.Dropout.__call__()
  │     │     └── F.dropout(x, p, training)
  │     │
  │     └── for block in self.blocks:  ──── TransformerBlock.forward()  model.py:104
  │           │
  │           ├── self.ln1(x)                nn.LayerNorm.__call__()
  │           │     └── torch.layer_norm(x, [384], γ, β, eps=1e-5)
  │           │
  │           ├── self.attn(ln1_out)  ─────  CausalSelfAttention.forward()  model.py:46
  │           │     ├── self.W_q(x)          nn.Linear.__call__()
  │           │     │     └── F.linear(x, W_q.weight)  = x @ W_q.T
  │           │     ├── self.W_k(x)          same
  │           │     ├── self.W_v(x)          same
  │           │     ├── Q.view(...).transpose(1,2)
  │           │     │     ├── Tensor.view(B,T,h,d_k)
  │           │     │     └── Tensor.transpose(1,2)
  │           │     ├── torch.matmul(Q, K.transpose(-2,-1))
  │           │     ├── scores / math.sqrt(d_k)
  │           │     ├── scores + self.causal_mask[:,:,:T,:T]
  │           │     ├── F.softmax(scores, dim=-1)
  │           │     ├── self.attn_dropout(attn)   nn.Dropout.__call__()
  │           │     ├── torch.matmul(attn, V)
  │           │     ├── out.transpose(1,2).contiguous().view(B,T,C)
  │           │     ├── self.W_o(out)         nn.Linear.__call__()
  │           │     │     └── F.linear(out, W_o.weight)
  │           │     └── self.resid_dropout(out)   nn.Dropout.__call__()
  │           │
  │           ├── x = x + attn_out           Tensor.__add__ (residual)
  │           │
  │           ├── self.ln2(x)                nn.LayerNorm.__call__()
  │           │     └── torch.layer_norm(x, [384], γ, β, eps=1e-5)
  │           │
  │           ├── self.ffn(ln2_out)  ──────  nn.Sequential.__call__()
  │           │     ├── nn.Linear(384→1536)  F.linear(x, W1.weight, W1.bias)
  │           │     ├── nn.GELU()            F.gelu(x)
  │           │     │     └── 0.5*x*(1+torch.erf(x/√2))
  │           │     ├── nn.Linear(1536→384)  F.linear(x, W2.weight, W2.bias)
  │           │     └── nn.Dropout(0.1)      F.dropout(x, 0.1, training)
  │           │
  │           └── x = x + ffn_out           Tensor.__add__ (residual)
  │
  │     ├── self.ln_final(x)                 nn.LayerNorm.__call__()
  │     ├── self.lm_head(x)                  nn.Linear.__call__()
  │     │     └── F.linear(x, token_emb.weight, lm_head.bias)  ← tied weight
  │     └── F.cross_entropy(logits, targets, ignore_index=0)
  │           ├── F.log_softmax(logits, dim=-1)
  │           └── F.nll_loss(log_probs, targets, ignore_index=0)
  │
  ├── loss.backward()                        autograd engine
  │     └── reverse-mode AD through entire graph above
  │           fills .grad on: W_q, W_k, W_v, W_o, W1, W2,
  │                           token_emb.weight, pos_emb.weight,
  │                           all LN γ/β, all biases, lm_head.bias
  │
  ├── nn.utils.clip_grad_norm_(params, 1.0)
  │     ├── p.grad.norm(2) for each param    → per-param L2 norm
  │     ├── total_norm = sqrt(Σ norms²)      → global norm
  │     └── if total_norm > 1.0:
  │             p.grad *= 1.0/total_norm     for each param
  │
  └── optimizer.step()                       AdamW.step()
        └── for each param p:
              m  = β1*m + (1-β1)*g           update first moment
              v  = β2*v + (1-β2)*g²          update second moment
              m̂  = m/(1-β1^t)                bias correction
              v̂  = v/(1-β2^t)
              p *= (1 - lr*λ)                weight decay
              p -= lr * m̂/(√v̂+ε)            parameter update
```

---

### 12.12 Module Hierarchy (`model.named_modules()`)

What `model.named_modules()` yields — every `nn.Module` in the model:

```
""                              GPTLanguageModel
"token_emb"                     nn.Embedding(32000, 384)
"pos_emb"                       nn.Embedding(256, 384)
"emb_dropout"                   nn.Dropout(p=0.1)
"blocks"                        nn.ModuleList
"blocks.0"                      TransformerBlock
"blocks.0.ln1"                  nn.LayerNorm(384)
"blocks.0.attn"                 CausalSelfAttention
"blocks.0.attn.W_q"             nn.Linear(384, 384, bias=False)
"blocks.0.attn.W_k"             nn.Linear(384, 384, bias=False)
"blocks.0.attn.W_v"             nn.Linear(384, 384, bias=False)
"blocks.0.attn.W_o"             nn.Linear(384, 384, bias=False)
"blocks.0.attn.attn_dropout"    nn.Dropout(p=0.1)
"blocks.0.attn.resid_dropout"   nn.Dropout(p=0.1)
"blocks.0.ln2"                  nn.LayerNorm(384)
"blocks.0.ffn"                  nn.Sequential
"blocks.0.ffn.0"                nn.Linear(384, 1536, bias=True)
"blocks.0.ffn.1"                nn.GELU()
"blocks.0.ffn.2"                nn.Linear(1536, 384, bias=True)
"blocks.0.ffn.3"                nn.Dropout(p=0.1)
"blocks.1"                      TransformerBlock   (same sub-tree)
...
"blocks.6"                      TransformerBlock   (last, Model H)
"ln_final"                      nn.LayerNorm(384)
"lm_head"                       nn.Linear(384, 32000, bias=True)
                                 └── .weight POINTS TO token_emb.weight
```

Every name above is also a key in `model.state_dict()` with `.weight` or `.bias` appended (e.g. `"blocks.0.attn.W_q.weight"`), plus registered buffers like `"blocks.0.attn.causal_mask"`.

---

### 12.13 Which Functions Touch Which Parameters

| Parameter | Set by | Read by | Updated by |
|-----------|--------|---------|-----------|
| `token_emb.weight` | `_init_weights` (N(0,0.02)) | `forward` (embedding lookup) + `lm_head` (tied) | `AdamW.step()` |
| `pos_emb.weight` | `_init_weights` (N(0,0.02)) | `forward` (pos embedding lookup) | `AdamW.step()` |
| `blocks.i.ln1.weight/bias` | `_init_weights` (γ=1, β=0) | `torch.layer_norm` inside `TransformerBlock.forward` | `AdamW.step()` (no_decay group) |
| `blocks.i.attn.W_q.weight` | `_init_weights` (N(0,0.02)) | `F.linear` inside `CausalSelfAttention.forward` | `AdamW.step()` (decay group) |
| `blocks.i.attn.causal_mask` | `__init__` (triu of -inf) | `CausalSelfAttention.forward` (added to scores) | **Never** — buffer, no grad |
| `blocks.i.ffn.0.weight/bias` | `_init_weights` | `F.linear` inside `nn.Sequential` | `AdamW.step()` (decay/no_decay) |
| `lm_head.bias` | `_init_weights` (zeros) | `F.linear` in `forward` | `AdamW.step()` (no_decay group) |
| `lm_head.weight` | alias of `token_emb.weight` | same tensor read twice | updated once by AdamW (shared) |
