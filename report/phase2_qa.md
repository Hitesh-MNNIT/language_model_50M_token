# Phase 2 — Full Technical Reference: Models, Training, and Evaluation

**Language Models and Agents (Monsoon 2026)**
**Date:** 3 September 2026

---

## Table of Contents

1. [Project Goal and Constraints](#1-project-goal-and-constraints)
2. [Data Pipeline](#2-data-pipeline)
3. [Tokenizer Design](#3-tokenizer-design)
4. [Architecture: GPTLanguageModel](#4-architecture-gptlanguagemodel)
   - 4.1 Token and Positional Embeddings
   - 4.2 CausalSelfAttention
   - 4.3 TransformerBlock (Pre-norm)
   - 4.4 Output Head and Weight Tying
   - 4.5 Parameter Counts
5. [Training Pipeline](#5-training-pipeline)
   - 5.1 Optimizer
   - 5.2 Learning Rate Schedule
   - 5.3 Gradient Clipping
   - 5.4 Checkpointing
   - 5.5 Logging
6. [Evaluation Suite](#6-evaluation-suite)
   - 6.1 Intrinsic Metrics (PPL, BPB)
   - 6.2 Generation
   - 6.3 BLEU-4
   - 6.4 chrF
   - 6.5 ROUGE-L
   - 6.6 Diversity Metrics
   - 6.7 Attention Analysis
7. [Model H vs Model L: Side-by-Side Comparison](#7-model-h-vs-model-l-side-by-side-comparison)
8. [CPU Verification Run Results (Model H)](#8-cpu-verification-run-results-model-h)
9. [Colab GPU Training Plan](#9-colab-gpu-training-plan)
10. [Design Decisions and Rationale](#10-design-decisions-and-rationale)

> **Continued in [phase2_qa_2.md](phase2_qa_2.md)**
> - §11 train() Step-by-Step: Every Line Mapped to the Transformer
> - §12 Masked MHA, MHA, Add & Norm, Feed-Forward: Implementation Deep-Dive

---

## 1. Project Goal and Constraints

Two independent decoder-only Transformer language models, each ~25M parameters, trained from scratch:

| | Model H | Model L |
|---|---|---|
| **Language** | Hindi | Bhojpuri |
| **Script** | Devanagari | Devanagari |
| **Resource level** | Higher-resource | Lower-resource |

Hard constraints from the assignment:
- No pretrained models, tokenizers, or weights
- No HuggingFace `Transformers` model classes — architecture implemented purely in PyTorch
- Models cannot share data, tokenizers, vocabularies, or weights
- ≥20% of training tokens must come from manually collected sources
- Target ~500M tokens per language after tokenization
- 98/1/1 train/val/test split with `seed=42`
- Checkpointing mandatory: saves `model_state_dict`, `optimizer_state_dict`, `step`, `config`

---

## 2. Data Pipeline

### 2.1 Collection

**Hindi (Model H):**
- Automated sources: CC-100 Hindi, IndicNLP, AI4Bharat IndicCorp, Wikipedia, WikiSource, PIB (Press Information Bureau), NPTEL lectures, news archives, court/parliament proceedings
- Manual collection (≥20% requirement): scraping via custom scripts in `scripts/` — kavitakosh poetry, literature, government sites, social content, UPSC materials, YouTube transcripts

**Bhojpuri (Model L):**
- Automated: CC-100 Bhojpuri, bhojpurisangam, jogira.com, bhojpuri lyric/text sites
- Manual: custom scrapers for anjoria, sansmarana, bhojpuri literary PDFs, court records

### 2.2 Preprocessing (`scripts/preprocess.py`)

For each document (blank-line-separated in the raw files):
1. **NFC Unicode normalization** — canonicalises Unicode representations of Devanagari characters
2. **Devanagari-dominant filter** — keep only documents where ≥40% of characters are in the Devanagari Unicode block (U+0900–U+097F). Removes English, mixed, or noise documents.
3. **MD5 deduplication** — whitespace-normalize the document text, hash it; skip if seen before
4. **Split** — 98/1/1 train/val/test with `seed=42`

Output: `{lang}/data/processed/{train,val,test}.txt` — blank-line-separated documents.

### 2.3 Dataset Class (`scripts/dataset.py`)

`LanguageModelDataset` reads the processed text file, tokenizes each document, and packs all tokens into a contiguous flat buffer:

```
[BOS t1 t2 ... tN EOS] [BOS t1 ... EOS] ...  (all documents concatenated)
```

**Memory optimization:** token buffer uses `array.array('l')` (8 bytes/token) instead of a Python list (28 bytes/token). For the full Hindi train set (543M tokens) this is ~4.4 GB vs ~15 GB.

**Window extraction:** `__getitem__(idx)` slices `buf[idx*seq_len : idx*seq_len + seq_len + 1]` and returns:
- `x = chunk[:-1]` — input tokens, shape `(T,)`
- `y = chunk[1:]` — target tokens (shifted left by 1), shape `(T,)`

The model learns to predict `y[t]` from `x[0:t+1]` (next-token prediction).

**Caps:** `max_docs` and `max_tokens` parameters allow capping for validation sets or CPU runs.

| Split | Hindi docs | Hindi tokens | Bhojpuri docs | Bhojpuri tokens |
|-------|-----------|--------------|---------------|-----------------|
| Train | 2,670,356 | 543,294,716 | TBD | TBD |
| Val (capped 5K) | 5,000 | ~571,130 | 5,000 | TBD |
| Test (capped 100) | 100 | ~35,333 | 100 | TBD |

---

## 3. Tokenizer Design

Both tokenizers are SentencePiece BPE models (`sp_bpe`), trained from scratch using `scripts/train_tokenizer.py`.

| Property | Model H (Hindi) | Model L (Bhojpuri) |
|----------|----------------|-------------------|
| Algorithm | SentencePiece BPE | SentencePiece BPE |
| Vocabulary size | 32,000 | 16,000 |
| Special tokens | pad=0, unk=1, bos=2, eos=3 | pad=0, unk=1, bos=2, eos=3 |
| Fertility (chars/token) | ~4.09 | ~3.90 |
| UTF-8 bytes per char (Devanagari) | 3 | 3 |
| Avg bytes per token | ~12.3 | ~11.7 |

Wrapper: `scripts/tokenizer_wrapper.py` — thin Python class over `sentencepiece.SentencePieceProcessor`:
- `encode(text, add_bos=True, add_eos=True)` → `List[int]`
- `decode(ids)` → `str` (strips pad/bos/eos before decoding)
- `vocab_size`, `pad_id`, `unk_id`, `bos_id`, `eos_id` properties

**Why 32K vs 16K?**
Hindi is higher-resource with a richer vocabulary; 32K tokens provide finer granularity and reduce UNK rate. Bhojpuri has far less training data — a 16K vocab is appropriate to avoid sparse coverage of the vocabulary. This also means Model L needs more layers to reach the ~25M parameter target (see §4.5).

---

## 4. Architecture: GPTLanguageModel

File: `scripts/model.py`. Implemented entirely from scratch in PyTorch — no `nn.MultiheadAttention`, no HuggingFace model classes.

```
Input token IDs (B, T)
        │
   token_emb(V, d)   ←── learned token embedding
        +
   pos_emb(T, d)     ←── learned absolute positional embedding
        │
   emb_dropout
        │
   ┌──────────────┐
   │ TransformerBlock × n_layers │
   └──────────────┘
        │
   LayerNorm (final)
        │
   lm_head: Linear(d, V, bias=True)   ←── weight TIED to token_emb
        │
   logits (B, T, V)
```

### 4.1 Token and Positional Embeddings

```python
self.token_emb = nn.Embedding(V, d)       # vocab_size × d_model
self.pos_emb   = nn.Embedding(T, d)       # max_seq_len × d_model  (learned, not sinusoidal)
```

At forward time:
```python
positions = torch.arange(T, device=...).unsqueeze(0)   # (1, T)
x = self.token_emb(input_ids) + self.pos_emb(positions)  # (B, T, d)
x = self.emb_dropout(x)
```

- **Learned positional embeddings** (not sinusoidal): each position 0…T-1 has its own embedding vector updated by gradient descent. Simple and works well for fixed or short contexts.
- Both embedding tables initialized with `N(0, 0.02)`.

### 4.2 CausalSelfAttention

Implements scaled dot-product multi-head attention with a **causal (autoregressive) mask** — position `t` can only attend to positions `0…t`, never to future tokens.

```
x (B, T, d)
    │
  W_q, W_k, W_v                (d × d, bias=False, following GPT-2)
    │
  reshape: (B, T, h, d_k) → transpose → (B, h, T, d_k)
    │
  scores = QK^T / sqrt(d_k)    (B, h, T, T)
    │
  + causal_mask                (upper triangle = -inf → zeroed after softmax)
    │
  attn = softmax(scores)       (B, h, T, T)
    │
  attn_dropout
    │
  out = attn @ V               (B, h, T, d_k)
    │
  reshape: (B, T, d)
    │
  W_o                          (d × d, bias=False)
    │
  resid_dropout
    │
  output (B, T, d)
```

**Key implementation details:**

- `d_k = d_model / n_heads = 384 / 6 = 64` — head dimension
- Scale factor `1/√d_k = 1/8.0` — prevents dot products from growing too large for softmax
- Causal mask registered as a **buffer** (not a parameter): `torch.triu(full(-inf), diagonal=1)`, shape `(1,1,T,T)`, upper triangle = -inf
- The mask is sliced to `[:,:,:T,:T]` at runtime to support sequences shorter than `max_seq_len`
- All 4 projections (Q, K, V, O) use `bias=False` — GPT-2/nanoGPT convention; the LayerNorm before attention already provides bias-like centering
- `return_attn` flag: when enabled, stores `attn` (the softmax weights) in `last_attn_weights` for post-hoc visualization — disabled during training to save memory

**Why bias=False on Q/K/V/O?**
LayerNorm (applied before attention in pre-norm layout) already subtracts the mean, making a bias redundant in the attention projections. Removing it saves 4 × d_model parameters per layer and reduces overfitting risk.

### 4.3 TransformerBlock (Pre-norm)

```python
# Forward pass
x = x + attn(ln1(x))   # attention sub-layer
x = x + ffn(ln2(x))    # FFN sub-layer
```

This is **pre-norm** (Layer Normalization applied before each sub-layer, not after). Pre-norm is more stable than post-norm for deep networks, with smoother gradient flow — especially important when training from random init without a learning rate warmup period.

**Feed-Forward Network (FFN):**
```
Linear(d_model → d_ff)   # d_ff = 1536 = 4 × d_model
GELU activation           # smoother than ReLU, standard in GPT-style models
Linear(d_ff → d_model)
Dropout
```

The FFN expands the representation to `d_ff = 4 × d_model = 1536` then projects back. This 4× ratio is standard (GPT-2, PaLM, LLaMA). GELU (Gaussian Error Linear Unit) is used instead of ReLU because it provides a smoother gradient around zero, empirically improving training for Transformers.

**Two LayerNorms per block:**
- `ln1`: before attention
- `ln2`: before FFN
- Each has `weight` (γ) and `bias` (β) parameters of size `d_model`

### 4.4 Output Head and Weight Tying

```python
self.lm_head = nn.Linear(d_model, vocab_size, bias=True)
self.lm_head.weight = self.token_emb.weight   # TIED
```

**Weight tying** makes the output projection matrix the same object as the input token embedding matrix. The intuition: a token that is easy to embed is also easy to predict as an output — they share representation. This saves `vocab_size × d_model` parameters (12.3M for Hindi, 6.1M for Bhojpuri) and is standard practice in language models (GPT-2, BERT, T5).

Only the `lm_head` bias is an extra parameter (size `vocab_size`).

The final forward step applies one more LayerNorm (`ln_final`) before the output projection, a practice from GPT-2 that stabilizes the logit distribution.

### 4.5 Parameter Counts

**Parameter budget formula (per layer):**
```
Attention:  4 × d_model²           (W_q, W_k, W_v, W_o — no biases)
FFN:        d_model×d_ff + d_ff    (first linear + bias)
          + d_ff×d_model + d_model  (second linear + bias)
LayerNorms: 2 × 2 × d_model        (2 LNs × (γ+β))
─────────────────────────────────────────────────────────
Per-layer total: 4×384² + 384×1536 + 1536 + 1536×384 + 384 + 4×384
               = 589,824 + 589,824 + 1,536 + 589,824 + 384 + 1,536
               = 1,772,928
```

**Non-layer params:**
```
token_emb:    vocab_size × d_model
pos_emb:      max_seq_len × d_model  = 256 × 384 = 98,304
final_ln:     2 × d_model = 768
lm_head_bias: vocab_size             (weight is tied, only bias is extra)
```

| Component | Model H (Hindi) | Model L (Bhojpuri) |
|-----------|----------------|-------------------|
| vocab_size | 32,000 | 16,000 |
| n_layers | **7** | **10** |
| token_emb | 12,288,000 | 6,144,000 |
| pos_emb | 98,304 | 98,304 |
| Transformer layers | 7 × 1,772,928 = 12,410,496 | 10 × 1,772,928 = 17,729,280 |
| final_ln | 768 | 768 |
| lm_head bias | 32,000 | 16,000 |
| **Total** | **24,829,568 (24.83M)** | **23,988,352 (23.99M)** |

Both are close to the 25M target. The n_layers differ because weight tying removes the large output projection matrix — Hindi's bigger vocab means a bigger embedding table, leaving fewer "slots" for layers within the 25M budget.

**Why does n_layers differ?**
- Model H: vocab=32K → token_emb = 12.3M, leaving 12.5M for 7 layers
- Model L: vocab=16K → token_emb = 6.1M, leaving 17.9M for 10 layers

More layers in Model L partially compensates for having less data — deeper models can learn more abstract representations from fewer tokens.

---

## 5. Training Pipeline

File: `scripts/train.py`. Runs on CPU locally or GPU on Google Colab.

### 5.1 Optimizer

```python
decay    = [p for n, p in model.named_parameters() if p.dim() >= 2]   # weight matrices
no_decay = [p for n, p in model.named_parameters() if p.dim() <  2]   # biases, LN params

optimizer = AdamW(
    [{"params": decay,    "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
)
```

**AdamW** (Adam with decoupled weight decay):
- Uses first and second moment estimates of gradients for adaptive per-parameter learning rates
- `betas=(0.9, 0.95)`: β₁=0.9 controls the momentum (exponential decay of gradient mean), β₂=0.95 controls the adaptive learning rate (exponential decay of gradient variance). β₂=0.95 is more aggressive than Adam's default 0.999 — discards old gradient history faster, better for Transformer training
- `eps=1e-8`: numerical stability in the denominator
- `weight_decay=0.1` on 2D parameters only — L2 regularization on weight matrices (linear layers, embedding tables) to prevent overfitting
- `weight_decay=0.0` on 1D parameters (biases, LayerNorm γ/β) — standard practice; regularizing these can hurt training dynamics

**Why AdamW not Adam?**
In vanilla Adam, weight decay is applied to the gradient update, which interacts with the adaptive learning rate and is often too weak. AdamW decouples weight decay from the gradient step — it applies it directly to the weights before the gradient update, making it more effective at preventing overfitting.

### 5.2 Learning Rate Schedule

```python
def get_lr(step, warmup_steps, max_steps, max_lr):
    min_lr = max_lr * 0.1
    if step < warmup_steps:
        return max_lr * step / warmup_steps       # linear warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(π × progress))  # cosine decay
```

Three phases:
1. **Linear warmup** (0 → warmup_steps): LR ramps from 0 to `max_lr`. Prevents large gradient updates at initialization when weights are random.
2. **Cosine decay** (warmup_steps → max_steps): LR smoothly decays following a cosine curve from `max_lr` to `min_lr = 0.1 × max_lr`.
3. **Floor** (step ≥ max_steps): stays at `min_lr` = 3e-5. Never goes fully to zero — the model keeps refining.

| | Model H | Model L |
|---|---|---|
| max_lr | 3e-4 | 3e-4 |
| min_lr | 3e-5 | 3e-5 |
| warmup_steps | 2,000 | 2,000 |
| max_steps (Colab) | 120,000 | 300,000 |

**Why cosine decay?**
Linear decay drops too fast early and too slow late. Cosine decay is gentle at first (high LR for exploration), then progressively more aggressive (low LR for fine refinement). This matches the training dynamics well — the model needs higher LR when loss is still falling fast, and lower LR for final convergence.

### 5.3 Gradient Clipping

```python
grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
```

`grad_clip = 1.0` — if the global gradient L2 norm exceeds 1.0, all gradients are rescaled so the norm equals exactly 1.0. This prevents gradient explosion, which can occur when long sequences create very large products of gradients through the chain rule. Tracking `grad_norm` in the log is useful — spikes above ~2-3 indicate unstable steps.

### 5.4 Checkpointing

```python
torch.save({
    "model_state_dict":     model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "step":                 step,
    "config":               vars(config),
}, path)
```

- Saves every `save_every` steps (5,000 on Colab) and at the final step
- Saves both model weights AND optimizer state — critical for correct resumption, since AdamW's moment estimates contain training history that must be restored
- `config` is saved alongside the weights so checkpoints are self-describing
- Resume: `load_checkpoint(path, model, optimizer)` restores all state and returns `step` to continue from

**Why save optimizer state?**
If you resume training with a fresh optimizer, the moment estimates (m, v in Adam) start at zero. This causes an effective learning rate spike at the resume point — the optimizer hasn't "warmed up" its estimates yet. Without optimizer state, you'd see a loss spike and degraded training quality after resumption.

### 5.5 Logging

Every `log_every` steps, appends a JSON line to `train_log.jsonl`:
```json
{"step": 1000, "loss": 5.1234, "lr": 0.00028, "grad_norm": 0.8123, "tokens_per_sec": 85000}
```
Every `val_every` steps:
```json
{"step": 1000, "val_loss": 5.4321}
```

This log is used by the notebook to plot loss curves and track convergence.

---

## 6. Evaluation Suite

File: `scripts/evaluate.py`. All metrics work on both CPU and GPU, on any checkpoint.

### 6.1 Intrinsic Metrics: PPL and BPB

**Perplexity (PPL):**
```
PPL = exp(mean cross-entropy loss)
```
- Measures how "surprised" the model is by the validation set
- Lower is better; a random model on vocab=32K would score PPL≈32,000
- Depends on vocabulary size — PPL for a 32K-vocab model is not directly comparable to a 16K-vocab model

**Bits-per-Byte (BPB):**
```
BPB = CE_loss(nats) × log₂(e) / avg_bytes_per_token
    = CE_loss(nats) × 1.4427 / (fertility × 3.0)
```
where:
- `fertility` = average characters per token (Hindi sp_bpe ≈ 4.091, Bhojpuri sp_bpe ≈ 3.901)
- 3.0 bytes per Devanagari character (UTF-8 encodes each Devanagari codepoint in 3 bytes)
- `avg_bytes_per_token` ≈ 12.3 (Hindi), ≈ 11.7 (Bhojpuri)

**Why BPB instead of just PPL for cross-model comparison?**
PPL is vocabulary-dependent — a model with a 16K vocab can achieve lower perplexity than a 32K-vocab model purely because there are fewer possible next tokens, not because it's "better". BPB normalizes by the byte-level information content, making Model H and Model L directly comparable. BPB below 1.0 means the model compresses text better than a naive byte-level model.

### 6.2 Generation

`GPTLanguageModel.generate(prompt_ids, max_new_tokens, temperature, device)`:

```python
for _ in range(max_new_tokens):
    x_cond = x[:, -max_seq_len:]        # clip to context window
    logits, _ = model(x_cond)
    next_logits = logits[0, -1, :]      # logits for next token (B=1, last position)

    if temperature == 0:
        next_id = next_logits.argmax()  # greedy
    else:
        probs = softmax(next_logits / temperature)
        next_id = multinomial(probs, 1) # stochastic sampling
```

**Temperature parameter:**
- `temperature < 1.0` (e.g., 0.5): sharpens the probability distribution → more confident, repetitive output
- `temperature = 1.0`: unmodified softmax → balanced output
- `temperature > 1.0` (e.g., 1.5): flattens the distribution → more random, creative, sometimes incoherent

Generation stops on `eos_id=3` or when `max_new_tokens` is reached.

### 6.3 BLEU-4

```python
def compute_bleu(references, hypotheses, max_n=4) -> float:
```

Corpus-level BLEU-4 (0–100 scale):
1. For each n ∈ {1,2,3,4}: count "clipped" n-gram matches — each n-gram in the hypothesis can match at most as many times as it appears in the reference
2. Precision_n = clipped_matches_n / total_n_grams_in_hypotheses
3. log_BLEU = (1/4) × Σ log(Precision_n)
4. Brevity penalty (BP): `exp(1 - |ref|/|hyp|)` if hypothesis is shorter; 1 otherwise
5. BLEU = BP × exp(log_BLEU) × 100

For open-ended generation evaluation, the "reference" is the actual continuation of the text after the prompt. BLEU-4 = 0 is common here — exact 4-gram matches between a generated continuation and a single reference continuation are very rare. BLEU-4 is more meaningful when there are multiple references or the generation task is constrained (translation, summarization).

### 6.4 chrF

```python
def compute_chrf(references, hypotheses, n=6, beta=2.0) -> float:
```

Character n-gram F-score (0–100):
- Computes precision and recall over **character 6-grams** (overlapping windows of 6 chars)
- `beta=2.0`: recall-weighted (β²=4 means recall counts 4× more than precision)
- F = (1 + β²) × P × R / (β² × P + R)

**Why chrF for Devanagari?**
Devanagari is a morphologically rich script where character-level n-grams capture sub-word morphological patterns. Word-level metrics like BLEU-4 don't capture partial word matches, but chrF does. A generated word like `जाएगा` partially matching reference `जाना` scores non-zero on chrF but 0 on BLEU.

### 6.5 ROUGE-L

```python
def compute_rouge_l(references, hypotheses) -> float:
```

Sentence-level ROUGE-L F1, averaged (0–100):
- Finds the Longest Common Subsequence (LCS) between reference and hypothesis token sequences
- `P = LCS / len(hyp)`, `R = LCS / len(ref)`, `F = 2PR/(P+R)`
- LCS uses a rolling 2-row DP array (`O(len_ref)` space instead of `O(len_ref × len_hyp)`)

ROUGE-L measures structural (order-preserving) overlap. Unlike BLEU which requires contiguous n-grams, ROUGE-L allows gaps — it captures whether the model generates the same content in the same order even with interpolated tokens.

### 6.6 Diversity Metrics

**Distinct-n** (`evaluate.distinct_n`):
```
Distinct-n = unique n-grams / total n-grams  (across all generated sequences)
```
- Distinct-1: unique unigrams / total unigrams — how varied the vocabulary is
- Distinct-2: unique bigrams / total bigrams — how varied the word pairs are
- Range: 0 (fully repetitive) to 1 (every n-gram unique)
- Undertrained models tend to collapse to a small set of frequent tokens (low Distinct-1)

**Repetition rate** (`evaluate.repetition_rate`):
```
rep_n = count(n-grams with count > 1) / total unique n-grams
```
- Fraction of unique n-grams that appear more than once in the generated sequence
- High repetition-4 (>0.1) indicates the model is "stuck" generating the same patterns

### 6.7 Attention Analysis

Three visualization tools, all computed from attention weights captured at forward time:

**Attention heatmap** (`attention_heatmap`):
- Takes stored `attn_weights` tensor `(B, h, T, T)` for one head of one layer
- Displays a `T×T` grid where cell `(i,j)` shows how much query position `i` attends to key position `j`
- Rows = query positions, columns = key positions
- Causal mask guarantees upper triangle is zero (no future attention)
- At early training: typically diffuse/uniform (model hasn't learned what to focus on)
- At convergence: expect specialized patterns — some heads focus on previous token, some attend to syntactic anchors

**Attention entropy** (`attention_entropy`):
```
H_head = -Σ_j a_ij × log(a_ij)   (averaged over query positions and batch)
```
- Shannon entropy of the attention distribution per head per layer
- Returns `(n_layers, n_heads)` matrix
- High entropy ≈ diffuse, uniform attention (looks at everything)
- Low entropy ≈ sharp, focused attention (looks at specific positions)
- Expected progression: early training → high entropy everywhere; converged model → lower entropy in later layers, specialized heads

**Mean attention distance** (`mean_attention_distance`):
```
dist_head = Σ_j a_ij × |i - j|   (averaged over query positions and batch)
```
- Average number of tokens between query and its attended keys
- Low distance ≈ local attention (focuses on recent context, like a bigram)
- High distance ≈ long-range attention
- GPT-style models typically develop a mixture: early layers local, later layers more global

**Capturing attention weights:**
```python
model.enable_attn_capture()   # sets return_attn=True in all CausalSelfAttention modules
logits, _ = model(x)
all_weights = model.get_all_attn_weights()   # list of (B, h, T, T) tensors, one per layer
model.disable_attn_capture()
```
This is disabled during training to avoid the memory overhead of storing `n_layers` full attention matrices.

---

## 7. Model H vs Model L: Side-by-Side Comparison

| Property | Model H (Hindi) | Model L (Bhojpuri) |
|-----------|----------------|-------------------|
| Language | Hindi | Bhojpuri |
| Tokenizer | sp_bpe, 32K vocab | sp_bpe, 16K vocab |
| d_model | 384 | 384 |
| n_layers | **7** | **10** |
| n_heads | 6 | 6 |
| d_k (head dim) | 64 | 64 |
| d_ff | 1536 | 1536 |
| max_seq_len | 256 | 256 |
| Total params | **24,829,568** | **23,988,352** |
| Embedding params | 12,288,000 + 98,304 | 6,144,000 + 98,304 |
| Transformer layers | 12,410,496 | 17,729,280 |
| Config | `configs/model_h.yaml` | `configs/model_l.yaml` |
| Colab max_steps | 120,000 | 300,000 |
| Colab batch_size | 32 | 32 |
| Warmup steps | 2,000 | 2,000 |
| Checkpoint dir | `checkpoints/model_h/` | `checkpoints/model_l/` |
| Notebook (Colab) | `phase2_hindi.ipynb` | `phase2_bhojpuri.ipynb` |
| Notebook (CPU) | `phase2_hindi_cpu.ipynb` | `phase2_bhojpuri_cpu.ipynb` |

**Tokens seen per epoch (Colab training):**
- Model H: 32 × 256 × 120,000 = **983,040,000 tokens** (~1.8 epochs of 543M-token train set)
- Model L: 32 × 256 × 300,000 = **2,457,600,000 tokens** (~several epochs given Bhojpuri's smaller corpus)

Model L is trained for more steps because Bhojpuri has less data — multiple passes over the data are needed to reach comparable convergence.

---

## 8. CPU Verification Run Results (Model H)

The CPU run is a **sanity check**, not full training. It verifies the full pipeline end-to-end.

| Parameter | Value |
|-----------|-------|
| Hardware | CPU (local machine, PyTorch 2.14.0+cpu) |
| batch_size | 4 |
| max_seq_len | 256 |
| max_steps | 500 |
| warmup_steps | 50 |
| Throughput | ~1,700 tokens/sec |
| Total tokens seen | ~500K (0.09% of train set) |

**Training loss curve:**

| Step | Train Loss | Val Loss | PPL |
|------|-----------|----------|-----|
| 0 | 10.45 | — | — |
| 100 | 7.76 | 8.51 | 4,981 |
| 200 | 7.41 | 8.24 | 3,801 |
| 300 | 6.98 | 8.23 | 3,750 |
| 400 | 7.28 | 8.10 | 3,288 |
| 490 | 6.48 | — | — |

**Final metrics (500-step checkpoint):**

| Metric | Value |
|--------|-------|
| Val Loss | 6.9912 nats |
| PPL | 1086.99 |
| BPB | 0.8218 |

BPB=0.82 is already below 1.0, meaning the model compresses Devanagari text better than a naive byte-level baseline even after just 500 steps. PPL=1087 will drop substantially with full training (expected final range: 30–80).

**Attention analysis at 500 steps:**
- Mean entropy ≈ 1.51 nats — diffuse attention (expected for early training)
- Layer 2, Head 0 shows the lowest entropy (1.043) — one head already beginning to specialize
- Mean attention distance ≈ 2.5–3 tokens across all heads — all short-range at this stage; long-range specialization emerges with more training

---

## 9. Colab GPU Training Plan

| | Model H | Model L |
|---|---|---|
| Notebook | `phase2_hindi.ipynb` | `phase2_bhojpuri.ipynb` |
| GPU | T4 (free Colab) or A100 (Colab Pro) | same |
| batch_size | 32 | 32 |
| max_steps | 120,000 | 300,000 |
| Estimated T4 time | ~24–36 hours | ~60–90 hours |
| Save to | Google Drive `checkpoints/model_h/` | Google Drive `checkpoints/model_l/` |
| Resume | `--resume /path/to/ckpt.pt` | same |
| Expected final PPL | 30–80 | TBD (less data) |

Checkpoints saved every 5,000 steps — training can be paused and resumed across multiple Colab sessions.

---

## 10. Design Decisions and Rationale

### Why decoder-only and not encoder-decoder?
The task is language modeling (next-token prediction), not sequence-to-sequence. Decoder-only GPT-style architectures are simpler, more efficient for pure LM pretraining, and scale better at the ~25M parameter range. Encoder-decoder (like T5) is better suited for translation or summarization tasks.

### Why pre-norm (LayerNorm before sub-layer)?
Post-norm (original "Attention is All You Need" layout) can be unstable at random initialization, requiring careful learning rate tuning. Pre-norm provides better gradient flow — the residual stream passes directly through unchanged while the normalized branch gets transformed. This makes training stable from step 0 without requiring warmup as strongly.

### Why learned positional embeddings (not sinusoidal)?
Sinusoidal embeddings are fixed and follow a mathematical formula. Learned embeddings are updated by gradient descent to best serve the model's needs. For sequences up to 256 tokens (our max_seq_len), learned embeddings work at least as well and are simpler to implement. The trade-off is that learned embeddings don't generalize to sequence lengths seen for the first time at test time, but since we cap inputs at 256 this is not an issue.

### Why GELU and not ReLU?
GELU (Gaussian Error Linear Unit): `x × Φ(x)` where Φ is the standard normal CDF. It's smoother than ReLU near zero and has a slight negative slope for small negative values (like a soft version of ELU). Empirically outperforms ReLU in Transformer models. Used in GPT-2, BERT, and most modern architectures.

### Why weight tying?
Reduces parameters by `vocab_size × d_model` (12.3M for Hindi) without hurting performance — in practice it slightly improves it by enforcing a shared representation between input tokens and output predictions. Standard in language models since Inan et al. (2017).

### Why `array.array('l')` for the token buffer?
Python lists of integers use 28 bytes per element (object overhead). `array.array('l')` (signed long) uses exactly 8 bytes per element. For a 543M-token corpus, this is 4.3 GB vs 15.2 GB — the difference between feasible on a 16GB machine and impossible. The `array.array` type supports slicing and `.extend()` like a list, so dataset code is minimal.

### Why ignore_index=0 in cross-entropy loss?
Token ID 0 is the pad token. When a chunk's length isn't a multiple of `seq_len`, pad tokens may appear. We don't want the model to "learn" that pad tokens are predictable — they carry no linguistic information. `ignore_index=0` tells PyTorch's `F.cross_entropy` to skip positions where the target is 0, so pad tokens don't contribute to the loss gradient.

---

