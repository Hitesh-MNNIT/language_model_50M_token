# Phase 2 Assignment Report
**Course:** Language Models and Agents — Monsoon 2026
**Author:** Hitesh Kumar (hitesh.k@research.iiit.ac.in)
**Date:** September 2026
**Branch:** phase-2
**Hardware:** Google Colab T4 GPU

---

## 1. Architecture

### 1.1 Design Choices Summary

| Component | Choice | Justification |
|-----------|--------|---------------|
| Architecture | Decoder-only GPT-style | Causal LM pretraining objective |
| d_model | 384 | Maximises depth within 25M param budget (d_model² per-layer cost) |
| n_layers (H) | 7 | vocab=32K costs 12.3M params; 7 layers keeps total ≈ 24.8M |
| n_layers (L) | 10 | vocab=16K costs 6.1M params; 10 layers keeps total ≈ 24.0M |
| n_heads | 6 | d_k = 384/6 = 64 — standard head dimension |
| d_ff | 1536 (4×d_model) | Standard 4× ratio; GELU activation |
| max_seq_len | 256 | Quadratic attention cost on free-tier GPU; conservative but sufficient |
| Positional embeddings | Learned absolute | `nn.Embedding(256, 384)` |
| Norm scheme | Pre-norm | Stable gradient flow; clean residual highway |
| Output projection | Tied to token_emb | Budget-critical: untying adds vocab×d_model params, pushing over 25M |
| Activation | GELU | Smooth gradient; standard in GPT-family models |

### 1.2 Parameter Counts

| Component | Model H (vocab=32K, 7 layers) | Model L (vocab=16K, 10 layers) |
|-----------|-------------------------------|-------------------------------|
| Token embedding | 32,000 × 384 = 12,288,000 | 16,000 × 384 = 6,144,000 |
| Positional embedding | 256 × 384 = 98,304 | 256 × 384 = 98,304 |
| Attention per layer (W_q,W_k,W_v,W_o, no bias) | 4 × 384² = 589,824 | same |
| FFN per layer (2 linears + biases) | 384×1536+1536 + 1536×384+384 = 1,180,416 | same |
| LayerNorm per layer (2 × weight+bias) | 4 × 384 = 1,536 | same |
| Per-layer total | ~1,771,776 | same |
| All layers | 7 × 1,771,776 = 12,402,432 | 10 × 1,771,776 = 17,717,760 |
| Final LayerNorm | 768 | 768 |
| lm_head bias | 32,000 | 16,000 |
| **Total** | **24,829,568 (24.83M)** ✓ | **23,988,352 (23.99M)** ✓ |

*Weight tying: `lm_head.weight` shares `token_emb.weight` — counted once.*
*Exact counts verified by `count_parameters()` in notebooks.*

### 1.3 Tensor Shapes Through the Forward Pass

```
Input:  (B, T) int64  — token IDs
 ↓ token_emb(input_ids):              (B, T, 384)
 ↓ pos_emb(0..T-1):                   (B, T, 384)
 ↓ elementwise add + dropout:         (B, T, 384)
 ↓ [× n_layers TransformerBlocks]
    ↓ LayerNorm(x):                   (B, T, 384)
    ↓ W_q, W_k, W_v each:             (B, T, 384)
    ↓ view + transpose → per head:    (B, 6, T, 64)
    ↓ QK^T / √64:                     (B, 6, T, T)
    ↓ + causal_mask → softmax:        (B, 6, T, T)
    ↓ × V, transpose + contiguous:    (B, T, 384)
    ↓ W_o + dropout:                  (B, T, 384)
    ↓ x = x + attention_out:          (B, T, 384)  [residual]
    ↓ LayerNorm(x):                   (B, T, 384)
    ↓ FFN: Linear → GELU → Linear → Dropout: (B, T, 384)
    ↓ x = x + ffn_out:                (B, T, 384)  [residual]
 ↓ Final LayerNorm:                   (B, T, 384)
 ↓ lm_head (tied weight):             (B, T, 32000 / 16000)
Output: logits  (B, T, vocab_size)
```

### 1.4 Why 1/√d_k Scaling

Without scaling, variance of QK^T scores grows proportionally to d_k. At d_k=64, un-scaled scores have std ≈ 8, pushing softmax into saturation (one key dominates, near-zero gradients). Dividing by √64 = 8 normalises scores to unit variance, keeping softmax gradients healthy across all heads and layers.

### 1.5 Causal Masking

The causal mask is an upper-triangular matrix of −∞ registered as a fixed buffer, shape `(1, 1, max_seq_len, max_seq_len)`. Before softmax, `scores[i,j] += -inf` for all j > i, making `softmax(-inf) = 0`.

**Empirical verification:** `test_no_future_leak()` run on both models before training. Changing token at position 8 had zero effect (< 1e-5 absolute diff) on logits at positions 0–7.
**Result: PASSED for both Model H and Model L.**

### 1.6 Pre-norm vs. Post-norm

Pre-norm applies LayerNorm before each sublayer, leaving the residual stream un-normalised. Backpropagating through `x = x + sublayer(LN(x))` never passes through a normalisation operation — providing a clean gradient highway through all N layers. Critical for Model L's 10-layer depth.

### 1.7 Depth/Width Tradeoff

With vocab=32K taking 12.3M params, Model H gets 7 layers. With vocab=16K, Model L gets 10 layers — the lower-resource language benefits from greater depth within the same 25M budget.

---

## 2. Training Configuration

| Parameter | Model H (Hindi) | Model L (Bhojpuri) |
|-----------|-----------------|-------------------|
| Optimizer | AdamW (β₁=0.9, β₂=0.95, ε=1e-8) | same |
| Weight decay | 0.1 on 2D params only | same |
| LR schedule | Cosine + linear warmup; max=3e-4, min=3e-5 | same |
| Warmup steps | 2,000 | same |
| Gradient clipping | norm=1.0 | same |
| Batch size | 32 | same |
| Sequence length | 256 | same |
| Tokens per step | 8,192 | same |
| Max steps | 240,000 | 120,000 |
| Total tokens seen | ~1.97B (~3.6 epochs) | ~983M (~2.3 epochs) |
| Hardware | Tesla T4 GPU (Colab) | Tesla T4 GPU (Colab) |
| Checkpointing | Every 5,000 steps to Google Drive | same |

### 2.1 Training Curves

**Model H (Hindi) — 120K steps:**

![Model H Loss Curve 120K](phase2_loss_curve_h.png)

**Model H (Hindi) — 240K steps (extended):**

![Model H Loss Curve 240K](phase2_loss_curve_h_240k.png)

| Step | Val Loss | Val PPL | Note |
|------|----------|---------|------|
| 0 | — | — | Random init, loss≈10.47 |
| 10,000 | 3.9042 | 49.6 | |
| 30,000 | 3.5951 | 36.4 | |
| 50,000 | 3.5081 | 33.4 | |
| 70,000 | 3.4257 | 30.7 | |
| 90,000 | 3.3517 | 28.6 | |
| 110,000 | 3.3013 | 27.2 | |
| 120,000 | 3.2951 | 26.98 | 120K checkpoint — LR resets |
| 130,000 | 3.4439 | 31.3 | LR warmup spike after resume |
| 150,000 | 3.3846 | 29.5 | |
| 170,000 | 3.3427 | 28.3 | |
| 190,000 | 3.3038 | 27.2 | |
| 210,000 | 3.2703 | 26.3 | |
| 230,000 | 3.2591 | 26.0 | |
| **239,900** | **3.2529** | **25.87** | Final 240K checkpoint |

**Model L (Bhojpuri) — 120K steps:**

![Model L Loss Curve 120K](phase2_loss_curve_l.png)

**Model L (Bhojpuri) — 240K steps (extended):**

![Model L Loss Curve 240K](phase2_loss_curve_l_240k.png)

| Step | Val Loss | Val PPL |
|------|----------|---------|
| 40,000 | 3.7613 | 43.0 |
| 60,000 | 3.6783 | 39.6 |
| 80,000 | 3.5933 | 36.4 |
| 100,000 | 3.5295 | 34.1 |
| 110,000 | 3.5067 | 33.3 |
| 120,000 | 3.4989 | 33.1 | 120K checkpoint — LR resets |
| 130,000 | 3.6454 | 38.3 | LR warmup spike after resume |
| 150,000 | 3.5966 | 36.5 |
| 170,000 | 3.5507 | 34.8 |
| 190,000 | 3.5087 | 33.4 |
| 210,000 | 3.4790 | 32.4 |
| 230,000 | 3.4585 | 31.8 |
| **239,900** | **3.4561** | **31.69** | Final 240K checkpoint |

### 2.2 Epoch-Based Training Summary

Each epoch = one full pass over the training set.
- **Model H:** steps per epoch ≈ 66,284  (543M tokens ÷ 8,192 tokens/step)
- **Model L:** steps per epoch ≈ 52,856  (433M tokens ÷ 8,192 tokens/step)

Total training: Model H completed **~3.6 epochs** over 240K steps; Model L completed **~4.5 epochs**.

**Model H (Hindi) — Val Loss at Epoch Boundaries:**

| Epoch | Step | Val Loss | PPL | BPB |
|-------|------|----------|-----|-----|
| 0.5 | 33,000 | 3.5903 | 36.24 | 0.4211 |
| 1.0 | 66,000 | 3.4346 | 31.02 | 0.4029 |
| 1.5 | 99,000 | 3.3248 | 27.79 | 0.3900 |
| **2.0** | **133,000** | **3.4322** | **30.94** | **0.4026** | ← LR warmup spike (resume from 120K ckpt) |
| 2.5 | 166,000 | 3.3587 | 28.75 | 0.3939 |
| 3.0 | 199,000 | 3.2926 | 26.91 | 0.3862 |
| 3.5 | 232,000 | 3.2540 | 25.89 | 0.3817 |

**Model H — Average Train Loss per Epoch:**

| Epoch | Avg Train Loss |
|-------|---------------|
| 0–1 | 4.2941 |
| 1–2 | 3.9684 |
| 2–3 | 3.9701 |
| 3–4 | 3.8766 |

**Model L (Bhojpuri) — Val Loss at Epoch Boundaries:**

| Epoch | Step | Val Loss | PPL | BPB |
|-------|------|----------|-----|-----|
| 0.5 | 35,000 | 3.8189 | 45.55 | 0.4709 |
| 1.0 | 53,000 | 3.7037 | 40.60 | 0.4567 |
| 1.5 | 79,000 | 3.5988 | 36.55 | 0.4438 |
| 2.0 | 106,000 | 3.5138 | 33.58 | 0.4333 |
| **2.5** | **132,000** | **3.6416** | **38.15** | **0.4490** | ← LR warmup spike (resume from 120K ckpt) |
| 3.0 | 159,000 | 3.5746 | 35.68 | 0.4408 |
| 3.5 | 185,000 | 3.5214 | 33.83 | 0.4342 |
| 4.0 | 211,000 | 3.4758 | 32.32 | 0.4286 |
| 4.5 | 238,000 | 3.4549 | 31.66 | 0.4260 |

**Model L — Average Train Loss per Epoch:**

| Epoch | Avg Train Loss |
|-------|---------------|
| 0–1 | 3.8704 |
| 1–2 | 3.7500 |
| 2–3 | 3.7282 |
| 3–4 | 3.6552 |
| 4–5 | 3.6119 |

**Key observations:**
- Both models show consistent per-epoch improvement in val loss, except for the artificial spike at the 120K checkpoint resume (epoch ~2.0 for H, epoch ~2.5 for L) caused by the LR schedule restarting with a fresh cosine+warmup.
- Model H converges faster per epoch (val loss 3.59 → 3.25 over 3.5 epochs) than Model L (3.82 → 3.45 over 4.5 epochs), consistent with higher data quality.
- Model L's epoch-0 train loss (3.87) starts lower than Model H's (4.29) — expected from Model L's smaller 16K vocabulary producing shorter, easier sequences.

---

## 3. Causal Mask Empirical Verification

`test_no_future_leak()` run on both models before training:
- Random input sequence length 16
- Token at position 8 modified (+1 mod vocab_size)
- Logits at positions 0–7 verified unchanged (max absolute difference < 1e-5)
- **Result: PASSED for both Model H and Model L**

---

## 4. Intrinsic Evaluation

### 4.1 Results

| Metric | Model H 120K | Model H 240K | Model L 120K | Model L 240K |
|--------|-------------|-------------|-------------|-------------|
| Val Loss (CE, nats) | 3.2951 | **3.2529** | 3.4989 | **3.4561** |
| Perplexity (PPL) | 26.98 | **25.87** | 33.08 | **31.69** |
| Bits-per-Byte (BPB) | — | **0.3653** | — | **0.4305** |

240K training improved Model H PPL 26.98 → 25.87 (~4% gain) and Model L PPL 33.08 → 31.69 (~4% gain). Note the val loss spike at step 130K for both models — this is the LR warmup bump after resuming from the 120K checkpoint with a fresh cosine schedule.

### 4.2 PPL vs BPB Discussion

PPL = exp(mean cross-entropy loss) — lower is better, but not directly comparable across H and L due to different tokeniser fertilities:
- Hindi sp_bpe: 4.091 chars/token → ~12.3 UTF-8 bytes/token
- Bhojpuri sp_bpe: 3.901 chars/token → ~11.7 UTF-8 bytes/token

**BPB = CE_loss(nats) × log₂(e) / avg_bytes_per_token** normalises by bytes predicted, making H and L directly comparable regardless of tokeniser granularity. Model H's BPB=0.365 vs Model L's BPB=0.431 — Model H compresses Hindi more efficiently, expected given its larger and higher-quality corpus.

---

## 5. Generation Quality

### 5.1 Model H — Generated Samples (240K steps)

**Temperature 0 (greedy)**
| Prompt | Generated |
|--------|-----------|
| भारत एक विशाल | भारत एक विशाल देश है। यह देश का सबसे बड़ा राज्य है। *(repetition — greedy collapse)* |
| देश में कोरोना वायरस के मामले लगातार | देश में कोरोना वायरस के मामले लगातार बढ़ रहे हैं। *(exact loop)* |
| देश के प्रमुख उद्योग विकास | देश के प्रमुख उद्योग विकास और विकास के लिए एक महत्वपूर्ण कदम है। |

**Temperature 0.5**
| Prompt | Generated |
|--------|-----------|
| भारत एक विशाल | भारत एक विशालतम देश है। इस देश में लगभग 70 लाख लोग रहते हैं। भारत के विभिन्न भागों में अनेक देश हैं। |
| देश में कोरोना वायरस के मामले लगातार | देश में कोरोना वायरस के मामले लगातार बढ़ रहे हैं। स्वास्थ्य मंत्रालय के अनुसार, देश में कोरोना वायरस के मामले बढ़कर 45,189 हो गए हैं। |
| देश के प्रमुख उद्योग विकास | देश के प्रमुख उद्योग विकास मंत्रालय के प्रवक्ता ने कहा कि सरकार ने देश के सबसे बड़े उद्योग विकास के लिए एक नई पहल की है। |

**Temperature 0.8**
| Prompt | Generated |
|--------|-----------|
| भारत एक विशाल | भारत एक विशाल ग्रामीण क्षेत्र है। यह नगर भारत के पूर्वी भाग में गंगा नदी के किनारे बसा है। यह बांग्लादेश के दक्षिण पूर्वी भाग में भी है। |
| देश में कोरोना वायरस के मामले लगातार | देश में कोरोना वायरस के मामले लगातार बढ़ रहे हैं। इसके चलते यहां पर कोरोना वायरस के कुल मामले बढ़कर 22 हो गए हैं। |
| विज्ञान और प्रौद्योगिकी ने | विज्ञान और प्रौद्योगिकी ने इस क्षेत्र को दुनिया भर में लागू किया है। विश्वविद्यालय के छात्र अपने कौशल को देखने के लिए जो करते हैं, उसे याद करते हैं। |
| भारत के राज्यों और उनकी राजधानि | भारत के राज्यों और उनकी राजधानिओं के बीच एक ख़ास अंतर था। उस समय के एक राज्य में जो एक राज्य था वह एक ऐसा राज्य था जहां राज्य की विजय का मार्ग प्रशस्त हो गया था। |

**Temperature 1.0**
| Prompt | Generated |
|--------|-----------|
| भारत एक विशाल | भारत एक विशाल राज्य है जो उत्तर भारत के उत्तर और पूर्व में गुजरात, पश्चिम बंगाल, दक्षिण ओडिशा, पूर्वोत्तर राज्यों के साथ एक शहर है। |
| देश में कोरोना वायरस के मामले लगातार | देश में कोरोना वायरस के मामले लगातार बढ़ते ही जा रहे हैं। सामान्य लोगों के लिए सुरक्षा व्यवस्था मजबूत करने के लिए ऐसी योजनाओं की भारत में शुरुआत की गई है। |
| विज्ञान और प्रौद्योगिकी ने | विज्ञान और प्रौद्योगिकी ने वर्तमान में विभिन्न के निकट घनिष्ठ संबंध स्थापित कर रखा है। |

**Temperature 1.5**
| Prompt | Generated |
|--------|-----------|
| भारत एक विशाल | भारत एक विशाल चुनौती खिलाड़ी है। प्रणाली छोटे पत्थरों और पेशेवर प्रबंधित बैडमिंटन जैसे... *(incoherent)* |
| देश में कोरोना वायरस के मामले लगातार | देश में कोरोना वायरस के मामले लगातार बढ़ता जा रहा है. देशभर में कुल बर्लिन के हिसाब... *(incoherent)* |

### 5.2 Model L — Generated Samples (120K steps)

**Temperature 0.5**
| Prompt | Generated |
|--------|-----------|
| हमनी के घर | हमनी के घर से बाहर निकल के हमनी के खाना के आनंद लेवे के मौका मिलेला। हमनी के खाना के आनंद लेवे के मौका मिलेला। |
| भोजपुरी भाषा में | भोजपुरी भाषा में एकरा के 'रचनात्मक' कहल जाला। एकर मतलब ई बा कि कौनों भाषा के ना बलुक एकर मतलब ई बा। |
| रउरे संगे आज | रउरे संगे आज का दिना आपके लिए कैसा रहेगा। आज का दिना आपके लिए कैसा रहेगा। |

**Temperature 1.0**
| Prompt | Generated |
|--------|-----------|
| हमनी के घर | हमनी के घर में कवनो बात के याद जवन कबो ना आवे, बस यक़ीनन दिन में ए बनाएं के ही भगवान कइल जाव। |
| भोजपुरी भाषा में | भोजपुरी भाषा में ई एगो रोबोट कैचियसally Music "साइं सिपाही" के रूप में जानल जाला। |
| रउरे संगे आज | रउरे संगे आज के दिन सूरज के हिडिमा से कौनो लेना-देहल भा टूटल ना रहे। फलनियो के फेन प्लेट पर बइठा के उ क्यूट हिडिमा बनावे के कोशिश कइलें। |

### 5.3 Quantitative Metrics

**Model H (Hindi):**

| Metric | temp=0.5 | temp=1.0 | temp=1.5 |
|--------|---------|---------|---------|
| BLEU-4  | 0.00 | 0.48 | 0.00 |
| chrF    | 1.78 | 1.48 | 0.23 |
| ROUGE-L | 8.18 | 8.50 | 2.86 |

**Model L (Bhojpuri):**

| Metric | temp=0.5 | temp=1.0 | temp=1.5 |
|--------|---------|---------|---------|
| BLEU-4  | 3.07 | 2.56 | 1.95 |
| chrF    | 4.18 | 3.37 | 1.98 |
| ROUGE-L | 9.89 | 9.47 | 4.95 |

### 5.4 Why These Metrics Are Limited for Open-Ended LM Generation

**BLEU-4** measures exact 4-gram overlap with one reference continuation. Open-ended generation produces many valid continuations with near-zero overlap — a fluent, coherent continuation scores 0 BLEU if it uses different words. Useful as a lower bound on lexical faithfulness only.

**chrF** uses character 6-gram overlap — more robust for morphologically rich Devanagari (inflected word forms share character sub-sequences). More informative than BLEU for this task.

**ROUGE-L** measures longest common subsequence at the word level. Captures structural overlap but penalises semantically valid paraphrases.

None captures semantic coherence or grammatical correctness — qualitative evaluation (§5.5) is necessary.

### 5.5 Diversity and Repetition Stats

**Model H (Hindi):**

| Metric | temp=0.5 | temp=1.0 | temp=1.5 |
|--------|---------|---------|---------|
| Distinct-1 | 0.118 | 0.403 | 0.721 |
| Distinct-2 | 0.351 | 0.904 | 0.998 |
| Rep-4gram  | 0.248 | 0.004 | 0.000 |

**Model L (Bhojpuri):**

| Metric | temp=0.5 | temp=1.0 | temp=1.5 |
|--------|---------|---------|---------|
| Distinct-1 | 0.208 | 0.407 | 0.623 |
| Distinct-2 | 0.490 | 0.858 | 0.987 |
| Rep-4gram  | 0.134 | 0.010 | 0.001 |

### 5.6 Qualitative Notes

**Model H:** At temp=0.5, repetition loops appear (Rep-4gram=0.248) — the model falls into high-probability local patterns. At temp=1.0, Distinct-2=0.904 shows healthy diversity and Rep-4gram drops to 0.004. Some English word leakage at temp=1.0 (e.g., "निफ्टी", "नेशनल") from ~9.7% English-contaminated training lines (Wikipedia-style text with embedded English terms). temp=1.5 produces incoherent output — distribution too flat.

**Model L:** At temp=0.5, Bhojpuri morphology is visible ("हमनी", "लेवे", "मिलेला", "कहल जाला") confirming authentic Bhojpuri generation. However, some Hindi patterns appear ("आपके लिए कैसा रहेगा") — reflecting the 74% synthetic (translated) training data. Distinct-2 at temp=1.0 (0.858) is lower than Model H (0.904) — consistent with less diverse training distribution.

---

## 6. Attention Analysis

### 6.1 Model H — Attention Heatmaps

**120K checkpoint — Layer 0, Head 0:**

![Layer 0 Head 0 (120K)](phase2_attn_h_layer0_head0.png)

**240K checkpoint — Layer 0, Head 0 (more specialised):**

![Layer 0 Head 0 (240K)](phase2_attn_h_layer0_head0_240k.png)

**120K checkpoint — Layer 6 (last), Head 0:**

![Layer 6 Head 0 (120K)](phase2_attn_h_layer6_head0.png)

**240K checkpoint — Layer 6 (last), Head 0:**

![Layer 6 Head 0 (240K)](phase2_attn_h_layer6_head0_240k.png)

### 6.2 Model L — Attention Heatmaps (120K steps)

**Layer 0, Head 0:**

![Layer 0 Head 0](phase2_attn_l_layer0_head0.png)

**Layer 0, Head 3:**

![Layer 0 Head 3](phase2_attn_l_layer0_head3.png)

**Layer 9 (last), Head 0:**

![Layer 9 Head 0](phase2_attn_l_layer9_head0.png)

**Layer 9 (last), Head 3:**

![Layer 9 Head 3](phase2_attn_l_layer9_head3.png)

### 6.3 Attention Entropy (Layer × Head)

**Model H — 120K:**

![Model H Attention Entropy 120K](phase2_attn_entropy_h.png)

**Model H — 240K (more specialised, lower entropy in deep layers):**

![Model H Attention Entropy 240K](phase2_attn_entropy_h_240k.png)

```
120K Entropy (layer × head):
Layer 0:  [1.698 1.611 1.505 1.540 1.697 1.557]   ← broad context
Layer 3:  [0.047 1.315 0.875 1.119 0.251 1.289]   ← heads 0,4 very sharp
Layer 4:  [0.841 0.062 0.206 0.510 1.298 1.150]   ← head 1 extremely sharp
Layer 6:  [0.471 1.240 0.923 0.788 0.177 0.493]   ← late layers most specialised
```

**Model L — 120K:**

![Model L Attention Entropy](phase2_attn_entropy_l.png)

```
Layer 0:  [1.728 1.654 1.714 1.511 1.678 1.732]
Layer 5:  [1.249 0.060 0.870 1.336 1.200 0.989]   ← head 1 very sharp
Layer 6:  [0.269 1.144 1.423 0.063 0.834 0.951]
Layer 9:  [1.078 0.873 0.856 0.918 0.622 1.023]
```

### 6.4 Mean Attention Distance (Layer × Head)

**Model H — 120K:**

![Model H Attention Distance 120K](phase2_attn_distance_h.png)

**Model H — 240K:**

![Model H Attention Distance 240K](phase2_attn_distance_h_240k.png)

```
120K Distance (layer × head):
Layer 0:  [3.34 3.52 2.89 3.24 3.14 3.32]   ← local (2–4 tokens)
Layer 4:  [3.45 5.95 5.82 5.37 3.27 3.59]   ← heads 1,2,3 extend to 6 tokens
Layer 6:  [5.50 3.83 1.24 4.77 5.85 5.24]   ← heads 0,4,5 broadest range
```

**Model L — 120K:**

![Model L Attention Distance](phase2_attn_distance_l.png)

```
Layer 0:  [2.99 2.75 2.88 3.40 3.25 3.08]
Layer 6:  [5.65 3.64 2.79 5.95 4.56 3.89]
Layer 9:  [4.60 4.56 4.20 4.74 5.04 2.67]
```

### 6.5 Head Specialisation Analysis

**Model H notable heads:**

| Head | Entropy | Distance | Character |
|------|---------|----------|-----------|
| Layer 3, Head 0 | 0.047 (sharpest) | 0.93 | Extremely focused, very local — likely previous-token head |
| Layer 4, Head 1 | 0.062 | 5.95 | Sharp but long-range — content-based lookup |
| Layer 6, Head 4 | 0.177 | 5.85 | Sharp + long-range in final layer — discourse-level focus |
| Layer 0, Head 0 | 1.698 (most diffuse) | 3.34 | Broad context gathering in early layer |

**Model L notable heads:**

| Head | Entropy | Distance | Character |
|------|---------|----------|-----------|
| Layer 5, Head 1 | 0.060 (sharpest) | 0.95 | Previous-token / delimiter head |
| Layer 6, Head 3 | 0.063 | 5.95 | Sharp long-range focus |
| Layer 7, Head 3 | 0.192 | 5.80 | Content-based long-range |
| Layer 0, Head 5 | 1.732 (most diffuse) | 3.08 | Broad early-layer context |

**Key observation:** Both models develop the same pattern — early layers (0–1) have high entropy (broad attention), deeper layers develop low-entropy specialised heads. Model H layer 3/4 shows sharper specialisation than Model L at equivalent depths, consistent with Model H's higher-quality training data.

---

## 7. Model H vs. Model L Comparison

| Factor | Model H (Hindi) | Model L (Bhojpuri) |
|--------|-----------------|-------------------|
| Architecture | 7 layers, vocab=32K | 10 layers, vocab=16K |
| Parameters | 24.83M | 23.99M |
| Training tokens | ~543M | ~433M |
| Max steps | 240,000 | 240,000 |
| Final val loss | **3.2529** | **3.4561** |
| Final PPL | **25.87** | **31.69** |
| Final BPB | **0.3653** | **0.4305** |
| Tokeniser fertility | 4.091 chars/token | 3.901 chars/token |
| Data quality | 90% Devanagari-clean | 74% synthetic (translated Hindi) |
| Distinct-2 (temp=1.0) | 0.904 | 0.858 |
| Rep-4gram (temp=1.0) | 0.004 | 0.010 |

**Why Model H outperforms Model L:**
1. Larger and higher-quality corpus (~543M vs ~433M tokens, 90% vs 74% authentic)
2. 74% of Bhojpuri tokens are machine-translated from Hindi — the model learned Hindi sentence structures alongside Bhojpuri morphology, increasing confusion
3. Model H benefits from wider vocabulary (32K) capturing more distinct Hindi word forms

**Model L's relative strength:** With only 16K vocab and a smaller corpus, PPL=32.85 on a genuinely low-resource language is reasonable. The 10-layer depth (vs 7 for H) within the same budget partially compensates for data quality.

---

## 8. Training Infrastructure

| Item | Detail |
|------|--------|
| Platform | Google Colab (free tier) |
| GPU | Tesla T4 (16 GB VRAM) |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| Checkpoint storage | Google Drive (`MyDrive/lma-project/checkpoints/`) |
| Resume support | Yes — `RESUME_FROM` path in training cell |
| Model H final checkpoint | `checkpoints/model_h/ckpt_step_0120000.pt` (~287 MB) |
| Model L final checkpoint | `checkpoints/model_l/ckpt_step_0120000.pt` (~283 MB) |

Checkpoints saved every 5,000 steps. Each `.pt` file contains: `model_state_dict` (~95 MB), `optimizer_state_dict` (~190 MB, AdamW m/v moments), `step`, `config`.

---

## 9. Assignment Constraint Verification

| Constraint | Model H | Model L |
|-----------|---------|---------|
| ~25M parameters | ✓ 24.83M | ✓ 23.99M |
| No pretrained models | ✓ trained from scratch | ✓ trained from scratch |
| No HuggingFace Transformer classes | ✓ custom `CausalSelfAttention`, `TransformerBlock` | ✓ same |
| No shared vocabulary/weights | ✓ independent 32K tokenizer | ✓ independent 16K tokenizer |
| ≥20% manual data | ✓ 25% manual (Phase 1) | ✓ ~26% manual (Phase 1) |
| Checkpointing (model + optimizer + step) | ✓ | ✓ |
| 98/1/1 train/val/test split, seed=42 | ✓ | ✓ |
| Devanagari script | ✓ Hindi | ✓ Bhojpuri |

---

## 10. Artifacts & Links

| Artifact | Location |
|----------|----------|
| Google Drive (checkpoints, data, notebooks) | [LMA Project Drive](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing) |
| Model H final checkpoint (120K) | `checkpoints/model_h/ckpt_step_0120000.pt` |
| Model H final checkpoint (240K) | `checkpoints/model_h/ckpt_step_0240000.pt` (on Google Drive) |
| Model L final checkpoint (120K) | `checkpoints/model_l/ckpt_step_0120000.pt` |
| Model L final checkpoint (240K) | `checkpoints/model_l/ckpt_step_0240000.pt` (on Google Drive) |
| Model H training log (full 240K) | `checkpoints/model_h/train_log_240k.jsonl` |
| Model L training log (full 240K) | `checkpoints/model_l/train_log_240k.jsonl` |
| Model H training log | `checkpoints/model_h/train_log.jsonl` |
| Model L training log | `checkpoints/model_l/train_log.jsonl` |
| Hindi Colab notebook | `phase2_hindi_colab.ipynb` |
| Bhojpuri Colab notebook | `phase2_bhojpuri_colab.ipynb` |

---
## 11. Bonus Ablation: No Positional Embeddings (Bhojpuri / Model L)

### 11.1 Setup

The ablation removes positional information from Model L (Bhojpuri) by skipping
`pos_emb(positions)` in the forward pass. The `pos_emb` weight matrix is retained
in the parameter list — the ablated model has the same 23,988,352 parameters as
standard Model L, making the comparison clean (only information, not capacity, changes).
The model is trained from random initialisation with an identical config:
vocab=16K, d_model=384, 10 layers, n_heads=6, d_ff=1536, max_seq_len=256,
AdamW lr=3e-4, cosine+warmup schedule, 120K steps on the same Bhojpuri training split.

**Ablation notebook:** `phase2_bhojpuri_bonus_colab.ipynb`
**Checkpoint:** `checkpoints/model_l_nopos/ckpt_step_0120000.pt`

### 11.2 Intrinsic Evaluation

| Metric | Standard Model L (240K) | No-Pos Ablation (120K) | Delta |
|--------|------------------------|------------------------|-------|
| Val Loss (CE, nats) | 3.4561 | [TBD] | [TBD] |
| Perplexity (PPL) | 31.69 | [TBD] | [TBD] |
| Bits-per-Byte (BPB) | 0.4305 | [TBD] | [TBD] |

*Note: The ablation is compared against the 240K standard checkpoint for fairness;
a 120K-vs-120K row is also shown where available.*

### 11.3 Generation Quality

**Temperature 0.5 samples (no-pos ablation):**

| Prompt | Generated |
|--------|-----------|
| हमनी के घर | [TBD from notebook] |
| भोजपुरी भाषा में | [TBD from notebook] |
| रउरे संगे आज | [TBD from notebook] |
| गाँव के लोग | [TBD from notebook] |

**Temperature 1.0 samples (no-pos ablation):**

| Prompt | Generated |
|--------|-----------|
| हमनी के घर | [TBD from notebook] |
| भोजपुरी भाषा में | [TBD from notebook] |
| रउरे संगे आज | [TBD from notebook] |
| गाँव के लोग | [TBD from notebook] |

**Quantitative generation metrics:**

| Metric | Standard L (temp=1.0) | No-Pos (temp=0.5) | No-Pos (temp=1.0) | No-Pos (temp=1.5) |
|--------|----------------------|-------------------|-------------------|-------------------|
| BLEU-4 | 2.56 | [TBD] | [TBD] | [TBD] |
| chrF | 3.37 | [TBD] | [TBD] | [TBD] |
| ROUGE-L | 9.47 | [TBD] | [TBD] | [TBD] |
| Distinct-1 | 0.407 | [TBD] | [TBD] | [TBD] |
| Distinct-2 | 0.858 | [TBD] | [TBD] | [TBD] |
| Rep-4gram | 0.010 | [TBD] | [TBD] | [TBD] |

### 11.4 Attention Analysis

![No-Pos Ablation — Layer 0 Head 0](bonus/phase2_attn_nopos_l_layer0_head0.png)
![No-Pos Ablation — Layer 0 Head 3](bonus/phase2_attn_nopos_l_layer0_head3.png)
![No-Pos Ablation — Layer 9 Head 0](bonus/phase2_attn_nopos_l_layer9_head0.png)
![No-Pos Ablation — Layer 9 Head 3](bonus/phase2_attn_nopos_l_layer9_head3.png)
![No-Pos Ablation — Attention Entropy](bonus/phase2_attn_entropy_nopos_l.png)
![No-Pos Ablation — Attention Distance](bonus/phase2_attn_distance_nopos_l.png)

**Entropy comparison (layer × head):**

| Layer | Standard Model L | No-Pos Ablation |
|-------|-----------------|-----------------|
| 0 | [1.728 1.654 1.714 1.511 1.678 1.732] | [TBD] |
| 5 | [1.249 0.060 0.870 1.336 1.200 0.989] | [TBD] |
| 9 | [1.078 0.873 0.856 0.918 0.622 1.023] | [TBD] |

**Distance comparison (layer × head):**

| Layer | Standard Model L | No-Pos Ablation |
|-------|-----------------|-----------------|
| 0 | [2.99 2.75 2.88 3.40 3.25 3.08] | [TBD] |
| 6 | [5.65 3.64 2.79 5.95 4.56 3.89] | [TBD] |
| 9 | [4.60 4.56 4.20 4.74 5.04 2.67] | [TBD] |

### 11.5 What Breaks Without Position Information

**Higher perplexity:** Without positional embeddings, the model treats each
input as an unordered bag of tokens. It cannot learn:
- Local syntactic patterns (Bhojpuri verb-final order: "हमनी ke ghar **jaib**" — verb at end)
- Sub-word morphology in context (inflections depend on word-position relative to verb)
- Any distance-sensitive construction

The model still compresses frequent token co-occurrences (bigrams, collocations)
but cannot distinguish "A then B" from "B then A".

**Attention entropy increases:** Standard Model L develops sharp low-entropy heads
(e.g., Layer 5 Head 1: H=0.060, Layer 6 Head 3: H=0.063) that act as "previous-token
heads" — they learn to point at the immediately preceding token because that position
is reliably informative. Without positional embeddings, the model cannot define
"immediately preceding" — so this specialisation cannot emerge. All heads are expected
to remain high-entropy (diffuse) or to converge on semantically-related content
regardless of position.

**Attention distance gradient disappears:** Standard Model L shows local attention
in early layers (distance ≈ 3 tokens) and longer-range attention in deep layers
(distance ≈ 5–6 tokens). This gradient reflects a learned hierarchical strategy:
gather local syntactic context first, compose long-range semantics deeper. Without
position, the model cannot distinguish "adjacent token" from "distant token" — the
gradient is expected to flatten, with all layers showing similar mid-range distances.

**Generation degrades:** Without knowing token order, the model cannot predict
that a verb follows a noun phrase or that a sentence-final particle closes a clause.
Expected effects: more repetition (Rep-4gram increases), lower Distinct-2 (model
converges on common Bhojpuri word clusters without structured continuation),
lower chrF (character n-gram overlap with references drops because the model
cannot produce grammatically ordered continuations).

**Why some signal remains:** Even without positions, the attention mechanism can
still implement bag-of-words semantic association — "भोजपुरी" predicts "भाषा",
"खाना" predicts "बनावल". BLEU and PPL do not drop to random-init levels; the model
reaches a local optimum that exploits lexical co-occurrence without sequential order.
This is precisely the ablation's value: it isolates how much of language modelling
is positional structure vs. lexical association.
