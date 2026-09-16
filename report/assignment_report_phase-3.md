# Phase 3 Final Report
**Course:** Language Models and Agents — Monsoon 2026
**Author:** Khitesh
**Date:** September 2026
**Branch:** phase-3

---

## 1. Reasoning Dataset

### 1.1 Dataset Statistics

Both models use independent reasoning datasets generated in their respective languages using Devanagari script. Datasets are designed to test three distinct axes of generalisation: seen entities/wording, unseen entities, and unseen surface wording.

| Property | Model H (Hindi) | Model L (Bhojpuri) |
|----------|-----------------|--------------------|
| Script | Devanagari | Devanagari |
| Template classes | 3 (T1 pairwise, T2 chain, T3 multihop) | 3 (same) |
| Surface forms per template | 4 (SF0–SF2 train, SF3 held-out) | 4 (same) |
| Train examples | 15,000 | 15,000 |
| Val examples | 300 | 200 |
| test_seen | 300 | 200 |
| test_unseen_ent | 300 | 200 |
| test_unseen_wording | 300 | 200 |
| Train entity pool | 80 names/objects | 80 Bhojpuri names/objects |
| Test entity pool (held-out) | 20 (disjoint from train) | 20 (disjoint) |
| Generation seed | 42 | 42 |
| Generation scripts | `scripts/generate_reasoning_hindi.py` | `scripts/generate_reasoning_bhojpuri.py` |

### 1.2 Leakage Prevention

Two orthogonal axes of leakage are prevented by design:

- **Entity leakage:** `POOL_TRAIN` (80 items) and `POOL_TEST_ENT` (20 items) are fully disjoint. Entity names in training examples never appear in `test_unseen_ent`. Verified by checking zero intersection between pools.
- **Wording leakage:** SF3 is excluded from all train/val/test_seen/test_unseen_ent splits. `test_unseen_wording` contains *only* SF3 examples, so the model has never seen these surface forms during training.

This follows the assignment requirement (Lecture 9): "Train on one pool of entities, test on a disjoint pool. Write four surface forms, train on three, hold the fourth back."

### 1.3 Template Classes and Example Instances

Three template classes represent increasing reasoning complexity.

**T1 — Pairwise comparison (SF0):**
- Input: `राम की उम्र 72 साल है। श्याम की उम्र 45 साल है। किसकी उम्र अधिक है?`
- Output: `राम`

**T2 — Chain comparison (SF0, smallest):**
- Input: `रवि का वजन अरुण से अधिक है। अरुण का वजन विकास से अधिक है। सबसे कम वजन किसका है?`
- Output: `विकास`

**T3 — Multihop / yes-no (SF1):**
- Input: `नाशपाती का वजन, काला से ज़्यादा है। काला का वजन, घड़ी से ज़्यादा है। क्या नाशपाती का वजन घड़ी से अधिक है?`
- Output: `हाँ`

**Bhojpuri T1 (pairwise, SF0):**
- Input: `रामु के उमिर 72 साल बा। श्यामु के उमिर 45 साल बा। केकर उमिर जादा बा?`
- Output: `रामु`

### 1.4 Limitation: Semantically Implausible Entity-Dimension Combinations

The entity pool mixes people's names, fruits, animals, colors, places, and days of the week to maximise surface-form variety. This produces combinations such as "शुक्रवार का वजन" (Friday's weight) or "लाल की ऊंचाई" (Red's height).

This is a deliberate trade-off following the bAbI / ROPES benchmark convention: the task is purely syntactic chain-following, and a model achieving high accuracy despite implausible combinations has genuinely learned the relational reasoning pattern rather than a semantic shortcut. A future improvement would restrict each entity category to compatible dimensions (people↔age/height, fruits↔weight/price) for more naturalistic data.

---

## 2. Finetuning Protocol

### 2.1 Hyperparameters

| Parameter | Model H (Hindi) | Model L (Bhojpuri) |
|-----------|-----------------|-------------------|
| Pretrained checkpoint | `ckpt_step_0240000.pt` | `ckpt_step_0240000.pt` |
| LR | 5e-6 (60× lower than pretraining 3e-4) | 5e-6 |
| Warmup steps | 100 | 100 |
| Max steps | 4,000 | 4,000 |
| Batch size | 16 | 16 |
| Loss masking | Input tokens masked (−100) | same |
| Weight decay | 0.01 | 0.01 |
| Gradient clip | 1.0 | 1.0 |
| LR schedule | Cosine decay after warmup | Cosine decay after warmup |
| Device | CUDA (Tesla T4) | CUDA (Tesla T4) |

The learning rate 5e-6 is 60× lower than the pretraining rate (3e-4). As discussed in Lecture 9, a high LR during finetuning overwrites pretrained representations with the small task signal, destroying generalisation. Both models converged by step ~1000 (val_loss < 0.2).

### 2.2 Loss Mask (SFT Objective)

Each example is formatted as `[BOS] input_tokens [SEP] output_tokens [EOS]`. The `|` character is used as the separator token (token id 745 in Hindi tokenizer). Loss is computed **only** on output tokens and final `[EOS]`; all input tokens receive `ignore_index=-100`.

This is the standard SFT masking (Lecture 9, option B: "every assistant turn"). It prevents the model from memorising prompt text and forces it to learn the premise→answer mapping. Label shift is applied correctly: `inputs = full_ids[:-1]`, `labels = labels[1:]`, so `logits[t]` predicts `full_ids[t+1]`.

### 2.3 Finetuning Loss Curves

**Model H (Hindi) — selected steps:**

| Step | Train Loss | Val Loss | LR |
|------|-----------|---------|-----|
| 200 | 1.2733 | 0.7945 | 4.99e-6 |
| 400 | 0.4986 | 0.4699 | 4.93e-6 |
| 600 | 0.3041 | 0.3843 | 4.82e-6 |
| 800 | 0.1610 | 0.2734 | 4.65e-6 |
| 1000 | 0.2151 | 0.1926 | 4.43e-6 |
| 1400 | 0.1095 | 0.0982 | 3.88e-6 |
| 1800 | 0.0046 | 0.0878 | 3.20e-6 |
| 2200 | 0.0074 | 0.0647 | 2.48e-6 |
| 3200 | 0.4025 | 0.0592 | 9.51e-7 |
| 4000 | 0.0249 | 0.0726 | 5.00e-7 |

Loss drops sharply in steps 200–1000 (2.7 → 0.2), then plateaus near zero. Occasional spikes at steps 1450, 2350, 3050, 3200 are normal with cosine decay at low LR — gradient norms briefly spike before clip.

> **Pretrain loss curves (Phase 2, carried forward):**
>
> Model H — 240K steps (LR-restart spike at ~130K):
> ![Model H pretrain loss](phase2_loss_curve_h_240k.png)
>
> Model L — 240K steps:
> ![Model L pretrain loss](phase2_loss_curve_l_240k.png)

---

## 3. Reasoning Results

### 3.1 PPL Before and After Finetuning (on pretraining val.txt)

Perplexity is measured on the original pretraining validation set. A PPL increase after finetuning is expected — it reflects adaptation to the structured reasoning format, which differs from natural running text. The key is the increase is bounded and the model retains fluent generation.

| Model | PPL before FT | PPL after FT | Increase |
|-------|--------------|-------------|---------|
| Model H (Hindi) | 46.08 | 131.51 | +185% |
| Model L (Bhojpuri) | 40.64 | 55.51 | +37% |

Model H shows a larger PPL increase (+185%) while Model L shows a more moderate increase (+37%). Both are consistent with Lecture 9's example (before 1.33 → after 194.7). Model L's smaller increase may reflect that its finetuning data distribution was closer to its pretraining distribution, or that the structured format was easier to learn from the Bhojpuri dataset's simpler surface forms.

### 3.2 Three-Split Accuracy: Pretrained vs. Finetuned

Accuracy is exact-match on the output field. Pre-FT model outputs repetitive news text for all inputs (0% on all splits), confirming the finetuned jump is genuine.

| Split | What it tests | Model H Pre | Model H FT | Model L Pre | Model L FT |
|-------|--------------|------------|-----------|------------|-----------|
| test_seen | Seen entities, seen wording | 0.0% | **98.7%** | 0.0% | **99.5%** |
| test_unseen_ent | Unseen entities, seen wording | 0.0% | **78.0%** | 0.0% | **90.0%** |
| test_unseen_wording | Seen entities, unseen wording (SF3) | 0.0% | **13.7%** | 0.0% | **35.5%** |

Both models learned the reasoning task from scratch (0% → 98%+). Model L outperforms Model H on all three splits, which is discussed in Section 5.

> **Accuracy bar chart** (from consolidated report):
> Model H (blue) vs Model L (green) across all three test splits. Model L leads on every split, largest gap on unseen wording (35.5% vs 13.7%).
>
> *(pgfplots chart in `report/final_report.pdf` §4.3)*

### 3.3 Qualitative Examples

#### Model H — Pretrained failures (shows model generates news text, not answers)

| Input | Gold | Pretrained Prediction |
|-------|------|-----------------------|
| गाय का कीमत डिब्बा से अधिक है... कौन अधिक है? | गाय | "पशु चिकित्सा समाचार पशु चिकित्सा समाचार..." (news loop) |
| राम का वजन > कुर्सी > आम। कौन कम है? | आम | "राम का वजन कुर्सी से अधिक है। राम का वजन..." (prompt repeat) |
| काला की गति 16 km/h, रिया 66 km/h। कौन बड़ा? | रिया | "2x = 16 किमी/घंटा \|2x = 16 किमी/घंटा..." (arithmetic hallucination) |

#### Model H — Finetuned successes (test_seen, 98.7%)

| Input | Gold | Finetuned Prediction |
|-------|------|----------------------|
| काला की गति 16... रिया की गति 66... कौन बड़ा? | रिया | **रिया** ✓ |
| राम का वजन > कुर्सी > आम। कौन कम है? | आम | **आम** ✓ |
| नाशपाती > काला > घड़ी। क्या नाशपाती > घड़ी? | हाँ | **हाँ** ✓ |
| मुकेश > अंगूर > प्रकाश। सबसे कम ऊंचाई किसका? | प्रकाश | **प्रकाश** ✓ |

#### Model H — Finetuned failures (test_seen, 4 failures / 1.3%)

All 4 failures are close-value pairs where numbers differ by small margins (57 vs 54, 77 vs 80, 77 vs 74):

| Input | Gold | Pred |
|-------|------|------|
| विकास 77 रु, गीता 80 रु, किसकी कीमत अधिक? | गीता | विकास ✗ |
| रमेश 57 साल, सुरेश 54 साल, कौन आगे? | रमेश | सुरेश ✗ |
| जनवरी 77 km/h, नदी 74 km/h, किसकी गति अधिक? | जनवरी | नदी ✗ |

**Pattern:** When values are numerically close, the model occasionally reverses the comparison. It did not learn true numerical magnitude comparison — it learned surface pattern matching.

#### Model H — Failures on test_unseen_wording (SF3, 13.7%)

The dominant SF3 failure is the "X और Y" two-part answer format, which was never in SF0–SF2 training:

| Input | Gold | Pred | Failure type |
|-------|------|------|-------------|
| बकरी > पपीता > सफेद। सबसे बड़ा और सबसे छोटा बताइए। | **बकरी और सफेद** | बकरी | Only first entity |
| गीता > श्याम > नीता। सबसे बड़ा और सबसे छोटा बताइए। | **गीता और नीता** | गीता | Only first entity |
| शहर > महेश > कलम। तो कलम और शहर में से सबसे छोटा कौन है? | कलम | शहर | Wrong direction |
| बाजार की वजन रवि से 34 किलो अधिक है। छोटा कौन है? | रवि | बाजार | Wrong direction |

**SF3 successes** come from the "X से N अधिक, छोटा कौन?" sub-pattern where the answer format is still a single entity:

| Input | Gold | Pred |
|-------|------|------|
| सुभाष की उम्र बाजार से 6 साल अधिक, 50 साल है। उम्र में छोटा? | सुभाष | **सुभाष** ✓ |
| शुक्रवार की ऊंचाई गीता से 11 cm अधिक, 79 cm है। छोटा? | शुक्रवार | **शुक्रवार** ✓ |

**Root cause:** SF3 changed two things simultaneously: (1) question wording (intended) and (2) answer format — single entity → "X और Y" (unintended). The model learned single-entity answers during training and cannot generalise to the two-part format. This is a dataset design issue: ideally all surface forms should keep the same answer format, only varying the question phrasing.

---

## 4. Attention Analysis

### 4.1 Methodology

Attention weights captured using `enable_attn_capture()` hook. After a forward pass on a T1 pairwise probe prompt, `get_all_attn_weights()` returns tensors `[n_layers × n_heads × T × T]`. Two statistics computed per head:

- **Shannon entropy** — mean over all query positions of `H = -Σ a[i,j] log(a[i,j])`. Low entropy = focused head; high entropy = diffuse attention.
- **Mean attention distance** — `E[|i-j|]` weighted by `a[i,j]`, averaged over all query positions. Low = local; high = long-range.

Probe prompt: `"राम की उम्र 72 साल है। श्याम की उम्र 45 साल है। किसकी उम्र अधिक है?"` + answer `"राम"` (T=22 tokens, 7 layers × 6 heads for Model H).

### 4.2 Attention Entropy Table — Model H (Hindi)

| Layer | Head | Pre Entropy | FT Entropy | Delta | Note |
|-------|------|-------------|-----------|-------|------|
| L00 | H0 | 2.122 | 2.132 | +0.010 | — |
| L00 | H1 | 2.023 | 2.042 | +0.019 | — |
| L00 | H2 | 1.892 | 1.874 | -0.018 | — |
| L00 | H3 | 1.640 | 1.632 | -0.008 | — |
| L00 | H4 | 2.159 | 2.158 | -0.000 | — |
| L00 | H5 | 1.929 | 1.923 | -0.005 | — |
| L01 | H0 | 1.935 | 1.957 | +0.022 | — |
| L01 | H1 | 1.229 | 1.351 | +0.122 | — |
| L01 | H5 | 1.849 | 1.722 | **-0.128** | sharpened |
| L02 | H3 | 1.356 | 1.099 | **-0.257** | sharpened |
| L02 | H5 | 1.661 | 1.233 | **-0.428** ★ | most sharpened |
| L03 | H0 | 0.068 | 0.255 | +0.187 | diffused (was already sharp) |
| L03 | H4 | 0.469 | 0.490 | +0.021 | — |
| L04 | H1 | 0.345 | 0.779 | **+0.434** ★ | most diffused |
| L04 | H2 | 0.451 | 0.680 | +0.229 | — |
| L05 | H4 | 0.713 | 1.079 | **+0.367** ★ | diffused |
| L06 | H0 | 0.835 | 1.098 | +0.262 | — |
| L06 | H4 | 0.620 | 0.904 | +0.284 | — |

*(Full table available in `report/attention/hindi/attention_entropy.csv`)*

**Key observations:**
- Early layers (L00): near-zero change (<0.02) — pretraining broad attention preserved
- Middle layers (L02–L03): L02H5 sharpened most (−0.43) — possible entity-extraction head
- Late layers (L04–L06): L04H1 diffused most (+0.43) — previously sharp head becomes broader after finetuning, possibly redistributing attention over the full reasoning chain

> **Model H pretrain attention entropy heatmap** (darker = sharper, from Phase 2):
> ![Model H entropy](phase2_attn_entropy_h_240k.png)

### 4.3 Mean Attention Distance Table — Model H (Hindi)

| Layer | Pre Distance | FT Distance | Delta |
|-------|-------------|------------|-------|
| L00 | 5.489 | 5.448 | -0.041 |
| L01 | 5.190 | 5.127 | -0.063 |
| L02 | 4.733 | 4.417 | -0.316 |
| L03 | 4.197 | 3.763 | **-0.433** |
| L04 | 7.341 | 6.256 | **-1.085** ★ |
| L05 | 7.577 | 6.894 | **-0.683** ★ |
| L06 | 7.369 | 7.062 | -0.307 |

*(Full table: `report/attention/hindi/attention_distance.csv`)*

**Key observations:**
- All layers show negative delta — finetuned model attends *more locally* on average
- L04 shows the largest shift (−1.09): heads in this layer shifted from long-range (7.3 tokens) to shorter-range (6.3 tokens) attention after finetuning
- L05 similarly narrows (−0.68). This suggests finetuning on short structured prompts (T=22) trained the model to focus on nearby tokens — the entities in a T1 prompt are separated by only 3–5 tokens
- Early layers (L00–L01) are almost unchanged (<0.07), confirming pretraining representations are preserved

> **Model H pretrain attention distance** (local→global gradient with depth):
> ![Model H distance](phase2_attn_distance_h_240k.png)
>
> **Model L pretrain attention distance:**
> ![Model L distance](phase2_attn_distance_l.png)

### 4.4 Attention Heatmaps — Model H (Hindi) — Pre vs Post-FT

Each image shows all 6 heads for one layer. Left column = pretrained; right column = finetuned. Probe: T1 question, 22 tokens.

**Layer 0** — early layer, broad context. Barely changes after FT.

![H layer 0](attention/hindi/attn_layer_00.png)

**Layer 1**

![H layer 1](attention/hindi/attn_layer_01.png)

**Layer 2** — L02H5 sharpens most (entropy −0.43 nats after FT → entity extraction)

![H layer 2](attention/hindi/attn_layer_02.png)

**Layer 3** — L03H0 was already very sharp (entropy 0.07 pre-FT); diffuses slightly after FT

![H layer 3](attention/hindi/attn_layer_03.png)

**Layer 4** — L04H1 diffuses most (+0.43 nats); largest distance drop (−1.09 tokens)

![H layer 4](attention/hindi/attn_layer_04.png)

**Layer 5** — distance narrows −0.68 tokens

![H layer 5](attention/hindi/attn_layer_05.png)

**Layer 6** — final layer

![H layer 6](attention/hindi/attn_layer_06.png)

### 4.5 Attention Heatmaps — Model L (Bhojpuri) — Pre vs Post-FT

Probe: Bhojpuri T1 question, 22 tokens. Model L has 10 layers.

**Layer 0** — early, broad context. Preserved after FT.

![L layer 0](attention/bhojpuri/attn_layer_00.png)

**Layer 1**

![L layer 1](attention/bhojpuri/attn_layer_01.png)

**Layer 2**

![L layer 2](attention/bhojpuri/attn_layer_02.png)

**Layer 3**

![L layer 3](attention/bhojpuri/attn_layer_03.png)

**Layer 4** — mid-depth, sharpens locally after FT

![L layer 4](attention/bhojpuri/attn_layer_04.png)

**Layer 5** — L05H1 was the sharpest pretrained head (entropy 0.060)

![L layer 5](attention/bhojpuri/attn_layer_05.png)

**Layer 6**

![L layer 6](attention/bhojpuri/attn_layer_06.png)

**Layer 7**

![L layer 7](attention/bhojpuri/attn_layer_07.png)

**Layer 8**

![L layer 8](attention/bhojpuri/attn_layer_08.png)

**Layer 9** — final layer, long-range content lookup head

![L layer 9](attention/bhojpuri/attn_layer_09.png)

> **Model L pretrain entropy heatmap** (per layer × head, 10 layers × 6 heads):
> ![Model L entropy](phase2_attn_entropy_l.png)

### 4.6 Discussion

**Finetuning sharpens middle layers, diffuses some late-layer heads:**
L02H5 sharpened by −0.43 nats, suggesting it became a focused entity-extraction head on the reasoning prompt. In contrast, L04H1 diffused by +0.43 — a previously specialised pretraining head became broader, possibly repurposed to distribute contextual signal across the full input.

**Local attention shift after finetuning:**
All layers show reduced mean attention distance, most strongly at L04 (−1.09) and L05 (−0.68). Short structured reasoning prompts (22 tokens) train the model to look locally — entities are nearby in the prompt, unlike pretraining where context spans 512+ tokens.

**Pretrained model — no specialised heads for reasoning:**
The pretrained model (which scores 0% on all reasoning splits) shows high entropy in most heads (>1.5 at L00, L01), consistent with diffuse general-purpose attention. The few pre-existing sharp heads (L03H0: entropy 0.07, L03H4: 0.47) are from pretraining structure, not reasoning specialisation.

---

## 5. Final Cross-Phase Comparison

### 5.1 Data Scale and Quality

| Factor | Model H (Hindi) | Model L (Bhojpuri) |
|--------|-----------------|-------------------|
| Train tokens | ~543M | ~433M |
| Manual proportion | ~25% | ~26% |
| Authentic (non-translated) | ~90% | ~26% |
| Vocabulary size | 32K | 16K |
| Tokenizer fertility | 4.091 chars/token | 3.901 chars/token |

Key difference: 74% of Bhojpuri tokens are machine-translated from Hindi — a data *quality* gap, not just quantity. The smaller vocabulary (16K vs 32K) means more subword merges per word, reducing morphological expressiveness.

### 5.2 LM and Reasoning Results Across Resource Tiers

| Metric | Model H (Hindi) | Model L (Bhojpuri) |
|--------|-----------------|-------------------|
| Pretrain val loss | 3.2529 | 3.4561 |
| Pretrain PPL | 46.08 | 40.64 |
| Pretrain BPB | 0.3653 | 0.4305 |
| PPL after finetuning | 131.51 (+185%) | 55.51 (+37%) |
| Reasoning acc (pretrained, test_seen) | 0.0% | 0.0% |
| Reasoning acc (finetuned, test_seen) | **98.7%** | **99.5%** |
| Reasoning acc (finetuned, test_unseen_ent) | **78.0%** | **90.0%** |
| Reasoning acc (finetuned, test_unseen_wording) | **13.7%** | **35.5%** |
| Generalisation gap (seen → unseen_ent) | 20.7pp | **9.5pp** |
| Generalisation gap (seen → unseen_wording) | 85.0pp | **64.0pp** |

**Surprising finding:** Model L (Bhojpuri) outperforms Model H (Hindi) on all three reasoning splits despite lower pretraining data quality. Model L also has smaller generalisation gaps (9.5pp vs 20.7pp for entity, 64.0pp vs 85.0pp for wording).

### 5.3 Explanation of Model L > Model H on Reasoning

Three factors explain why the lower-resource model generalises better on reasoning:

1. **Smaller vocabulary → simpler tokenisation of reasoning keywords.** With 16K vocabulary, core reasoning words like "अधिक", "कम", "सबसे" are likely single tokens. In the 32K Hindi tokenizer, these may be split into multiple subwords, making the attention pattern over the key comparison tokens noisier.

2. **Bhojpuri reasoning dataset has less surface-form variation.** Generated from the same templates, Bhojpuri natural language has fewer synonyms and alternative phrasings than Hindi. SF0–SF2 training examples are more lexically consistent, making it easier to generalise from seen to unseen variants.

3. **Smaller PPL increase after FT.** Model L adapted more smoothly (40.64 → 55.51, +37%) vs. Model H (46.08 → 131.51, +185%), suggesting its pretrained representations were more compatible with the structured format. This may be a consequence of its more constrained vocabulary compressing reasoning patterns more densely.

### 5.4 Error Analysis

**Both models:**
- 0% pretrained accuracy — the task requires learning from scratch; pretrained models generate fluent news text, not structured short answers
- test_seen > test_unseen_ent > test_unseen_wording holds for both (as expected from Lecture 9)
- SF3 failures dominated by "X और Y" two-part answer format not seen in training

**Model H specific failures:**
- Close-value numerical comparisons (77 vs 80, 57 vs 54) cause reversals — surface pattern matching, not true numerical reasoning
- New entity names (जामुन, मंदिर, इमली) sometimes produce off-target short tokens ("शुद्ध", "ये", "पार") — tokenizer mismatch between train/test entity pools

**Model L advantage:**
- 9.5pp entity generalisation gap vs. 20.7pp for Hindi — Bhojpuri model transfers reasoning pattern more reliably to new names
- 35.5% vs 13.7% on unseen wording — Bhojpuri SF3 includes more sub-patterns that overlap with SF0–SF2 structure

---

## 6. Artifacts and Links

| Artifact | Location |
|----------|----------|
| Google Drive (all checkpoints, data, notebooks) | [LMA Project Drive](https://drive.google.com/drive/folders/1XmL8bxRdRuxDIlTgOvDRCE-Tw1mbHDZc?usp=sharing) |
| Model H pretrained (240K steps) | `checkpoints/model_h/ckpt_step_0240000.pt` |
| Model L pretrained (240K steps) | `checkpoints/model_l/ckpt_step_0240000.pt` |
| Model H finetuned (final, 4000 steps) | `checkpoints/model_h_ft/ft_final.pt` |
| Model L finetuned (final, 4000 steps) | `checkpoints/model_l_ft/ft_final.pt` |
| Hindi reasoning data | [`hindi/data/reasoning/train.jsonl`](../hindi/data/reasoning/train.jsonl) · [`val.jsonl`](../hindi/data/reasoning/val.jsonl) · [`test_seen.jsonl`](../hindi/data/reasoning/test_seen.jsonl) · [`test_unseen_ent.jsonl`](../hindi/data/reasoning/test_unseen_ent.jsonl) · [`test_unseen_wording.jsonl`](../hindi/data/reasoning/test_unseen_wording.jsonl) |
| Bhojpuri reasoning data | [`bhojpuri/data/reasoning/train.jsonl`](../bhojpuri/data/reasoning/train.jsonl) · [`val.jsonl`](../bhojpuri/data/reasoning/val.jsonl) · [`test_seen.jsonl`](../bhojpuri/data/reasoning/test_seen.jsonl) · [`test_unseen_ent.jsonl`](../bhojpuri/data/reasoning/test_unseen_ent.jsonl) · [`test_unseen_wording.jsonl`](../bhojpuri/data/reasoning/test_unseen_wording.jsonl) |
| Hindi eval results (JSON) | [`checkpoints/model_h_ft/eval_results.json`](../checkpoints/model_h_ft/eval_results.json) |
| Bhojpuri eval results (JSON) | [`checkpoints/model_l_ft/eval_results.json`](../checkpoints/model_l_ft/eval_results.json) |
| Hindi attention plots | [`attn_layer_00.png`](attention/hindi/attn_layer_00.png) · [`01`](attention/hindi/attn_layer_01.png) · [`02`](attention/hindi/attn_layer_02.png) · [`03`](attention/hindi/attn_layer_03.png) · [`04`](attention/hindi/attn_layer_04.png) · [`05`](attention/hindi/attn_layer_05.png) · [`06`](attention/hindi/attn_layer_06.png) |
| Hindi entropy CSV | [`report/attention/hindi/attention_entropy.csv`](attention/hindi/attention_entropy.csv) |
| Hindi distance CSV | [`report/attention/hindi/attention_distance.csv`](attention/hindi/attention_distance.csv) |
| Phase 3 Hindi Colab notebook | [`phase3_hindi_colab.ipynb`](../phase3_hindi_colab.ipynb) · [Open in Colab](https://colab.research.google.com/drive/1HdFhQsFszEJFf5GQ2xAKvd9967k9Znxm#scrollTo=t61GRkTQ3lJQ) |
| Phase 3 Bhojpuri Colab notebook | [`phase3_bhojpuri_colab.ipynb`](../phase3_bhojpuri_colab.ipynb) · [Open in Colab](https://colab.research.google.com/drive/1GJZ-_2RMAkvWqDB8ipYsRo6GPNyBgkRg#scrollTo=e5cb73a1) |

**Scripts (deliverable 1):**

| Script | Purpose |
|--------|---------|
| [`scripts/generate_reasoning_hindi.py`](../scripts/generate_reasoning_hindi.py) | Generate Hindi reasoning JSONL dataset |
| [`scripts/generate_reasoning_bhojpuri.py`](../scripts/generate_reasoning_bhojpuri.py) | Generate Bhojpuri reasoning JSONL dataset |
| [`scripts/finetune.py`](../scripts/finetune.py) | SFT training loop with masked-input loss, checkpointing, resume |
| [`scripts/evaluate_reasoning.py`](../scripts/evaluate_reasoning.py) | PPL + exact-match accuracy on all 3 test splits |
| [`scripts/attention_compare.py`](../scripts/attention_compare.py) | Attention heatmaps, entropy, distance for pre vs. ft model |
| [`configs/finetune_h.yaml`](../configs/finetune_h.yaml) | Hindi finetuning config (lr, steps, paths) |
| [`configs/finetune_l.yaml`](../configs/finetune_l.yaml) | Bhojpuri finetuning config |

---

## 7. Reproducibility

All steps to reproduce Phase 3 results from scratch:

```bash
# 1. Generate reasoning datasets (local, no GPU needed)
cd lma-project
python scripts/generate_reasoning_hindi.py
python scripts/generate_reasoning_bhojpuri.py

# 2. Verify dataset files
ls hindi/data/reasoning/
# → train.jsonl val.jsonl test_seen.jsonl test_unseen_ent.jsonl test_unseen_wording.jsonl
ls bhojpuri/data/reasoning/

# 3. Upload lma-project/ to Google Drive

# 4. Open phase3_hindi_colab.ipynb in Google Colab (free T4 GPU)
#    Run all cells in order:
#      Cell 1: Mount Drive + chdir
#      Cell 2: Font setup (Noto Devanagari)
#      Cell 3: GPU check
#      Cell 4: Imports
#      Cell 5: Generate reasoning data (%run generate_reasoning_hindi.py)
#      Cell 6: Finetune (python scripts/finetune.py configs/finetune_h.yaml)
#      Cell 7: Evaluate (evaluate_reasoning.py)
#      Cell 8: Print eval_results.json
#      Cell 9: Run attention_compare.py
#      Cell 10: View attention plots
#      Cell 11: Print entropy/distance CSV tables

# 5. Open phase3_bhojpuri_colab.ipynb → run all cells (same structure)

# 6. Download from Drive:
#    checkpoints/model_h_ft/eval_results.json
#    checkpoints/model_l_ft/eval_results.json
#    report/attention/hindi/*.png, *.csv
#    report/attention/bhojpuri/*.png, *.csv
```

**Expected runtime:** ~25 min per model on Colab T4 (4000 steps, batch=16).

**Resume:** If Colab disconnects, re-run Cell 6. The script auto-detects the latest `ft_step_*.pt` checkpoint via `_find_latest_ft_checkpoint()` and resumes. To force a fresh start: `python scripts/finetune.py configs/finetune_h.yaml --resume none`.

---

## 8. References

1. Vaswani, A. et al. (2017). Attention Is All You Need. *NeurIPS*, 30.
2. Radford, A. et al. (2019). Language Models are Unsupervised Multitask Learners. *OpenAI Blog*, 1(8).
3. Wei, J. et al. (2022). Emergent Abilities of Large Language Models. *TMLR*.
4. Ouyang, L. et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS*, 35.
5. Weston, J. et al. (2015). Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks (bAbI). *arXiv:1502.05698*.
