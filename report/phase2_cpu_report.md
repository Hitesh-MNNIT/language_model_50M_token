# Phase 2 — CPU Training Report
**Model H (Hindi) — Full Dataset, 500 Steps**
**Date:** 2 September 2026

---

## 1. Setup

| Parameter | Value |
|-----------|-------|
| Hardware | CPU only (local machine) |
| PyTorch | 2.14.0+cpu |
| Architecture | Decoder-only GPT, pre-norm |
| d_model | 384 |
| n_layers | 7 |
| n_heads | 6 |
| d_ff | 1536 |
| max_seq_len | 256 |
| Parameters | 24,829,568 (24.83M) |
| Tokenizer | sp_bpe, vocab=32,000 |

---

## 2. Dataset

| Split | Docs | Tokens | Chunks (seq=256) |
|-------|------|--------|-----------------|
| Train (full) | 2,670,356 | 543,294,716 | 2,122,244 |
| Val (capped) | 5,000 | 571,130 | 2,230 |
| Test (capped) | 100 | 35,333 | 535 |

---

## 3. Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch size | 4 |
| Max steps | 500 |
| Warmup steps | 50 |
| Max LR | 3e-4 |
| Min LR | 3e-5 (cosine decay) |
| Weight decay | 0.1 (2D params only) |
| Grad clip | 1.0 |
| Dropout | 0.0 (CPU convergence check) |
| Log every | 10 steps |
| Val every | 100 steps |

---

## 4. Training Loss Curve

![Loss curve](phase2_loss_curve_h_cpu.png)

| Step | Train Loss | Val Loss | Val PPL |
|------|-----------|----------|---------|
| 0    | 10.4521   | —        | —       |
| 50   | 7.8698    | —        | —       |
| 100  | 7.7578    | 8.5134   | 4,981   |
| 200  | 7.4143    | 8.2430   | 3,801   |
| 300  | 6.9767    | 8.2295   | 3,750   |
| 400  | 7.2776    | 8.0979   | 3,288   |
| 490  | 6.4835    | —        | —       |

Train loss dropped **10.45 → 6.48** over 500 steps. Val loss improved steadily from 8.51 → 8.10. Gap between train and val loss is expected at only 500 steps (model not yet fit).

---

## 5. Intrinsic Evaluation (Val Set, 500-step checkpoint)

| Metric | Value |
|--------|-------|
| Val Loss (CE, nats) | **6.9912** |
| Perplexity (PPL)    | **1086.99** |
| Bits-per-Byte (BPB) | **0.8218** |

PPL of ~1087 at 500 steps is expected — full convergence requires ~120,000 steps on Colab GPU. BPB = 0.822 will decrease significantly with more training.

---

## 6. Generation Samples

**Prompt: "भारत एक महान"**

| Temp | Generated text |
|------|---------------|
| 0.5  | भारत एक महान के लिए, और अपने एक एक एक सभी के लिए, एक एक दिन से एक एक एक साथ... |
| 1.0  | भारत एक महान लागत उम्र से सिकंदर के दौरान गैंग मिला जाए... |
| 1.5  | भारत एक महान अगले आधेदि जाधव केंद्र आलोक पाए नई जैनसाद... |

**Prompt: "हिंदी भाषा में"**

| Temp | Generated text |
|------|---------------|
| 0.5  | हिंदी भाषा में एक लोगों के लिए, तो उनके नाम में, अपनी अपना चला गया। |
| 1.0  | हिंदी भाषा में यह तरह से सदा से किम में कहा, उसकी घरों भीड़ नहीं समय से... |

*Note: temp=0.5 shows repetition ("एक एक एक") typical of undertrained models. temp=1.0 produces more varied Hindi text with recognisable words. Full 120K-step Colab training expected to eliminate repetition and improve coherence.*

---

## 7. Generation Quality Metrics

| Metric | temp=0.5 | temp=1.0 | temp=1.5 |
|--------|---------|---------|---------|
| BLEU-4  | 0.00 | 0.00 | 0.00 |
| chrF    | 0.31 | 0.21 | 0.06 |
| ROUGE-L | 4.06 | 5.60 | 1.58 |

BLEU-4=0 is expected — open-ended generation rarely matches exact n-grams of a single reference continuation. chrF=0.31 at temp=0.5 shows some character-level overlap.

---

## 8. Diversity and Repetition Stats

| Metric | temp=0.5 | temp=1.0 | temp=1.5 |
|--------|---------|---------|---------|
| Distinct-1 | 0.171 | 0.606 | 0.885 |
| Distinct-2 | 0.533 | 0.962 | 1.000 |
| Rep-4gram  | 0.002 | 0.000 | 0.000 |

Diversity scales correctly with temperature. At temp=1.0, Distinct-2=0.962 indicates the model is generating varied bigrams — a healthy sign even at 500 steps.

---

## 9. Attention Analysis

### 9.1 Attention Heatmaps

Saved to `report/`:
- `phase2_attn_h_cpu_layer0_head0.png` — Layer 0, Head 0
- `phase2_attn_h_cpu_layer0_head3.png` — Layer 0, Head 3
- `phase2_attn_h_cpu_layer6_head0.png` — Layer 6 (last), Head 0
- `phase2_attn_h_cpu_layer6_head3.png` — Layer 6 (last), Head 3

### 9.2 Attention Entropy (nats) — Layer × Head

![Entropy heatmap](phase2_attn_entropy_h_cpu.png)

```
Layer 0:  [1.543 1.576 1.553 1.502 1.533 1.581]
Layer 1:  [1.555 1.350 1.529 1.548 1.287 1.552]
Layer 2:  [1.043 1.576 1.331 1.448 1.517 1.211]
Layer 3:  [1.567 1.595 1.589 1.538 1.442 1.554]
Layer 4:  [1.422 1.620 1.531 1.496 1.567 1.556]
Layer 5:  [1.609 1.533 1.603 1.614 1.465 1.609]
Layer 6:  [1.572 1.589 1.545 1.532 1.592 1.604]
```

Mean entropy ≈ 1.51 nats. Layer 2 head 0 (1.043) is the sharpest — already developing focused attention at only 500 steps.

### 9.3 Mean Attention Distance (tokens) — Layer × Head

![Distance heatmap](phase2_attn_distance_h_cpu.png)

```
Layer 0:  [2.76 2.55 2.80 2.79 3.00 2.74]
Layer 1:  [2.42 2.41 2.23 2.37 2.23 2.41]
Layer 2:  [3.15 2.61 2.42 2.37 2.43 2.48]
Layer 3:  [2.54 2.77 2.80 2.56 2.54 2.70]
Layer 4:  [2.65 2.70 2.62 3.03 2.98 2.52]
Layer 5:  [2.77 2.84 2.83 2.90 2.83 2.90]
Layer 6:  [3.13 2.67 2.78 2.64 2.95 2.77]
```

All heads show short-range attention (distance 2–3 tokens) at this early training stage — long-range specialisation emerges with more training.

---

## 10. Checkpoint

| File | Size | Location |
|------|------|----------|
| `ckpt_step_0000500.pt` | 287 MB | `/tmp/lma_checkpoints/model_h/` |

Contents: `model_state_dict`, `optimizer_state_dict`, `step=500`, `config`.

---

## 11. Notes

- **This is a CPU verification run only.** 500 steps covers ~5M tokens out of 543M in the training set (~0.9% of one epoch).
- Full training (120,000 steps, batch=32, seq=256 on Colab T4 GPU) is needed to reach converged PPL. Expected final PPL: 30–80 range for a 25M-param model on this data.
- Bhojpuri (Model L) run pending — same procedure, seq_len=256, 500 steps.
