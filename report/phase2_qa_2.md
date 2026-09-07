# Phase 2 — Technical Reference (Part 2)

**Language Models and Agents (Monsoon 2026)**
**Date:** 3 September 2026

> **Part 1 (§1–§10):** [phase2_qa.md](phase2_qa.md)

---

## Table of Contents

11. [train() Step-by-Step: Every Line Mapped to the Transformer](#11-train-step-by-step-every-line-mapped-to-the-transformer)
    - 11.1 Setup Phase
    - 11.2 Optimizer Parameter Groups
    - 11.3 The Training Loop — One Step in Full
      - Step 1: Fetch a Batch
      - Step 2: Update Learning Rate
      - Step 3: Zero Gradients
      - Step 4: Forward Pass (full Transformer walkthrough)
      - Step 5: Backward Pass
      - Step 6: Gradient Clipping
      - Step 7: Optimizer Step (AdamW math)
      - Step 8: Logging
      - Step 9: Validation
      - Step 10: Checkpoint
    - 11.4 Complete Step Diagram
12. [Masked MHA, MHA, Add & Norm, Feed-Forward: Implementation Deep-Dive](#12-masked-multi-head-attention-multi-head-attention-add--norm-feed-forward-implementation-deep-dive)
    - 12.1 Multi-Head Attention — the General Idea
    - 12.2 Masked Multi-Head Attention — Why the Mask
    - 12.3 CausalSelfAttention — Every Line
    - 12.4 Add & Norm — Residual Connection + LayerNorm
    - 12.5 Feed-Forward Network (FFN)
    - 12.6 Full Annotated Block Pass
    - 12.7 Information Flow Summary

---

## 11. train() Step-by-Step: Every Line Mapped to the Transformer

This section traces a single call to `train(config_path)` in `scripts/train.py` from first line to last, explaining what each operation does inside the Transformer architecture.

---

### 11.1 Setup Phase

```python
cfg = load_config(config_path)
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer(cfg.tokenizer_path)
model = GPTLanguageModel(cfg).to(device)
```

**What this builds in memory:**

```
token_emb  (V × 384)        ← random N(0, 0.02) — 32K×384 = 12.3M floats for Hindi
pos_emb    (256 × 384)      ← random N(0, 0.02) — 256 position vectors
Block 0:  LN1 → Attn(W_q,W_k,W_v,W_o) → LN2 → FFN(W1,W2)
Block 1:  ...
...
Block 6 (last, Model H):  same
ln_final   (384,)           ← γ=1, β=0
lm_head    bias only        ← weight pointer → token_emb.weight (tied)
```

All weights live as `float32` tensors on `device`. At this point the model can produce logits but they are random — loss ≈ `log(vocab_size)` ≈ `log(32000)` ≈ 10.37 nats for Model H.

---

### 11.2 Optimizer Parameter Groups

```python
decay    = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() <  2]

optimizer = AdamW(
    [{"params": decay,    "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
)
```

**What goes into each group:**

| Group | Params (dim ≥ 2) | Params (dim < 2) |
|-------|-----------------|------------------|
| `decay` | W_q, W_k, W_v, W_o per block; W1, W2 per FFN; token_emb matrix; pos_emb matrix | — |
| `no_decay` | — | LN γ, LN β (each size `d_model`=384); FFN biases; lm_head bias |

For every param, AdamW allocates two extra tensors of the same shape — `m` (gradient mean, first moment) and `v` (gradient variance, second moment). At step 0, both are zero. Total optimizer memory ≈ 2× model weights.

**Why β₂=0.95 instead of the Adam default 0.999?**
β₂ controls how fast the second-moment estimate `v` forgets old squared-gradients. 0.999 keeps history for ~1000 steps; 0.95 keeps it for ~20 steps. Transformers have highly non-stationary gradient distributions — different parameter groups receive different gradient magnitudes at different phases of training. A shorter memory (0.95) lets the adaptive learning rate respond faster to these changes.

---

### 11.3 The Training Loop — One Step in Full

```python
for step in range(start_step, cfg.max_steps):
```

Each iteration is one gradient update touching all 24.8M parameters. Here is every line explained.

---

#### Step 1: Fetch a Batch

```python
try:
    x, y = next(train_iter)
except StopIteration:
    train_iter = iter(train_loader)   # new epoch — reshuffle
    x, y = next(train_iter)
x, y = x.to(device), y.to(device)
```

`x` and `y` are shape `(B, T)` = `(32, 256)` on Colab GPU, `(4, 256)` on CPU.

**How x and y are constructed (from `dataset.py`):**

The full train corpus is packed into a flat token buffer:
```
[BOS 482 7193 2041 389 ... EOS BOS 1024 ... EOS BOS ...]
      doc 0                   doc 1           doc 2 ...
```

`__getitem__(idx)` slices a window of length `seq_len+1=257` starting at `idx * 256`:
```
chunk = buf[idx*256 : idx*256 + 257]
x = chunk[:256]    ← tokens 0..255
y = chunk[1:257]   ← tokens 1..256  (shifted left by 1)
```

Relationship: `y[t] = x[t+1]`. The model must predict `y[t]` — the next token — given `x[0:t+1]`. This is causal language modeling (next-token prediction).

---

#### Step 2: Update Learning Rate

```python
lr = get_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.lr)
for pg in optimizer.param_groups:
    pg["lr"] = lr
```

The LR at each step:

```
Steps 0–1999:      lr = 3e-4 × (step / 2000)              ← linear warmup
Steps 2000–120000: lr = 3e-5 + 0.5×(2.7e-4) × (1+cos(πp)) ← cosine decay
                   where p = (step−2000) / 118000
Steps 120000+:     lr = 3e-5                               ← floor
```

LR is written directly into `optimizer.param_groups[i]["lr"]` — PyTorch reads this from the param group dict on each `.step()` call. This approach (manual LR vs `LRScheduler`) means that when resuming from a checkpoint at step 60,000, `get_lr(60000, ...)` immediately returns the correct value without needing to replay 60K scheduler steps.

---

#### Step 3: Zero Gradients

```python
optimizer.zero_grad()
```

Sets `.grad = None` (or zeros if `set_to_none=False`) on every parameter tensor. Without this, gradients from the previous iteration would accumulate into this iteration's gradients — producing twice the gradient signal and corrupting training.

---

#### Step 4: Forward Pass

```python
_, loss = model(x, targets=y)
```

This triggers the entire Transformer computation graph. Internally:

**4a — Embedding lookup:**
```python
positions = torch.arange(T, device=device).unsqueeze(0)  # (1, 256)
x_emb = token_emb(input_ids) + pos_emb(positions)        # (B, 256, 384)
x_emb = emb_dropout(x_emb)                               # zeros some positions during training
```

Each token ID is looked up in `token_emb` (a `(32000, 384)` matrix) to get a 384-dim vector. Position 0–255 each add their own 384-dim offset from `pos_emb`. The result is a `(B, 256, 384)` tensor carrying both what the token is and where it appears.

Dimension meaning at this point: axis 0 = batch item, axis 1 = sequence position, axis 2 = feature (the 384-dim "representation space" every subsequent computation reads and writes).

**4b — Through each TransformerBlock (repeated 7 times for Model H):**

The pre-norm layout:
```
x = x + attn(ln1(x))    ← attention sub-layer
x = x + ffn(ln2(x))     ← FFN sub-layer
```

The residual connection `x + ...` is critical: gradients flow back through the `+` unmodified all the way to layer 0, preventing vanishing gradients in deep networks.

Inside `CausalSelfAttention`:
```
LN_output = ln1(x)                              # (B, 256, 384) — normalised to mean≈0, std≈1

Q = LN_output @ W_q.T                           # (B, 256, 384)
K = LN_output @ W_k.T
V = LN_output @ W_v.T

# split into h=6 heads of size d_k=64
Q = Q.view(B, 256, 6, 64).transpose(1,2)       # (B, 6, 256, 64)
K = K.view(B, 256, 6, 64).transpose(1,2)
V = V.view(B, 256, 6, 64).transpose(1,2)

scores = Q @ K.transpose(-2,-1) / 8.0          # (B, 6, 256, 256)
#         ^^^^^^^^^^^^^^^^^^^^^^^^^ scale = 1/√64 = 1/8
#         without scale, dot products grow with d_k → softmax saturates → vanishing gradients

scores += causal_mask[:,:,:256,:256]
# causal_mask[i,j] = 0 if j≤i, -inf if j>i
# after adding -inf, softmax maps those positions to exactly 0

attn = softmax(scores, dim=-1)                  # (B, 6, 256, 256) — rows sum to 1
attn = attn_dropout(attn)                       # randomly zero some attention weights

out = attn @ V                                  # (B, 6, 256, 64) — weighted sum of values
out = out.transpose(1,2).reshape(B, 256, 384)  # merge heads
out = resid_dropout(out @ W_o.T)               # (B, 256, 384) — output projection
```

The causal mask is the architectural guarantee of autoregressive behavior: token at position 5 receives information from positions 0–5 only. The upper-triangle entries become `-inf` before `softmax`, which maps them to `exp(-inf)=0`. The gradient of a softmax output for a `-inf` input is 0 — those positions contribute nothing.

Inside the FFN:
```
h = GELU(LN2_output @ W1.T + b1)   # (B, 256, 384) → (B, 256, 1536)
h = dropout(h @ W2.T + b2)         # (B, 256, 1536) → (B, 256, 384)
```

The FFN expands to 1536 (4× d_model) and contracts back. GELU applies `x·Φ(x)` elementwise — a smooth gating function that keeps large positive values, suppresses near-zero values, and slightly passes small negatives. This acts as a learned sparse filter: different hidden units activate for different input patterns.

After all 7 blocks, `x` has shape `(B, 256, 384)` — the same shape as after the embedding lookup, because residual connections preserve shape throughout.

**4c — Final LayerNorm and logits:**
```python
x = ln_final(x)          # (B, 256, 384)
logits = lm_head(x)      # (B, 256, 32000) — lm_head.weight IS token_emb.weight
```

`lm_head` computes `x @ token_emb.weight.T + bias`. This produces a score for every token in the vocabulary at every position. The score for token `v` at position `t` is the dot product between the model's representation at position `t` and the embedding vector of token `v` — which is why weight tying makes intuitive sense.

**4d — Cross-entropy loss:**
```python
loss = F.cross_entropy(
    logits.view(-1, 32000),   # (B×256, 32000)
    y.view(-1),               # (B×256,)
    ignore_index=0,
)
```

For each of the `B×256` positions (except those where `y==0`):
```
loss_t = -log( exp(logits[true_token]) / Σ_v exp(logits[v]) )
       = -logits[true_token] + log( Σ_v exp(logits[v]) )
       = -logit_of_correct_next_token + log_sum_exp_of_all_logits
```

`loss` is the mean over all positions. A loss of 10.37 (random init) means the model assigns probability `e^{-10.37} ≈ 1/32000` to the correct token — essentially uniform. A loss of 3.0 means probability `e^{-3.0} ≈ 5%` — much better than random.

---

#### Step 5: Backward Pass

```python
loss.backward()
```

PyTorch traverses the computation graph in reverse — every operation that produced `loss` is visited in reverse topological order. The chain rule computes `∂loss/∂param` for every learnable parameter:

```
loss
 └─ cross_entropy → ∂loss/∂logits
     └─ lm_head   → ∂loss/∂ln_final_output  AND  ∂loss/∂lm_head_bias
         └─ ln_final → ∂loss/∂block_6_output
             └─ Block 6 residual: ∂ flows through + to both branches
                 ├─ FFN branch: ∂→W2 ∂→GELU ∂→W1 ∂→LN2 ∂→LN2.γ,β
                 └─ Attn branch: ∂→W_o ∂→(head merge) ∂→V ∂→attn_softmax
                                  ∂→scores ∂→(Q@K^T/8) ∂→W_q,W_k,W_v ∂→LN1 ∂→LN1.γ,β
             └─ Block 5 ... Block 0 (same pattern)
         └─ emb_dropout
             └─ token_emb ← gradients land here
                pos_emb   ← gradients land here
```

After `.backward()` every parameter `p` has `p.grad` filled. The causal mask has no gradient (registered buffer). The `ignore_index=0` positions contribute zero gradient — positions where `y==0` (pad token) are completely excluded from the backward pass.

**Gradient accumulation through residuals:** The `+` in `x = x + attn(...)` means the gradient of loss with respect to the input of each block has two additive paths — one through the attention/FFN sub-layer and one directly from the downstream blocks' gradient. This is what prevents vanishing gradients through 7 layers: the "highway" of the residual stream carries gradient directly from the loss to every layer.

---

#### Step 6: Gradient Clipping

```python
grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

Internally:
```python
total_norm = sqrt( Σ_param (p.grad ** 2).sum() )   # global L2 norm across all params
if total_norm > 1.0:
    scale = 1.0 / total_norm
    for p in model.parameters():
        p.grad *= scale
```

**Why clip at 1.0?**
In a 7-layer Transformer, a single "bad" batch (very long or unusual document) can produce gradients that are 10–100× larger than the typical step. Without clipping, that one update would move all 24.8M parameters far from their current position, potentially destroying previously learned structure. Clipping at norm=1.0 ensures no single step takes a larger "jump" than norm 1 in parameter space, regardless of how extreme the gradient is.

The returned `grad_norm` is logged. Values consistently above 1.0 (meaning clipping fires every step) suggest the LR is too high. Spikes above 5–10 at isolated steps are normal.

---

#### Step 7: Optimizer Step

```python
optimizer.step()
```

For each parameter `p` with gradient `g`, AdamW does these operations in order:

```
# 1. Update first moment (momentum — exponential moving average of gradient)
m  ← β₁·m + (1−β₁)·g          # β₁=0.9: new gradient gets weight 0.1, history 0.9

# 2. Update second moment (adaptive scale — EMA of squared gradient)
v  ← β₂·v + (1−β₂)·g²         # β₂=0.95: new g² gets weight 0.05, history 0.95

# 3. Bias correction (critical at early steps when m,v start near 0)
m̂  = m / (1 − β₁ᵗ)            # at step 1: divides by 0.1, amplifying the tiny m
v̂  = v / (1 − β₂ᵗ)            # at step 1: divides by 0.05, amplifying the tiny v

# 4. Weight decay (applied to weights before gradient update — decoupled)
p  ← p · (1 − lr·λ)           # λ=0.1 for decay group; pulls p toward 0

# 5. Gradient update
p  ← p − lr · m̂ / (√v̂ + ε)   # ε=1e-8 prevents division by zero
```

**Interpreting the update:**
- `m̂ / (√v̂ + ε)` is the "normalized gradient": direction from `m̂` (where the gradient has been pointing recently), magnitude dampened by `√v̂` (if the gradient has been large and consistent, `v̂` is large, so the step is smaller). This per-parameter adaptive scaling is what makes Adam powerful — parameters with historically small gradients (like rare tokens in the embedding) get larger effective learning rates.
- Weight decay step 4 is separate from the gradient step — it pulls every weight toward zero every step regardless of gradient direction. For rare-token embeddings that rarely receive gradients, weight decay gradually shrinks them toward zero, preventing "dead" embeddings from accumulating large noise.

**Bias correction intuition:** At step 1, `m = (1-0.9)·g = 0.1·g`. Without correction, the "momentum" would look 10× smaller than it actually is (because the running average just started). Dividing by `(1-0.9¹) = 0.1` rescales it back to `g`, giving the correct effective gradient.

---

#### Step 8: Logging

```python
if step % cfg.log_every == 0:
    elapsed = time.time() - t0
    tps = cfg.batch_size * cfg.max_seq_len * cfg.log_every / max(elapsed, 1e-6)
    rec = {"step": step, "loss": round(loss.item(), 4),
           "lr": round(lr, 8), "grad_norm": round(grad_norm.item(), 4),
           "tokens_per_sec": int(tps)}
    print(f"step {step} | loss {loss:.4f} | lr {lr:.2e} | gnorm {grad_norm:.3f} | {tps:.0f} tok/s")
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    t0 = time.time()
```

`tokens_per_sec = B × T × log_every / elapsed` measures real throughput — tokens processed per second averaged over the last `log_every` steps. On a Colab T4 with batch=32, seq=256, this is typically 80,000–120,000 tok/s. On CPU with batch=4 it is ~1,700 tok/s.

`loss.item()` extracts the scalar from the GPU tensor — this is a CPU synchronization point (a small stall while GPU finishes outstanding work). Log every 100 steps to keep this overhead negligible.

---

#### Step 9: Validation

```python
if step % cfg.val_every == 0 and step > 0:
    vl = eval_val_loss(model, val_loader, device)
    print(f"  [val] step {step} | val_loss {vl:.4f} | val_ppl {math.exp(vl):.2f}")
```

Inside `eval_val_loss`:
```python
model.eval()                      # ← disables dropout in all Dropout layers
with torch.no_grad():             # ← disables gradient computation and autograd graph
    for i, (x, y) in enumerate(val_loader):
        if i >= 50: break         # 50 batches × 32 × 256 ≈ 409,600 tokens evaluated
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        total += loss.item()
        n += 1
model.train()                     # ← re-enables dropout
return total / n
```

Two switches are essential:
- `model.eval()`: sets all `nn.Dropout` modules to pass-through mode (dropout probability = 0). Without this, validation loss would be stochastic and artificially inflated — the model sees its inputs partially zeroed out.
- `torch.no_grad()`: tells PyTorch not to build the computation graph for these forward passes. Saves ~50% memory (no need to store activations for backprop) and ~30% time (no gradient bookkeeping).

After validation, `model.train()` re-enables dropout for the next training step.

---

#### Step 10: Checkpoint

```python
if step % cfg.save_every == 0 and step > 0:
    save_checkpoint(model, optimizer, step, cfg, cfg.checkpoint_dir)
```

```python
torch.save({
    "model_state_dict":     model.state_dict(),      # all param tensors by name
    "optimizer_state_dict": optimizer.state_dict(),  # m, v for every param + step counter
    "step":                 step,
    "config":               vars(config),            # full config dict for self-description
}, f"ckpt_step_{step:07d}.pt")
```

On Colab, this writes ~287 MB to Google Drive per checkpoint (for Model H at fp32):
- model params: 24.83M × 4 bytes = ~99 MB
- optimizer state: 2 × 24.83M × 4 bytes = ~199 MB (m and v tensors)
- step + config: negligible

To resume:
```python
ckpt = torch.load(path, map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
start_step = ckpt["step"]
# loop starts at start_step, get_lr(start_step,...) gives the correct LR automatically
```

**Why optimizer state is mandatory for correct resumption:**
AdamW's update uses `m̂` and `v̂` — running estimates of gradient history. If you restore model weights but start a fresh optimizer, `m=0` and `v=0`. At step 1 of resumption, the bias correction gives `m̂ = g` and `v̂ = g²` — the update is effectively `lr × g / (|g| + ε)`, which has magnitude close to `lr` regardless of `g`'s true scale. This is an LR spike. With saved optimizer state, the update continues smoothly as if training was never interrupted.

---

### 11.4 Complete Step Diagram

```
Input: x (B=32, T=256) — token IDs
       y (B=32, T=256) — target IDs (x shifted left by 1)
                │
                ▼
┌─────────────────────────────────────────────────────────┐
│  EMBEDDING                                              │
│  token_emb(x)      (B,256,384)  ← lookup in 32K×384    │
│  + pos_emb(0..255) (B,256,384)  ← lookup in 256×384    │
│  emb_dropout                                            │
└────────────────────────┬────────────────────────────────┘
                         │ x: (B,256,384)
            ┌────────────▼────────────┐
            │   TransformerBlock × 7  │  (Model H; ×10 for Model L)
            │                         │
            │  ┌─ PRE-NORM ATT ──────┐│
            │  │ LN1(x)              ││
            │  │ Q=xW_q K=xW_k V=xW_v││  each (B,256,384)
            │  │ reshape→(B,6,256,64)││
            │  │ scores=QK^T/8.0     ││  (B,6,256,256)
            │  │ + causal_mask(-inf) ││  upper triangle zeroed
            │  │ attn=softmax(scores)││  (B,6,256,256)
            │  │ out=attn@V          ││  (B,6,256,64)
            │  │ merge→W_o→(B,256,384│
            │  └──────────┬──────────┘
            │  x = x + out▲  (residual)
            │  ┌─ PRE-NORM FFN ──────┐
            │  │ LN2(x)              │
            │  │ h=GELU(xW1+b1)      │  (B,256,1536)
            │  │ out=dropout(hW2+b2) │  (B,256,384)
            │  └──────────┬──────────┘
            │  x = x + out▲  (residual)
            └────────────┬────────────┘
                         │ x: (B,256,384)  after all 7 blocks
                         ▼
               ln_final(x)                  (B,256,384)
               lm_head(x) = x@token_emb.T  (B,256,32000) ← TIED WEIGHTS
                         │
                         ▼ logits (B,256,32000)
               cross_entropy(logits, y, ignore_index=0)
                         │
                         ▼ loss: scalar
               ══════════════════════════════
               loss.backward()
               → fills .grad on all 24.8M params
               ══════════════════════════════
               clip_grad_norm_(params, 1.0)
               → rescale if ||∇||₂ > 1.0
               ══════════════════════════════
               AdamW.step()
               m ← 0.9m + 0.1g
               v ← 0.95v + 0.05g²
               p ← p·(1−lr·0.1)   [decay group]
               p ← p − lr·m̂/√v̂
               ══════════════════════════════
               repeat for step+1
```

Each pass processes `32×256 = 8,192 tokens` (Colab) or `4×256 = 1,024 tokens` (CPU) and updates all 24.8M parameters once via a single backward + optimizer step.

---

## 12. Masked Multi-Head Attention, Multi-Head Attention, Add & Norm, Feed-Forward: Implementation Deep-Dive

This section dissects every building block of `TransformerBlock` and `CausalSelfAttention` line by line, explaining the math, the shapes, and exactly where each concept from the "Attention is All You Need" diagram lives in the code.

---

### 12.1 Multi-Head Attention — the General Idea

Plain (single-head) attention computes one alignment score between every query-key pair. Multi-head attention runs `h` independent attention "heads" in parallel, each operating in a `d_k = d_model/h` dimensional subspace. The idea: different heads can learn to focus on different aspects of the input simultaneously — one head might track syntactic dependencies, another semantic similarity, another local context.

**Canonical formula:**
```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_o

where head_i = Attention(Q @ W_qi, K @ W_ki, V @ W_vi)
      Attention(Q, K, V) = softmax(QK^T / √d_k) @ V
```

In this implementation all heads share the same four weight matrices (`W_q`, `W_k`, `W_v`, `W_o`), each of size `(d_model, d_model)`. The multi-head split is done by reshaping — no separate matrices per head. This is equivalent mathematically and more efficient in practice.

---

### 12.2 Masked Multi-Head Attention — Why the Mask

In a decoder (autoregressive generation), position `t` must not see positions `t+1, t+2, ...`. During training we feed all `T` positions simultaneously (teacher forcing) for efficiency, so we need the mask to simulate the fact that position `t` cannot look ahead.

The mask is **additive**: add `-inf` to attention scores at future positions before `softmax`. Since `softmax(x) = exp(x)/Σexp(x)`, adding `-inf` to position `j` makes `exp(-inf) = 0` — that position contributes exactly zero to the weighted value sum. This is the "masked" in "masked multi-head attention."

---

### 12.3 CausalSelfAttention — Every Line

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, max_seq_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model        # 384
        self.n_heads = n_heads        # 6
        self.d_k     = d_model // n_heads   # 384/6 = 64  ← head dimension
```

`d_k = 64` is the dimension each head works in. The scale factor `1/√d_k = 1/8` is derived from this.

---

#### Weight Matrices

```python
        self.W_q = nn.Linear(d_model, d_model, bias=False)  # (384→384)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
```

All four projections are `384×384` weight matrices with no bias. Each is initialized `N(0, 0.02)`.

**Parameter count per attention layer:**
```
4 × (384 × 384) = 4 × 147,456 = 589,824 params
(no bias because LayerNorm before attention already centers the input)
```

`W_q`, `W_k`, `W_v` produce queries, keys, values from the same input `x`. `W_o` mixes the outputs of all heads back into `d_model` space. All four can be thought of as learned projection spaces — the model chooses which directions in the 384-dim space to use for "querying", "holding information", and "outputting".

---

#### Dropout

```python
        self.attn_dropout  = nn.Dropout(dropout)   # applied to attention weights
        self.resid_dropout = nn.Dropout(dropout)   # applied after W_o
```

Two separate dropout layers — one regularizes the attention distribution (randomly suppressing some attention connections), the other regularizes the output projection.

---

#### Causal Mask — Registration

```python
        mask = torch.full((max_seq_len, max_seq_len), float("-inf"))
        mask = torch.triu(mask, diagonal=1)   # keep upper triangle, zero the rest
        self.register_buffer("causal_mask", mask.unsqueeze(0).unsqueeze(0))
        # final shape: (1, 1, max_seq_len, max_seq_len)
```

`torch.triu(..., diagonal=1)` fills the upper triangle (excluding the main diagonal) with `-inf` and leaves the lower triangle (including diagonal) as 0.

```
Example for seq_len=4:
     pos0  pos1  pos2  pos3   ← key positions (columns = "attended to")
pos0 [  0   -inf  -inf  -inf]
pos1 [  0    0   -inf  -inf]   ← row = query position (row 1 can see col 0,1 only)
pos2 [  0    0    0   -inf]
pos3 [  0    0    0    0  ]
```

`register_buffer` means:
- The mask is saved with the model (appears in `state_dict` under `"blocks.0.attn.causal_mask"`)
- It moves to the same device as the model when `.to(device)` is called
- It is NOT a parameter — has no `.grad`, not updated by the optimizer

Shape `(1, 1, T, T)` broadcasts over the `(B, h, T, T)` score tensor: the same mask applies to every batch item and every head.

---

#### Attention Capture Flag

```python
        self.return_attn: bool = False
        self.last_attn_weights: Optional[torch.Tensor] = None
```

Off during training (saves memory — no need to store `n_layers` full attention matrices). Enabled via `model.enable_attn_capture()` for analysis/visualization. When on, `last_attn_weights` holds the detached `(B, h, T, T)` softmax output after each forward pass.

---

#### Forward Pass — Step by Step

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # C == d_model == 384
```

`x` has already been LayerNorm'd by `ln1` in `TransformerBlock` before arriving here.

---

**Step 1 — Project to Q, K, V:**

```python
        Q = self.W_q(x)   # (B, T, 384) @ (384, 384)  →  (B, T, 384)
        K = self.W_k(x)
        V = self.W_v(x)
```

All three projections operate on the same normalized `x`. The model learns to produce queries that "ask questions", keys that "advertise content", and values that "provide the answer". After training, these three roles become distinct — in a head that tracks the previous verb, queries look like "what verb preceded me?", keys encode "I am a verb", and values carry the verb's embedding.

---

**Step 2 — Reshape into h=6 heads:**

```python
        Q = Q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        # (B, T, 384) → (B, T, 6, 64) → (B, 6, T, 64)
        K = K.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
```

`.view(B, T, 6, 64)` splits the last dimension (384) into 6 heads of 64 each. `.transpose(1, 2)` moves the head dimension before the time dimension so that `(B, head, time, d_k)` — every operation below works independently per head.

Why is this equivalent to 6 separate weight matrices?
```
W_q is (384, 384). Conceptually it is 6 sub-matrices stacked:
   W_q = [ W_q0 (384,64) | W_q1 (384,64) | ... | W_q5 (384,64) ]
The view/reshape just reads them out in the right order.
```

---

**Step 3 — Scaled dot-product attention scores:**

```python
        scale = math.sqrt(self.d_k)   # √64 = 8.0
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        # Q: (B, 6, T, 64)   K^T: (B, 6, 64, T)   →   scores: (B, 6, T, T)
```

`scores[b, h, i, j]` = how much query at position `i` in head `h` "wants to attend to" key at position `j`. Before softmax, this is an unnormalized alignment score.

**Why divide by `√d_k`?**
Each element of `Q[i]` and `K[j]` are independent random variables with mean 0. Their dot product sums `d_k=64` such products. The expected variance of `Q·K` scales as `d_k` — so the standard deviation scales as `√d_k = 8`. Without division, scores with std≈8 push `softmax` into saturation: the largest score dominates completely (`softmax([0, 8, 0]) ≈ [0, 1, 0]`), gradients through softmax vanish, and learning stalls. Dividing by `√d_k` brings the scores back to std≈1, keeping `softmax` in a well-behaved regime.

---

**Step 4 — Apply the causal mask:**

```python
        scores = scores + self.causal_mask[:, :, :T, :T]
        # causal_mask is (1, 1, max_seq_len, max_seq_len)
        # slice to (1, 1, T, T) for current sequence length
        # broadcast over (B, 6, T, T)
```

This is the masking operation. After this line:
- `scores[b, h, i, j]` = finite value if `j ≤ i` (past or current position — allowed)
- `scores[b, h, i, j]` = `-inf` if `j > i` (future position — forbidden)

The mask is **additive** (not multiplicative). Adding `-inf` rather than zeroing the scores ensures `softmax` maps future positions to exactly 0, not to `1/T`. If we zeroed the scores (set them to 0), softmax would still assign equal probability `1/T` to all positions — the model could still "see" future tokens.

---

**Step 5 — Softmax → attention weights:**

```python
        attn = F.softmax(scores, dim=-1)   # (B, 6, T, T)
```

`softmax` is applied over the last dimension (key positions). For each query position `i`, `attn[b, h, i, :]` is a probability distribution over the `i+1` allowed key positions (positions 0 to `i`). The future positions have weight exactly 0 because `exp(-inf) = 0`.

```
After softmax for row i=2 (can attend to positions 0,1,2):
   attn[b,h,2] = [0.3, 0.5, 0.2, 0.0, 0.0, ...]   ← future positions are 0
                  pos0  pos1  pos2  pos3  pos4
```

```python
        attn = self.attn_dropout(attn)
```

During training, `attn_dropout` randomly zeros some entries (replaces with 0) and scales the rest by `1/(1-p)` to maintain expected value. This forces the model not to rely on any single attention connection — a regularization technique. During `model.eval()`, `attn_dropout` is a no-op.

```python
        if self.return_attn:
            self.last_attn_weights = attn.detach().cpu()
```

If analysis mode is on, save a CPU copy. `.detach()` cuts the gradient tape — the stored tensor won't block backpropagation or hold GPU memory beyond what's needed.

---

**Step 6 — Weighted sum of values:**

```python
        out = torch.matmul(attn, V)
        # attn: (B, 6, T, T)   V: (B, 6, T, 64)   →   out: (B, 6, T, 64)
```

`out[b, h, i]` = Σ_j `attn[b,h,i,j] × V[b,h,j]` — a convex combination of value vectors weighted by attention. Position `i` receives information from positions it attends to, weighted by how strongly it attends. Positions it ignores (weight 0) contribute nothing.

This is the "reading" step: attention weights determine what to read, value vectors hold the content to be read.

---

**Step 7 — Merge heads and output projection:**

```python
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # (B, 6, T, 64) → (B, T, 6, 64) → (B, T, 384)
```

`.transpose(1,2)` undoes the head/time transposition. `.contiguous()` ensures the memory layout is contiguous after transposition (required for `.view()`). `.view(B, T, 384)` concatenates the 6 heads' 64-dim outputs into a single 384-dim vector per position.

```python
        out = self.resid_dropout(self.W_o(out))
        # W_o: (B, T, 384) @ (384, 384) → (B, T, 384)
        return out
```

`W_o` mixes the concatenated head outputs. Conceptually: each head learned a different view of the input; `W_o` learns how to combine those views into a single useful representation. `resid_dropout` regularizes the output before it is added back via the residual connection.

---

### 12.4 Add & Norm — Residual Connection + LayerNorm

This is implemented in `TransformerBlock.forward()`:

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # attention sub-layer
        x = x + self.ffn(self.ln2(x))    # FFN sub-layer
        return x
```

Two operations are interleaved here: **Add** (the `x + ...`) and **Norm** (the `self.ln1` / `self.ln2`). This is **pre-norm** layout — LayerNorm is applied *before* the sub-layer, not after.

---

#### LayerNorm (`ln1`, `ln2`, `ln_final`)

```python
self.ln1 = nn.LayerNorm(d_model)   # learnable γ (scale) and β (shift), both size 384
self.ln2 = nn.LayerNorm(d_model)
```

For each token position `t`, LayerNorm normalizes across the `d_model=384` feature dimension:

```
μ  = mean(x[b,t,:])                 ← mean of the 384 features
σ² = var(x[b,t,:])                  ← variance of the 384 features
x̂  = (x[b,t,:] − μ) / √(σ² + ε)   ← normalize to mean=0, std=1
y  = γ ⊙ x̂ + β                     ← rescale with learned γ,β
```

- `ε=1e-5` (PyTorch default) prevents division by zero when `σ²≈0`
- `γ` initialized to all-ones (preserves magnitude after normalization)
- `β` initialized to all-zeros (no shift at start)

**Why LayerNorm and not BatchNorm?**
BatchNorm normalizes across the batch dimension — it requires large batches and doesn't work well for variable-length sequences (padding complicates batch statistics). LayerNorm normalizes each token's representation independently across its features. This works with batch size 1, handles variable lengths naturally, and is invariant to batch composition — essential for language modeling.

**Why normalize at all?**
Without normalization, the scale of activations drifts as gradients compound through layers. A small change in early layers can create large changes in later layers. LayerNorm keeps the input to each sub-layer in a controlled range, stabilizing training.

---

#### Residual Connection (Add)

```python
x = x + self.attn(self.ln1(x))
```

The `x +` is the residual (skip) connection. The input `x` bypasses the attention sub-layer and is added directly to its output. This creates two gradient paths during backprop:

```
∂loss/∂x_input = ∂loss/∂x_output × (1 + ∂attn/∂x)
                  ↑                       ↑
             direct path             through attn
         (gradient highway)
```

The "1" in `(1 + ∂attn/∂x)` is the identity path — gradient flows directly from layer `l+1` back to layer `l` without passing through the attention weights. This is what allows gradients to reach layer 0 without vanishing across 7 blocks.

**Pre-norm vs post-norm:**

Post-norm (original Transformer, 2017):
```
x = LayerNorm(x + attn(x))    ← normalize AFTER adding residual
```
Problem: at initialization, the attention output can dominate the residual, creating large activation norms that grow through layers.

Pre-norm (used here):
```
x = x + attn(LayerNorm(x))    ← normalize BEFORE sub-layer
```
The residual stream `x` passes through unchanged — only the branch going into attention gets normalized. This means the residual stream can grow in magnitude over layers (the model uses this freedom to scale information importance), while each sub-layer always receives a well-normalized input. Pre-norm trains stably from random init without special tricks.

---

### 12.5 Feed-Forward Network (FFN)

```python
self.ffn = nn.Sequential(
    nn.Linear(d_model, d_ff),    # (384 → 1536)  W1, b1
    nn.GELU(),
    nn.Linear(d_ff, d_model),   # (1536 → 384)  W2, b2
    nn.Dropout(dropout),
)
```

Applied as:
```python
x = x + self.ffn(self.ln2(x))
```

**Shapes:**
```
ln2(x):    (B, T, 384)
Linear W1: (B, T, 384) × (384, 1536) + b1  →  (B, T, 1536)
GELU:      (B, T, 1536)  (elementwise)
Linear W2: (B, T, 1536) × (1536, 384) + b2  →  (B, T, 384)
Dropout:   (B, T, 384)
```

**Parameter count per FFN:**
```
W1: 384 × 1536 = 589,824   b1: 1,536
W2: 1536 × 384 = 589,824   b2: 384
Total: 1,181,568 per layer
```

---

#### Why expand then contract?

The 4× expansion (`d_ff = 4 × d_model`) creates a large intermediate space where the model can express complex, position-wise nonlinear transformations. Think of it as:
1. **Expand** (W1 + GELU): project the 384-dim representation into a 1536-dim "concept space", activate a subset of the 1536 neurons depending on the input
2. **Contract** (W2): read out the activated concepts and compress back to 384-dim

The FFN operates independently on each position (no cross-position mixing). While attention handles "which positions to mix", the FFN handles "what transformation to apply at each position". Together they form complementary operations: attention = routing information, FFN = processing information.

---

#### GELU Activation

```
GELU(x) = x × Φ(x)    where Φ is the standard normal CDF
         ≈ x × σ(1.702x)    (fast approximation)
```

```
x=-3:  GELU≈-0.004  (near zero — suppressed)
x=-1:  GELU≈-0.159  (slightly negative — soft leak)
x= 0:  GELU= 0.000  (zero)
x= 1:  GELU≈ 0.841  (close to linear)
x= 3:  GELU≈ 2.996  (nearly linear — passes through)
```

Compared to ReLU (`max(0,x)`):
- GELU is smooth everywhere — differentiable at 0, better gradient flow
- GELU has a slight negative lobe for small negative `x` — allows the network to "almost pass" weak negative signals rather than completely blocking them
- Empirically outperforms ReLU in Transformers across many benchmarks

---

#### FFN has biases, Attention does not

| Layer | bias |
|-------|------|
| W_q, W_k, W_v, W_o | `bias=False` |
| W1 (FFN expand) | `bias=True` |
| W2 (FFN contract) | `bias=True` |
| LayerNorm γ, β | always (these are the "bias") |

Attention projections skip biases because the LayerNorm applied immediately before already provides centering (subtracts mean). Adding a bias after a zero-mean normalization would be immediately redundant — the model could learn the same thing by adjusting `β` in the LayerNorm. FFN receives the normalized input but the intermediate hidden state `h` after W1+GELU is not normalized — a bias there meaningfully shifts the activation threshold per neuron.

---

### 12.6 Putting It Together — One TransformerBlock Pass

Full annotated forward pass for one block with concrete shapes (B=4, T=256, d=384, h=6, d_k=64):

```
Input x:  (4, 256, 384)   ← residual stream coming in
─────────────────────────────────────────────────────
ATTENTION SUB-LAYER

ln1(x):              (4, 256, 384)   ← normalize each token's 384 features
  μ,σ computed per (b,t) over d=384
  output: mean≈0, std≈1, then γ·x̂+β

W_q(ln1):            (4, 256, 384)   ← query vectors
W_k(ln1):            (4, 256, 384)   ← key vectors
W_v(ln1):            (4, 256, 384)   ← value vectors

reshape + transpose: (4, 6, 256, 64) ← split 384 into 6 heads of 64

Q @ K^T:             (4, 6, 256, 256) ← all-pairs dot products
/ √64 = /8:          (4, 6, 256, 256) ← scale to prevent saturation

+ causal_mask:       (4, 6, 256, 256) ← upper triangle → -inf
softmax(dim=-1):     (4, 6, 256, 256) ← future positions = 0.0
attn_dropout:        (4, 6, 256, 256) ← randomly zero some weights

@ V:                 (4, 6, 256, 64) ← weighted sum of values

merge heads + W_o:   (4, 256, 384)   ← mix head outputs
resid_dropout:       (4, 256, 384)

x = x + out:         (4, 256, 384)   ← ADD: residual connection
─────────────────────────────────────────────────────
FFN SUB-LAYER

ln2(x):              (4, 256, 384)   ← normalize again
W1 + bias1:          (4, 256, 1536)  ← expand
GELU:                (4, 256, 1536)  ← nonlinear activation
W2 + bias2:          (4, 256, 384)   ← contract
dropout:             (4, 256, 384)

x = x + out:         (4, 256, 384)   ← ADD: residual connection
─────────────────────────────────────────────────────
Output x:  (4, 256, 384)   ← residual stream going to next block
```

This exact pattern repeats for all 7 blocks (Model H) or 10 blocks (Model L). Each block refines the representation in the residual stream, with the earlier blocks tending to handle lower-level patterns (local context, common bigrams) and later blocks handling higher-level abstractions (syntax, semantics).

---

### 12.7 Information Flow Summary

```
token_emb + pos_emb   ← where does content come from?
        │                 answer: token identity + position
        ▼
  ┌─ Block 0 ──────────────────────────────────────────────────────┐
  │  Attention: each position gathers from all prior positions     │
  │             (weighted by query-key similarity)                 │
  │  Add:       blend gathered info with current representation    │
  │  Norm:      stabilize scale before FFN                        │
  │  FFN:       per-position nonlinear transformation             │
  │  Add:       blend FFN output with current representation      │
  └─────────────────────────────────────────────────────────────── ┘
        │   (residual stream carries all information forward)
  ┌─ Block 1 ──────────────────────────────────────────────────────┐
  │  (same — builds on what block 0 learned)                      │
  └────────────────────────────────────────────────────────────────┘
        ...
  ┌─ Block 6 / 9 (last) ───────────────────────────────────────────┐
  │  (highest-level representations)                               │
  └────────────────────────────────────────────────────────────────┘
        │
   ln_final                ← one final normalization before projection
        │
   lm_head (tied weights)  ← project 384-dim repr → 32000/16000 logits
        │
   softmax → next token probability distribution
```

**Role of each component:**
| Component | Role | Cross-position? |
|-----------|------|----------------|
| Token embedding | Encode token identity | No |
| Positional embedding | Encode token position | No |
| LayerNorm (pre) | Stabilize input scale | No (per-token) |
| Causal attention | Route information between positions | **Yes** (the only cross-position operation) |
| Add (residual) | Preserve original representation, enable gradient highway | No |
| LayerNorm (pre FFN) | Stabilize after attention mix | No |
| FFN (expand+GELU+contract) | Nonlinear per-token transformation | No |
| Add (residual) | Preserve after FFN | No |
| Final LN + lm_head | Project to vocab space | No |

---

## 13. How Q, K, V Are Calculated — and How W_q, W_k, W_v Are Learned

This section answers two separate questions:
1. **How Q, K, V are computed** from an input `x` using the weight matrices
2. **How W_q, W_k, W_v themselves are learned** — i.e., what gradient signal they receive and how they update

---

### 13.1 What Q, K, V Are

Q (Query), K (Key), V (Value) are three different linear projections of the **same input** `x`. They are not separate inputs — they are three learned "views" of the same token representations.

At every forward pass, for a single attention layer:

```
x is the input: shape (B, T, d_model) = (B, 256, 384)
     (already LayerNorm'd by ln1 before entering CausalSelfAttention)

Q = x @ W_q.T    →  shape (B, 256, 384)
K = x @ W_k.T    →  shape (B, 256, 384)
V = x @ W_v.T    →  shape (B, 256, 384)
```

W_q, W_k, W_v are all `(384, 384)` weight matrices (no bias).

In PyTorch this is written as:
```python
Q = self.W_q(x)   # nn.Linear(384, 384, bias=False) calls x @ W_q.T internally
K = self.W_k(x)
V = self.W_v(x)
```

---

### 13.2 What Each Projection Does — Conceptually

Before training, W_q, W_k, W_v are random. After training, they learn to extract specific information:

| Projection | Role | Analogy |
|------------|------|---------|
| Q = x @ W_q.T | "What am I looking for?" | A search query typed into a search engine |
| K = x @ W_k.T | "What do I contain / advertise?" | The title/tags of a webpage being indexed |
| V = x @ W_v.T | "What do I actually give if attended to?" | The actual webpage content returned |

For each position `i`, the model computes:
- **Q[i]**: what token at position `i` is "asking for"
- **K[j]**: what token at position `j` is "offering"
- Match score: `Q[i] · K[j]` — high if they are compatible (position `i` wants what position `j` offers)
- **V[j]**: the actual content flowing from position `j` to position `i` if the match is strong

---

### 13.3 Step-by-Step Computation with Numbers

Concrete example: `d_model=384`, `n_heads=6`, `d_k=64`, `T=4` (short sequence for clarity), `B=1`.

**Input after LayerNorm:**
```
x: (1, 4, 384)   ← 4 tokens, each a 384-dim vector, mean≈0 std≈1
```

**Step 1 — Linear projection:**
```
Q = x @ W_q.T
  = (1, 4, 384) @ (384, 384)
  = (1, 4, 384)

Each token's 384-dim vector is multiplied by W_q to produce a new 384-dim "query" vector.
Token 0's query: Q[0,0,:] = x[0,0,:] @ W_q.T   ← dot product of 384-dim input with each row of W_q
Token 1's query: Q[0,1,:] = x[0,1,:] @ W_q.T
...
```

Same for K and V with their respective weight matrices.

**Step 2 — Split into h=6 heads:**
```
Q = Q.view(1, 4, 6, 64).transpose(1,2)   →   (1, 6, 4, 64)

The 384-dim query vector is split into 6 chunks of 64:
  Head 0 uses Q[:, :, :, 0:64]
  Head 1 uses Q[:, :, :, 64:128]
  ...
  Head 5 uses Q[:, :, :, 320:384]

This is equivalent to having separate W_q0...W_q5 matrices of size (384,64) each —
just more memory-efficient to use one (384,384) and split the output.
```

**Step 3 — Attention scores for one head (head 0):**
```
Q_h0: (1, 4, 64)    ← queries for head 0
K_h0: (1, 4, 64)    ← keys for head 0

scores = Q_h0 @ K_h0.T / √64
       = (1, 4, 64) @ (1, 64, 4) / 8.0
       = (1, 4, 4)

scores[0, i, j] = (Q_h0[0,i,:] · K_h0[0,j,:]) / 8.0
                = dot product of query at position i with key at position j, scaled
```

Concrete score for position 2 attending to position 1:
```
scores[0, 2, 1] = Σ_{d=0}^{63} Q[0,0,2,d] × K[0,0,1,d]  /  8.0
```

This is a single scalar — "how much does token 2 want to attend to token 1 (in head 0)?".

**Step 4 — Apply causal mask:**
```
scores[0, 0, 1] += -inf   (position 0 cannot see position 1)
scores[0, 0, 2] += -inf   (position 0 cannot see position 2)
scores[0, 0, 3] += -inf   (position 0 cannot see position 3)
scores[0, 1, 2] += -inf   (position 1 cannot see position 2)
scores[0, 1, 3] += -inf   ...
scores[0, 2, 3] += -inf   ...
```

After mask:
```
         key0   key1   key2   key3
query0 [  s00   -inf   -inf   -inf ]
query1 [  s10    s11   -inf   -inf ]
query2 [  s20    s21    s22   -inf ]
query3 [  s30    s31    s32    s33 ]
```

**Step 5 — Softmax → attention weights:**
```
attn[0, 2, :] = softmax([s20, s21, s22, -inf])
              = [exp(s20), exp(s21), exp(s22), 0] / (exp(s20)+exp(s21)+exp(s22))
```

Position 2's attention weight over position 3 is exactly 0 (causal mask). The remaining three weights sum to 1.

**Step 6 — Weighted sum of values:**
```
V_h0: (1, 4, 64)

out[0, 2, :] = attn[0,2,0]*V_h0[0,0,:] + attn[0,2,1]*V_h0[0,1,:] + attn[0,2,2]*V_h0[0,2,:]
             = convex combination of value vectors at positions 0, 1, 2
```

Position 2's output for head 0 is a 64-dim weighted blend of the value vectors it can attend to.

**Step 7 — Merge all 6 heads:**
```
All 6 heads produce (1, 4, 64) outputs
Concatenate: (1, 4, 6×64) = (1, 4, 384)
Apply W_o:   (1, 4, 384) @ (384, 384) → (1, 4, 384)
```

---

### 13.4 How W_q, W_k, W_v Are Initialized

All three are `nn.Linear(384, 384, bias=False)`, initialized in `GPTLanguageModel._init_weights()`:

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

So at the start of training:
```
W_q[i, j] ~ N(0, 0.02)   for all i,j in {0..383}
W_k[i, j] ~ N(0, 0.02)
W_v[i, j] ~ N(0, 0.02)
```

With std=0.02, the initial weight values are small — typically in the range `[-0.06, +0.06]`. This means:
- Q, K, V start as small random projections of the input
- Dot products `Q·K` are small → scores ≈ 0 → softmax ≈ uniform distribution
- All positions attend to each other roughly equally at step 0
- Output is a near-uniform weighted average of V vectors — essentially random noise

**Why std=0.02 specifically?**
The "Gaussian init with std=0.02" comes from GPT-2. It is small enough that:
1. The initial logits don't saturate softmax (keeping attention diffuse)
2. The initial loss is close to the theoretical maximum `log(vocab_size)` — the model starts "maximally uncertain" which is the correct prior

---

### 13.5 How W_q, W_k, W_v Are Learned — Gradient Flow

This is the core of backpropagation through attention. Starting from the scalar `loss`:

**Forward path (what was computed):**
```
x → Q=xW_q → scores=QK^T/√d_k → masked → attn=softmax → out=attn@V → W_o → residual → ... → loss
x → K=xW_k ↗
x → V=xW_v ─────────────────────────────────────────────────────────────────↗
```

**Backward path (what gradients flow):**

```
loss
  │
  ▼ ∂loss/∂W_o  (from output projection)
  │
  ▼ ∂loss/∂out   shape (B, h, T, d_k)
  │
  ├──→ ∂loss/∂attn = ∂loss/∂out @ V^T        shape (B, h, T, T)
  │       │
  │       ▼ through softmax:
  │    ∂loss/∂scores  shape (B, h, T, T)
  │       │
  │       ├──→ ∂loss/∂Q = ∂loss/∂scores @ K / √d_k   shape (B, h, T, d_k)
  │       │       │
  │       │       ▼ through reshape:
  │       │    ∂loss/∂Q_flat   shape (B, T, d_model)
  │       │       │
  │       │       ▼
  │       │    ∂loss/∂W_q = x^T @ ∂loss/∂Q_flat      shape (d_model, d_model)
  │       │    ∂loss/∂x  += ∂loss/∂Q_flat @ W_q       (passed to LN and upstream)
  │       │
  │       └──→ ∂loss/∂K = ∂loss/∂scores^T @ Q / √d_k  shape (B, h, T, d_k)
  │               │
  │               ▼ through reshape:
  │            ∂loss/∂K_flat   shape (B, T, d_model)
  │               │
  │               ▼
  │            ∂loss/∂W_k = x^T @ ∂loss/∂K_flat
  │            ∂loss/∂x  += ∂loss/∂K_flat @ W_k
  │
  └──→ ∂loss/∂V = attn^T @ ∂loss/∂out               shape (B, h, T, d_k)
          │
          ▼ through reshape:
       ∂loss/∂V_flat   shape (B, T, d_model)
          │
          ▼
       ∂loss/∂W_v = x^T @ ∂loss/∂V_flat
       ∂loss/∂x  += ∂loss/∂V_flat @ W_v
```

**In plain terms:**

| Matrix | Gradient source | What it learns |
|--------|----------------|----------------|
| W_q | ∂loss/∂scores via Q path | Which directions in input space make good "queries" — patterns that identify "what information do I need?" |
| W_k | ∂loss/∂scores via K path | Which directions in input space make good "keys" — patterns that identify "what information do I hold?" |
| W_v | ∂loss/∂out directly | Which directions in input space carry useful "content" — the actual information to be transferred |
| W_o | ∂loss/∂out directly | How to mix the multi-head outputs into a coherent representation |

---

### 13.6 AdamW Update for W_q (same for W_k, W_v, W_o)

After `.backward()` fills `W_q.grad` (shape `(384, 384)`), AdamW does:

```
# step t

m_q  ←  0.9 × m_q  +  0.1 × W_q.grad          # first moment
v_q  ←  0.95 × v_q  +  0.05 × (W_q.grad)²      # second moment (elementwise square)

m̂_q  =  m_q / (1 − 0.9ᵗ)                       # bias-corrected first moment
v̂_q  =  v_q / (1 − 0.95ᵗ)                      # bias-corrected second moment

W_q  ←  W_q × (1 − lr × 0.1)                   # weight decay (W_q is 2D → decay group)
W_q  ←  W_q  −  lr × m̂_q / (√v̂_q + 1e-8)      # gradient step
```

W_q has `384 × 384 = 147,456` scalar entries, each updated independently with its own `m` and `v`. Entries corresponding to directions that get large, consistent gradients get smaller effective learning rates (large `v̂`); rarely-updated entries get larger effective rates.

---

### 13.7 What the Matrices Learn to Do — After Training

At convergence, in a well-trained GPT-style model, the Q, K, V matrices develop distinct specialized behaviors per head:

**Example head patterns (observed in GPT-2 and similar models):**

| Head type | W_q learns | W_k learns | W_v learns |
|-----------|-----------|-----------|-----------|
| Previous-token head | Query that matches "I want the token just before me" | Key that says "I am a token" | Value = the token's full embedding |
| Subject-verb head | Query that says "I am a verb, find my subject" | Key that identifies noun phrases | Value = subject's semantic content |
| Copy head | Query that matches specific syntax positions | Key that marks those positions | Value = identity (passes the token through unchanged) |
| Local context head | Query matching local n-gram patterns | Key encoding local window | Value = local context summary |

None of these patterns are hand-coded — they emerge purely from gradient descent minimizing next-token cross-entropy loss over millions of steps.

---

### 13.8 Why Three Separate Matrices (Not One)?

A common question: why not use the same matrix for Q and K?

If `W_q = W_k`, then `scores[i,j] = (xW_q)[i] · (xW_q)[j]` — a symmetric score. Symmetric attention means `score(i→j) = score(j→i)`, so position 2 attends to position 5 exactly as much as position 5 attends to position 2 (ignoring the causal mask). This removes directional asymmetry — the model can't distinguish "I'm a verb looking for my subject" from "I'm a subject being found by my verb". Separate W_q and W_k allow asymmetric roles.

If `W_v = W_q` or `W_v = W_k`, the content flowing through attention would be coupled to how attention is computed — changes to improve routing would corrupt the content, and vice versa. Separating V from Q/K means the model can learn independently: Q/K control *who attends to whom*, V controls *what is communicated*.

---

### 13.9 Summary Table

| Step | Operation | Input shape | Output shape | Parameters involved |
|------|-----------|------------|-------------|-------------------|
| 1 | LN1(x) | (B,T,384) | (B,T,384) | LN1 γ,β |
| 2 | Q=xW_q | (B,T,384) | (B,T,384) | W_q (384×384) |
| 3 | K=xW_k | (B,T,384) | (B,T,384) | W_k (384×384) |
| 4 | V=xW_v | (B,T,384) | (B,T,384) | W_v (384×384) |
| 5 | Reshape Q,K,V | (B,T,384) | (B,6,T,64) | none |
| 6 | scores=QK^T/8 | (B,6,T,64)×(B,6,64,T) | (B,6,T,T) | none |
| 7 | +causal_mask | (B,6,T,T) | (B,6,T,T) | none (buffer) |
| 8 | attn=softmax | (B,6,T,T) | (B,6,T,T) | none |
| 9 | out=attn@V | (B,6,T,T)×(B,6,T,64) | (B,6,T,64) | none |
| 10 | merge heads | (B,6,T,64) | (B,T,384) | none |
| 11 | out=outW_o | (B,T,384) | (B,T,384) | W_o (384×384) |
| 12 | x=x+out | (B,T,384) | (B,T,384) | none (residual) |

Attention is the only operation that mixes information across positions. Everything else operates independently on each token's 384-dim vector.

---

## 14. Fully Worked Numerical Example — 1 Token, 2D Vectors

Everything scaled down to tiny numbers so every single multiplication is visible:

- `B=1` (one sequence in the batch)
- `T=3` (three tokens: positions 0, 1, 2)
- `d_model=4` (4-dim instead of 384)
- `n_heads=2` (2 heads instead of 6)
- `d_k=2` (head dimension = d_model/n_heads = 4/2 = 2)
- We will trace **token at position 2** through the full attention block

---

### 14.1 Input After LayerNorm

The input `x` after `ln1` — 3 tokens, each a 4-dim vector:

```
x = [
  pos0: [ 1.0,  0.0, -1.0,  0.5 ],
  pos1: [ 0.0,  1.0,  0.5, -0.5 ],
  pos2: [ 0.5, -0.5,  1.0,  1.0 ],   ← our focus token
]
shape: (1, 3, 4)
```

---

### 14.2 Weight Matrices (toy values, shape 4×4 each)

```
W_q = [[ 1,  0,  0,  0 ],    W_k = [[ 0,  1,  0,  0 ],    W_v = [[ 0,  0,  1,  0 ],
        [ 0,  1,  0,  0 ],            [ 1,  0,  0,  0 ],            [ 0,  0,  0,  1 ],
        [ 0,  0,  1,  0 ],            [ 0,  0,  0,  1 ],            [ 1,  0,  0,  0 ],
        [ 0,  0,  0,  1 ]]            [ 0,  0,  1,  0 ]]            [ 0,  1,  0,  0 ]]
```

These are permutation-like matrices (easy to trace by hand). In real training they are dense `N(0,0.02)` matrices, but the math is identical — just bigger.

---

### 14.3 Step 1 — Compute Q, K, V for All Tokens

**Q = x @ W_q.T** — since `W_q` here is the identity-permutation, `Q = x` (each row unchanged):

```
Q[pos0] = [1.0,  0.0, -1.0,  0.5]   (x[0] @ W_q.T)
Q[pos1] = [0.0,  1.0,  0.5, -0.5]
Q[pos2] = [0.5, -0.5,  1.0,  1.0]   ← query for our focus token
```

**K = x @ W_k.T** — W_k swaps columns 0↔1 and 2↔3:

```
K[pos0] = [ 0.0,  1.0,  0.5, -1.0]
K[pos1] = [ 1.0,  0.0, -0.5,  0.5]
K[pos2] = [-0.5,  0.5,  1.0,  1.0]
```

**V = x @ W_v.T** — W_v rotates: new[0]=old[2], new[1]=old[3], new[2]=old[0], new[3]=old[1]:

```
V[pos0] = [-1.0,  0.5,  1.0,  0.0]
V[pos1] = [ 0.5, -0.5,  0.0,  1.0]
V[pos2] = [ 1.0,  1.0,  0.5, -0.5]
```

---

### 14.4 Step 2 — Split into 2 Heads (d_k=2)

Split the last dimension (4) into 2 heads of 2 each:

```
Head 0 uses dims 0–1,  Head 1 uses dims 2–3

Q_h0 = [ [1.0,  0.0],   Q_h1 = [ [-1.0,  0.5],
          [0.0,  1.0],             [ 0.5, -0.5],
          [0.5, -0.5] ]            [ 1.0,  1.0] ]

K_h0 = [ [0.0,  1.0],   K_h1 = [ [ 0.5, -1.0],
          [1.0,  0.0],             [-0.5,  0.5],
          [-0.5, 0.5] ]            [ 1.0,  1.0] ]

V_h0 = [ [-1.0,  0.5],  V_h1 = [ [1.0,  0.0],
          [ 0.5, -0.5],            [0.0,  1.0],
          [ 1.0,  1.0] ]           [0.5, -0.5] ]
```

---

### 14.5 Step 3 — Attention Scores for Token 2 (Head 0)

Scale = √d_k = √2 ≈ 1.414

**Raw scores** = Q_h0[pos2] · K_h0[j] for j = 0, 1, 2:

```
Q_h0[pos2] = [0.5, -0.5]

score(2→0) = Q·K[pos0] / √2
           = (0.5×0.0 + (-0.5)×1.0) / 1.414
           = (0.0 - 0.5) / 1.414
           = -0.500 / 1.414
           = -0.354

score(2→1) = Q·K[pos1] / √2
           = (0.5×1.0 + (-0.5)×0.0) / 1.414
           = (0.5 + 0.0) / 1.414
           = 0.500 / 1.414
           = +0.354

score(2→2) = Q·K[pos2] / √2
           = (0.5×(-0.5) + (-0.5)×0.5) / 1.414
           = (-0.25 - 0.25) / 1.414
           = -0.500 / 1.414
           = -0.354
```

Raw scores for token 2, head 0:
```
scores_h0[2] = [-0.354,  +0.354,  -0.354]
                 ↑pos0     ↑pos1     ↑pos2
```

---

### 14.6 Step 4 — Apply Causal Mask

Token 2 can see positions 0, 1, 2 (all allowed — it's the last token).
No masking needed here since T=3 and position 2 is the last.

```
masked_scores_h0[2] = [-0.354,  +0.354,  -0.354]
```

If we were computing token 0's scores, positions 1 and 2 would be masked:
```
masked_scores_h0[0] = [-0.354,  -inf,  -inf]   ← token 0 can only see itself
```

---

### 14.7 Step 5 — Softmax

```
masked_scores_h0[2] = [-0.354,  +0.354,  -0.354]

exp(-0.354) = 0.702
exp(+0.354) = 1.425
exp(-0.354) = 0.702

sum = 0.702 + 1.425 + 0.702 = 2.829

attn_h0[2] = [0.702/2.829,  1.425/2.829,  0.702/2.829]
           = [0.248,         0.504,         0.248]
```

Token 2 attends to position 1 most strongly (0.504), positions 0 and 2 equally (0.248 each).

**Sanity check:** 0.248 + 0.504 + 0.248 = 1.000 ✓

---

### 14.8 Step 6 — Weighted Sum of Values (Head 0)

```
V_h0 = [ [-1.0,  0.5],   ← pos0
          [ 0.5, -0.5],   ← pos1
          [ 1.0,  1.0] ]  ← pos2

out_h0[pos2] = 0.248 × V_h0[pos0]
             + 0.504 × V_h0[pos1]
             + 0.248 × V_h0[pos2]

dim 0: 0.248×(-1.0) + 0.504×(0.5)  + 0.248×(1.0)
     = -0.248       + 0.252         + 0.248
     = +0.252

dim 1: 0.248×(0.5)  + 0.504×(-0.5) + 0.248×(1.0)
     =  0.124       - 0.252         + 0.248
     = +0.120

out_h0[pos2] = [+0.252,  +0.120]
```

---

### 14.9 Step 3–8 Repeated for Head 1

**Scores for token 2, head 1:**

```
Q_h1[pos2] = [1.0, 1.0]

score(2→0) = (1.0×0.5  + 1.0×(-1.0)) / 1.414 = (0.5 - 1.0) / 1.414 = -0.354
score(2→1) = (1.0×(-0.5) + 1.0×0.5)  / 1.414 = (0.0)       / 1.414 =  0.000
score(2→2) = (1.0×1.0  + 1.0×1.0)    / 1.414 = 2.0         / 1.414 = +1.414
```

**Softmax:**
```
exp(-0.354) = 0.702
exp( 0.000) = 1.000
exp(+1.414) = 4.113

sum = 5.815

attn_h1[2] = [0.702/5.815,  1.000/5.815,  4.113/5.815]
           = [0.121,         0.172,         0.707]
```

Token 2 attends strongly to itself in head 1 (0.707) — this head learned (in this toy example) that position 2's own content is most relevant.

**Weighted sum of values (head 1):**
```
V_h1 = [ [1.0,  0.0],   ← pos0
          [0.0,  1.0],   ← pos1
          [0.5, -0.5] ]  ← pos2

out_h1[pos2]:
  dim 0: 0.121×1.0 + 0.172×0.0 + 0.707×0.5 = 0.121 + 0.000 + 0.354 = +0.475
  dim 1: 0.121×0.0 + 0.172×1.0 + 0.707×(-0.5) = 0.000 + 0.172 - 0.354 = -0.182

out_h1[pos2] = [+0.475,  -0.182]
```

---

### 14.10 Step 7 — Concatenate Heads

```
out_h0[pos2] = [+0.252,  +0.120]   ← 2 dims from head 0
out_h1[pos2] = [+0.475,  -0.182]   ← 2 dims from head 1

concat[pos2] = [+0.252,  +0.120,  +0.475,  -0.182]
               ←── head 0 ───→    ←── head 1 ───→
shape: (4,)  ← back to d_model=4
```

---

### 14.11 Step 8 — Output Projection W_o

Using a toy `W_o` = identity (4×4):

```
W_o = I₄   (identity matrix for this example)

attn_out[pos2] = concat @ W_o.T
               = [+0.252,  +0.120,  +0.475,  -0.182]
```

In real training `W_o` is a learned dense `(384,384)` matrix — it mixes the head outputs so the model can recombine information across heads.

---

### 14.12 Step 9 — Residual Connection (Add)

```
x[pos2]        = [ 0.5,  -0.5,   1.0,   1.0]   ← original input to this block
attn_out[pos2] = [+0.252, +0.120, +0.475, -0.182]

x_new[pos2] = x[pos2] + attn_out[pos2]
            = [0.5+0.252,  -0.5+0.120,  1.0+0.475,  1.0+(-0.182)]
            = [+0.752,      -0.380,      +1.475,      +0.818]
```

The residual connection blends what the token **already was** with what **attention contributed**. Position 2's representation is now updated with weighted information from positions 0, 1, 2 — it has "read" from the context.

---

### 14.13 What Changed for Token 2

Tracking just the `dim 0` feature across the whole block:

```
Start (after embedding):          x[pos2, dim0] = 0.500
After LN1:                        x[pos2, dim0] = 0.500  (normalized, unchanged here)
After Q projection (dim0 of Q):   Q[pos2, dim0] = 0.500  (W_q row 0 = [1,0,0,0])
Attention output (head 0, dim0):             = 0.252
After residual add:               x[pos2, dim0] = 0.752
```

Interpretation: attention "pushed" dim0 from 0.5 toward 0.252 (from the attended context), but the residual preserved some of the original 0.5. The final value (0.752) reflects both the token's own content and what it learned from positions 0 and 1.

---

### 14.14 Full Attention Score Matrix (All Tokens, Head 0)

For completeness — scores and attention weights for all query positions:

```
Raw scores (before causal mask):
         key0    key1    key2
query0 [ -0.354  +0.354  -0.354 ]
query1 [ +0.354  +0.000  -0.354 ]
query2 [ -0.354  +0.354  -0.354 ]

After causal mask (upper triangle → -inf):
         key0    key1    key2
query0 [ -0.354   -inf    -inf  ]   ← can only see itself
query1 [ +0.354  +0.000   -inf  ]   ← can see pos0, pos1
query2 [ -0.354  +0.354  -0.354 ]   ← can see all three

After softmax:
         key0    key1    key2
query0 [ 1.000   0.000   0.000 ]   ← forced to attend only to itself
query1 [ 0.588   0.412   0.000 ]   ← attends to pos0 more (higher score)
query2 [ 0.248   0.504   0.248 ]   ← attends to pos1 most
```

This is the `(T, T) = (3, 3)` attention weight matrix you see in heatmap visualizations, for head 0 of this toy example. Each row sums to 1.0. The upper triangle is always 0 (causal masking). The diagonal entries represent self-attention (a token attending to itself).

---

### 14.15 Key Numbers to Remember

| Quantity | Value (toy) | Value (real model) |
|----------|------------|-------------------|
| d_model | 4 | 384 |
| n_heads | 2 | 6 |
| d_k | 2 | 64 |
| Scale factor | 1/√2 = 0.707 | 1/√64 = 0.125 |
| W_q size | 4×4 = 16 weights | 384×384 = 147,456 weights |
| Q size | (1, 3, 4) | (B, 256, 384) |
| scores size | (1, 2, 3, 3) | (B, 6, 256, 256) |
| attn size | (1, 2, 3, 3) | (B, 6, 256, 256) |
| out per head | (1, 2, 3, 2) | (B, 6, 256, 64) |
| concat | (1, 3, 4) | (B, 256, 384) |
