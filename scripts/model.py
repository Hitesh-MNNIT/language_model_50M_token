import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention from scratch (no nn.MultiheadAttention).

    Input:  x  shape (B, T, d_model)
    Output:    shape (B, T, d_model)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, max_seq_len: int):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads          # head dimension, e.g. 384/6 = 64

        # Q, K, V, O projections — bias=False following GPT-2 convention
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout  = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: upper-triangular -inf matrix, registered as a non-parameter buffer.
        # Shape (1, 1, max_seq_len, max_seq_len) — broadcasts over batch and head dims.
        # mask[i,j] = -inf when j > i (future position), 0 otherwise.
        mask = torch.full((max_seq_len, max_seq_len), float("-inf"))
        mask = torch.triu(mask, diagonal=1)    # upper triangle excluding diagonal
        self.register_buffer("causal_mask", mask.unsqueeze(0).unsqueeze(0))

        # Attention weight capture (disabled during training to save memory)
        self.return_attn: bool = False
        self.last_attn_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # C == d_model

        # Project to Q, K, V — each (B, T, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape into h heads: (B, T, d_model) -> (B, h, T, d_k)
        Q = Q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)
        K = K.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)
        V = V.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)

        # Scaled dot-product attention
        # QK^T: (B, h, T, d_k) x (B, h, d_k, T) -> (B, h, T, T)
        scale = math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale     # (B, h, T, T)

        # Apply causal mask: add -inf to future positions before softmax
        scores = scores + self.causal_mask[:, :, :T, :T]          # (B, h, T, T)

        # Softmax over key dimension, then dropout
        attn = F.softmax(scores, dim=-1)    # (B, h, T, T)
        attn = self.attn_dropout(attn)

        if self.return_attn:
            self.last_attn_weights = attn.detach().cpu()

        # Weighted sum of values
        out = torch.matmul(attn, V)         # (B, h, T, d_k)

        # Concatenate heads: (B, h, T, d_k) -> (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection + residual dropout
        out = self.resid_dropout(self.W_o(out))   # (B, T, d_model)
        return out


class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer block:
        x -> LN1 -> CausalSelfAttention -> x+residual
          -> LN2 -> FFN                 -> x+residual
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, max_seq_len: int):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, max_seq_len)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # (B, T, d_model)
        x = x + self.ffn(self.ln2(x))    # (B, T, d_model)
        return x


class GPTLanguageModel(nn.Module):
    """
    Decoder-only GPT-style language model.

    token_emb + pos_emb -> dropout -> N × TransformerBlock -> LayerNorm -> lm_head (tied)

    Weight tying: lm_head.weight shares the token_emb.weight matrix,
    saving vocab_size × d_model parameters (~12.3M for Hindi, ~6.1M for Bhojpuri).
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        V = config.vocab_size
        d = config.d_model
        T = config.max_seq_len

        self.token_emb   = nn.Embedding(V, d)
        self.pos_emb     = nn.Embedding(T, d)   # learned absolute positional embeddings
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d, config.n_heads, config.d_ff, config.dropout, T)
            for _ in range(config.n_layers)
        ])
        self.ln_final = nn.LayerNorm(d)

        # Tied output projection: lm_head.weight = token_emb.weight (no extra weight matrix)
        self.lm_head = nn.Linear(d, V, bias=True)
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,                      # (B, T)
        targets: Optional[torch.Tensor] = None,       # (B, T)
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds model max {self.config.max_seq_len}"
        )

        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)
        x = self.token_emb(input_ids) + self.pos_emb(positions)   # (B, T, d_model)
        x = self.emb_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)                      # (B, T, d_model)
        logits = self.lm_head(x)                  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # (B*T, V)
                targets.view(-1),                  # (B*T,)
                ignore_index=0,                    # skip pad token (id=0)
            )

        return logits, loss

    def enable_attn_capture(self) -> None:
        for block in self.blocks:
            block.attn.return_attn = True

    def disable_attn_capture(self) -> None:
        for block in self.blocks:
            block.attn.return_attn = False
            block.attn.last_attn_weights = None

    def get_all_attn_weights(self) -> List[Optional[torch.Tensor]]:
        """Return stored attention weights from all blocks (shape per block: (B, h, T, T))."""
        return [block.attn.last_attn_weights for block in self.blocks]

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int,
        temperature: float = 1.0,
        device: str = "cpu",
        top_p: float = 1.0,
    ) -> List[int]:
        """Autoregressive generation. temperature=0 → greedy. top_p<1.0 → nucleus sampling."""
        self.eval()
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated = list(prompt_ids)

        for _ in range(max_new_tokens):
            x_cond = x[:, -self.config.max_seq_len:]    # keep within context window
            logits, _ = self(x_cond)
            next_logits = logits[0, -1, :]               # (V,)

            if temperature == 0 or temperature < 1e-6:
                next_id = next_logits.argmax().item()
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cumsum = torch.cumsum(sorted_probs, dim=0)
                    sorted_probs[cumsum - sorted_probs > top_p] = 0.0
                    probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)
                    probs = probs / probs.sum()
                next_id = torch.multinomial(probs, num_samples=1).item()

            generated.append(next_id)
            if next_id == 3:     # eos_id
                break
            x = torch.cat([x, torch.tensor([[next_id]], device=device)], dim=1)

        return generated


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_no_future_leak(model: GPTLanguageModel, device: str = "cpu") -> None:
    """
    Verify that changing token at position t+1 does NOT change logits at position t.
    Must pass before any training begins.
    """
    model.eval()
    V = model.config.vocab_size
    T = 16
    x = torch.randint(0, V, (1, T)).to(device)

    with torch.no_grad():
        logits_orig = model(x)[0]

    x_mod = x.clone()
    x_mod[0, 8] = (x[0, 8] + 1) % V      # change position 8

    with torch.no_grad():
        logits_mod = model(x_mod)[0]

    for t in range(8):    # positions 0–7 must be unchanged
        diff = (logits_orig[0, t] - logits_mod[0, t]).abs().max().item()
        assert diff < 1e-5, (
            f"LEAK at position {t}: max abs diff={diff:.2e} when token 8 changed"
        )
    print("test_no_future_leak: PASSED")
