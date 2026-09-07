import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import yaml
from dataclasses import dataclass


@dataclass
class ModelConfig:
    language: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    dropout: float
    tokenizer_path: str
    train_data: str
    val_data: str
    test_data: str
    checkpoint_dir: str
    batch_size: int
    max_steps: int
    warmup_steps: int
    lr: float
    weight_decay: float
    grad_clip: float
    log_every: int
    val_every: int
    save_every: int

    def param_count_estimate(self) -> int:
        """Expected param count assuming tied output projection.

        Attention: bias=False on all 4 projections (matches model.py CausalSelfAttention).
        FFN: bias=True on both Linear layers (standard).
        """
        tok_emb = self.vocab_size * self.d_model
        pos_emb = self.max_seq_len * self.d_model
        attn_per_layer = 4 * self.d_model ** 2           # Wq,Wk,Wv,Wo — no biases
        ffn_per_layer = (
            self.d_model * self.d_ff + self.d_ff +       # first linear + bias
            self.d_ff * self.d_model + self.d_model      # second linear + bias
        )
        ln_per_layer = 4 * self.d_model                  # 2 LNs × (weight+bias) each size d_model
        per_layer = attn_per_layer + ffn_per_layer + ln_per_layer
        final_ln = 2 * self.d_model
        lm_head_bias = self.vocab_size                   # weight is tied; only bias is extra
        return tok_emb + pos_emb + self.n_layers * per_layer + final_ln + lm_head_bias


def load_config(path: str) -> ModelConfig:
    with open(path) as f:
        d = yaml.safe_load(f)
    return ModelConfig(**d)


if __name__ == "__main__":
    import os, sys
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for lang, fname in [("Hindi (H)", "model_h.yaml"), ("Bhojpuri (L)", "model_l.yaml")]:
        cfg = load_config(os.path.join(base, "configs", fname))
        est = cfg.param_count_estimate()
        print(f"Model {lang}: ~{est:,} params  ({est/1e6:.2f}M)")
