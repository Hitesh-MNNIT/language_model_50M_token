"""
Attention comparison script: pretrained vs finetuned GPT model.

Usage:
    python scripts/attention_compare.py \\
        --config configs/finetune_h.yaml \\
        --pre_ckpt /path/to/ckpt_step_0240000.pt \\
        --ft_ckpt  /path/to/ft_step_004000.pt \\
        --output_dir report/attention/

Outputs:
  - {output_dir}/attn_layer_{i:02d}.png   — one per layer, all heads (rows) x 2 cols (pre/ft)
  - {output_dir}/attention_entropy.csv    — Shannon entropy per layer/head
  - {output_dir}/attention_distance.csv  — Mean attention distance per layer
"""
import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import argparse
import csv
import warnings
warnings.filterwarnings("ignore", message="Glyph.*missing from font")
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
import matplotlib.font_manager as fm
import subprocess as _sp
import torch

# Install Noto font and find the TTF file for use with FontProperties
_sp.run(["apt-get", "install", "-y", "fonts-noto"], capture_output=True)
_fm._load_fontmanager(try_read_cache=False)
_NOTO_FONT = None
for _f in _fm.fontManager.ttflist:
    if "Noto" in _f.name and "Devanagari" in _f.name:
        _NOTO_FONT = fm.FontProperties(fname=_f.fname)
        break
if _NOTO_FONT is None:
    # fallback: try to find any Noto Sans TTF file directly
    import glob as _glob
    _candidates = _glob.glob("/usr/share/fonts/**/NotoSans*.ttf", recursive=True)
    if _candidates:
        _NOTO_FONT = fm.FontProperties(fname=_candidates[0])

# Add scripts directory so sibling imports work regardless of cwd
_SCRIPTS_DIR = str(Path(__file__).parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from model import GPTLanguageModel
from finetune import load_finetune_config


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def attn_entropy(attn_weights: torch.Tensor) -> float:
    """Shannon entropy of one head's attention matrix.

    Args:
        attn_weights: (seq_len, seq_len) — each row is a probability distribution
                      (sums to 1 after softmax in the forward pass).
    Returns:
        Mean entropy across all query positions (scalar float).
    """
    eps = 1e-9
    H = -(attn_weights * torch.log(attn_weights + eps)).sum(dim=-1)  # (seq_len,)
    return H.mean().item()


def mean_attn_distance(attn_weights: torch.Tensor) -> float:
    """Mean distance to attended tokens for one head.

    For each query position i, the expected distance is:
        E[|i - j|] = sum_j |i - j| * attn[i, j]

    Args:
        attn_weights: (seq_len, seq_len)
    Returns:
        Mean over all query positions (scalar float).
    """
    seq_len = attn_weights.shape[0]
    positions = torch.arange(seq_len, dtype=torch.float32, device=attn_weights.device)
    dist = torch.zeros(seq_len, device=attn_weights.device)
    for i in range(seq_len):
        dist[i] = (torch.abs(positions - i) * attn_weights[i]).sum()
    return dist.mean().item()


# ---------------------------------------------------------------------------
# Model loading & attention capture
# ---------------------------------------------------------------------------

def load_model(cfg, ckpt_path: str, device: str) -> GPTLanguageModel:
    """Load a GPTLanguageModel from a checkpoint, set to eval mode."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPTLanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def capture_attention(model: GPTLanguageModel, ids_tensor: torch.Tensor):
    """Run one forward pass with attention capture.

    Returns a list of (1, n_heads, T, T) tensors — one per layer.
    """
    model.enable_attn_capture()
    with torch.no_grad():
        model(ids_tensor)
    weights = model.get_all_attn_weights()
    model.disable_attn_capture()
    return weights


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_layer_comparison(pre_w, ft_w, layer_idx: int, tokens, output_dir: str, input_text: str = "") -> None:
    """Plot all heads for a given layer side-by-side (pretrained | finetuned).

    Grid layout: rows = n_heads, cols = 2.
    Saves to {output_dir}/attn_layer_{layer_idx:02d}.png.

    Args:
        pre_w: attention tensor for this layer from pretrained model, shape (1, n_heads, T, T)
        ft_w:  attention tensor for this layer from finetuned model,  shape (1, n_heads, T, T)
        layer_idx: zero-based layer index (for title and filename)
        tokens: list of token strings for axis tick labels
        output_dir: directory to write the PNG
    """
    n_heads = pre_w.shape[1]
    T = pre_w.shape[2]
    tick_labels = tokens[:T]

    # Layout: 2 rows (Pretrained/Finetuned) x n_heads cols — wide and compact
    cell = 4  # inches per cell
    fig, axes = plt.subplots(2, n_heads, figsize=(cell * n_heads, cell * 2 + 1), squeeze=False)
    fig.suptitle(
        f"Layer {layer_idx:02d} — Pretrained (top)  vs  Finetuned (bottom)",
        fontsize=12, fontweight="bold",
    )

    step = max(1, T // 12)

    for col, h in enumerate(range(n_heads)):
        for row, (w, label) in enumerate(
            [(pre_w[0, h], "Pretrained"), (ft_w[0, h], "Finetuned")]
        ):
            ax = axes[row, col]
            attn = w.numpy()
            vmax = max(float(attn.max()), 1e-6)
            im = ax.imshow(attn, vmin=0, vmax=vmax, cmap="Blues", aspect="equal")
            ax.set_title(f"{label} H{h}", fontsize=8)

            shown_ticks = list(range(0, T, step))
            shown_labels = [tick_labels[i] for i in shown_ticks]

            ax.set_xticks(shown_ticks)
            ax.set_xticklabels(shown_labels, rotation=90, fontsize=5,
                               fontproperties=_NOTO_FONT)
            ax.set_yticks(shown_ticks)
            ax.set_yticklabels(shown_labels, fontsize=5,
                               fontproperties=_NOTO_FONT)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path = str(Path(output_dir) / f"attn_layer_{layer_idx:02d}.png")
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare attention patterns: pretrained vs finetuned GPT model"
    )
    ap.add_argument("--config",     required=True, help="Path to finetune YAML config")
    ap.add_argument("--pre_ckpt",   required=True, help="Pretrained checkpoint (.pt)")
    ap.add_argument("--ft_ckpt",    required=True, help="Finetuned checkpoint (.pt)")
    ap.add_argument(
        "--output_dir", default="report/attention",
        help="Directory for output PNGs and CSVs (default: report/attention)",
    )
    ap.add_argument(
        "--input_text", default="",
        help="Custom input sentence for attention probe (Devanagari). "
             "If omitted, first example from test_seen is used.",
    )
    ap.add_argument(
        "--output_text", default="",
        help="Expected output for the custom input (used for full sequence labelling).",
    )
    args = ap.parse_args()

    import sentencepiece as spm

    device = "cpu"
    cfg = load_finetune_config(args.config)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    sp = spm.SentencePieceProcessor()
    sp.Load(cfg.tokenizer_path)
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
    sep_ids: list = sp.encode("|")

    # ------------------------------------------------------------------
    # Load example: custom input or first from test_seen.jsonl
    # ------------------------------------------------------------------
    if args.input_text:
        example = {"input": args.input_text, "output": args.output_text or ""}
    else:
        example = None
        with open(cfg.test_seen, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    example = json.loads(line)
                    break
        if example is None:
            raise RuntimeError(f"No examples found in {cfg.test_seen}")

    inp_ids: list = sp.encode(example["input"])
    out_ids: list = sp.encode(example["output"])
    full_ids: list = [bos_id] + inp_ids + sep_ids + out_ids + [eos_id]

    # Token labels: Devanagari subword strings
    # Token labels: Devanagari subword strings, rendered via FontProperties
    tokens = (
        ["BOS"]
        + sp.encode(example["input"],  out_type=str)
        + sp.encode("|",               out_type=str)
        + sp.encode(example["output"], out_type=str)
        + ["EOS"]
    )

    T = len(full_ids)
    print(f"[attention_compare] input: {example['input'][:80]!r}")
    print(f"[attention_compare] sequence length: {T}")

    if T > cfg.max_seq_len:
        raise RuntimeError(
            f"Sequence length {T} exceeds model max_seq_len {cfg.max_seq_len}. "
            "Pick a shorter example or truncate."
        )

    ids_tensor = torch.tensor([full_ids], dtype=torch.long)

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    print(f"[attention_compare] loading pretrained model from {args.pre_ckpt}")
    pre_model = load_model(cfg, args.pre_ckpt, device)
    print(f"[attention_compare] loading finetuned  model from {args.ft_ckpt}")
    ft_model  = load_model(cfg, args.ft_ckpt,  device)

    # ------------------------------------------------------------------
    # Capture attention weights
    # ------------------------------------------------------------------
    print("[attention_compare] capturing attention weights …")
    pre_attn = capture_attention(pre_model, ids_tensor)
    ft_attn  = capture_attention(ft_model,  ids_tensor)

    n_layers = len(pre_attn)
    n_heads  = pre_attn[0].shape[1]
    print(f"[attention_compare] {n_layers} layers × {n_heads} heads")

    # ------------------------------------------------------------------
    # 1. Per-layer side-by-side heatmaps
    # ------------------------------------------------------------------
    print("\n[1/3] Plotting layer heatmaps …")
    for i in range(n_layers):
        plot_layer_comparison(pre_attn[i], ft_attn[i], i, tokens, args.output_dir,
                              input_text=example["input"])

    # ------------------------------------------------------------------
    # 2. Entropy table
    # ------------------------------------------------------------------
    print("\n[2/3] Computing entropy table …")
    entropy_rows = []
    header = f"{'Layer':>7} {'Head':>5} {'Pre Entropy':>13} {'FT Entropy':>13} {'Delta':>10}"
    print(header)
    print("-" * len(header))

    for i in range(n_layers):
        for h in range(n_heads):
            pre_e = attn_entropy(pre_attn[i][0, h])
            ft_e  = attn_entropy(ft_attn[i][0, h])
            delta = ft_e - pre_e
            flag = "  *" if abs(delta) > 0.3 else ""
            print(f"  L{i:02d}    H{h:d}  {pre_e:13.5f} {ft_e:13.5f} {delta:+10.5f}{flag}")
            entropy_rows.append({
                "layer":       i,
                "head":        h,
                "pre_entropy": round(pre_e, 6),
                "ft_entropy":  round(ft_e,  6),
                "delta":       round(delta, 6),
            })

    entropy_csv = str(Path(args.output_dir) / "attention_entropy.csv")
    with open(entropy_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["layer", "head", "pre_entropy", "ft_entropy", "delta"]
        )
        writer.writeheader()
        writer.writerows(entropy_rows)
    print(f"\nSaved: {entropy_csv}")

    # ------------------------------------------------------------------
    # 3. Mean attention distance (averaged over all heads per layer)
    # ------------------------------------------------------------------
    print("\n[3/3] Computing mean attention distance …")
    distance_rows = []
    header2 = f"{'Layer':>7} {'Pre Distance':>14} {'FT Distance':>14} {'Delta':>10}"
    print(header2)
    print("-" * len(header2))

    for i in range(n_layers):
        pre_dists = [mean_attn_distance(pre_attn[i][0, h]) for h in range(n_heads)]
        ft_dists  = [mean_attn_distance(ft_attn[i][0, h])  for h in range(n_heads)]
        pre_d = float(np.mean(pre_dists))
        ft_d  = float(np.mean(ft_dists))
        delta = ft_d - pre_d
        print(f"  L{i:02d}  {pre_d:14.5f} {ft_d:14.5f} {delta:+10.5f}")
        distance_rows.append({
            "layer":        i,
            "pre_distance": round(pre_d, 6),
            "ft_distance":  round(ft_d,  6),
            "delta":        round(delta, 6),
        })

    distance_csv = str(Path(args.output_dir) / "attention_distance.csv")
    with open(distance_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["layer", "pre_distance", "ft_distance", "delta"]
        )
        writer.writeheader()
        writer.writerows(distance_rows)
    print(f"\nSaved: {distance_csv}")
    print("\n[attention_compare] Done.")


if __name__ == "__main__":
    main()
