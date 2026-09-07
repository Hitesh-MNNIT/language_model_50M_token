"""
Evaluation suite for Phase 2 language models.
Provides: PPL, BPB, generation, BLEU-4, chrF, ROUGE-L, repetition-rate,
          Distinct-1/2, attention heatmaps, entropy, mean attention distance.
Runs on both CPU (local) and Colab GPU.
"""
import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import math
import collections
import warnings
from typing import List, Tuple, Optional

import numpy as np

# Suppress spurious "Glyph missing" warnings that fire when Matplotlib checks
# every font in the fallback list (e.g. Noto Sans Devanagari lacks Latin glyphs)
# even though an earlier font in the list (DejaVu Sans) already covers them.
warnings.filterwarnings("ignore", message="Glyph .* missing from font")

_SCRIPTS = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)


# ---------------------------------------------------------------------------
# Devanagari font setup
# ---------------------------------------------------------------------------

def setup_devanagari_font():
    """
    Download Noto Sans Devanagari and return a FontProperties object for it.
    Does NOT touch global rcParams — caller applies it only to Devanagari text.
    Safe to call multiple times (downloads only if file absent).
    """
    import os
    import matplotlib.font_manager as fm

    font_path = "/usr/share/fonts/NotoSansDevanagari-Regular.ttf"
    if not os.path.exists(font_path):
        os.system(
            "wget -q -O /usr/share/fonts/NotoSansDevanagari-Regular.ttf "
            "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/"
            "NotoSansDevanagari/NotoSansDevanagari-Regular.ttf"
        )
    fm.fontManager.addfont(font_path)
    return fm.FontProperties(fname=font_path)


# ---------------------------------------------------------------------------
# Intrinsic metrics
# ---------------------------------------------------------------------------

def compute_perplexity(model, val_loader, device: str, max_batches: int = 200) -> float:
    """PPL = exp(mean CE loss) on val_loader."""
    import torch
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            total += loss.item()
            n += 1
    return math.exp(total / max(n, 1))


def compute_bpb(
    model,
    val_loader,
    tokenizer,
    device: str,
    max_batches: int = 200,
) -> float:
    """
    Bits-per-byte = CE_loss(nats) * log2(e) / avg_bytes_per_token.
    Makes H and L comparable despite different tokenizer fertilities.
    Fertility (chars/token): Hindi sp_bpe ≈ 4.091, Bhojpuri sp_bpe ≈ 3.901.
    Devanagari ≈ 3 UTF-8 bytes per character.
    """
    import torch
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            total += loss.item()
            n += 1
    avg_ce_nats = total / max(n, 1)
    fertility = 4.091 if tokenizer.vocab_size == 32000 else 3.901
    avg_bytes_per_token = fertility * 3.0
    return avg_ce_nats * math.log2(math.e) / avg_bytes_per_token


def format_intrinsic_table(h: dict, l: dict) -> str:
    rows = [
        "| Metric | Model H (Hindi) | Model L (Bhojpuri) |",
        "|--------|-----------------|-------------------|",
        f"| Val Loss (CE, nats) | {h['val_loss']:.4f} | {l['val_loss']:.4f} |",
        f"| Perplexity (PPL)    | {h['ppl']:.2f}   | {l['ppl']:.2f}   |",
        f"| Bits-per-Byte (BPB) | {h['bpb']:.4f} | {l['bpb']:.4f} |",
    ]
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------

def generate(
    model,
    prompt_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    device: str,
) -> List[int]:
    """Wrapper around GPTLanguageModel.generate()."""
    return model.generate(prompt_ids, max_new_tokens, temperature, device)


# ---------------------------------------------------------------------------
# N-gram utilities
# ---------------------------------------------------------------------------

def _ngrams(seq: List, n: int) -> List[tuple]:
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


# ---------------------------------------------------------------------------
# Translation-style metrics (BLEU-4, chrF, ROUGE-L)
# ---------------------------------------------------------------------------

def compute_bleu(references: List[str], hypotheses: List[str], max_n: int = 4) -> float:
    """Corpus-level BLEU-4. Returns score in range 0–100."""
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


def compute_chrf(references: List[str], hypotheses: List[str], n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF). Returns 0–100."""
    total = 0.0
    for ref, hyp in zip(references, hypotheses):
        rc = set(_ngrams(list(ref), n))
        hc = set(_ngrams(list(hyp), n))
        if not rc or not hc:
            continue
        prec = len(rc & hc) / len(hc)
        rec  = len(rc & hc) / len(rc)
        if prec + rec == 0:
            continue
        f = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec)
        total += f
    return (total / len(references)) * 100.0 if references else 0.0


def _lcs(a: List, b: List) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(2)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i % 2][j] = dp[(i-1) % 2][j-1] + 1 if a[i-1] == b[j-1] else max(dp[(i-1) % 2][j], dp[i % 2][j-1])
    return dp[m % 2][n]


def compute_rouge_l(references: List[str], hypotheses: List[str]) -> float:
    """Sentence-level ROUGE-L F-score, averaged. Returns 0–100."""
    total = 0.0
    for ref, hyp in zip(references, hypotheses):
        r, h = ref.split(), hyp.split()
        lcs = _lcs(r, h)
        if lcs == 0:
            continue
        p = lcs / len(h) if h else 0.0
        rec = lcs / len(r) if r else 0.0
        f = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        total += f
    return (total / len(references)) * 100.0 if references else 0.0


# ---------------------------------------------------------------------------
# Diversity metrics
# ---------------------------------------------------------------------------

def repetition_rate(token_ids: List[int], n: int = 4) -> float:
    """Fraction of unique n-grams that appear more than once."""
    if len(token_ids) < n:
        return 0.0
    counts = collections.Counter(_ngrams(token_ids, n))
    repeated = sum(1 for c in counts.values() if c > 1)
    return repeated / len(counts) if counts else 0.0


def distinct_n(token_id_lists: List[List[int]], n: int) -> float:
    """Distinct-n: unique n-grams / total n-grams across all sequences."""
    all_ng = []
    for ids in token_id_lists:
        all_ng.extend(_ngrams(ids, n))
    if not all_ng:
        return 0.0
    return len(set(all_ng)) / len(all_ng)


# ---------------------------------------------------------------------------
# Attention analysis
# ---------------------------------------------------------------------------

def attention_heatmap(
    attn_weights,           # torch.Tensor (B, h, T, T)
    layer_idx: int,
    head_idx: int,
    tokens: List[str],
    title: str = "",
):
    """Return matplotlib Figure of attention weights for one head."""
    import matplotlib.pyplot as plt
    dev_font = setup_devanagari_font()
    attn = attn_weights[0, head_idx].float().cpu().numpy()   # (T, T)
    T = attn.shape[0]
    labels = tokens[:T]

    fig, ax = plt.subplots(figsize=(max(8, T // 2), max(6, T // 2)))
    im = ax.imshow(attn, aspect="auto", cmap="Blues", vmin=0.0, vmax=attn.max())
    plt.colorbar(im, ax=ax, label="Attention weight")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    # Apply Devanagari font only to labels that contain Devanagari characters;
    # leave Latin/punctuation tokens on the default DejaVu Sans.
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        if any('ऀ' <= c <= 'ॿ' for c in t.get_text()):
            t.set_fontproperties(dev_font)
            t.set_fontsize(7)
    ax.set_xlabel("Key position (attended to)", fontsize=10)
    ax.set_ylabel("Query position (attending from)", fontsize=10)
    full_title = f"{title}\n" if title else ""
    ax.set_title(f"{full_title}Layer {layer_idx}, Head {head_idx}", fontsize=11)
    plt.tight_layout()
    return fig


def attention_entropy(attn_weights_list) -> np.ndarray:
    """
    Shannon entropy of attention distribution per head per layer.
    Higher entropy = more diffuse / uniform attention.

    Returns: np.ndarray shape (n_layers, n_heads)
    """
    n_layers = len(attn_weights_list)
    n_heads = attn_weights_list[0].shape[1]
    result = np.zeros((n_layers, n_heads))
    eps = 1e-9
    for li, attn in enumerate(attn_weights_list):
        a = attn.float().cpu().numpy()    # (B, h, T, T)
        h_vals = -(a * np.log(a + eps)).sum(axis=-1)   # (B, h, T)
        result[li] = h_vals.mean(axis=(0, 2))
    return result


def mean_attention_distance(attn_weights_list) -> np.ndarray:
    """
    Mean |query_pos - key_pos| weighted by attention, per head per layer.
    Local heads have small distance; long-range heads have large distance.

    Returns: np.ndarray shape (n_layers, n_heads)
    """
    n_layers = len(attn_weights_list)
    n_heads = attn_weights_list[0].shape[1]
    result = np.zeros((n_layers, n_heads))
    for li, attn in enumerate(attn_weights_list):
        a = attn.float().cpu().numpy()    # (B, h, T, T)
        T = a.shape[-1]
        pos = np.arange(T)
        dist = np.abs(pos[:, None] - pos[None, :])   # (T, T)
        weighted = (a * dist[None, None, :, :]).sum(axis=-1)   # (B, h, T)
        result[li] = weighted.mean(axis=(0, 2))
    return result


def plot_matrix_heatmap(matrix: np.ndarray, title: str, xlabel: str = "Head", ylabel: str = "Layer"):
    """Generic (n_layers, n_heads) heatmap — entropy, distance, etc."""
    import matplotlib.pyplot as plt
    setup_devanagari_font()
    fig, ax = plt.subplots(figsize=(max(6, matrix.shape[1]), max(4, matrix.shape[0] // 2)))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    plt.tight_layout()
    return fig
