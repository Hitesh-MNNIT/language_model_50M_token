"""
Three-split reasoning evaluation + PPL before/after finetuning.

Usage:
    python scripts/evaluate_reasoning.py \\
        --config configs/finetune_h.yaml \\
        --pre_ckpt /path/to/ckpt_step_0240000.pt \\
        --ft_ckpt  /path/to/ft_step_004000.pt \\
        --pretrain_val /path/to/hindi/data/processed/val.txt

Outputs:
  - Summary table to stdout
  - {checkpoint_dir}/eval_results.json
"""
import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import json
import math
import argparse
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

# Add scripts/ dir so sibling imports work regardless of cwd
_SCRIPTS_DIR = str(Path(__file__).parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from model import GPTLanguageModel
from finetune import FinetuneConfig, load_finetune_config, ReasoningDataset, collate_fn  # noqa: F401


# ---------------------------------------------------------------------------
# Greedy decoding
# ---------------------------------------------------------------------------

def greedy_decode(
    model: GPTLanguageModel,
    input_ids: List[int],
    sp,
    max_new_tokens: int = 32,
    device: str = "cpu",
) -> str:
    """
    Greedy autoregressive decoding.

    Starts from input_ids (prompt), generates up to max_new_tokens new tokens,
    stops early on EOS. Returns decoded string of the new tokens only (no prompt).
    """
    model.eval()
    ids = list(input_ids)
    eos = sp.eos_id()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Truncate to model's context window
            t = torch.tensor(
                [ids[-model.config.max_seq_len:]], dtype=torch.long, device=device
            )
            logits, _ = model(t)           # (1, seq_len, vocab_size)
            next_id = logits[0, -1, :].argmax().item()
            ids.append(next_id)
            if next_id == eos:
                break

    # Decode only the newly generated tokens (after the original prompt)
    new_ids = ids[len(input_ids):]
    # Strip trailing EOS if present
    if new_ids and new_ids[-1] == eos:
        new_ids = new_ids[:-1]
    return sp.decode(new_ids)


# ---------------------------------------------------------------------------
# Exact-match accuracy on a single test JSONL split
# ---------------------------------------------------------------------------

def exact_match_accuracy(
    model: GPTLanguageModel,
    test_jsonl: str,
    sp,
    device: str,
    max_new_tokens: int = 32,
) -> Dict:
    """
    Compute exact-match accuracy on a JSONL test split.

    Each line: {"input": "...", "output": "..."}
    Prompt:    [BOS] inp_ids sep_ids
    Separator: "→"  (must match the separator used during finetuning)

    Returns dict with: accuracy, n_correct, n_total, failures[:10], successes[:10]
    """
    model.eval()
    bos = sp.bos_id()
    sep_ids: List[int] = sp.encode("|")

    examples = []
    with open(test_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    correct, total = 0, 0
    failures: List[Dict] = []
    successes: List[Dict] = []

    for ex in examples:
        inp_ids: List[int] = sp.encode(ex["input"])
        prompt = [bos] + inp_ids + sep_ids

        pred = greedy_decode(model, prompt, sp, max_new_tokens=max_new_tokens, device=device)
        pred = pred.strip()
        gold = ex["output"].strip()

        total += 1
        if pred == gold:
            correct += 1
            if len(successes) < 10:
                successes.append({"input": ex["input"], "gold": gold, "pred": pred})
        else:
            if len(failures) < 10:
                failures.append({"input": ex["input"], "gold": gold, "pred": pred})

    return {
        "accuracy": correct / max(total, 1),
        "n_correct": correct,
        "n_total": total,
        "failures": failures,
        "successes": successes,
    }


# ---------------------------------------------------------------------------
# PPL on plain pretraining val.txt (windowed, non-overlapping)
# ---------------------------------------------------------------------------

def compute_ppl_on_text(
    model: GPTLanguageModel,
    text_path: str,
    sp,
    device: str,
    max_seq_len: int = None,
) -> float:
    """
    Perplexity on plain text (the pretraining val split, not reasoning JSONL).

    Algorithm:
      1. Tokenise every line with SentencePiece.
      2. Concatenate all token ids into one long sequence.
      3. Slide non-overlapping windows of size max_seq_len.
      4. For each window, feed ids[:-1] as input and ids[1:] as targets.
      5. Average the CE loss across windows, then exponentiate.

    This matches the Phase 2 evaluate.py logic.
    """
    if max_seq_len is None:
        max_seq_len = model.config.max_seq_len

    model.eval()

    # Tokenise line-by-line and concatenate
    all_ids: List[int] = []
    with open(text_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids = sp.encode(line)
            all_ids.extend(ids)

    total_loss = 0.0
    n_windows = 0
    stride = max_seq_len  # non-overlapping

    with torch.no_grad():
        # Each window needs max_seq_len+1 tokens: max_seq_len inputs, max_seq_len targets
        for start in range(0, len(all_ids) - max_seq_len, stride):
            chunk = all_ids[start : start + max_seq_len + 1]
            if len(chunk) < 2:
                break
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]],  dtype=torch.long, device=device)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=0,    # skip pad token (consistent with model's own loss)
            )
            total_loss += loss.item()
            n_windows += 1

    if n_windows == 0:
        return float("inf")
    return math.exp(total_loss / n_windows)


# ---------------------------------------------------------------------------
# Model loading helper
# ---------------------------------------------------------------------------

def _load_model(ckpt_path: str, cfg: FinetuneConfig, device: str) -> GPTLanguageModel:
    """Load GPTLanguageModel from a checkpoint (pretrained or finetuned)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPTLanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def run_full_eval(
    config_path: str,
    pre_ckpt_path: str,
    ft_ckpt_path: str,
    pretrain_val_txt: str,
) -> Dict:
    """
    Run the complete evaluation:
      - PPL on pretraining val.txt before and after finetuning
      - Exact-match accuracy on three test splits for both models

    Returns a dict with all results and writes JSON to checkpoint_dir/eval_results.json.
    """
    import sentencepiece as spm

    cfg = load_finetune_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[eval] language={cfg.language}  device={device}")

    sp = spm.SentencePieceProcessor()
    sp.Load(cfg.tokenizer_path)

    print(f"[eval] Loading pretrained model from: {pre_ckpt_path}")
    pre_model = _load_model(pre_ckpt_path, cfg, device)
    print(f"[eval] Loading finetuned model from:  {ft_ckpt_path}")
    ft_model  = _load_model(ft_ckpt_path,  cfg, device)

    # --- PPL on pretraining val.txt ---
    print("[eval] Computing PPL on pretraining val.txt ...")
    ppl_pre = compute_ppl_on_text(pre_model, pretrain_val_txt, sp, device, cfg.max_seq_len)
    ppl_ft  = compute_ppl_on_text(ft_model,  pretrain_val_txt, sp, device, cfg.max_seq_len)
    print(f"       PPL pre={ppl_pre:.2f}  ft={ppl_ft:.2f}")

    # --- Exact-match accuracy on three test splits ---
    split_paths = [
        ("test_seen",           cfg.test_seen),
        ("test_unseen_ent",     cfg.test_unseen_ent),
        ("test_unseen_wording", cfg.test_unseen_wording),
    ]

    results: Dict = {}
    for split_name, path in split_paths:
        print(f"[eval] Evaluating {split_name} ...")
        results[f"pre_{split_name}"] = exact_match_accuracy(pre_model, path, sp, device)
        results[f"ft_{split_name}"]  = exact_match_accuracy(ft_model,  path, sp, device)
        pre_acc = results[f"pre_{split_name}"]["accuracy"] * 100
        ft_acc  = results[f"ft_{split_name}"]["accuracy"]  * 100
        print(f"       {split_name}: pre={pre_acc:.1f}%  ft={ft_acc:.1f}%")

    results["ppl_pretrained"] = ppl_pre
    results["ppl_finetuned"]  = ppl_ft

    # --- Print summary table ---
    print()
    print("== Evaluation Results ==")
    print(f"PPL (pretrain val.txt):       pre={ppl_pre:.2f}   ft={ppl_ft:.2f}")
    for split_name, _ in split_paths:
        pre_acc = results[f"pre_{split_name}"]["accuracy"] * 100
        ft_acc  = results[f"ft_{split_name}"]["accuracy"]  * 100
        print(f"Accuracy {split_name:<22}: pre={pre_acc:.1f}%   ft={ft_acc:.1f}%")

    # --- Write JSON output ---
    out_path = Path(cfg.checkpoint_dir) / "eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Build a serialisable copy (exclude the large failures/successes lists for cleanliness,
    # but keep top-level metrics)
    json_out = {
        "ppl_pretrained": ppl_pre,
        "ppl_finetuned":  ppl_ft,
    }
    for split_name, _ in split_paths:
        for prefix in ("pre", "ft"):
            key = f"{prefix}_{split_name}"
            r = results[key]
            json_out[key] = {
                "accuracy":  r["accuracy"],
                "n_correct": r["n_correct"],
                "n_total":   r["n_total"],
                "failures":  r["failures"],
                "successes": r["successes"],
            }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)
    print(f"\n[eval] Results written to: {out_path}")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Three-split reasoning evaluation + PPL before/after finetuning"
    )
    ap.add_argument("--config",       required=True, help="Path to finetune YAML config")
    ap.add_argument("--pre_ckpt",     required=True, help="Pretrained checkpoint path")
    ap.add_argument("--ft_ckpt",      required=True, help="Finetuned checkpoint path")
    ap.add_argument(
        "--pretrain_val",
        required=True,
        help="val.txt from pretraining (plain text, not reasoning JSONL)",
    )
    args = ap.parse_args()

    run_full_eval(
        config_path=args.config,
        pre_ckpt_path=args.pre_ckpt,
        ft_ckpt_path=args.ft_ckpt,
        pretrain_val_txt=args.pretrain_val,
    )
