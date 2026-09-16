"""
Finetuning script for GPT-style language models on masked-input reasoning tasks.

Usage:
    python scripts/finetune.py configs/finetune_h.yaml
    python scripts/finetune.py --config configs/finetune_h.yaml

Loss is masked: only output tokens (after the separator "→") carry gradient.
Input tokens are masked with ignore_index=-100 in the label sequence.
"""
import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import os
import json
import math
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Add scripts directory so sibling imports work regardless of cwd
_SCRIPTS_DIR = str(Path(__file__).parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from model import GPTLanguageModel


# ---------------------------------------------------------------------------
# Finetune-specific config (superset of ModelConfig; loaded directly from yaml)
# ---------------------------------------------------------------------------

@dataclass
class FinetuneConfig:
    # Language identity
    language: str
    # Model architecture (must match pretrained checkpoint)
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    dropout: float
    # Paths
    pretrained_ckpt: str
    tokenizer_path: str
    train_data: str
    val_data: str
    test_seen: str
    test_unseen_ent: str
    test_unseen_wording: str
    checkpoint_dir: str
    # Training hyperparameters
    batch_size: int
    max_steps: int
    warmup_steps: int
    lr: float
    weight_decay: float
    grad_clip: float
    log_every: int
    val_every: int
    save_every: int


def load_finetune_config(path: str) -> FinetuneConfig:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return FinetuneConfig(**d)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ReasoningDataset(Dataset):
    """
    Loads a JSONL file where each line is {"input": "...", "output": "..."}.

    Builds sequences:  [BOS] inp_ids sep_ids out_ids [EOS]
    Labels:            [-100]*n_mask  out_ids  [EOS]

    The -100 mask causes CrossEntropyLoss to ignore the input portion, so
    gradient flows only through the output (answer) tokens.
    """

    def __init__(self, path: str, sp, max_seq_len: int):
        self.examples: List[Tuple[List[int], List[int]]] = []

        # Separator token "→" encoded with the language's tokenizer
        sep_ids: List[int] = sp.encode("|")

        bos: int = sp.bos_id()
        eos: int = sp.eos_id()

        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                inp_ids: List[int] = sp.encode(ex["input"])
                out_ids: List[int] = sp.encode(ex["output"])

                # Full token sequence
                full_ids = [bos] + inp_ids + sep_ids + out_ids + [eos]

                # Number of prefix tokens to mask (BOS + input + separator)
                n_mask = 1 + len(inp_ids) + len(sep_ids)

                # Label sequence: -100 for prefix, actual ids for output+EOS
                labels = [-100] * n_mask + out_ids + [eos]

                # Skip sequences that exceed the context window
                # Shift: input = full_ids[:-1], target = labels[1:]
                # This aligns logits[t] (prediction after token t) with labels[t+1]
                # so the SEP position trains the model to predict out[0].
                if len(full_ids) <= max_seq_len:
                    self.examples.append((full_ids[:-1], labels[1:]))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.examples[idx]


def collate_fn(batch, pad_id: int):
    """
    Pad a batch of (full_ids, labels) pairs to the same length.

    - input_ids padded with pad_id (or 0 if pad_id is -1)
    - labels    padded with -100 (ignored by CrossEntropyLoss)
    """
    actual_pad = pad_id if pad_id != -1 else 0
    max_len = max(len(ids) for ids, _ in batch)

    input_ids_list = []
    labels_list = []
    for ids, lbls in batch:
        pad_len = max_len - len(ids)
        input_ids_list.append(ids + [actual_pad] * pad_len)
        labels_list.append(lbls + [-100] * pad_len)

    return (
        torch.tensor(input_ids_list, dtype=torch.long),
        torch.tensor(labels_list,    dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Learning-rate schedule (cosine with linear warmup)
# ---------------------------------------------------------------------------

def cosine_lr(step: int, max_steps: int, warmup_steps: int, lr: float) -> float:
    """Linear warmup then cosine decay to 10% of peak lr."""
    min_lr = lr * 0.1
    if step < warmup_steps:
        return lr * step / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: FinetuneConfig,
    log: list,
    path: str,
) -> None:
    torch.save({
        "step":                 step,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": {"step": step},   # manual cosine — just record step
        "config":               vars(config),
        "ft_train_log":         log,
    }, path)
    print(f"  [ckpt] saved → {path}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: str,
) -> float:
    model.eval()
    total, n = 0.0, 0
    for xv, yv in val_loader:
        xv, yv = xv.to(device), yv.to(device)
        logits, _ = model(xv)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            yv.view(-1),
            ignore_index=-100,
        )
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


# ---------------------------------------------------------------------------
# Main finetune loop
# ---------------------------------------------------------------------------

def _find_latest_ft_checkpoint(checkpoint_dir: str) -> str:
    """Return the latest ft_step_*.pt file in checkpoint_dir, or '' if none."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        return ""
    candidates = sorted(ckpt_dir.glob("ft_step_*.pt"))
    return str(candidates[-1]) if candidates else ""


def finetune(config_path: str, resume_path: str = "") -> list:
    import sentencepiece as spm

    cfg = load_finetune_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[finetune] language={cfg.language}  device={device}  config={config_path}")

    # Tokenizer
    sp = spm.SentencePieceProcessor()
    sp.Load(cfg.tokenizer_path)

    # Build model from config, then load pretrained weights
    model = GPTLanguageModel(cfg).to(device)
    raw_ckpt = torch.load(cfg.pretrained_ckpt, map_location=device)
    model.load_state_dict(raw_ckpt["model_state_dict"])
    print(f"  Loaded pretrained weights from step {raw_ckpt.get('step', '?')}")

    # Datasets and loaders
    train_ds = ReasoningDataset(cfg.train_data, sp, cfg.max_seq_len)
    val_ds   = ReasoningDataset(cfg.val_data,   sp, cfg.max_seq_len)
    print(f"  Train examples: {len(train_ds)}  |  Val examples: {len(val_ds)}")

    pad_id = sp.pad_id()
    _collate = lambda b: collate_fn(b, pad_id)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size,
        shuffle=True, drop_last=True, collate_fn=_collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size,
        shuffle=False, drop_last=False, collate_fn=_collate,
    )

    # AdamW with weight-decay separation (no decay on 1-D params)
    decay_params   = [p for _, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,   "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    log: list = []
    step = 0

    # --- Resume logic ---
    # Explicit path wins; if not given, auto-detect latest ft_step_*.pt
    actual_resume = resume_path or _find_latest_ft_checkpoint(cfg.checkpoint_dir)
    if actual_resume:
        print(f"  Resuming from checkpoint: {actual_resume}")
        ft_ckpt = torch.load(actual_resume, map_location=device)
        model.load_state_dict(ft_ckpt["model_state_dict"])
        optimizer.load_state_dict(ft_ckpt["optimizer_state_dict"])
        step = ft_ckpt["step"]
        log  = ft_ckpt.get("ft_train_log", [])
        print(f"  Resumed at step {step}")

    train_iter = iter(train_loader)

    while step < cfg.max_steps:
        model.train()

        # Fetch next batch; restart iterator at epoch boundary
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        x, y = x.to(device), y.to(device)

        # Forward pass — compute masked loss manually
        logits, _ = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
            ignore_index=-100,
        )

        # Increment step BEFORE computing lr so step=1 gets the correct
        # warmup value instead of zero (step=0 → lr=0 off-by-one bug).
        step += 1
        lr_now = cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        # --- Logging ---
        if step % cfg.log_every == 0:
            print(
                f"  step {step:5d}/{cfg.max_steps}"
                f"  train_loss={loss.item():.4f}"
                f"  lr={lr_now:.2e}"
            )

        # --- Validation ---
        if step % cfg.val_every == 0:
            val_loss = eval_val_loss(model, val_loader, device)
            print(
                f"  step {step:5d}/{cfg.max_steps}"
                f"  train_loss={loss.item():.4f}"
                f"  val_loss={val_loss:.4f}"
            )
            log.append({"step": step, "train_loss": loss.item(), "val_loss": val_loss})

        # --- Checkpoint ---
        if step % cfg.save_every == 0:
            ckpt_path = str(
                Path(cfg.checkpoint_dir) / f"ft_step_{step:07d}.pt"
            )
            save_checkpoint(model, optimizer, step, cfg, log, ckpt_path)

    # Final checkpoint
    final_path = str(Path(cfg.checkpoint_dir) / "ft_final.pt")
    save_checkpoint(model, optimizer, step, cfg, log, final_path)
    print(f"[finetune] Done. Final checkpoint: {final_path}")
    return log


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Finetune a pretrained GPT model on reasoning JSONL data"
    )
    # Support both positional and --config for convenience
    ap.add_argument(
        "config_pos", nargs="?", default=None,
        metavar="CONFIG",
        help="Path to finetune YAML config (positional)",
    )
    ap.add_argument(
        "--config", default=None,
        help="Path to finetune YAML config (named flag)",
    )
    ap.add_argument(
        "--resume", default="",
        metavar="CKPT_PATH",
        help=(
            "Path to a ft_step_*.pt checkpoint to resume from. "
            "If omitted, the script auto-detects the latest checkpoint in "
            "checkpoint_dir (from the config). Pass 'none' to force a fresh start."
        ),
    )
    args = ap.parse_args()

    config_path = args.config or args.config_pos
    if config_path is None:
        ap.error("Provide a config path: finetune.py configs/finetune_h.yaml")

    # 'none' sentinel lets users explicitly skip auto-detection
    resume_path = "" if args.resume.lower() == "none" else args.resume

    finetune(config_path, resume_path=resume_path)
