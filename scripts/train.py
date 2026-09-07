"""
Training script for GPT-style language models (Model H and Model L).
Designed to run on Google Colab with GPU; checkpoints saved to Google Drive.

Usage:
    python scripts/train.py --config configs/model_h.yaml
    python scripts/train.py --config configs/model_h.yaml --resume /path/to/ckpt.pt
"""
import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import os
import json
import math
import time
import argparse
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW

# Add scripts dir for sibling imports
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from config import load_config
from tokenizer_wrapper import Tokenizer
from dataset import LanguageModelDataset, make_loader
from model import GPTLanguageModel, count_parameters


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float) -> float:
    """Linear warmup then cosine decay to 10% of max_lr."""
    min_lr = max_lr * 0.1
    if step < warmup_steps:
        return max_lr * step / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(model, optimizer, step: int, config, checkpoint_dir: str) -> str:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"ckpt_step_{step:07d}.pt")
    torch.save({
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step":                 step,
        "config":               vars(config),
    }, path)
    print(f"  [ckpt] saved → {path}")
    return path


def load_checkpoint(path: str, model, optimizer) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    step = ckpt["step"]
    print(f"  [ckpt] resumed from step {step}")
    return step


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_val_loss(model, val_loader, device: str, max_batches: int = 50) -> float:
    model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(config_path: str, resume_from: Optional[str] = None) -> None:
    cfg = load_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Language: {cfg.language}  vocab: {cfg.vocab_size}")

    # Tokenizer
    tok = Tokenizer(cfg.tokenizer_path)
    assert tok.vocab_size == cfg.vocab_size, (
        f"Tokenizer vocab {tok.vocab_size} != config vocab {cfg.vocab_size}"
    )

    # Model
    model = GPTLanguageModel(cfg).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # AdamW — no weight decay on 1-D params (biases, LN weights)
    decay     = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay  = [p for n, p in model.named_parameters() if p.dim() <  2]
    optimizer = AdamW(
        [{"params": decay,    "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    # Data loaders (val capped at 5K docs for speed)
    print("Loading data …")
    train_ds   = LanguageModelDataset(cfg.train_data, tok, cfg.max_seq_len)
    val_ds     = LanguageModelDataset(cfg.val_data,   tok, cfg.max_seq_len, max_docs=5000)
    train_loader = make_loader(train_ds, cfg.batch_size, shuffle=True)
    val_loader   = make_loader(val_ds,   cfg.batch_size, shuffle=False)
    train_iter   = iter(train_loader)

    # Optionally resume
    start_step = 0
    if resume_from:
        start_step = load_checkpoint(resume_from, model, optimizer)

    # Log file
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    log_path = os.path.join(cfg.checkpoint_dir, "train_log.jsonl")
    model.train()
    t0 = time.time()

    for step in range(start_step, cfg.max_steps):
        # Fetch batch (cycle at end of epoch)
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        x, y = x.to(device), y.to(device)

        # LR update
        lr = get_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Forward + backward + clip + step
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        # Logging
        if step % cfg.log_every == 0:
            elapsed = time.time() - t0
            tps = cfg.batch_size * cfg.max_seq_len * cfg.log_every / max(elapsed, 1e-6)
            rec = {"step": step, "loss": round(loss.item(), 4),
                   "lr": round(lr, 8), "grad_norm": round(grad_norm.item(), 4),
                   "tokens_per_sec": int(tps)}
            print(f"step {step:7d} | loss {loss.item():.4f} | lr {lr:.2e} | "
                  f"gnorm {grad_norm:.3f} | {tps:.0f} tok/s")
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            t0 = time.time()

        # Validation
        if step % cfg.val_every == 0 and step > 0:
            vl = eval_val_loss(model, val_loader, device)
            print(f"  [val] step {step:7d} | val_loss {vl:.4f} | val_ppl {math.exp(vl):.2f}")
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "val_loss": round(vl, 4)}) + "\n")

        # Checkpoint
        if step % cfg.save_every == 0 and step > 0:
            save_checkpoint(model, optimizer, step, cfg, cfg.checkpoint_dir)

    # Final checkpoint
    save_checkpoint(model, optimizer, cfg.max_steps, cfg, cfg.checkpoint_dir)
    print("Training complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",  required=True, help="Path to model YAML config")
    ap.add_argument("--resume",  default=None,  help="Path to checkpoint to resume from")
    args = ap.parse_args()
    train(args.config, args.resume)
