"""
Tokenizer training — 4 algorithms, trained from scratch.

  bytelevel  : HuggingFace Tokenizers — Byte-level BPE (GPT-2 style)
  metaspace  : HuggingFace Tokenizers — Metaspace BPE (SentencePiece style)
  sp_bpe     : SentencePiece + BPE
  sp_unigram : SentencePiece + Unigram

Output layout:
  <lang>/tokenizer/bytelevel/   tokenizer_<lang>.json
  <lang>/tokenizer/metaspace/   tokenizer_<lang>.json
  <lang>/tokenizer/sp_bpe/      tokenizer_<lang>.model  tokenizer_<lang>.vocab
  <lang>/tokenizer/sp_unigram/  tokenizer_<lang>.model  tokenizer_<lang>.vocab

Stats saved alongside each tokenizer as tokenizer_stats_<lang>.json
Comparison across all 4 saved as <lang>/tokenizer/comparison_<lang>.json
"""

import os, sys, json, math, multiprocessing
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

from tqdm import tqdm
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel, Metaspace
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from tokenizers import normalizers as tnorm
import sentencepiece as spm

NUM_WORKERS   = max(1, multiprocessing.cpu_count() - 1)
SPECIAL_TOKENS_HF = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
HF_MODES      = ("bytelevel", "metaspace")
SP_MODES      = ("sp_bpe", "sp_unigram")
ALL_MODES     = HF_MODES + SP_MODES


# =============================================================================
# HF BPE tokenizer wrapper
# =============================================================================

class HFTokenizer:
    """Wraps HuggingFace Tokenizers for bytelevel and metaspace BPE."""

    def __init__(self, vocab_size=32000, mode="bytelevel"):
        assert mode in HF_MODES
        self.vocab_size = vocab_size
        self.mode = mode
        self._tok = None

    def train(self, corpus_file, min_frequency=2, max_lines=None):
        print(f"\n  [HF-BPE/{self.mode}] Training  vocab={self.vocab_size:,}  corpus={corpus_file}")
        tok = Tokenizer(BPE(unk_token=None))
        tok.normalizer = tnorm.NFC()
        if self.mode == "bytelevel":
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            initial_alphabet = ByteLevel.alphabet()
        else:
            tok.pre_tokenizer = Metaspace(replacement="▁", prepend_scheme="always")
            tok.decoder = MetaspaceDecoder(replacement="▁", prepend_scheme="always")
            initial_alphabet = []

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS_HF,
            initial_alphabet=initial_alphabet,
            show_progress=True,
        )

        train_file = corpus_file
        _tmp = None
        if max_lines:
            _tmp = corpus_file + f"._tmp_{max_lines}.txt"
            with open(corpus_file, encoding="utf-8") as fin, open(_tmp, "w", encoding="utf-8") as fout:
                for i, line in enumerate(fin):
                    if i >= max_lines: break
                    fout.write(line)
            train_file = _tmp

        tok.train([train_file], trainer)
        if _tmp and os.path.exists(_tmp):
            os.remove(_tmp)
        self._tok = tok
        print(f"  [HF-BPE/{self.mode}] Done — vocab size: {tok.get_vocab_size():,}")

    def encode(self, text):
        enc = self._tok.encode(text)
        bos = self._tok.token_to_id("[BOS]")
        eos = self._tok.token_to_id("[EOS]")
        ids    = [bos] + enc.ids + [eos]
        tokens = ["[BOS]"] + enc.tokens + ["[EOS]"]
        return tokens, ids

    def get_vocab_size(self):
        return self._tok.get_vocab_size()

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._tok.save(path)
        print(f"    Saved: {path}")

    @classmethod
    def load(cls, path, mode="bytelevel"):
        obj = cls(mode=mode)
        obj._tok = Tokenizer.from_file(path)
        obj.vocab_size = obj._tok.get_vocab_size()
        return obj


# =============================================================================
# SentencePiece wrapper (BPE or Unigram)
# =============================================================================

class SPTokenizer:
    """Wraps SentencePiece for sp_bpe and sp_unigram."""

    def __init__(self, vocab_size=32000, mode="sp_bpe"):
        assert mode in SP_MODES
        self.vocab_size = vocab_size
        self.mode = mode
        self._sp = None
        self.model_path = None

    def train(self, corpus_file, max_lines=None):
        algo = "bpe" if self.mode == "sp_bpe" else "unigram"
        print(f"\n  [SP/{algo}] Training  vocab={self.vocab_size:,}  corpus={corpus_file}")
        # SP needs a model prefix
        self._pending_corpus = corpus_file
        self._pending_algo   = algo
        self._pending_max    = max_lines

    def train_to(self, model_prefix, max_lines=None):
        """Actually run spm.SentencePieceTrainer.train() and save to model_prefix."""
        algo = self._pending_algo
        corpus_file = self._pending_corpus
        max_lines = max_lines or self._pending_max

        train_input = corpus_file
        _tmp = None
        if max_lines:
            _tmp = corpus_file + f"._sptmp_{max_lines}.txt"
            with open(corpus_file, encoding="utf-8") as fin, open(_tmp, "w", encoding="utf-8") as fout:
                for i, line in enumerate(fin):
                    if i >= max_lines: break
                    fout.write(line)
            train_input = _tmp

        spm.SentencePieceTrainer.train(
            input=train_input,
            model_prefix=model_prefix,
            vocab_size=self.vocab_size,
            model_type=algo,
            character_coverage=0.9995,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            pad_piece="[PAD]", unk_piece="[UNK]",
            bos_piece="[BOS]", eos_piece="[EOS]",
            num_threads=NUM_WORKERS,
            input_sentence_size=5_000_000,
            shuffle_input_sentence=True,
        )

        if _tmp and os.path.exists(_tmp):
            os.remove(_tmp)

        self.model_path = model_prefix + ".model"
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(self.model_path)
        print(f"  [SP/{algo}] Done — vocab size: {self._sp.GetPieceSize():,}")

    def encode(self, text):
        ids    = [2] + self._sp.EncodeAsIds(text) + [3]  # BOS=2 EOS=3
        tokens = ["[BOS]"] + self._sp.EncodeAsPieces(text) + ["[EOS]"]
        return tokens, ids

    def get_vocab_size(self):
        return self._sp.GetPieceSize()

    def load(self, model_path):
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(model_path)
        self.model_path = model_path
        self.vocab_size = self._sp.GetPieceSize()

    @classmethod
    def load_from(cls, model_path, mode="sp_bpe"):
        obj = cls(mode=mode)
        obj.load(model_path)
        return obj


# =============================================================================
# Quality metrics (shared)
# =============================================================================

def _quality_metrics(tokenizer, test_docs):
    token_counts  = Counter()
    token_lengths = Counter()
    total_tokens  = 0
    total_chars   = 0

    for doc in test_docs:
        tokens, _ = tokenizer.encode(doc)
        real = [t for t in tokens if t not in ('[BOS]','[EOS]','[PAD]','[UNK]')]
        for t in real:
            token_counts[t] += 1
            token_lengths[len(t)] += 1
        total_tokens += len(real)
        total_chars  += len(doc)

    vocab_used  = len(token_counts)
    fertility   = total_chars / max(total_tokens, 1)
    total_toks  = sum(token_lengths.values())
    avg_len     = sum(k * v for k, v in token_lengths.items()) / max(total_toks, 1)
    freq_total  = sum(token_counts.values())
    entropy     = -sum((c/freq_total)*math.log2(c/freq_total) for c in token_counts.values() if c > 0)
    max_entropy = math.log2(max(vocab_used, 2))
    length_dist = {k: round(100*v/total_toks, 1) for k, v in sorted(token_lengths.items()) if k <= 12}

    return {
        "fertility":         round(fertility, 3),
        "avg_token_length":  round(avg_len, 2),
        "vocab_used":        vocab_used,
        "vocab_size":        tokenizer.get_vocab_size(),
        "vocab_util_pct":    round(100*vocab_used/tokenizer.get_vocab_size(), 1),
        "entropy":           round(entropy, 3),
        "entropy_ratio":     round(entropy/max(max_entropy,1e-9), 3),
        "total_tokens":      total_tokens,
        "token_length_dist": length_dist,
        "top_20_tokens":     [(t,c) for t,c in token_counts.most_common(20)],
    }


def _load_tokenizer(mode, path):
    if mode == "bytelevel":
        return HFTokenizer.load(path, mode="bytelevel")
    elif mode == "metaspace":
        return HFTokenizer.load(path, mode="metaspace")
    elif mode == "sp_bpe":
        return SPTokenizer.load_from(path, mode="sp_bpe")
    else:
        return SPTokenizer.load_from(path, mode="sp_unigram")


def _tok_path_for(output_dir, language, mode):
    if mode in HF_MODES:
        return os.path.join(output_dir, mode, f"tokenizer_{language}.json")
    else:
        return os.path.join(output_dir, mode, f"tokenizer_{language}.model")


# =============================================================================
# Train one tokenizer
# =============================================================================

def train_one(train_file, output_dir, language, vocab_size, mode, max_lines=None):
    subdir = os.path.join(output_dir, mode)
    os.makedirs(subdir, exist_ok=True)

    if mode in HF_MODES:
        tok = HFTokenizer(vocab_size=vocab_size, mode=mode)
        tok.train(train_file, max_lines=max_lines)
        path = os.path.join(subdir, f"tokenizer_{language}.json")
        tok.save(path)
        return tok, path

    else:  # sp_bpe or sp_unigram
        tok = SPTokenizer(vocab_size=vocab_size, mode=mode)
        tok.train(train_file, max_lines=max_lines)
        prefix = os.path.join(subdir, f"tokenizer_{language}")
        tok.train_to(prefix)
        return tok, tok.model_path


# =============================================================================
# Compare all trained tokenizers
# =============================================================================

def compare_all(language, output_dir, test_file, n_docs=3000):
    with open(test_file, encoding="utf-8") as f:
        docs = [d.strip() for d in f.read().split('\n\n') if d.strip()][:n_docs]
    print(f"\n  Comparing all tokenizers on {len(docs):,} docs...")

    results = {}
    for mode in ALL_MODES:
        path = _tok_path_for(output_dir, language, mode)
        if not os.path.exists(path):
            print(f"  [SKIP] {mode} — not found: {path}")
            continue
        tok = _load_tokenizer(mode, path)
        print(f"  Computing [{mode}]...", flush=True)
        results[mode] = _quality_metrics(tok, docs)
        results[mode]["mode"] = mode

    # Save stats per tokenizer
    for mode, m in results.items():
        subdir = os.path.join(output_dir, mode)
        stats_path = os.path.join(subdir, f"tokenizer_stats_{language}.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)

    # Print comparison table
    col = 16
    modes_found = [m for m in ALL_MODES if m in results]
    header = f"  {'Metric':<28}" + "".join(f"{m:>{col}}" for m in modes_found)
    sep    = "  " + "-"*28 + ("-"*col)*len(modes_found)

    print(f"\n{'='*75}")
    print(f"  TOKENIZER COMPARISON — {language.upper()}")
    print(f"{'='*75}")
    print(header)
    print(sep)

    def row(label, key, fmt=".3f"):
        vals = "".join(f"{results[m].get(key,'N/A'):>{col}{fmt}}" if m in results else f"{'N/A':>{col}}" for m in modes_found)
        print(f"  {label:<28}{vals}")

    row("Fertility (chars/token)",   "fertility")
    row("Avg token length",          "avg_token_length", ".2f")
    row("Vocab utilization %",       "vocab_util_pct",   ".1f")
    row("Entropy ratio (0-1)",       "entropy_ratio")
    row("Total test tokens",         "total_tokens",     ",")

    print(f"\n  Token length distribution (% of tokens):")
    all_lens = sorted({l for m in modes_found for l in results[m]["token_length_dist"]})
    print(f"  {'len':>4}" + "".join(f"{m:>{col}}" for m in modes_found))
    for l in all_lens:
        vals = "".join(f"{results[m]['token_length_dist'].get(l,0.0):>{col}.1f}" for m in modes_found)
        print(f"  {l:>4}{vals}")

    print(f"\n  Top 10 tokens:")
    tops = {m: results[m]["top_20_tokens"][:10] for m in modes_found}
    for i in range(10):
        parts = []
        for m in modes_found:
            t = tops[m][i] if i < len(tops[m]) else ("", 0)
            parts.append(f"{repr(t[0]):<10}{t[1]:>7,}")
        print("  " + "   ".join(parts))

    comp_path = os.path.join(output_dir, f"comparison_{language}.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  Comparison saved: {comp_path}")
    return results


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train tokenizers (4 algorithms) from scratch")
    parser.add_argument("--language", choices=["hindi","bhojpuri","both"], default="both")
    parser.add_argument("--mode", default="all",
                        help="bytelevel | metaspace | sp_bpe | sp_unigram | all  (comma-separated ok)")
    parser.add_argument("--vocab-size-hindi",    type=int, default=32000)
    parser.add_argument("--vocab-size-bhojpuri", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--compare-only", action="store_true",
                        help="Skip training, only run comparison on existing tokenizers")
    args = parser.parse_args()

    NUM_WORKERS = args.workers

    if args.mode == "all":
        modes_to_run = list(ALL_MODES)
    else:
        modes_to_run = [m.strip() for m in args.mode.split(",")]

    base_dir = str(Path(__file__).resolve().parents[1])

    def _run(lang, vocab_size):
        train_file = os.path.join(base_dir, f"{lang}/data/processed/train.txt")
        test_file  = os.path.join(base_dir, f"{lang}/data/processed/test.txt")
        output_dir = os.path.join(base_dir, f"{lang}/tokenizer")

        if not args.compare_only:
            if not os.path.exists(train_file):
                print(f"ERROR: {train_file} not found.")
                return
            for mode in modes_to_run:
                train_one(train_file, output_dir, lang, vocab_size, mode, max_lines=args.max_lines)

        if os.path.exists(test_file):
            compare_all(lang, output_dir, test_file)

    langs = []
    if args.language in ("hindi", "both"):  langs.append(("hindi",    args.vocab_size_hindi))
    if args.language in ("bhojpuri","both"): langs.append(("bhojpuri", args.vocab_size_bhojpuri))

    for lang, vsz in langs:
        print(f"\n{'#'*72}")
        print(f"# {lang.upper()}  vocab={vsz:,}  modes={modes_to_run}")
        print(f"{'#'*72}")
        _run(lang, vsz)

    print("\n\nAll tokenizer training complete!")
