"""
Tokenizer Comparison — BPE vs WordPiece vs Unigram (all from scratch).

Trains all three algorithms on each language corpus and produces
comparison metrics: fertility, UNK rate, vocabulary coverage, encoding speed.

No external tokenizer libraries are used — everything is pure Python + multiprocessing.
"""

import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import json
import re
import math
import unicodedata
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from pathlib import Path

NUM_WORKERS = max(1, multiprocessing.cpu_count() - 1)
CHUNK_SIZE = 50_000


# =============================================================================
# Shared utilities
# =============================================================================

_PUNCT_RE = re.compile(r'([।॥,;:!?\.\(\)\[\]{}"\'\-/\\])')
_SPACE_RE = re.compile(r'\s+')

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def pre_tokenize_with_marker(text):
    """
    Split text into words with Ġ space marker (GPT-2 style).

    Args:
        text: input string (NFC-normalized)

    Returns:
        list of word strings with Ġ prefix for space-preceded tokens
    """
    text = unicodedata.normalize("NFC", text)
    text = _SPACE_RE.sub(' ', text).strip()
    text = _PUNCT_RE.sub(r' \1 ', text)
    text = _SPACE_RE.sub(' ', text).strip()

    words = []
    for i, token in enumerate(text.split(' ')):
        if not token:
            continue
        if i > 0:
            words.append("Ġ" + token)
        else:
            words.append(token)
    return words


def pre_tokenize_sentencepiece(text):
    """
    SentencePiece-style pre-tokenization: treat full text as-is,
    replace spaces with ▁ marker at word boundaries.

    Args:
        text: input string

    Returns:
        list of word-pieces with ▁ prefix for word starts
    """
    text = unicodedata.normalize("NFC", text)
    text = _SPACE_RE.sub(' ', text).strip()
    words = text.split(' ')
    result = []
    for w in words:
        if w:
            result.append("▁" + w)
    return result


def _count_word_freqs_chunk_gpt2(lines):
    """Count word frequencies with Ġ marker for a chunk of lines."""
    freqs = Counter()
    for line in lines:
        line = unicodedata.normalize("NFC", line)
        words = pre_tokenize_with_marker(line)
        freqs.update(words)
    return freqs


def _count_word_freqs_chunk_sp(lines):
    """Count word frequencies with ▁ marker for a chunk of lines."""
    freqs = Counter()
    for line in lines:
        line = unicodedata.normalize("NFC", line)
        words = pre_tokenize_sentencepiece(line)
        freqs.update(words)
    return freqs


def build_word_freqs(corpus_file, style="gpt2", max_lines=None):
    """
    Count word frequencies from a corpus file using parallel processing.

    Args:
        corpus_file: path to text file
        style: "gpt2" (Ġ marker) or "sentencepiece" (▁ marker)
        max_lines: limit lines to read

    Returns:
        Counter of word -> frequency
    """
    lines = []
    with open(corpus_file, 'r', encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            line = line.strip()
            if line:
                lines.append(line)

    chunks = [lines[i:i+CHUNK_SIZE] for i in range(0, len(lines), CHUNK_SIZE)]
    worker_fn = _count_word_freqs_chunk_gpt2 if style == "gpt2" else _count_word_freqs_chunk_sp

    total_freqs = Counter()
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for chunk_freqs in tqdm(ex.map(worker_fn, chunks), total=len(chunks),
                                desc="    Counting words", unit="chunk", dynamic_ncols=True):
            total_freqs.update(chunk_freqs)

    return total_freqs


# =============================================================================
# WordPiece Tokenizer (SentencePiece-style with ▁ word boundaries)
# =============================================================================

class WordPieceTokenizer:
    """
    WordPiece tokenizer trained from scratch.

    Uses likelihood-based scoring: score(a,b) = freq(ab) / (freq(a) * freq(b))
    instead of raw frequency (as in BPE). Uses ▁ for word boundaries.
    """

    def __init__(self, vocab_size=32000):
        """
        Initialize empty WordPiece tokenizer.

        Args:
            vocab_size: target vocabulary size including special tokens
        """
        self.target_vocab_size = vocab_size
        self.merges = []
        self.vocab = {}
        self.id_to_token = {}

    def train(self, corpus_file, min_frequency=2, max_lines=None):
        """
        Train WordPiece on a corpus using likelihood-based pair scoring.

        Args:
            corpus_file: path to training text
            min_frequency: minimum pair frequency to merge
            max_lines: limit corpus lines (for testing)
        """
        print(f"\n{'='*60}")
        print(f"  WordPiece Training (from scratch)")
        print(f"  Target vocab: {self.target_vocab_size:,}")
        print(f"{'='*60}")

        # Build word frequencies
        print("\n  Step 1/3 — Building word frequencies (▁ style)...")
        word_freqs = build_word_freqs(corpus_file, style="sentencepiece", max_lines=max_lines)
        print(f"    Unique words: {len(word_freqs):,}")

        # Initialize character vocabulary
        print("\n  Step 2/3 — Building initial character vocabulary...")
        word_splits = {}
        char_set = set()

        for word in word_freqs:
            chars = list(word)
            word_splits[word] = chars
            char_set.update(chars)

        self.vocab = {}
        for i, st in enumerate(SPECIAL_TOKENS):
            self.vocab[st] = i
        for ch in sorted(char_set):
            self.vocab[ch] = len(self.vocab)

        initial_vocab = len(self.vocab)
        num_merges_needed = self.target_vocab_size - initial_vocab
        print(f"    Initial vocab: {initial_vocab:,}")
        print(f"    Merges needed: {num_merges_needed:,}")

        if num_merges_needed <= 0:
            self._finalize()
            return

        # Iterative merging with WordPiece scoring
        print(f"\n  Step 3/3 — Merging pairs (WordPiece scoring)...")

        # Count pairs and individual token frequencies
        pair_counts = Counter()
        token_freqs = Counter()

        for word, splits in word_splits.items():
            freq = word_freqs[word]
            for tok in splits:
                token_freqs[tok] += freq
            for i in range(len(splits) - 1):
                pair_counts[(splits[i], splits[i+1])] += freq

        pbar = tqdm(total=num_merges_needed, desc="    Merging", unit="merge", dynamic_ncols=True)

        for merge_i in range(num_merges_needed):
            if not pair_counts:
                break

            # WordPiece score: freq(ab) / (freq(a) * freq(b))
            best_pair = None
            best_score = -1
            for pair, freq in pair_counts.items():
                if freq < min_frequency:
                    continue
                a_freq = token_freqs[pair[0]]
                b_freq = token_freqs[pair[1]]
                if a_freq == 0 or b_freq == 0:
                    continue
                score = freq / (a_freq * b_freq)
                if score > best_score:
                    best_score = score
                    best_pair = pair

            if best_pair is None:
                break

            pair_a, pair_b = best_pair
            new_token = pair_a + pair_b
            self.merges.append((pair_a, pair_b))
            self.vocab[new_token] = len(self.vocab)

            # Update splits
            new_token_freq = 0
            words_to_update = [w for w in word_splits if pair_a in word_splits[w]]

            for word in words_to_update:
                splits = word_splits[word]
                freq = word_freqs[word]
                new_splits = []
                i = 0
                while i < len(splits):
                    if i < len(splits) - 1 and splits[i] == pair_a and splits[i+1] == pair_b:
                        new_splits.append(new_token)
                        new_token_freq += freq
                        # Update pair counts for neighbors
                        if new_splits and len(new_splits) >= 2:
                            new_pair = (new_splits[-2], new_token)
                            pair_counts[new_pair] += freq
                        if i + 2 < len(splits):
                            new_pair = (new_token, splits[i+2])
                            pair_counts[new_pair] += freq
                            old_pair = (pair_b, splits[i+2])
                            pair_counts[old_pair] -= freq
                            if pair_counts[old_pair] <= 0:
                                del pair_counts[old_pair]
                        if new_splits and len(new_splits) >= 2:
                            pass
                        i += 2
                    else:
                        new_splits.append(splits[i])
                        i += 1
                word_splits[word] = new_splits

            # Update token frequencies
            merge_freq = pair_counts.get((pair_a, pair_b), 0)
            token_freqs[new_token] = new_token_freq
            token_freqs[pair_a] -= new_token_freq
            token_freqs[pair_b] -= new_token_freq
            del pair_counts[(pair_a, pair_b)]

            pbar.update(1)
            if merge_i % 500 == 0:
                pbar.set_postfix({"score": f"{best_score:.6f}", "token": new_token[:15]})

        pbar.close()
        self._finalize()
        print(f"    Final vocab size: {len(self.vocab):,}")

    def _finalize(self):
        """Rebuild reverse vocab."""
        self.id_to_token = {v: k for k, v in self.vocab.items()}

    def encode(self, text):
        """
        Encode text to token IDs.

        Args:
            text: input string

        Returns:
            list of integer token IDs (with BOS/EOS)
        """
        text = unicodedata.normalize("NFC", text)
        words = pre_tokenize_sentencepiece(text)
        ids = [self.vocab["[BOS]"]]
        for word in words:
            ids.extend(self._encode_word(word))
        ids.append(self.vocab["[EOS]"])
        return ids

    def encode_to_tokens(self, text):
        """
        Encode text and return both token strings and IDs.

        Args:
            text: input string

        Returns:
            (tokens_list, ids_list) tuple
        """
        text = unicodedata.normalize("NFC", text)
        words = pre_tokenize_sentencepiece(text)
        tokens = ["[BOS]"]
        ids = [self.vocab["[BOS]"]]
        for word in words:
            word_result = self._encode_word_tokens(word)
            for t, tid in word_result:
                tokens.append(t)
                ids.append(tid)
        tokens.append("[EOS]")
        ids.append(self.vocab["[EOS]"])
        return tokens, ids

    def _encode_word(self, word):
        """Apply merges to a word and return token IDs."""
        symbols = list(word)
        for pair_a, pair_b in self.merges:
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == pair_a and symbols[i+1] == pair_b:
                    new_symbols.append(pair_a + pair_b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) == 1:
                break
        unk_id = self.vocab["[UNK]"]
        return [self.vocab.get(s, unk_id) for s in symbols]

    def _encode_word_tokens(self, word):
        """Apply merges and return (token, id) pairs."""
        symbols = list(word)
        for pair_a, pair_b in self.merges:
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == pair_a and symbols[i+1] == pair_b:
                    new_symbols.append(pair_a + pair_b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) == 1:
                break
        unk_id = self.vocab["[UNK]"]
        return [(s, self.vocab.get(s, unk_id)) for s in symbols]

    def decode(self, token_ids):
        """Decode token IDs back to text."""
        tokens = []
        for tid in token_ids:
            t = self.id_to_token.get(tid, "")
            if t in SPECIAL_TOKENS:
                continue
            tokens.append(t)
        text = "".join(tokens).replace("▁", " ")
        if text.startswith(" "):
            text = text[1:]
        return text

    def get_vocab_size(self):
        """Return vocabulary size."""
        return len(self.vocab)

    def token_to_id(self, token):
        """Return ID for token string."""
        return self.vocab.get(token, None)

    def save(self, path):
        """Save tokenizer to JSON."""
        data = {
            "type": "WordPiece",
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.target_vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        """Load tokenizer from JSON."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tok = cls(vocab_size=data["target_vocab_size"])
        tok.vocab = {k: int(v) for k, v in data["vocab"].items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok._finalize()
        return tok


# =============================================================================
# Unigram Language Model Tokenizer
# =============================================================================

class UnigramTokenizer:
    """
    Unigram Language Model tokenizer trained from scratch.

    Algorithm:
    1. Seed a large initial vocabulary (all characters + frequent substrings)
    2. Compute log-likelihood of corpus under current vocab using Viterbi segmentation
    3. For each token, compute how much likelihood drops if removed
    4. Prune tokens with smallest loss (keep top desired_pct)
    5. Repeat until target vocab_size reached
    """

    def __init__(self, vocab_size=32000):
        """
        Initialize empty Unigram tokenizer.

        Args:
            vocab_size: target vocabulary size
        """
        self.target_vocab_size = vocab_size
        self.vocab = {}  # token -> id
        self.id_to_token = {}
        self.token_scores = {}  # token -> log probability

    def train(self, corpus_file, min_frequency=2, seed_vocab_factor=4,
              shrink_factor=0.75, max_lines=None):
        """
        Train Unigram tokenizer by iteratively pruning a seeded vocabulary.

        Args:
            corpus_file: path to training text
            min_frequency: minimum substring frequency to include in seed vocab
            seed_vocab_factor: seed vocab will be target_size * this factor
            shrink_factor: fraction of vocab to keep each pruning iteration
            max_lines: limit corpus lines for testing
        """
        print(f"\n{'='*60}")
        print(f"  Unigram Training (from scratch)")
        print(f"  Target vocab: {self.target_vocab_size:,}")
        print(f"{'='*60}")

        # Step 1: Build word frequencies
        print("\n  Step 1/4 — Building word frequencies...")
        word_freqs = build_word_freqs(corpus_file, style="sentencepiece", max_lines=max_lines)
        print(f"    Unique words: {len(word_freqs):,}")

        # Step 2: Seed vocabulary with frequent substrings
        print("\n  Step 2/4 — Seeding initial vocabulary...")
        seed_size = self.target_vocab_size * seed_vocab_factor
        seed_vocab = self._build_seed_vocab(word_freqs, seed_size, min_frequency)
        print(f"    Seed vocab size: {len(seed_vocab):,}")

        # Step 3: Iterative pruning
        print(f"\n  Step 3/4 — Iterative pruning (target: {self.target_vocab_size:,})...")
        current_vocab = seed_vocab  # token -> freq

        # Shrink words list for faster iteration (sample top-frequency words)
        sampled_words = dict(word_freqs.most_common(min(100000, len(word_freqs))))

        iteration = 0
        while len(current_vocab) > self.target_vocab_size:
            iteration += 1
            # Compute token log-probabilities
            total_freq = sum(current_vocab.values())
            log_probs = {t: math.log(f / total_freq) for t, f in current_vocab.items() if f > 0}

            # For each token, estimate loss if removed (Viterbi segmentation)
            token_loss = {}
            always_keep = set(SPECIAL_TOKENS) | set(ch for ch in current_vocab if len(ch) == 1)

            for token in current_vocab:
                if token in always_keep:
                    token_loss[token] = float('inf')
                else:
                    token_loss[token] = self._estimate_token_loss(
                        token, current_vocab, sampled_words, log_probs)

            # Keep top (shrink_factor * current) by loss (highest loss = most important)
            target_this_round = max(
                self.target_vocab_size,
                int(len(current_vocab) * shrink_factor)
            )

            sorted_tokens = sorted(token_loss.items(), key=lambda x: -x[1])
            kept_tokens = set(t for t, _ in sorted_tokens[:target_this_round])

            new_vocab = {t: f for t, f in current_vocab.items() if t in kept_tokens}
            pruned = len(current_vocab) - len(new_vocab)
            current_vocab = new_vocab

            print(f"    Iter {iteration}: {len(current_vocab):,} tokens (pruned {pruned:,})")

            if pruned == 0:
                break

        # Step 4: Finalize
        print(f"\n  Step 4/4 — Finalizing vocabulary...")
        total_freq = sum(current_vocab.values())
        self.token_scores = {t: math.log(f / total_freq)
                            for t, f in current_vocab.items() if f > 0}

        self.vocab = {}
        for i, st in enumerate(SPECIAL_TOKENS):
            self.vocab[st] = i
            self.token_scores.setdefault(st, -10.0)

        for token in sorted(current_vocab.keys()):
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        self._finalize()
        print(f"    Final vocab size: {len(self.vocab):,}")

    def _build_seed_vocab(self, word_freqs, seed_size, min_frequency):
        """
        Build seed vocabulary from character n-grams found in corpus.

        Args:
            word_freqs: word -> frequency Counter
            seed_size: target seed vocab size
            min_frequency: minimum frequency threshold

        Returns:
            dict of token -> frequency
        """
        # Always include all characters
        char_freqs = Counter()
        substring_freqs = Counter()

        max_subword_len = 12  # max chars in a subword

        for word, freq in tqdm(word_freqs.most_common(200000),
                              desc="    Extracting substrings", dynamic_ncols=True):
            for ch in word:
                char_freqs[ch] += freq
            # Extract all substrings up to max length
            for start in range(len(word)):
                for end in range(start + 2, min(start + max_subword_len + 1, len(word) + 1)):
                    substr = word[start:end]
                    substring_freqs[substr] += freq

        # Start with special tokens and all characters
        seed = {}
        for st in SPECIAL_TOKENS:
            seed[st] = 1
        for ch, freq in char_freqs.items():
            seed[ch] = freq

        # Add most frequent substrings until seed_size
        for substr, freq in substring_freqs.most_common():
            if len(seed) >= seed_size:
                break
            if freq >= min_frequency and substr not in seed:
                seed[substr] = freq

        return seed

    def _estimate_token_loss(self, token, vocab, word_freqs, log_probs):
        """
        Estimate how much corpus log-likelihood would decrease if token is removed.

        Uses a simple heuristic: sum of (word_freq * token_score) for words
        that use this token in their optimal segmentation.

        Args:
            token: token string to evaluate
            vocab: current vocab dict
            word_freqs: word -> freq dict
            log_probs: token -> log_prob dict

        Returns:
            float loss estimate (higher = more important to keep)
        """
        loss = 0.0
        token_score = log_probs.get(token, -20.0)

        for word, freq in word_freqs.items():
            if token in word:
                loss += freq * abs(token_score)

        return loss

    def encode(self, text):
        """
        Encode text using Viterbi segmentation.

        Args:
            text: input string

        Returns:
            list of token IDs (with BOS/EOS)
        """
        text = unicodedata.normalize("NFC", text)
        words = pre_tokenize_sentencepiece(text)
        ids = [self.vocab["[BOS]"]]
        for word in words:
            ids.extend(self._viterbi_encode(word))
        ids.append(self.vocab["[EOS]"])
        return ids

    def encode_to_tokens(self, text):
        """
        Encode text and return both tokens and IDs.

        Args:
            text: input string

        Returns:
            (tokens_list, ids_list) tuple
        """
        text = unicodedata.normalize("NFC", text)
        words = pre_tokenize_sentencepiece(text)
        tokens = ["[BOS]"]
        ids = [self.vocab["[BOS]"]]
        for word in words:
            word_tokens = self._viterbi_decode_tokens(word)
            for t, tid in word_tokens:
                tokens.append(t)
                ids.append(tid)
        tokens.append("[EOS]")
        ids.append(self.vocab["[EOS]"])
        return tokens, ids

    def _viterbi_encode(self, word):
        """
        Find optimal segmentation of word using Viterbi algorithm.

        Args:
            word: word string to segment

        Returns:
            list of token IDs for optimal segmentation
        """
        n = len(word)
        if n == 0:
            return []

        # best_score[i] = best log-prob for segmenting word[:i]
        best_score = [-float('inf')] * (n + 1)
        best_score[0] = 0.0
        best_edge = [0] * (n + 1)  # where the best last token started

        for end in range(1, n + 1):
            for start in range(max(0, end - 20), end):  # max token length 20
                substr = word[start:end]
                if substr in self.token_scores:
                    score = best_score[start] + self.token_scores[substr]
                    if score > best_score[end]:
                        best_score[end] = score
                        best_edge[end] = start

        # Backtrack
        tokens = []
        pos = n
        while pos > 0:
            start = best_edge[pos]
            token = word[start:pos]
            tokens.append(token)
            pos = start

        tokens.reverse()

        # If Viterbi fails (no valid path), fall back to character-level
        if best_score[n] == -float('inf'):
            tokens = list(word)

        unk_id = self.vocab["[UNK]"]
        return [self.vocab.get(t, unk_id) for t in tokens]

    def _viterbi_decode_tokens(self, word):
        """
        Viterbi segmentation returning (token, id) pairs.

        Args:
            word: word string

        Returns:
            list of (token_string, token_id) tuples
        """
        n = len(word)
        if n == 0:
            return []

        best_score = [-float('inf')] * (n + 1)
        best_score[0] = 0.0
        best_edge = [0] * (n + 1)

        for end in range(1, n + 1):
            for start in range(max(0, end - 20), end):
                substr = word[start:end]
                if substr in self.token_scores:
                    score = best_score[start] + self.token_scores[substr]
                    if score > best_score[end]:
                        best_score[end] = score
                        best_edge[end] = start

        tokens = []
        pos = n
        while pos > 0:
            start = best_edge[pos]
            tokens.append(word[start:pos])
            pos = start
        tokens.reverse()

        if best_score[n] == -float('inf'):
            tokens = list(word)

        unk_id = self.vocab["[UNK]"]
        return [(t, self.vocab.get(t, unk_id)) for t in tokens]

    def decode(self, token_ids):
        """Decode token IDs to text."""
        tokens = []
        for tid in token_ids:
            t = self.id_to_token.get(tid, "")
            if t in SPECIAL_TOKENS:
                continue
            tokens.append(t)
        text = "".join(tokens).replace("▁", " ")
        if text.startswith(" "):
            text = text[1:]
        return text

    def get_vocab_size(self):
        """Return vocabulary size."""
        return len(self.vocab)

    def token_to_id(self, token):
        """Return ID for token string."""
        return self.vocab.get(token, None)

    def _finalize(self):
        """Rebuild reverse vocab."""
        self.id_to_token = {v: k for k, v in self.vocab.items()}

    def save(self, path):
        """Save tokenizer to JSON."""
        data = {
            "type": "Unigram",
            "vocab_size": len(self.vocab),
            "target_vocab_size": self.target_vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "vocab": self.vocab,
            "token_scores": self.token_scores,
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        """Load tokenizer from JSON."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tok = cls(vocab_size=data["target_vocab_size"])
        tok.vocab = {k: int(v) for k, v in data["vocab"].items()}
        tok.token_scores = {k: float(v) for k, v in data["token_scores"].items()}
        tok._finalize()
        return tok


# =============================================================================
# Comparison Runner
# =============================================================================

def compare_tokenizers(train_file, test_file, language, output_dir, vocab_size=32000,
                        max_lines_train=None, n_test_docs=500):
    """
    Train BPE, WordPiece, and Unigram tokenizers, then compare on test set.

    Args:
        train_file: path to training corpus
        test_file: path to test corpus
        language: language name
        output_dir: directory to save results
        vocab_size: target vocab size for all three
        max_lines_train: limit training lines (for testing)
        n_test_docs: number of test docs to evaluate

    Returns:
        dict of {algorithm: stats_dict}
    """
    from train_tokenizer import BPETokenizer, train_bpe_tokenizer

    os.makedirs(output_dir, exist_ok=True)

    results = {}

    # --- BPE ---
    print("\n" + "="*70)
    print(f"  [1/3] Training BPE for {language.upper()}")
    print("="*70)
    bpe = BPETokenizer(vocab_size=vocab_size)
    bpe.train(train_file, min_frequency=2, checkpoint_every=2000, max_lines=max_lines_train)
    bpe_path = os.path.join(output_dir, f"compare_bpe_{language}.json")
    bpe.save(bpe_path)
    results["BPE"] = _evaluate_tokenizer(bpe, test_file, n_test_docs)

    # --- WordPiece ---
    print("\n" + "="*70)
    print(f"  [2/3] Training WordPiece for {language.upper()}")
    print("="*70)
    wp = WordPieceTokenizer(vocab_size=vocab_size)
    wp.train(train_file, min_frequency=2, max_lines=max_lines_train)
    wp_path = os.path.join(output_dir, f"compare_wordpiece_{language}.json")
    wp.save(wp_path)
    results["WordPiece"] = _evaluate_tokenizer(wp, test_file, n_test_docs)

    # --- Unigram ---
    print("\n" + "="*70)
    print(f"  [3/3] Training Unigram for {language.upper()}")
    print("="*70)
    uni = UnigramTokenizer(vocab_size=vocab_size)
    uni.train(train_file, min_frequency=2, max_lines=max_lines_train)
    uni_path = os.path.join(output_dir, f"compare_unigram_{language}.json")
    uni.save(uni_path)
    results["Unigram"] = _evaluate_tokenizer(uni, test_file, n_test_docs)

    # Save comparison results
    comparison = {
        "language": language,
        "vocab_size_target": vocab_size,
        "algorithms": results,
    }
    comp_path = os.path.join(output_dir, f"tokenizer_comparison_{language}.json")
    with open(comp_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # Print comparison table
    print("\n" + "="*70)
    print(f"  COMPARISON RESULTS — {language.upper()}")
    print("="*70)
    print(f"\n  {'Algorithm':<12} {'Vocab':>8} {'Fertility':>10} {'UNK Rate':>10} {'Tokens':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    for algo, stats in results.items():
        print(f"  {algo:<12} {stats['vocab_size']:>8,} {stats['fertility']:>10.3f} "
              f"{stats['unk_rate']:>9.4%} {stats['total_tokens']:>10,}")

    return results


def _evaluate_tokenizer(tokenizer, test_file, n_docs=500):
    """
    Evaluate a tokenizer on test data and return metrics.

    Args:
        tokenizer: tokenizer instance (any of the three types)
        test_file: path to test text
        n_docs: max documents to evaluate

    Returns:
        dict with vocab_size, fertility, unk_rate, total_tokens
    """
    with open(test_file, 'r', encoding='utf-8') as f:
        text = f.read()

    docs = [d.strip() for d in text.split('\n\n') if d.strip()][:n_docs]

    total_tokens = 0
    total_chars = 0
    unk_count = 0
    unk_id = tokenizer.token_to_id("[UNK]")

    for doc in docs:
        tokens, ids = tokenizer.encode_to_tokens(doc)
        real_tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
        total_tokens += len(real_tokens)
        total_chars += len(doc)
        unk_count += sum(1 for tid in ids if tid == unk_id)

    fertility = total_chars / max(total_tokens, 1)
    unk_rate = unk_count / max(total_tokens + 2 * len(docs), 1)  # +2 for BOS/EOS per doc

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "fertility": round(fertility, 3),
        "unk_rate": round(unk_rate, 6),
        "total_tokens": total_tokens,
        "total_chars": total_chars,
        "unk_count": unk_count,
    }


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare BPE vs WordPiece vs Unigram")
    parser.add_argument("--language", choices=["hindi", "bhojpuri", "both"], default="both")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="Vocab size (default: 32000 for Hindi, 16000 for Bhojpuri)")
    parser.add_argument("--max-lines", type=int, default=None,
                        help="Limit training corpus lines")
    parser.add_argument("--n-test-docs", type=int, default=500)
    args = parser.parse_args()

    base_dir = str(Path(__file__).resolve().parents[2] / 'lma-project')

    if args.language in ("hindi", "both"):
        vs = args.vocab_size or 32000
        compare_tokenizers(
            train_file=os.path.join(base_dir, "hindi/data/processed/train.txt"),
            test_file=os.path.join(base_dir, "hindi/data/processed/test.txt"),
            language="hindi",
            output_dir=os.path.join(base_dir, "hindi/tokenizer"),
            vocab_size=vs,
            max_lines_train=args.max_lines,
            n_test_docs=args.n_test_docs,
        )

    if args.language in ("bhojpuri", "both"):
        vs = args.vocab_size or 16000
        compare_tokenizers(
            train_file=os.path.join(base_dir, "bhojpuri/data/processed/train.txt"),
            test_file=os.path.join(base_dir, "bhojpuri/data/processed/test.txt"),
            language="bhojpuri",
            output_dir=os.path.join(base_dir, "bhojpuri/tokenizer"),
            vocab_size=vs,
            max_lines_train=args.max_lines,
            n_test_docs=args.n_test_docs,
        )

    print("\n\nComparison complete!")
