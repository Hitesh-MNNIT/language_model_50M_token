import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import array
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional


class LanguageModelDataset(Dataset):
    """
    Reads a text file (blank-line-separated documents), tokenizes each document,
    packs all tokens into a flat buffer, and yields (input, target) chunks of
    length seq_len where target is input shifted left by 1.

    Uses array.array('l') for the token buffer (8 bytes/token vs 28 for Python list).
    Use max_docs or max_tokens to cap loading on memory-limited machines.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,                       # scripts.tokenizer_wrapper.Tokenizer
        seq_len: int,
        max_docs: Optional[int] = None,
        max_tokens: Optional[int] = None,
        verbose: bool = True,
    ):
        self.seq_len = seq_len
        self._buf: array.array = array.array("l")

        doc_lines: List[str] = []
        doc_count = 0

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line == "":
                    if doc_lines:
                        text = " ".join(doc_lines).strip()
                        if not text:
                            doc_lines = []
                            continue
                        self._buf.extend(
                            tokenizer.encode(text, add_bos=True, add_eos=True)
                        )
                        doc_lines = []
                        doc_count += 1
                        if max_docs is not None and doc_count >= max_docs:
                            break
                        if max_tokens is not None and len(self._buf) >= max_tokens:
                            break
                else:
                    doc_lines.append(line)

            # Handle last doc with no trailing blank line
            if doc_lines and (max_docs is None or doc_count < max_docs):
                if max_tokens is None or len(self._buf) < max_tokens:
                    text = " ".join(doc_lines).strip()
                    if not text:
                        pass
                    else:
                        self._buf.extend(
                        tokenizer.encode(text, add_bos=True, add_eos=True)
                    )
                    doc_count += 1

        # Number of complete windows of length seq_len+1
        self.n_chunks = max(0, (len(self._buf) - 1) // seq_len)
        if verbose:
            print(
                f"  {data_path.split('/')[-1]}: {doc_count} docs, "
                f"{len(self._buf):,} tokens, {self.n_chunks:,} chunks"
            )

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        chunk = self._buf[start : start + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)   # (T,)
        y = torch.tensor(chunk[1:],  dtype=torch.long)   # (T,) — shifted left by 1
        return x, y


def make_loader(
    dataset: LanguageModelDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 2,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
