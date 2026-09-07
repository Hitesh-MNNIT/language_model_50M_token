import sys
sys.path.insert(0, "/local/mnt/workspace/khitesh/MS/pylibs")

import sentencepiece as spm
from typing import List


class Tokenizer:
    """Thin wrapper around SentencePiece sp_bpe model."""

    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        # Verify special token IDs are as expected
        assert self.sp.pad_id() == 0, f"pad_id={self.sp.pad_id()}, expected 0"
        assert self.sp.unk_id() == 1, f"unk_id={self.sp.unk_id()}, expected 1"
        assert self.sp.bos_id() == 2, f"bos_id={self.sp.bos_id()}, expected 2"
        assert self.sp.eos_id() == 3, f"eos_id={self.sp.eos_id()}, expected 3"

    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    @property
    def bos_id(self) -> int:
        return 2

    @property
    def eos_id(self) -> int:
        return 3

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = self.sp.EncodeAsIds(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        filtered = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.DecodeIds(filtered)

    def id_to_piece(self, token_id: int) -> str:
        return self.sp.IdToPiece(token_id)

    def encode_batch(self, texts: List[str], add_bos: bool = True, add_eos: bool = True) -> List[List[int]]:
        return [self.encode(t, add_bos, add_eos) for t in texts]


if __name__ == "__main__":
    import os
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    for lang, path, sample in [
        ("Hindi", os.path.join(base, "hindi/tokenizer/sp_bpe/tokenizer_hindi.model"),
         "भारत एक महान देश है।"),
        ("Bhojpuri", os.path.join(base, "bhojpuri/tokenizer/sp_bpe/tokenizer_bhojpuri.model"),
         "हमनी के घर जाई।"),
    ]:
        tok = Tokenizer(path)
        ids = tok.encode(sample)
        print(f"{lang}: vocab={tok.vocab_size}, tokens={len(ids)}, decoded='{tok.decode(ids)}'")
