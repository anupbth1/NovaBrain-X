"""Tokenizers for NovaBrain-X: byte-level fallback and deterministic BPE.

Both tokenizers share one JSON file format and reserve the same special ids:
``0=<pad> 1=<bos> 2=<eos> 3=<unk>``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer.  ids 4..259 are raw bytes 0..255."""

    type = "byte"
    vocab_size = 260
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID
    unk_id = UNK_ID

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [4 + b for b in text.encode("utf-8")]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(
        self, texts: Iterable[str], add_bos: bool = False, add_eos: bool = False
    ) -> list[list[int]]:
        return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            token_id = int(token_id)
            if token_id < 4:
                if skip_special_tokens:
                    continue
                continue
            if token_id < 260:
                raw.append(token_id - 4)
            else:
                raw.extend("\ufffd".encode("utf-8"))
        return bytes(raw).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "type": "byte",
            "vocab_size": self.vocab_size,
            "special_tokens": SPECIAL_TOKENS,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False)


class BPETokenizer:
    """Byte-level BPE backed by HuggingFace ``tokenizers``."""

    type = "bpe"

    def __init__(self, hf_tokenizer):
        self._tok = hf_tokenizer
        vocab = self._tok.get_vocab(with_added_tokens=True)
        for expected_id, token in enumerate(SPECIAL_TOKENS):
            if token not in vocab:
                raise ValueError(f"BPE tokenizer is missing special token {token!r}")
            if int(vocab[token]) != expected_id:
                raise ValueError(
                    f"special token {token!r} has id {vocab[token]}, expected {expected_id}"
                )
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.unk_id = UNK_ID
        self._vocab_size = int(self._tok.get_vocab_size(with_added_tokens=True))

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        if vocab_size < 260:
            raise ValueError("BPE vocab_size must be >= 260 (256 byte tokens + 4 specials)")
        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(self._tok.encode(text, add_special_tokens=False).ids)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(
        self, texts: Iterable[str], add_bos: bool = False, add_eos: bool = False
    ) -> list[list[int]]:
        texts = list(texts)
        encodings = self._tok.encode_batch(texts, add_special_tokens=False)
        out = []
        for enc in encodings:
            ids = list(enc.ids)
            if add_bos:
                ids = [self.bos_id] + ids
            if add_eos:
                ids = ids + [self.eos_id]
            out.append(ids)
        return out

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def to_dict(self) -> dict:
        return {
            "type": "bpe",
            "vocab_size": self._vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "tokenizer": json.loads(self._tok.to_str()),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False)


def load_tokenizer(path: str | Path):
    """Load a tokenizer saved by :meth:`ByteTokenizer.save` / :meth:`BPETokenizer.save`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    kind = data.get("type")
    if kind == "byte":
        return ByteTokenizer()
    if kind == "bpe":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_str(json.dumps(data["tokenizer"]))
        return BPETokenizer(tok)
    raise ValueError(f"unknown tokenizer type: {kind!r}")


def tokenizer_file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
