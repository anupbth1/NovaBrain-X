"""Deterministic synthetic tasks for inexpensive cognitive prototypes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class AssociativeRecallSpec:
    n_keys: int = 8
    n_vals: int = 8
    pairs: int = 4

    @property
    def bos(self) -> int:
        return 0

    @property
    def eos(self) -> int:
        return 1

    @property
    def query_token(self) -> int:
        return 2

    @property
    def key0(self) -> int:
        return 3

    @property
    def val0(self) -> int:
        return 3 + self.n_keys

    @property
    def answer_token(self) -> int:
        return self.val0 + self.n_vals

    @property
    def vocab_size(self) -> int:
        return self.answer_token + 1

    @property
    def length(self) -> int:
        # BOS + pairs*(key,value) + QUERY + key + ANSWER + value + EOS
        return 2 + 2 * self.pairs + 4

    @property
    def answer_label_index(self) -> int:
        # Labels are next tokens: token index of value is length-2, label index length-3.
        return self.length - 3


AR_SPEC = AssociativeRecallSpec()
AR_VOCAB = AR_SPEC.vocab_size


def make_associative_recall_batch(
    batch_size: int = 64,
    *,
    seed: int = 0,
    spec: AssociativeRecallSpec = AR_SPEC,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate fixed-length key-value recall episodes.

    Format::

        <bos> k1 v1 ... kP vP <query> kq <answer> vq <eos>

    Keys are sampled without replacement from ``spec.n_keys`` key tokens and
    values without replacement from ``spec.n_vals`` value tokens.  The query
    key is uniformly random among the stored pairs, so the queried value is
    unpredictable unless at least the queried pair has been remembered.
    """
    if spec.pairs > spec.n_keys or spec.pairs > spec.n_vals:
        raise ValueError("pairs cannot exceed n_keys or n_vals")
    rng = np.random.default_rng(seed)
    tokens = np.empty((batch_size, spec.length), dtype=np.int64)
    for i in range(batch_size):
        keys = rng.choice(spec.n_keys, size=spec.pairs, replace=False) + spec.key0
        vals = rng.choice(spec.n_vals, size=spec.pairs, replace=False) + spec.val0
        q_idx = int(rng.integers(0, spec.pairs))
        row = [spec.bos]
        for k, v in zip(keys, vals):
            row.extend([int(k), int(v)])
        row.extend([
            spec.query_token, int(keys[q_idx]), spec.answer_token,
            int(vals[q_idx]), spec.eos,
        ])
        tokens[i] = row
    inputs = torch.from_numpy(tokens[:, :-1])
    labels = torch.from_numpy(tokens[:, 1:])
    return inputs, labels


def ar_answer_accuracy(
    logits: torch.Tensor, labels: torch.Tensor, spec: AssociativeRecallSpec = AR_SPEC
) -> float:
    """Accuracy on the queried value position."""
    pos = spec.answer_label_index
    pred = logits[:, pos].argmax(dim=-1)
    return float((pred == labels[:, pos]).float().mean())


def make_sequence_copy_batch(
    batch_size: int = 32, *, n_symbols: int = 8, length: int = 6, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Delayed copy: ``BOS symbols SEP symbols EOS`` (tests longer memory)."""
    rng = np.random.default_rng(seed)
    bos, sep, eos = n_symbols, n_symbols + 1, n_symbols + 2
    seq = rng.integers(0, n_symbols, size=(batch_size, length))
    rows = np.concatenate(
        [
            np.full((batch_size, 1), bos),
            seq,
            np.full((batch_size, 1), sep),
            seq,
            np.full((batch_size, 1), eos),
        ],
        axis=1,
    )
    tok = torch.from_numpy(rows.astype(np.int64))
    return tok[:, :-1], tok[:, 1:]


def copy_accuracy(
    logits: torch.Tensor, labels: torch.Tensor, n_symbols: int = 8, length: int = 6
) -> float:
    """Accuracy over the copied output symbols."""
    # Inputs: BOS s0..sL-1 SEP s0..sL-1 EOS ; labels shift by one.
    # First output symbol is predicted from SEP at input index L+1 -> label index L+1.
    start = 1 + length + 1
    pred = logits[:, start - 1:start - 1 + length].argmax(dim=-1)
    return float((pred == labels[:, start - 1:start - 1 + length]).float().mean())
