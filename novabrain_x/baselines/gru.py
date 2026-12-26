"""Baseline-only causal GRU language model.

This module exists ONLY as a comparison baseline.  It is never imported by the
core model.  It uses PyTorch's built-in ``nn.GRU`` (which uses cuDNN on CUDA and
a sequential recurrence on CPU) followed by a tied output head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import BaselineOutput


class BaselineGRULM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 64,
        n_layers: int = 2,
        dropout: float = 0.0,
        tie_embeddings: bool = True,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.gru = nn.GRU(
            d_model,
            d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        # Same embedding convention as the other compared models (std 0.02);
        # nn.GRU keeps its default uniform(-1/sqrt(d), 1/sqrt(d)) init.
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            if self.pad_token_id < self.vocab_size:
                self.token_emb.weight[self.pad_token_id].zero_()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_ignored) -> BaselineOutput:
        x = self.token_emb(input_ids)
        x, _ = self.gru(x)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        lm_loss = None
        if labels is not None:
            if bool((labels != -100).any()):
                lm_loss = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size).float(), labels.reshape(-1), ignore_index=-100
                )
            else:
                lm_loss = logits.sum() * 0.0
            loss = lm_loss
        return BaselineOutput(logits=logits, loss=loss, lm_loss=lm_loss)
