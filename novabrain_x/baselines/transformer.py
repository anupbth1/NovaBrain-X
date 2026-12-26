"""Baseline-only decoder-only Transformer LM (uses scaled dot-product attention).

This module exists ONLY as a comparison baseline.  It is never imported by
``novabrain_x.model`` or any core engine.  It uses PyTorch's fused
``scaled_dot_product_attention`` with ``is_causal=True`` and a learned absolute
positional-embedding table.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BaselineOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None


class _CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))  # [B, H, T, hd]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.out(y)


class _MLP(nn.Module):
    def __init__(self, d_model: int, ffn_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_hidden, bias=False)
        self.fc2 = nn.Linear(ffn_hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = _MLP(d_model, ffn_hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class BaselineTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn_hidden: int = 256,
        max_seq_len: int = 512,
        dropout: float = 0.0,
        tie_embeddings: bool = True,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_Block(d_model, n_heads, ffn_hidden, dropout) for _ in range(n_layers)]
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        self._reset_parameters(n_layers)

    def _reset_parameters(self, n_layers: int) -> None:
        """Standard GPT-style initialisation.

        PyTorch's default ``nn.Embedding`` init is N(0, 1); tied to the LM head
        that yields initial logits of magnitude ~sqrt(d_model) and a starting
        cross-entropy of ~35 instead of ~ln(V).  A fair comparison requires the
        same well-scaled initialisation convention used by the NovaBrain-X core
        (Gaussian std 0.02, residual output projections scaled by
        1/sqrt(2*n_layers)).
        """
        std = 0.02
        residual_std = std / ((2.0 * n_layers) ** 0.5)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=std)
        with torch.no_grad():
            if self.pad_token_id < self.vocab_size:
                self.token_emb.weight[self.pad_token_id].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=std)
        for block in self.blocks:
            nn.init.normal_(block.attn.out.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=residual_std)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_ignored) -> BaselineOutput:
        b, t = input_ids.shape
        if t > self.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.max_seq_len}")
        positions = torch.arange(t, device=input_ids.device)
        x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions).unsqueeze(0))
        for block in self.blocks:
            x = block(x)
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
