"""Recurrent sequence cells and a toy recurrent language model.

Candidates
----------
``gru``
    Standard GRU cell (baseline only; never assumed to be the final core).
``multiscale``
    Selective multi-timescale diagonal state: several parallel gated state
    banks with input-dependent retention and a learned read mixture.  Inspired
    by gated linear recurrences / selective SSMs (LRU, Griffin, Mamba) and
    xLSTM's multiple memory timescales, without copying any paper's full block.
``delta``
    Matrix-valued fast-weight associative memory updated with the delta rule
    (key/value binding, normalized keys, gated decay).  Inspired by fast-weight
    programmers / delta-rule linear attention, implemented here as a compact
    recurrent cell with no softmax token-to-token attention.

All cells expose ``init_state`` and ``step``.  ``RecurrentLM`` adds a residual
embedding stream, RMSNorm and a tied output head so the three cells can be
compared at equal sequence-modelling budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# No nn.MultiheadAttention / softmax over a sequence-pair score matrix is used
# anywhere in this module.  Associative read-out in the delta cell is a matrix
# multiplication of a fixed-size memory state by one query vector.


def count_parameters(module: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GRUCellWrapper(nn.Module):
    """Baseline standard GRU cell."""

    cell_type = "gru"

    def __init__(self, d_model: int, **_: Any):
        super().__init__()
        self.d_model = d_model
        self.cell = nn.GRUCell(d_model, d_model)

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.d_model, device=device)

    def step(self, x: torch.Tensor, state: torch.Tensor):
        h = self.cell(x, state)
        return h, h


class SelectiveMultiScaleCell(nn.Module):
    """Parallel selective gated recurrences with multiple learned timescales.

    For each scale ``k`` and channel ``c``::

        u_t      = tanh(W_u x_t)                       shared candidate
        lambda_t = sigmoid(W_decay x_t + b_scale)      input-dependent retention
        w_t      = sigmoid(W_write x_t + b_write)      per-scale write gate
        h_k,t    = lambda_k,t * h_k,t-1 + (1-lambda_k,t) * w_k,t * u_t
        r_t      = softmax(W_read x_t + b_read)        read mixture over scales
        c_t      = sum_k r_k,t * h_k,t
        y_t      = W_o(c_t * SiLU(W_gate x_t))
    """

    cell_type = "multiscale"

    def __init__(self, d_model: int, n_scales: int = 3, **_: Any):
        super().__init__()
        self.d_model = d_model
        self.n_scales = n_scales
        self.candidate = nn.Linear(d_model, d_model)
        # Initialize retention biases from fast to slow; values are logits.
        base = torch.linspace(1.8, -0.8, n_scales)
        self.decay = nn.Linear(d_model, n_scales * d_model)
        self.write = nn.Linear(d_model, n_scales)
        self.read = nn.Linear(d_model, n_scales)
        self.gate = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        with torch.no_grad():
            # Start with a spread of retention biases per scale.
            self.decay.bias.copy_(base.repeat_interleave(d_model))
            self.write.bias.fill_(-0.5)
            self.read.bias.zero_()

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.n_scales, self.d_model, device=device)

    def step(self, x: torch.Tensor, state: torch.Tensor):
        # x: [B, D], state: [B, K, D]
        u = torch.tanh(self.candidate(x))
        lam = torch.sigmoid(self.decay(x)).view(x.shape[0], self.n_scales, self.d_model)
        w = torch.sigmoid(self.write(x)).unsqueeze(-1)  # [B,K,1]
        h = lam * state + (1.0 - lam) * w * u.unsqueeze(1)
        r = torch.softmax(self.read(x), dim=-1).unsqueeze(-1)  # [B,K,1]
        c = (r * h).sum(dim=1)
        y = self.out(c * F.silu(self.gate(x)))
        return y, h


class DeltaAssociativeCell(nn.Module):
    """Matrix-valued associative state updated with the gated delta rule.

    State ``M`` has shape ``[B, key_dim, value_dim]``.  For input ``x_t``::

        q,k = normalize(W_q x_t), normalize(W_k x_t)
        v   = W_v x_t
        gamma = sigmoid(W_gamma x_t), beta = sigmoid(W_beta x_t)
        M_t = gamma * M_{t-1} + beta * (v_t - M_{t-1} k_t) outer k_t
        y_t = W_o(M_t q_t)

    The delta correction overwrites the value currently addressed by ``k_t``
    instead of purely accumulating, which reduces associative crosstalk.
    """

    cell_type = "delta"

    def __init__(self, d_model: int, key_dim: int | None = None, **_: Any):
        super().__init__()
        self.d_model = d_model
        self.key_dim = int(key_dim or max(8, d_model // 2))
        self.value_dim = d_model
        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, d_model)
        self.decay = nn.Linear(d_model, 1)
        self.beta = nn.Linear(d_model, 1)
        with torch.no_grad():
            self.decay.bias.fill_(2.0)  # retain by default
            self.beta.bias.fill_(0.0)

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.key_dim, self.value_dim, device=device)

    def step(self, x: torch.Tensor, state: torch.Tensor):
        q = F.normalize(self.q_proj(x), dim=-1)
        k = F.normalize(self.k_proj(x), dim=-1)
        v = self.v_proj(x)
        gamma = torch.sigmoid(self.decay(x)).unsqueeze(-1)  # [B,1,1]
        beta = torch.sigmoid(self.beta(x)).unsqueeze(-1)    # [B,1,1]
        recalled = torch.bmm(k.unsqueeze(1), state).squeeze(1)  # [B,V]
        delta = v - recalled
        new_state = gamma * state + beta * k.unsqueeze(-1) * delta.unsqueeze(1)
        read = torch.bmm(q.unsqueeze(1), new_state).squeeze(1)
        return self.o_proj(read), new_state


class HybridAssociativeCell(nn.Module):
    """Compact GRU recurrence with a parallel delta-rule associative matrix.

    The GRU carries general temporal state; the small matrix memory explicitly
    stores key->value bindings and its read-out is added to the GRU output.
    This tests whether explicit associative memory adds value over a matched
    recurrent baseline instead of assuming it does.
    """

    cell_type = "hybrid"

    def __init__(self, d_model: int, key_dim: int | None = None, **_: Any):
        super().__init__()
        self.d_model = d_model
        self.gru = nn.GRUCell(d_model, d_model)
        self.delta = DeltaAssociativeCell(d_model, key_dim=key_dim)

    def init_state(self, batch: int, device: torch.device):
        return (
            torch.zeros(batch, self.d_model, device=device),
            self.delta.init_state(batch, device),
        )

    def step(self, x: torch.Tensor, state):
        h_prev, m_prev = state
        h = self.gru(x, h_prev)
        a, m = self.delta.step(x, m_prev)
        return h + a, (h, m)


class GRUBaselineLM(nn.Module):
    """Parallel nn.GRU baseline used only for comparison."""

    cell_type = "gru"

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        y, _ = self.gru(x)
        return self.head(self.norm(x + y))


class RecurrentLM(nn.Module):
    """Small recurrent LM over one of the candidate cells."""

    def __init__(self, vocab_size: int, d_model: int = 64, cell_type: str = "multiscale", **cell_kwargs: Any):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.cell_type = cell_type
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        if cell_type == "gru":
            self.cell = GRUCellWrapper(d_model, **cell_kwargs)
        elif cell_type == "multiscale":
            self.cell = SelectiveMultiScaleCell(d_model, **cell_kwargs)
        elif cell_type == "delta":
            self.cell = DeltaAssociativeCell(d_model, **cell_kwargs)
        elif cell_type == "hybrid":
            self.cell = HybridAssociativeCell(d_model, **cell_kwargs)
        else:
            raise ValueError(f"unknown cell_type: {cell_type}")
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie input/output embeddings; all comparison models share this choice.
        self.head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor, return_hidden: bool = False):
        batch, length = input_ids.shape
        x = self.embedding(input_ids)
        state = self.cell.init_state(batch, x.device)
        outs = []
        for t in range(length):
            y, state = self.cell.step(x[:, t], state)
            outs.append(y + x[:, t])
        h = torch.stack(outs, dim=1)
        logits = self.head(self.norm(h))
        if return_hidden:
            return logits, h
        return logits


@dataclass
class TrainResult:
    train_losses: list[float]
    val_loss: float
    metrics: dict[str, Any]


def train_sequence_cell(
    cell_type: str,
    train_fn,
    val_fn,
    *,
    vocab_size: int,
    d_model: int,
    steps: int = 300,
    lr: float = 2e-3,
    weight_decay: float = 0.01,
    seed: int = 0,
    eval_every: int = 50,
    cell_kwargs: dict[str, Any] | None = None,
    device: str = "cpu",
) -> tuple[RecurrentLM, TrainResult]:
    """Train a toy recurrent LM on deterministic batch callables.

    ``train_fn(step_seed)`` returns ``(input_ids, labels)`` with identical shape
    ``[B, T]``; ``val_fn()`` returns the fixed validation batch.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = RecurrentLM(vocab_size, d_model, cell_type, **(cell_kwargs or {})).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, min(20, steps // 5))) *
        (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    )
    losses: list[float] = []
    model.train()
    for step in range(1, steps + 1):
        inp, lab = train_fn(seed * 1_000_003 + step)
        inp, lab = inp.to(dev), lab.to(dev)
        out = model(inp)
        loss = F.cross_entropy(out.reshape(-1, vocab_size), lab.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        vinp, vlab = val_fn()
        vout = model(vinp.to(dev))
        val_loss = float(F.cross_entropy(vout.reshape(-1, vocab_size), vlab.to(dev).reshape(-1)))
    metrics = {"eval_every": eval_every}
    return model, TrainResult(train_losses=losses, val_loss=val_loss, metrics=metrics)
