"""Latent iterative refinement ("learned cognitive workspace") with adaptive halting.

This is the *neural* iterative-compute component.  It is deliberately separate
from the deterministic planner / verifier / retry controller in
``novabrain_x.reasoning``.

Training (soft, differentiable)::

    h^(k) = h^(k-1) + RefineCell(h^(k-1))               k = 1 .. K_train
    p_k   = sigmoid(HaltHead(h^(k)))                    per position
    out   = sum_k [prod_{j<k}(1-p_j)] p_k h^(k) + [prod_{j<=K}(1-p_j)] h^(K)

Inference (hard, per position): run up to ``K_max`` steps; stop a position at
the first step with ``p_k >= halt_threshold``; otherwise use ``h^(K_max)``.
Easy positions can therefore halt after one step while harder ones use more,
and the incremental state is per token (no sequence-level dependency).

Lineage: Universal Transformer / ACT-style adaptive computation (Dehghani et
al., 2018; Graves, 2016), looped/recurrent-depth networks, and the
quality-aware halting idea from the legacy NovaBrain engine.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norms import RMSNorm


class LatentRefiner(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden: int,
        train_steps: int = 2,
        max_steps: int = 4,
        halt_threshold: float = 0.9,
        eps: float = 1e-6,
        halt_hidden: int = 64,
    ):
        super().__init__()
        if train_steps < 1 or max_steps < train_steps:
            raise ValueError("require 1 <= train_steps <= max_steps")
        self.d_model = d_model
        self.train_steps = train_steps
        self.max_steps = max_steps
        self.halt_threshold = halt_threshold

        self.norm = RMSNorm(d_model, eps)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.halt = nn.Sequential(
            nn.Linear(d_model, halt_hidden),
            nn.SiLU(),
            nn.Linear(halt_hidden, 1),
        )
        residual_scale = 1.0 / math.sqrt(2.0 * max_steps)
        for linear in (self.w_gate, self.w_up):
            nn.init.normal_(linear.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 * residual_scale)
        nn.init.normal_(self.halt[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.halt[0].bias)
        nn.init.normal_(self.halt[2].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt[2].bias, -1.0)  # start with low halt probability

    def refine_once(self, h: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        delta = self.w_down(F.silu(self.w_gate(z)) * self.w_up(z))
        return h + delta

    def _halt_prob(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.halt(h))  # [..., 1]

    def forward_soft(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Training path.  Returns ``(refined_hidden, normalized_ponder_cost)``."""
        h_cur = h
        out = torch.zeros_like(h)
        survival = torch.ones(*h.shape[:-1], 1, dtype=h.dtype, device=h.device)
        expected_steps = torch.zeros_like(survival)
        for _ in range(self.train_steps):
            h_new = self.refine_once(h_cur)
            p = self._halt_prob(h_new).to(h.dtype)
            out = out + (survival * p) * h_new
            expected_steps = expected_steps + survival
            survival = survival * (1.0 - p)
            h_cur = h_new
        out = out + survival * h_cur
        ponder = (expected_steps / float(self.train_steps)).mean()
        return out, ponder

    def forward_hard(self, h: torch.Tensor) -> torch.Tensor:
        """Inference path: per-position hard halting, vectorised over positions."""
        h_cur = h.clone()
        out = h.clone()
        active = torch.ones(h.shape[:-1], dtype=torch.bool, device=h.device)
        for _ in range(self.max_steps):
            active_idx = active.nonzero(as_tuple=False)
            if active_idx.numel() == 0:
                break
            rows = active_idx[:, 0]
            if h.ndim == 3:
                cols = active_idx[:, 1]
                selected = h_cur[rows, cols]
            else:
                cols = None
                selected = h_cur[rows]
            new = self.refine_once(selected)
            p = self._halt_prob(new).squeeze(-1)
            stop = p >= self.halt_threshold
            if cols is None:
                h_cur = h_cur.index_put((rows,), new)
            else:
                h_cur = h_cur.index_put((rows, cols), new)
            if bool(stop.any()):
                stop_rows = rows[stop]
                if cols is None:
                    out = out.index_put((stop_rows,), new[stop])
                    active = active.index_put((stop_rows,), torch.zeros_like(stop[stop]))
                else:
                    stop_cols = cols[stop]
                    out = out.index_put((stop_rows, stop_cols), new[stop])
                    active = active.index_put(
                        (stop_rows, stop_cols), torch.zeros_like(stop[stop])
                    )
        return torch.where(active.unsqueeze(-1), h_cur, out)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.training:
            out, ponder = self.forward_soft(h)
            return out, ponder
        return self.forward_hard(h), None
