"""State Update Engine: selective gated linear recurrence with learned retention.

Mechanism (per channel ``c``, per token ``t``)::

    rate_{t,c} = softplus( raw_rate_c + delta_{t,c} )          (delta = low-rank of x_t)
    lambda_{t,c} = exp(-rate_{t,c})                             (retention in (0, 1))
    w_t = sigmoid(W_w x_t + b_w)                                (write gate)
    u_t = W_u x_t                                               (written content)
    h_t = lambda_t * h_{t-1} + (1 - lambda_t) * w_t * u_t       (convex gated state)
    y_t = W_o( RMSNorm(h_t) * SiLU(W_r x_t) )                   (gated read-out)

``h_t`` is a diagonal, input-dependent linear recurrence.  The full-sequence
training path uses :func:`linear_recurrence_scan` (O(log T) vectorised steps);
the inference path applies the same equation one token at a time (O(1) FLOPs /
state per token).

Lineage: gated linear recurrences (RG-LRU / Griffin, LRU, Mamba's input-dependent
decay, GLA).  NovaBrain-X's particular combination -- per-channel log-uniform
base timescales, low-rank content-dependent rate modulation, convex
``(1-lambda)`` writes and gated RMS read-out -- is an engineering synthesis, not
a claim of a new recurrence family.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from novabrain_x.core.scan import linear_recurrence_scan


@dataclass(slots=True)
class SelectiveState:
    """Per-sequence recurrent state of one State Update Engine."""

    h: torch.Tensor  # [B, d_model]


class StateUpdateEngine(nn.Module):
    def __init__(
        self,
        d_model: int,
        decay_rank: int = 32,
        eps: float = 1e-6,
        residual_scale: float = 1.0,
        rate_min: float = 0.0005,
        rate_max: float = 0.7,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        self.u_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        self.read_gate_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.decay_down = nn.Linear(d_model, decay_rank, bias=False)
        self.decay_up = nn.Linear(decay_rank, d_model, bias=False)
        # Learned per-channel base rate (log-uniform timescales at init).
        rates = torch.exp(
            torch.linspace(
                torch.log(torch.tensor(rate_min, dtype=torch.float64)),
                torch.log(torch.tensor(rate_max, dtype=torch.float64)),
                d_model,
                dtype=torch.float64,
            )
        )
        raw = torch.log(torch.expm1(rates))
        self.decay_raw = nn.Parameter(raw.float())

        self._reset_parameters(residual_scale)

    def _reset_parameters(self, residual_scale: float) -> None:
        std = 0.02
        for linear in (
            self.u_proj,
            self.gate_proj,
            self.read_gate_proj,
            self.out_proj,
            self.decay_down,
            self.decay_up,
        ):
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)
        nn.init.normal_(self.decay_up.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_proj.bias, 0.5)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=std * residual_scale)

    def _rates_and_writes(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (lambda, a, u_write, read_gate) for a batch of vectors."""
        u = self.u_proj(x)
        w = torch.sigmoid(self.gate_proj(x))
        delta = self.decay_up(torch.tanh(self.decay_down(x)))
        raw = self.decay_raw.to(device=x.device)
        rate = F.softplus((raw + delta).float())
        lam = torch.exp(-rate).to(dtype=x.dtype)
        a = (1.0 - lam) * w * u
        read_gate = F.silu(self.read_gate_proj(x))
        return lam, a, read_gate

    def _read(self, h: torch.Tensor, read_gate: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        h_norm = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(h.dtype)
        return self.out_proj(h_norm * read_gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lam, a, read_gate = self._rates_and_writes(x)
        h = linear_recurrence_scan(lam, a)
        return self._read(h, read_gate)

    # ------------------------------------------------------------------
    # Incremental inference
    # ------------------------------------------------------------------
    def init_state(self, batch_size: int, device, dtype) -> SelectiveState:
        return SelectiveState(h=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype))

    def step(self, x: torch.Tensor, state: SelectiveState) -> tuple[torch.Tensor, SelectiveState]:
        """Advance one token.  ``x`` has shape ``[B, d_model]``."""
        lam, a, read_gate = self._rates_and_writes(x)
        h = lam * state.h + a
        y = self._read(h, read_gate)
        return y, SelectiveState(h=h)
