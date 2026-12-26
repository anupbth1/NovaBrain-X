"""Core block: parallel gated engine integration + SwiGLU nonlinear predictor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from novabrain_x.associative_engine import BindingState, HolographicBindingEngine
from novabrain_x.state_engine import SelectiveState, StateUpdateEngine
from novabrain_x.temporal_engine import MultiDilationCausalMixer, TemporalMixerState

from .norms import RMSNorm


class SwiGLU(nn.Module):
    """Gated nonlinear predictor: ``W_down(SiLU(W_gate x) * W_up x)``."""

    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0, residual_scale: float = 1.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for linear in (self.w_gate, self.w_up):
            nn.init.normal_(linear.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 * residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(hidden))


@dataclass(slots=True)
class CoreBlockState:
    state: SelectiveState
    temporal: TemporalMixerState
    binding: BindingState


class CoreBlock(nn.Module):
    """One NovaBrain-X core block.

    ``x = x + sum_i sigmoid(W_gate h)_i * Engine_i(h)`` with ``h = RMSNorm(x)``
    for the three engines (state, temporal, binding), followed by a pre-norm
    SwiGLU residual.  Gates are per-channel and content-dependent; there is no
    routing / gating over blocks or examples (not MoE).
    """

    def __init__(self, cfg, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        d = cfg.d_model
        residual_scale = 1.0 / math.sqrt(2.0 * cfg.n_blocks)

        self.norm1 = RMSNorm(d, cfg.rms_eps)
        self.state = StateUpdateEngine(
            d, decay_rank=cfg.state_decay_rank, eps=cfg.rms_eps, residual_scale=residual_scale
        )
        self.temporal = MultiDilationCausalMixer(
            d,
            kernel_size=cfg.conv_kernel,
            dilations=cfg.dilations,
            residual_scale=residual_scale,
        )
        self.binding = HolographicBindingEngine(d, eps=cfg.rms_eps, residual_scale=residual_scale)
        self.gate_proj = nn.Linear(d, 3 * d, bias=True)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_proj.bias)

        self.norm2 = RMSNorm(d, cfg.rms_eps)
        self.ffn = SwiGLU(d, cfg.ffn_hidden, dropout=cfg.dropout, residual_scale=residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        gates = torch.sigmoid(self.gate_proj(h))
        g_state, g_temp, g_bind = gates.chunk(3, dim=-1)
        mixed = (
            g_state * self.state(h)
            + g_temp * self.temporal(h)
            + g_bind * self.binding(h)
        )
        x = x + mixed
        x = x + self.ffn(self.norm2(x))
        return x

    # ------------------------------------------------------------------
    # Incremental inference
    # ------------------------------------------------------------------
    def init_state(self, batch_size: int, device, dtype) -> CoreBlockState:
        return CoreBlockState(
            state=self.state.init_state(batch_size, device, dtype),
            temporal=self.temporal.init_state(batch_size, device, dtype),
            binding=self.binding.init_state(batch_size, device, dtype),
        )

    def step(
        self, x_t: torch.Tensor, state: CoreBlockState
    ) -> tuple[torch.Tensor, CoreBlockState]:
        """Advance one token.  ``x_t`` has shape ``[B, D]``."""
        h = self.norm1(x_t)
        gates = torch.sigmoid(self.gate_proj(h))
        g_state, g_temp, g_bind = gates.chunk(3, dim=-1)

        y_state, new_state = self.state.step(h, state.state)
        y_temp, new_temporal = self.temporal.step(h, state.temporal)
        y_bind, new_binding = self.binding.step(h, state.binding)

        x_new = x_t + g_state * y_state + g_temp * y_temp + g_bind * y_bind
        x_new = x_new + self.ffn(self.norm2(x_new))
        return x_new, CoreBlockState(
            state=new_state, temporal=new_temporal, binding=new_binding
        )
