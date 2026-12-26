"""Causal Temporal Mixing Engine (no self-attention).

A content-gated multi-dilation causal convolution mixer::

    conv_b(x)_t = sum_k w_{b,k} * x_{t - (K-1-k)*d_b}   (depthwise, causal)
    g_t = softmax(W_branch x_t)                          (branch weights)
    m_t = sum_b g_{t,b} * conv_b(x)_t
    y_t = W_o( m_t * sigmoid(W_feat x_t) )               (feature gate)

With dilations (1, 2, 4) and kernel 5 the local receptive field is 17 tokens;
longer-range mixing is supplied by the State Update Engine and the Associative
Binding Engine.  There is no attention, no token-to-token similarity matrix and
no positional embedding table.

Lineage: gated/dilated causal convolutions (WaveNet, ByteNet, Conformer conv
modules, Hyena's implicit long convolutions).  This is a deliberately local,
content-gated CNN mixer rather than a long implicit convolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .causal_conv import CausalConv1d, CausalConvState


@dataclass(slots=True)
class TemporalMixerState:
    buffers: tuple[CausalConvState, ...]


class MultiDilationCausalMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        kernel_size: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4),
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.dilations = tuple(dilations)
        self.convs = nn.ModuleList(
            [CausalConv1d(d_model, kernel_size=kernel_size, dilation=d) for d in self.dilations]
        )
        self.branch_gate = nn.Linear(d_model, len(self.dilations), bias=True)
        self.feat_gate = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self._reset_parameters(residual_scale)

    def _reset_parameters(self, residual_scale: float) -> None:
        nn.init.zeros_(self.branch_gate.weight)
        nn.init.zeros_(self.branch_gate.bias)
        nn.init.normal_(self.feat_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.feat_gate.bias)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02 * residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        conv_outs = torch.stack([conv(x) for conv in self.convs], dim=2)  # [B, T, Bn, D]
        branch_weights = torch.softmax(self.branch_gate(x), dim=-1)  # [B, T, Bn]
        mixed = (conv_outs * branch_weights.unsqueeze(-1)).sum(dim=2)
        gated = mixed * torch.sigmoid(self.feat_gate(x))
        return self.out_proj(gated)

    # ------------------------------------------------------------------
    # Incremental inference
    # ------------------------------------------------------------------
    def init_state(self, batch_size: int, device, dtype) -> TemporalMixerState:
        return TemporalMixerState(
            buffers=tuple(conv.init_state(batch_size, device, dtype) for conv in self.convs)
        )

    def step(
        self, x_t: torch.Tensor, state: TemporalMixerState
    ) -> tuple[torch.Tensor, TemporalMixerState]:
        outputs = []
        new_buffers = []
        for conv, buf_state in zip(self.convs, state.buffers):
            out, new_state = conv.step(x_t, buf_state)
            outputs.append(out)
            new_buffers.append(new_state)
        conv_outs = torch.stack(outputs, dim=1)  # [B, Bn, D]
        branch_weights = torch.softmax(self.branch_gate(x_t), dim=-1)  # [B, Bn]
        mixed = (conv_outs * branch_weights.unsqueeze(-1)).sum(dim=1)
        gated = mixed * torch.sigmoid(self.feat_gate(x_t))
        return self.out_proj(gated), TemporalMixerState(buffers=tuple(new_buffers))
