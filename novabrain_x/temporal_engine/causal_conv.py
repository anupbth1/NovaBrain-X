"""Causal depthwise convolution with a cached incremental step."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class CausalConvState:
    buffer: torch.Tensor  # [B, (K-1)*dilation, D]


class CausalConv1d(nn.Module):
    """Depthwise causal convolution.

    ``y_t = sum_k w[:, k] * x_{t - (K-1-k)*dilation}`` (PyTorch ``conv1d``
    cross-correlation order: ``w[:, K-1]`` multiplies the current token).
    """

    def __init__(self, d_model: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        if kernel_size < 1 or dilation < 1:
            raise ValueError("kernel_size and dilation must be >= 1")
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.weight = nn.Parameter(torch.empty(d_model, kernel_size))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    @property
    def buffer_len(self) -> int:
        return (self.kernel_size - 1) * self.dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        pad = self.buffer_len
        xp = x.transpose(1, 2)  # [B, D, T]
        if pad > 0:
            xp = F.pad(xp, (pad, 0))
        weight = self.weight.unsqueeze(1)  # [D, 1, K]
        y = F.conv1d(xp, weight, dilation=self.dilation, groups=self.d_model)
        return y.transpose(1, 2)

    # ------------------------------------------------------------------
    # Incremental inference
    # ------------------------------------------------------------------
    def init_state(self, batch_size: int, device, dtype) -> CausalConvState:
        return CausalConvState(
            buffer=torch.zeros(batch_size, self.buffer_len, self.d_model, device=device, dtype=dtype)
        )

    def step(self, x_t: torch.Tensor, state: CausalConvState) -> tuple[torch.Tensor, CausalConvState]:
        """Advance one token.  ``x_t`` has shape ``[B, D]``."""
        buf = state.buffer
        length = buf.shape[1]
        window = torch.cat((buf, x_t.unsqueeze(1)), dim=1)  # [B, L+1, D]
        out = torch.zeros_like(x_t)
        for k in range(self.kernel_size):
            # window = [oldest ... newest]; conv kernel index k multiplies lag (K-1-k).
            index = k * self.dilation
            out = out + window[:, index, :] * self.weight[:, k]
        new_buf = window[:, 1:, :] if length > 0 else buf
        return out, CausalConvState(buffer=new_buf)
