"""Neural interface to external (non-parametric) memory.

The memory store itself lives outside the model (see ``novabrain_x.memory``).
Here only a small trainable FiLM gate fuses a per-sequence retrieved-memory
vector into the hidden states.  With zero-initialised FiLM weights, or with
all-zero memory vectors / mask, the gate is an exact identity.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MemoryFusionGate(nn.Module):
    def __init__(self, d_model: int, memory_dim: int):
        super().__init__()
        self.d_model = d_model
        self.memory_dim = memory_dim
        self.film = nn.Linear(memory_dim, 2 * d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=True)
        # Identity at initialisation: film weight = 0 -> gamma = beta = 0.
        nn.init.zeros_(self.film.weight)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        memory_vectors: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if memory_vectors is None:
            return hidden
        # hidden: [B, T, D] (or [B, 1, D] in incremental decoding)
        m = memory_vectors.to(device=hidden.device, dtype=hidden.dtype)
        if m.ndim != 2 or m.shape[0] != hidden.shape[0]:
            raise ValueError("memory_vectors must have shape [B, memory_dim]")
        if memory_mask is not None:
            m = m * memory_mask.to(device=hidden.device, dtype=m.dtype).unsqueeze(-1)
        gamma, beta = self.film(m).chunk(2, dim=-1)
        g = torch.sigmoid(self.gate(hidden))
        mod = hidden * torch.tanh(gamma).unsqueeze(1) + beta.unsqueeze(1)
        return hidden + g * mod
