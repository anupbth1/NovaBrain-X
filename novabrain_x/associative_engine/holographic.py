"""Holographic Associative Binding Engine (HRR-style trace memory).

Each token produces a role vector ``r_t``, filler ``f_t`` and query ``q_t``.
Role/filler are bound by circular convolution ``(r ⊛ f)`` which becomes an
element-wise product in the real-FFT domain::

    P_t      = R_t * F_t                              (bound pointer, FFT domain)
    M0_t     = alpha_t * M0_{t-1} + (1-alpha_t) * g_t * P_t
    e_t      = tanh( mean( (f_t - IFFT(conj(R_t) * M0_{t-1}))^2 ) )   (surprise)
    w_t      = sigmoid(W_w x_t + beta * e_t)          (surprise-modulated write)
    M_t      = alpha_t * M_{t-1} + (1-alpha_t) * w_t * P_t
    y_t      = W_o( RMSNorm( IFFT(conj(Q_t) * M_t) ) * sigmoid(W_r x_t) )

``M_t`` is a *complex-valued holographic trace* of shape ``[B, T, D//2+1]``
(kept in the FFT domain).  It is accumulated with an input-dependent scalar
retention ``alpha_t`` through the same parallel scan as the State Update
Engine.  Retrieval is circular correlation (unbinding) by the query.

Why two traces?  The surprise gate of token ``t`` compares the current filler
with what the *pre-write* trace predicts; that trace must not depend on the
current token's surprise.  ``M0`` is that preliminary trace, ``M`` the final
one.  Both are carried in the incremental inference state.

Lineage: Holographic Reduced Representations / Vector Symbolic Architectures
(Plate, 1995; Kanerva, 2009) for circular-convolution binding, and the
surprise-gated memory write idea from Titans (Behrouz et al., 2024).  The
specific integration as a causal, gated, FFT-domain sequence-mixing block with
learned role/filler/query projections is the novel part; we make no claim that
HRR binding itself is new.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from novabrain_x.core.scan import linear_recurrence_scan


def _working_dtype(dtype: torch.dtype) -> torch.dtype:
    # FFT on CPU is not reliably supported for half/bfloat16: compute in float32.
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if real_dtype == torch.float64 else torch.complex64


@dataclass(slots=True)
class BindingState:
    """FFT-domain holographic traces: preliminary (m0) and final (m)."""

    m0: torch.Tensor  # complex [B, D//2+1]
    m: torch.Tensor  # complex [B, D//2+1]


class HolographicBindingEngine(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6, residual_scale: float = 1.0):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("HolographicBindingEngine requires an even d_model")
        self.d_model = d_model
        self.eps = eps
        self.n_freq = d_model // 2 + 1

        self.role_proj = nn.Linear(d_model, d_model, bias=False)
        self.filler_proj = nn.Linear(d_model, d_model, bias=False)
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.read_gate_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.write_proj = nn.Linear(d_model, 1, bias=True)
        self.decay_proj = nn.Linear(d_model, 1, bias=True)
        self.surprise_scale = nn.Parameter(torch.tensor(1.0))
        self._reset_parameters(residual_scale)

    def _reset_parameters(self, residual_scale: float) -> None:
        for linear in (
            self.role_proj,
            self.filler_proj,
            self.query_proj,
            self.read_gate_proj,
            self.out_proj,
            self.write_proj,
            self.decay_proj,
        ):
            nn.init.normal_(linear.weight, mean=0.0, std=0.02)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)
        nn.init.constant_(self.write_proj.bias, 0.5)
        nn.init.constant_(self.decay_proj.bias, 2.0)  # alpha ~= 0.88 at init
        nn.init.constant_(self.read_gate_proj.bias, 1.0)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02 * residual_scale)

    def _finish(self, o: torch.Tensor, read_gate: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        o = o.float() if o.dtype in (torch.float16, torch.bfloat16) else o
        o = o * torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = self.out_proj((o * read_gate).to(out_dtype))
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        out_dtype = x.dtype
        work_dtype = _working_dtype(out_dtype)
        xf = x.to(work_dtype)
        batch, length, dim = xf.shape

        role = self.role_proj(xf)
        filler = self.filler_proj(xf)
        query = self.query_proj(xf)
        r_hat = torch.fft.rfft(role, dim=-1)  # [B, T, F]
        f_hat = torch.fft.rfft(filler, dim=-1)
        q_hat = torch.fft.rfft(query, dim=-1)
        pointer = r_hat * f_hat

        alpha = torch.sigmoid(self.decay_proj(xf))  # [B, T, 1]
        gate0 = torch.sigmoid(self.write_proj(xf))  # [B, T, 1]
        write0 = (1.0 - alpha) * gate0 * pointer
        m0 = linear_recurrence_scan(alpha, write0)

        zeros = torch.zeros(
            batch, 1, self.n_freq, dtype=m0.dtype, device=m0.device
        )
        m0_prev = torch.cat((zeros, m0[:, :-1]), dim=1)
        predicted_filler = torch.fft.irfft(torch.conj(r_hat) * m0_prev, n=dim, dim=-1)
        surprise = torch.tanh(((filler - predicted_filler) ** 2).mean(dim=-1, keepdim=True))

        gate = torch.sigmoid(self.write_proj(xf) + self.surprise_scale * surprise)
        write = (1.0 - alpha) * gate * pointer
        trace = linear_recurrence_scan(alpha, write)

        unbound = torch.fft.irfft(torch.conj(q_hat) * trace, n=dim, dim=-1)
        read_gate = torch.sigmoid(self.read_gate_proj(xf))
        return self._finish(unbound, read_gate, out_dtype)

    # ------------------------------------------------------------------
    # Incremental inference
    # ------------------------------------------------------------------
    def init_state(self, batch_size: int, device, dtype) -> BindingState:
        cdtype = _complex_dtype(_working_dtype(dtype))
        zeros = torch.zeros(batch_size, self.n_freq, dtype=cdtype, device=device)
        return BindingState(m0=zeros.clone(), m=zeros.clone())

    def step(self, x_t: torch.Tensor, state: BindingState) -> tuple[torch.Tensor, BindingState]:
        """Advance one token.  ``x_t`` has shape ``[B, D]``."""
        out_dtype = x_t.dtype
        work_dtype = _working_dtype(out_dtype)
        xf = x_t.to(work_dtype)
        dim = self.d_model

        r_hat = torch.fft.rfft(self.role_proj(xf), dim=-1)  # [B, F]
        f_hat = torch.fft.rfft(self.filler_proj(xf), dim=-1)
        q_hat = torch.fft.rfft(self.query_proj(xf), dim=-1)
        pointer = r_hat * f_hat

        alpha = torch.sigmoid(self.decay_proj(xf))  # [B, 1]
        gate0 = torch.sigmoid(self.write_proj(xf))
        predicted_filler = torch.fft.irfft(torch.conj(r_hat) * state.m0, n=dim, dim=-1)
        filler = torch.fft.irfft(f_hat, n=dim, dim=-1)
        surprise = torch.tanh(((filler - predicted_filler) ** 2).mean(dim=-1, keepdim=True))

        gate = torch.sigmoid(self.write_proj(xf) + self.surprise_scale * surprise)
        m0_new = alpha * state.m0 + (1.0 - alpha) * gate0 * pointer
        m_new = alpha * state.m + (1.0 - alpha) * gate * pointer

        unbound = torch.fft.irfft(torch.conj(q_hat) * m_new, n=dim, dim=-1)
        read_gate = torch.sigmoid(self.read_gate_proj(xf))
        y = self._finish(unbound, read_gate, out_dtype)
        return y, BindingState(m0=m0_new, m=m_new)
