"""Parallel first-order linear recurrence scan (Hillis-Steele, O(log T) steps).

Computes, for ``t = 0 .. T-1``::

    h_t = a_t * h_{t-1} + b_t,        h_{-1} = h0 (or 0)

where ``a`` and ``b`` have shape ``[B, T, ...]`` and ``a`` broadcasts against
``b`` (e.g. real decay ``[B, T, 1]`` and complex write ``[B, T, F]``).

This is the only sequence-length-dependent scan in NovaBrain-X.  It is fully
vectorised over time (no per-token Python loop), differentiable, and supports
real and complex writes.  Additive/log-space scans are associative, so the
Hillis-Steele doubling needs only ``ceil(log2(T))`` vectorised steps.
"""

from __future__ import annotations

import torch


def linear_recurrence_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return all inclusive states ``h`` of shape matching ``b``.

    Args:
        a: decay factors ``[B, T, ...]`` (broadcastable to ``b``); real.
        b: additive writes ``[B, T, ...]``; real or complex.
        h0: optional initial state ``[B, ...]`` applied before ``t = 0``.
    """
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"leading shapes differ: a={tuple(a.shape)} b={tuple(b.shape)}")
    if a.shape[1] == 0:
        return b

    # Make a broadcastable to b so that torch.cat works for e.g. [B,T,1] vs [B,T,F].
    if a.shape[2:] != b.shape[2:]:
        a = a.expand(*a.shape[:2], *b.shape[2:])
    if b.is_complex() and not a.is_complex():
        a = a.to(b.real.dtype)

    if h0 is not None:
        b = b.clone()
        b[:, 0] = b[:, 0] + a[:, 0] * h0

    length = a.shape[1]
    step = 1
    while step < length:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_shift = a[:, step:]
        b_shift = b[:, step:]
        b_new = b_shift + a_shift * b_prev
        a_new = a_shift * a_prev
        a = torch.cat((a[:, :step], a_new), dim=1)
        b = torch.cat((b[:, :step], b_new), dim=1)
        step <<= 1
    return b
