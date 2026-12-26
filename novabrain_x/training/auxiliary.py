"""Optional, separately configurable auxiliary objectives.

All six heads exist and are unit-tested, but every loss weight defaults to
0.0 in :class:`novabrain_x.config.ModelConfig`.  They are research hooks and
have NOT been validated at scale; do not enable them blindly.

Expected optional batch fields (``aux`` dict passed to ``model.forward``):

==========================  ==========================  =====================
objective (AUX_NAMES key)   batch key(s)                head / loss
==========================  ==========================  =====================
``state_pred``              (none; uses input_ids)      cosine regression on
                                                        normalised embedding of
                                                        the next token
``assoc``                   ``assoc_labels`` [B,T]      tied-embedding CE
``retrieval``               ``retrieval_labels`` [B]    BCE (pooled hidden)
``planner``                 ``planner_labels`` [B,T]    CE over plan classes
``verification``            ``verification_labels`` [B] BCE (pooled hidden)
``tool_use``                ``tool_labels`` [B,T]       CE over tool classes
==========================  ==========================  =====================

Labels use ``-100`` to mark positions that are ignored.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from novabrain_x.config import AUX_NAMES


class AuxiliaryHeads(nn.Module):
    def __init__(
        self,
        d_model: int,
        planner_classes: int = 8,
        tool_classes: int = 6,
    ):
        super().__init__()
        self.state_proj = nn.Linear(d_model, d_model, bias=False)
        self.assoc_proj = nn.Linear(d_model, d_model, bias=False)
        self.retrieval_head = nn.Linear(d_model, 1, bias=True)
        self.planner_head = nn.Linear(d_model, planner_classes, bias=True)
        self.verifier_head = nn.Linear(d_model, 1, bias=True)
        self.tool_head = nn.Linear(d_model, tool_classes, bias=True)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _pooled(hidden: torch.Tensor, input_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        valid = (input_ids != pad_id).to(hidden.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (hidden * valid).sum(dim=1) / denom

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        aux: dict | None,
        weights: dict[str, float],
        embedding_weight: torch.Tensor,
        pad_id: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``(total_weighted_loss, raw_losses)``.

        ``total_weighted_loss`` is a scalar tensor (zero if no objective has a
        nonzero weight and available labels).  ``raw_losses`` contains every
        objective that could be computed from ``aux`` (for logging/testing).
        """
        device = hidden.device
        zero = hidden.new_zeros(())
        raw: dict[str, torch.Tensor] = {}
        if aux is None:
            return zero, raw

        batch, length, _ = hidden.shape

        # ---- state prediction (self-supervised, no labels required) ----
        if "state_pred" in aux or weights.get("state_pred", 0.0) > 0.0:
            if length > 1:
                pred = F.normalize(self.state_proj(hidden[:, :-1]).float(), dim=-1)
                target_tokens = input_ids[:, 1:]
                target = F.normalize(
                    F.embedding(target_tokens, embedding_weight).detach().float(), dim=-1
                )
                valid = (target_tokens != pad_id).unsqueeze(-1)
                sq = ((pred - target) ** 2) * valid
                denom = valid.sum().clamp(min=1)
                raw["state_pred"] = sq.sum() / (denom * hidden.shape[-1])

        # ---- associative recall: predict value tokens at marked positions ----
        if "assoc_labels" in aux:
            labels = aux["assoc_labels"].to(device)
            mask = labels != -100
            if bool(mask.any()):
                sel = hidden[mask]
                logits = F.linear(self.assoc_proj(sel), embedding_weight)
                raw["assoc"] = F.cross_entropy(logits.float(), labels[mask])

        # ---- retrieval relevance (sequence-level BCE) ----
        if "retrieval_labels" in aux:
            labels = aux["retrieval_labels"].to(device=device, dtype=torch.float32).view(-1)
            pooled = self._pooled(hidden, input_ids, pad_id)
            logits = self.retrieval_head(pooled).squeeze(-1).float()
            raw["retrieval"] = F.binary_cross_entropy_with_logits(logits, labels)

        # ---- planner step classification (per-position CE) ----
        if "planner_labels" in aux:
            labels = aux["planner_labels"].to(device)
            mask = labels != -100
            if bool(mask.any()):
                logits = self.planner_head(hidden[mask]).float()
                raw["planner"] = F.cross_entropy(logits, labels[mask])

        # ---- answer verification (sequence-level BCE) ----
        if "verification_labels" in aux:
            labels = aux["verification_labels"].to(device=device, dtype=torch.float32).view(-1)
            pooled = self._pooled(hidden, input_ids, pad_id)
            logits = self.verifier_head(pooled).squeeze(-1).float()
            raw["verification"] = F.binary_cross_entropy_with_logits(logits, labels)

        # ---- tool-call classification (per-position CE) ----
        if "tool_labels" in aux:
            labels = aux["tool_labels"].to(device)
            mask = labels != -100
            if bool(mask.any()):
                logits = self.tool_head(hidden[mask]).float()
                raw["tool_use"] = F.cross_entropy(logits, labels[mask])

        total = zero
        for name in AUX_NAMES:
            weight = float(weights.get(name, 0.0))
            if weight != 0.0 and name in raw:
                total = total + weight * raw[name]
        return total, raw
