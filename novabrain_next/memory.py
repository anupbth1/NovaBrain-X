"""Cognitive memory hierarchy for NovaBrainNext.

This module is deliberately independent of SQLite and lexical search.  It
implements:

* ``WorkingMemory`` - bounded slot buffer with salience decay and associative
  cosine read-out.
* ``EpisodicMemory`` - timestamped experiences with salience, recency,
  reinforcement and replay sampling.
* ``SemanticMemory`` - provenance-aware subject/relation/object facts with
  contradiction tracking and explicit conflict resolution.
* ``ProceduralMemory`` - reusable action policies with empirical success
  statistics and context-dependent retrieval.
* ``AssociativeMemory`` - fast-weight key/value matrix with the delta rule.
* ``LearnedDenoisingEncoder`` - a small neural encoder trained to map noisy or
  partial cues back to concept space; measured against raw cues.
* ``CognitiveMemorySystem`` - integration, consolidation and combined retrieval.

Arrays returned to callers are NumPy float32 copies, making memory state a
plain non-parametric artefact that can be inspected, serialized or replaced.
No foundation-model weights are modified by memory writes.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), eps)


def _cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), eps)
    return float(np.dot(a, b) / denom)


def _cosine_matrix(queries: np.ndarray, items: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    q = np.asarray(queries, dtype=np.float32)
    m = np.asarray(items, dtype=np.float32)
    if m.size == 0:
        return np.zeros((q.shape[0], 0), dtype=np.float32)
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), eps)
    mn = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), eps)
    return qn @ mn.T


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
class HashedLexicalEncoder:
    """Deterministic hashed bag-of-token encoder used as the raw-cue baseline."""

    def __init__(self, dim: int = 32):
        self.dim = int(dim)

    def encode(self, text_or_vector: Any) -> np.ndarray:
        if isinstance(text_or_vector, np.ndarray):
            return _l2(text_or_vector)
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in str(text_or_vector).lower().split():
            h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) else -1.0
            vec[idx] += sign
        return _l2(vec)


class LearnedDenoisingEncoder(nn.Module):
    """Small MLP mapping noisy/partial concept cues back to concept space.

    It is trained on ``(corrupted_cue, clean_concept)`` pairs from a synthetic
    distribution of unit concept vectors.  The point is not to claim a strong
    language encoder, but to test the architectural claim that a *learned*
    memory representation can outperform raw hashed cues for retrieval.
    """

    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, output_dim: int = 32):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)

    @torch.no_grad()
    def encode_tensor(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        return self.forward(x.float()).cpu().numpy().astype(np.float32)

    def encode(self, x: Any) -> np.ndarray:
        if isinstance(x, np.ndarray):
            arr = np.asarray(x, dtype=np.float32).reshape(1, -1)
        elif torch.is_tensor(x):
            arr = x.detach().float().cpu().numpy().reshape(1, -1)
        else:
            arr = np.asarray(x, dtype=np.float32).reshape(1, -1)
        return _l2(self.encode_tensor(torch.from_numpy(arr))[0])


def make_denoising_data(
    n_concepts: int,
    dim: int,
    *,
    seed: int,
    n_train_per_concept: int = 120,
    mask_prob: float = 0.25,
    noise_std: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return train_x, train_y, query_x, query_y, concepts for retrieval tests.

    Concepts are fixed random unit vectors.  Surface cues live in a rotated
    sensor space: a random orthogonal transform ``A`` (unknown to the retriever)
    mixes dimensions, a random subset of concept dimensions is masked and
    isotropic Gaussian noise is added.  Raw cosine retrieval in cue space
    therefore fails, while a learned encoder can align the sensor basis back to
    concept space and denoise.  Queries use a different seed from training.
    """
    rng = np.random.default_rng(seed)
    concepts = rng.normal(size=(n_concepts, dim)).astype(np.float32)
    concepts = concepts / np.maximum(np.linalg.norm(concepts, axis=1, keepdims=True), 1e-8)
    # Random orthogonal sensor basis.
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    transform = (q * np.sign(np.diag(r))[None, :]).astype(np.float32)

    def corrupt(n: int, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        idx = r.integers(0, n_concepts, size=n)
        y = concepts[idx]
        mask = (r.random((n, dim)) > mask_prob).astype(np.float32)
        noisy = y * mask + r.normal(scale=noise_std, size=(n, dim)).astype(np.float32)
        return (noisy @ transform).astype(np.float32), y.astype(np.float32)

    tr = np.random.default_rng(seed + 11)
    te = np.random.default_rng(seed + 29)
    train_x, train_y = corrupt(n_concepts * n_train_per_concept, tr)
    query_x, query_y = corrupt(n_concepts * 5, te)
    return train_x, train_y, query_x, query_y, concepts


def train_denoising_encoder(
    *,
    seed: int = 0,
    n_concepts: int = 20,
    dim: int = 32,
    hidden_dim: int = 48,
    steps: int = 500,
    batch_size: int = 128,
    lr: float = 2e-3,
) -> tuple[LearnedDenoisingEncoder, dict[str, Any]]:
    torch.manual_seed(seed)
    encoder = LearnedDenoisingEncoder(dim, hidden_dim, dim)
    tx, ty, *_ = make_denoising_data(n_concepts, dim, seed=seed)
    tx_t = torch.from_numpy(tx)
    ty_t = torch.from_numpy(ty)
    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=2e-3)
    gen = torch.Generator().manual_seed(seed + 7)
    losses: list[float] = []
    encoder.train()
    for _ in range(steps):
        idx = torch.randint(0, tx_t.shape[0], (batch_size,), generator=gen)
        pred = encoder(tx_t[idx])
        target = F.normalize(ty_t[idx], dim=-1)
        loss = (1.0 - (pred * target).sum(dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    encoder.eval()
    with torch.no_grad():
        pred = encoder(tx_t)
        target = F.normalize(ty_t, dim=-1)
        train_cosine = float((pred * target).sum(dim=-1).mean())
    report = {
        "steps": steps,
        "final_loss": losses[-1],
        "initial_loss": losses[0],
        "train_mean_cosine": train_cosine,
        "params": int(sum(p.numel() for p in encoder.parameters())),
    }
    return encoder, report


# ---------------------------------------------------------------------------
# Working memory
# ---------------------------------------------------------------------------
class WorkingMemory:
    """Bounded associative slot workspace.

    Slots store a key, a value and a salience in [0, 1].  Reads are a soft
    cosine-addressed mixture over occupied slots (a small content-addressable
    read-out, not token-to-token sequence attention).  Writes prefer matching
    keys, then free slots, then the least salient slot; capacity is fixed.
    """

    def __init__(self, capacity: int = 6, dim: int = 32, temperature: float = 12.0):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.temperature = float(temperature)
        self.keys = np.zeros((self.capacity, self.dim), dtype=np.float32)
        self.values = np.zeros((self.capacity, self.dim), dtype=np.float32)
        self.salience = np.zeros(self.capacity, dtype=np.float32)
        self.occupied = np.zeros(self.capacity, dtype=bool)
        self.meta: list[dict[str, Any] | None] = [None] * self.capacity
        self.tick = 0

    def decay(self, factor: float = 0.9) -> None:
        self.salience *= float(factor)
        self.occupied &= self.salience > 1e-4
        self.tick += 1

    def write(
        self,
        key: np.ndarray,
        value: np.ndarray,
        salience: float = 1.0,
        *,
        match_threshold: float = 0.82,
        metadata: dict[str, Any] | None = None,
        novelty_weight: float = 0.25,
    ) -> dict[str, Any]:
        k = _l2(key)
        v = _l2(value)
        if k.shape[0] != self.dim or v.shape[0] != self.dim:
            raise ValueError("key/value dimension must match working memory dim")
        occ = np.flatnonzero(self.occupied)
        slot = -1
        update = False
        if occ.size:
            sims = self.keys[occ] @ k
            best = int(np.argmax(sims))
            if float(sims[best]) >= match_threshold:
                slot = int(occ[best])
                update = True
                sim = float(sims[best])
            else:
                sim = 0.0
        else:
            sim = 0.0
        if slot < 0:
            free = np.flatnonzero(~self.occupied)
            if free.size:
                slot = int(free[0])
            else:
                # Replace least salient slot.
                slot = int(np.argmin(self.salience))
        salience = float(np.clip(salience, 0.0, 1.0))
        if update:
            # Convex associative update, stronger when the cue is close.
            self.values[slot] = _l2(0.5 * self.values[slot] + 0.5 * v)
            self.keys[slot] = _l2(0.7 * self.keys[slot] + 0.3 * k)
            self.salience[slot] = min(1.0, max(float(self.salience[slot]), salience) + 0.1 * salience)
        else:
            self.keys[slot] = k
            self.values[slot] = v
            self.salience[slot] = salience
            self.occupied[slot] = True
        self.meta[slot] = dict(metadata or {})
        return {
            "slot": slot, "updated": update, "similarity": sim,
            "replaced": bool(not update and slot not in set(free.tolist()) if occ.size or free.size else False),
            "salience": float(self.salience[slot]),
        }

    def read(self, query: np.ndarray, top_k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        occ = np.flatnonzero(self.occupied)
        if occ.size == 0:
            return np.zeros(self.dim, dtype=np.float32), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
        q = _l2(query)
        sims = self.keys[occ] @ q
        k = min(int(top_k), occ.size)
        order = np.argsort(-sims)[:k]
        chosen = occ[order]
        logits = self.temperature * sims[order]
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= max(float(weights.sum()), 1e-8)
        # Salience modulates read-out strength.
        weights = weights * (0.5 + 0.5 * self.salience[chosen])
        weights /= max(float(weights.sum()), 1e-8)
        value = (weights[:, None] * self.values[chosen]).sum(axis=0)
        return _l2(value), chosen, weights.astype(np.float32)

    def occupancy(self) -> int:
        return int(self.occupied.sum())

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "occupancy": self.occupancy(),
            "saliences": [round(float(x), 4) for x in self.salience],
            "metadata": self.meta,
        }


# ---------------------------------------------------------------------------
# Episodic memory
# ---------------------------------------------------------------------------
@dataclass
class Episode:
    id: str
    text: str
    vector: np.ndarray
    step: int
    salience: float = 0.5
    strength: float = 1.0
    access_count: int = 0
    last_access: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    consolidated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "text": self.text, "step": self.step,
            "salience": self.salience, "strength": self.strength,
            "access_count": self.access_count, "last_access": self.last_access,
            "metadata": dict(self.metadata), "consolidated": self.consolidated,
        }


class EpisodicMemory:
    """Append-only episodic experiences with salience/recency retrieval."""

    def __init__(self, dim: int = 32):
        self.dim = int(dim)
        self.episodes: list[Episode] = []
        self._by_id: dict[str, Episode] = {}

    def add(
        self,
        text: str,
        vector: np.ndarray,
        *,
        step: int,
        salience: float = 0.5,
        metadata: dict[str, Any] | None = None,
        episode_id: str | None = None,
    ) -> Episode:
        eid = episode_id or f"ep_{len(self.episodes):05d}"
        vec = _l2(vector)
        if vec.shape[0] != self.dim:
            raise ValueError("episode vector dimension mismatch")
        ep = Episode(
            id=eid, text=str(text), vector=vec, step=int(step),
            salience=float(np.clip(salience, 0.0, 1.0)),
            last_access=int(step), metadata=dict(metadata or {}),
        )
        self.episodes.append(ep)
        self._by_id[eid] = ep
        return ep

    def get(self, episode_id: str) -> Episode | None:
        return self._by_id.get(episode_id)

    def reinforce(self, episode_id: str, amount: float = 0.2, *, step: int | None = None) -> bool:
        ep = self._by_id.get(episode_id)
        if ep is None:
            return False
        ep.strength = min(5.0, ep.strength + float(amount))
        ep.salience = min(1.0, ep.salience + 0.5 * float(amount))
        ep.access_count += 1
        if step is not None:
            ep.last_access = int(step)
        return True

    def decay(self, factor: float = 0.98, min_strength: float = 0.05, *, step: int | None = None) -> int:
        removed = 0
        kept: list[Episode] = []
        for ep in self.episodes:
            ep.strength *= float(factor)
            if ep.strength < min_strength and not ep.metadata.get("protected", False):
                removed += 1
                self._by_id.pop(ep.id, None)
            else:
                kept.append(ep)
        self.episodes = kept
        return removed

    def retrieve(
        self,
        query: np.ndarray,
        *,
        k: int = 5,
        now: int | None = None,
        recency_weight: float = 0.25,
        salience_weight: float = 0.15,
        similarity_weight: float = 1.0,
        recency_tau: float = 50.0,
    ) -> list[dict[str, Any]]:
        if not self.episodes:
            return []
        now = max((ep.step for ep in self.episodes), default=0) if now is None else int(now)
        q = _l2(query)
        mat = np.stack([ep.vector for ep in self.episodes], axis=0)
        sims = mat @ q
        rows = []
        for ep, sim in zip(self.episodes, sims):
            recency = math.exp(-max(0, now - ep.step) / max(recency_tau, 1e-6))
            score = (
                similarity_weight * float(sim)
                + recency_weight * recency
                + salience_weight * ep.salience
                + 0.05 * min(ep.strength, 3.0)
            )
            rows.append((score, ep))
        rows.sort(key=lambda r: (-r[0], r[1].id))
        out = []
        for score, ep in rows[: max(1, int(k))]:
            out.append({
                "id": ep.id, "text": ep.text, "score": float(score),
                "similarity": float(_cosine(q, ep.vector)),
                "salience": ep.salience, "strength": ep.strength, "step": ep.step,
                "metadata": dict(ep.metadata),
            })
        return out

    def replay_batch(self, batch_size: int, *, seed: int = 0, priority_alpha: float = 1.0) -> list[Episode]:
        if not self.episodes:
            return []
        rng = np.random.default_rng(seed)
        weights = np.array(
            [max(ep.salience * ep.strength, 1e-4) ** priority_alpha for ep in self.episodes],
            dtype=np.float64,
        )
        weights /= weights.sum()
        idx = rng.choice(len(self.episodes), size=min(batch_size, len(self.episodes)), replace=False, p=weights)
        return [self.episodes[int(i)] for i in idx]

    def __len__(self) -> int:
        return len(self.episodes)


# ---------------------------------------------------------------------------
# Semantic memory
# ---------------------------------------------------------------------------
@dataclass
class SemanticFact:
    id: str
    subject: str
    relation: str
    object: str
    confidence: float
    vector: np.ndarray
    provenance: str = "experience"
    step: int = 0
    support: int = 1
    active: bool = True
    conflict_group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "subject": self.subject, "relation": self.relation,
            "object": self.object, "confidence": self.confidence,
            "provenance": self.provenance, "step": self.step, "support": self.support,
            "active": self.active, "conflict_group": self.conflict_group,
            "metadata": dict(self.metadata),
        }


class SemanticMemory:
    """Subject/relation/object facts with explicit conflicts and provenance."""

    def __init__(self, dim: int = 32):
        self.dim = int(dim)
        self.facts: dict[str, SemanticFact] = {}

    def _same_slot(self, f: SemanticFact, subject: str, relation: str) -> bool:
        return f.subject == subject and f.relation == relation and f.active

    def add_fact(
        self,
        subject: str,
        relation: str,
        object: str,
        vector: np.ndarray,
        *,
        confidence: float = 0.8,
        provenance: str = "experience",
        step: int = 0,
        metadata: dict[str, Any] | None = None,
        fact_id: str | None = None,
    ) -> dict[str, Any]:
        subject, relation, object = str(subject), str(relation), str(object)
        vec = _l2(vector)
        if vec.shape[0] != self.dim:
            raise ValueError("fact vector dimension mismatch")
        # Exact same triple: reinforce instead of duplicating.
        for f in self.facts.values():
            if f.active and f.subject == subject and f.relation == relation and f.object == object:
                f.support += 1
                f.confidence = min(1.0, max(f.confidence, float(confidence)) + 0.02)
                f.step = int(step)
                return {"id": f.id, "status": "reinforced", "conflicts": []}
        conflicts = [
            f.id for f in self.facts.values()
            if self._same_slot(f, subject, relation) and f.subject == subject
            and f.relation == relation and f.object != object
        ]
        fid = fact_id or f"fact_{len(self.facts):05d}"
        group = fid if conflicts else None
        fact = SemanticFact(
            id=fid, subject=subject, relation=relation, object=object,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            vector=vec, provenance=str(provenance), step=int(step),
            conflict_group=group, metadata=dict(metadata or {}),
        )
        if conflicts:
            # Join an existing conflict group if present.
            existing = self.facts[conflicts[0]]
            group = existing.conflict_group or existing.id
            fact.conflict_group = group
            existing.conflict_group = group
            for cid in conflicts:
                self.facts[cid].conflict_group = group
        self.facts[fid] = fact
        return {"id": fid, "status": "added", "conflicts": conflicts, "conflict_group": group}

    def get(self, fact_id: str) -> SemanticFact | None:
        return self.facts.get(fact_id)

    def query(
        self,
        *,
        subject: str | None = None,
        relation: str | None = None,
        include_inactive: bool = False,
    ) -> list[SemanticFact]:
        out = []
        for f in self.facts.values():
            if not include_inactive and not f.active:
                continue
            if subject is not None and f.subject != subject:
                continue
            if relation is not None and f.relation != relation:
                continue
            out.append(f)
        out.sort(key=lambda f: (-f.confidence, -f.support, f.id))
        return out

    def resolve_conflict(self, winning_id: str, *, reason: str = "") -> list[str]:
        win = self.facts.get(winning_id)
        if win is None or not win.active:
            raise KeyError(f"active fact not found: {winning_id}")
        resolved: list[str] = []
        if not win.conflict_group:
            return resolved
        for f in self.facts.values():
            if f.id == winning_id:
                continue
            if f.active and f.conflict_group == win.conflict_group:
                # Same subject/relation different object in the same group.
                if f.subject == win.subject and f.relation == win.relation and f.object != win.object:
                    f.active = False
                    f.metadata["resolved_against"] = winning_id
                    if reason:
                        f.metadata["resolution_reason"] = reason
                    resolved.append(f.id)
        win.confidence = min(1.0, win.confidence + 0.05)
        win.metadata.pop("conflict_pending", None)
        return resolved

    def retrieve_vector(self, query: np.ndarray, *, k: int = 5, include_inactive: bool = False) -> list[dict[str, Any]]:
        q = _l2(query)
        rows = []
        for f in self.facts.values():
            if not include_inactive and not f.active:
                continue
            sim = _cosine(q, f.vector)
            score = sim + 0.15 * f.confidence + 0.02 * math.log1p(f.support)
            rows.append((score, sim, f))
        rows.sort(key=lambda r: (-r[0], r[2].id))
        return [
            {"id": f.id, "subject": f.subject, "relation": f.relation, "object": f.object,
             "score": float(score), "similarity": float(sim), "confidence": f.confidence,
             "provenance": f.provenance, "active": f.active}
            for score, sim, f in rows[: max(1, int(k))]
        ]

    def __len__(self) -> int:
        return sum(1 for f in self.facts.values() if f.active)


# ---------------------------------------------------------------------------
# Procedural memory
# ---------------------------------------------------------------------------
@dataclass
class Procedure:
    name: str
    context: np.ndarray
    actions: list[str]
    success_count: int = 0
    failure_count: int = 0
    version: int = 1
    last_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        n = self.success_count + self.failure_count
        # Empirical-Bayes beta(1,1) smoothing.
        return (self.success_count + 1.0) / (n + 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "actions": list(self.actions),
            "success_count": self.success_count, "failure_count": self.failure_count,
            "success_rate": round(self.success_rate, 4), "version": self.version,
            "last_step": self.last_step, "metadata": dict(self.metadata),
        }


class ProceduralMemory:
    """Reusable skills with context vectors and outcome statistics."""

    def __init__(self, dim: int = 32):
        self.dim = int(dim)
        self.procedures: dict[str, Procedure] = {}

    def register(
        self, name: str, context: np.ndarray, actions: Iterable[str],
        *, step: int = 0, metadata: dict[str, Any] | None = None,
    ) -> Procedure:
        ctx = _l2(context)
        if ctx.shape[0] != self.dim:
            raise ValueError("procedure context dimension mismatch")
        proc = Procedure(
            name=str(name), context=ctx, actions=[str(a) for a in actions],
            last_step=int(step), metadata=dict(metadata or {}),
        )
        self.procedures[proc.name] = proc
        return proc

    def record_outcome(self, name: str, success: bool, *, step: int = 0, new_actions: Iterable[str] | None = None) -> Procedure:
        proc = self.procedures[name]
        if success:
            proc.success_count += 1
        else:
            proc.failure_count += 1
        proc.last_step = int(step)
        if new_actions is not None:
            proc.actions = [str(a) for a in new_actions]
            proc.version += 1
        return proc

    def retrieve(self, context: np.ndarray, *, k: int = 3, min_success_rate: float = 0.0) -> list[dict[str, Any]]:
        q = _l2(context)
        rows = []
        for p in self.procedures.values():
            if p.success_rate < min_success_rate:
                continue
            sim = _cosine(q, p.context)
            score = sim + 0.5 * p.success_rate + 0.02 * math.log1p(p.success_count + p.failure_count)
            rows.append((score, sim, p))
        rows.sort(key=lambda r: (-r[0], r[2].name))
        return [
            {"name": p.name, "actions": list(p.actions), "score": float(score),
             "similarity": float(sim), "success_rate": round(p.success_rate, 4),
             "version": p.version, "metadata": dict(p.metadata)}
            for score, sim, p in rows[: max(1, int(k))]
        ]

    def __len__(self) -> int:
        return len(self.procedures)


# ---------------------------------------------------------------------------
# Associative memory (fast-weight matrix, delta rule)
# ---------------------------------------------------------------------------
class AssociativeMemory:
    """Fast-weight key/value matrix with delta-rule writes.

    ``M`` has shape ``[key_dim, value_dim]``.  It stores normalized keys and
    values in superposition.  A delta write removes the current prediction of
    the value for that key before adding the new association, reducing
    crosstalk relative to plain outer-product accumulation.
    """

    def __init__(self, key_dim: int = 32, value_dim: int = 32, *, decay: float = 1.0):
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.decay = float(decay)
        self.M = np.zeros((self.key_dim, self.value_dim), dtype=np.float32)
        self.writes = 0

    def write(self, key: np.ndarray, value: np.ndarray, *, strength: float = 1.0, decay: float | None = None) -> None:
        k = _l2(key)
        v = _l2(value)
        if k.shape[0] != self.key_dim or v.shape[0] != self.value_dim:
            raise ValueError("associative memory key/value dimension mismatch")
        d = self.decay if decay is None else float(decay)
        pred = k @ self.M
        self.M = d * self.M + float(strength) * np.outer(k, v - pred)
        self.writes += 1

    def read(self, query: np.ndarray) -> np.ndarray:
        q = _l2(query)
        if q.shape[0] != self.key_dim:
            raise ValueError("associative memory query dimension mismatch")
        return _l2(q @ self.M)

    def clear(self) -> None:
        self.M.fill(0.0)
        self.writes = 0


# ---------------------------------------------------------------------------
# Integrated cognitive memory system
# ---------------------------------------------------------------------------
class CognitiveMemorySystem:
    """Hierarchical memory coordinating working/episodic/semantic/procedural/assoc.

    Memory writes never modify model weights.  A learned encoder can be passed
    in; otherwise a deterministic hashed encoder is used so the system is usable
    without training.  Consolidation promotes frequently reinforced episodes to
    semantic summaries and decayed working slots back to episodic storage.
    """

    def __init__(
        self,
        dim: int = 32,
        *,
        working_capacity: int = 6,
        encoder: Callable[[Any], np.ndarray] | None = None,
    ):
        self.dim = int(dim)
        self.encoder = encoder or HashedLexicalEncoder(self.dim).encode
        self.working = WorkingMemory(capacity=working_capacity, dim=self.dim)
        self.episodic = EpisodicMemory(dim=self.dim)
        self.semantic = SemanticMemory(dim=self.dim)
        self.procedural = ProceduralMemory(dim=self.dim)
        self.assoc = AssociativeMemory(self.dim, self.dim)
        self.step = 0
        self.counters = {"events": 0, "facts_added": 0, "conflicts": 0, "consolidations": 0, "skills": 0}

    def encode(self, item: Any) -> np.ndarray:
        vec = np.asarray(self.encoder(item), dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != self.dim:
            raise ValueError(f"encoder must return vector of shape ({self.dim},)")
        return _l2(vec)

    def remember(
        self, text: str, *, importance: float = 0.5, step: int | None = None,
        metadata: dict[str, Any] | None = None, vector: Any | None = None,
    ) -> dict[str, Any]:
        step = self.step if step is None else int(step)
        self.step = max(self.step, step)
        vec = self.encode(text if vector is None else vector)
        w = self.working.write(vec, vec, salience=importance, metadata=metadata)
        ep = self.episodic.add(text, vec, step=step, salience=importance, metadata=metadata)
        self.counters["events"] += 1
        return {"episode_id": ep.id, "working": w, "vector": vec}

    def add_fact(
        self, subject: str, relation: str, object: str, *, confidence: float = 0.8,
        provenance: str = "experience", step: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        step = self.step if step is None else int(step)
        self.step = max(self.step, step)
        # Fact vector uses the encoded relation+triple text; associative binding stores key->value.
        vec = self.encode(f"{subject} {relation} {object}")
        res = self.semantic.add_fact(
            subject, relation, object, vec, confidence=confidence,
            provenance=provenance, step=step, metadata=metadata,
        )
        if res["conflicts"]:
            self.counters["conflicts"] += 1
        self.counters["facts_added"] += 1
        self.assoc.write(self.encode(subject), self.encode(object), strength=confidence)
        return res

    def register_procedure(
        self, name: str, context_text: str, actions: Iterable[str],
        *, step: int | None = None, metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        step = self.step if step is None else int(step)
        self.step = max(self.step, step)
        self.procedural.register(name, self.encode(context_text), actions, step=step, metadata=metadata)
        self.counters["skills"] += 1
        return self.procedural.procedures[name].to_dict()

    def record_outcome(self, name: str, success: bool, *, step: int | None = None, new_actions: Iterable[str] | None = None) -> dict[str, Any]:
        step = self.step if step is None else int(step)
        self.step = max(self.step, step)
        proc = self.procedural.record_outcome(name, success, step=step, new_actions=new_actions)
        return proc.to_dict()

    def retrieve(self, query: str, *, k: int = 5, now: int | None = None) -> dict[str, Any]:
        q = self.encode(query)
        now = self.step if now is None else int(now)
        ep = self.episodic.retrieve(q, k=k, now=now)
        sem = self.semantic.retrieve_vector(q, k=k)
        return {"episodic": ep, "semantic": sem, "working_value": self.working.read(q)[0].tolist()}

    def consolidate(self, *, step: int | None = None, min_events: int = 2, similarity: float = 0.88) -> dict[str, Any]:
        """Cluster similar unconsolidated episodes into semantic summaries.

        Episodes that have been accessed/reinforced or are sufficiently salient
        form an episode summary fact (subject ``episode_cluster``); the source
        episodes are marked consolidated but retained for audit.  Working
        memory is decayed and associative memory entry count reported.
        """
        step = self.step if step is None else int(step)
        self.step = max(self.step, step)
        candidates = [ep for ep in self.episodic.episodes if not ep.consolidated]
        clusters: list[list[Episode]] = []
        for ep in candidates:
            if ep.salience < 0.45 and ep.strength < 1.2:
                continue
            placed = False
            for cl in clusters:
                if _cosine(ep.vector, cl[0].vector) >= similarity:
                    cl.append(ep)
                    placed = True
                    break
            if not placed:
                clusters.append([ep])
        summaries = []
        for cl in clusters:
            if len(cl) < min_events:
                continue
            mean_vec = _l2(np.mean([e.vector for e in cl], axis=0))
            avg_sal = float(np.mean([e.salience for e in cl]))
            ids = [e.id for e in cl]
            cid = len(self.semantic.facts)
            summary = self.semantic.add_fact(
                subject=f"episode_cluster_{cid:05d}",
                relation="summary_of",
                object=",".join(ids),
                vector=mean_vec,
                confidence=float(np.clip(avg_sal, 0.0, 1.0)),
                provenance=f"consolidated:{','.join(ids)}",
                step=step,
            )
            for e in cl:
                e.consolidated = True
            summaries.append({"fact": summary, "episode_ids": ids, "count": len(cl)})
        self.working.decay(0.85)
        self.episodic.decay(0.99, step=step)
        self.counters["consolidations"] += len(summaries)
        return {
            "step": step,
            "summaries": summaries,
            "working_occupancy": self.working.occupancy(),
            "episodes": len(self.episodic),
            "facts_active": len(self.semantic),
            "procedures": len(self.procedural),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "dim": self.dim,
            "working_occupancy": self.working.occupancy(),
            "working_capacity": self.working.capacity,
            "episodes": len(self.episodic),
            "facts_active": len(self.semantic),
            "facts_total": len(self.semantic.facts),
            "procedures": len(self.procedural),
            "associative_writes": self.assoc.writes,
            **self.counters,
        }
