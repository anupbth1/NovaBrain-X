"""Continual-learning benchmark and trainers for NovaBrainNext.

Tasks
-----
A sequence of synthetic 4-class classification tasks.  Each task has its own
set of random class prototypes in R^8; examples are prototype + Gaussian noise.
Task-specific regions are separable from each other, so a model with enough
capacity can represent all tasks -- but sequential gradient updates on the
newest task overwrite older decision regions (catastrophic forgetting).

Methods
-------
``naive``        sequential fine-tuning on the current task only.
``replay``       fine-tuning on a mix of current-task and stored old examples
                 (bounded-memory reservoir, 1:1 batch mixture).
``ewc``          elastic weight consolidation: diagonal Fisher quadratic penalty
                 towards previous task parameters.
``replay_ewc``   replay plus EWC.

All methods share the same MLP backbone, task order, step budget and seeds.
No GPU is required; a full 5-task run takes a few seconds on CPU.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ContinualConfig:
    n_tasks: int = 5
    input_dim: int = 8
    hidden_dim: int = 96
    n_classes: int = 4
    train_per_task: int = 600
    test_per_task: int = 400
    noise_std: float = 0.55
    prototype_scale: float = 1.5
    steps_per_task: int = 400
    batch_size: int = 64
    replay_batch_size: int = 64
    replay_capacity: int = 1000          # total stored examples across tasks
    ewc_lambda: float = 3.0              # selected by a small single-seed sweep (0.5/1/3/10)
    lr: float = 3e-3
    weight_decay: float = 1e-4
    seed: int = 0


def config_hash(config: Any) -> str:
    blob = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def make_task_data(config: ContinualConfig, task: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(config.seed * 100_003 + task * 97 + seed_offset)

    def gen(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        proto = rng.normal(size=(config.n_classes, config.input_dim)).astype(np.float32)
        proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-8)
        proto *= config.prototype_scale
        y = rng.integers(0, config.n_classes, size=n)
        x = proto[y] + rng.normal(scale=config.noise_std, size=(n, config.input_dim)).astype(np.float32)
        return x.astype(np.float32), y.astype(np.int64), proto

    # Prototypes are drawn once per task and reused for train/test so both
    # splits share the same class regions; noise draws differ by seed_offset.
    base_rng = np.random.default_rng(config.seed * 100_003 + task * 97)
    proto = base_rng.normal(size=(config.n_classes, config.input_dim)).astype(np.float32)
    proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-8)
    proto *= config.prototype_scale
    y_tr = base_rng.integers(0, config.n_classes, size=config.train_per_task)
    x_tr = (proto[y_tr] + base_rng.normal(scale=config.noise_std, size=(config.train_per_task, config.input_dim))).astype(np.float32)
    y_te = base_rng.integers(0, config.n_classes, size=config.test_per_task)
    x_te = (proto[y_te] + base_rng.normal(scale=config.noise_std, size=(config.test_per_task, config.input_dim))).astype(np.float32)
    return {"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te, "prototypes": proto}


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Bounded-memory class-balanced-ish reservoir storing raw examples."""

    def __init__(self, capacity: int, input_dim: int):
        self.capacity = int(capacity)
        self.input_dim = int(input_dim)
        self.x = np.zeros((capacity, input_dim), dtype=np.float32)
        self.y = np.zeros(capacity, dtype=np.int64)
        self.size = 0
        self.seen = 0

    def add_task_data(self, x: np.ndarray, y: np.ndarray, *, per_task_cap: int | None = None) -> int:
        """Add a bounded slice of a task's examples (deterministic spaced index)."""
        n = x.shape[0]
        if per_task_cap is not None:
            n = min(n, per_task_cap)
        if n <= 0 or self.capacity <= 0:
            return 0
        idx = np.linspace(0, x.shape[0] - 1, n).astype(int)
        added = 0
        for i in idx:
            if self.size < self.capacity:
                self.x[self.size] = x[i]
                self.y[self.size] = y[i]
                self.size += 1
                added += 1
            else:
                # reservoir replacement: deterministic pseudo-random victim
                j = int((self.seen * 2654435761) % self.capacity)
                self.x[j] = x[i]
                self.y[j] = y[i]
                added += 1
            self.seen += 1
        return added

    def sample(self, batch: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0:
            return torch.zeros((0, self.input_dim)), torch.zeros((0,), dtype=torch.long)
        idx = torch.randint(0, self.size, (min(batch, self.size),), generator=gen)
        return torch.from_numpy(self.x[idx.numpy()]), torch.from_numpy(self.y[idx.numpy()])

    @property
    def nbytes(self) -> int:
        return int(self.x.nbytes + self.y.nbytes)


class ContinualLearner:
    def __init__(self, config: ContinualConfig, task_data: list[dict[str, np.ndarray]]):
        self.config = config
        self.tasks = task_data
        torch.manual_seed(config.seed)
        self.model = MLPClassifier(config.input_dim, config.hidden_dim, config.n_classes)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.ewc_tasks: list[tuple[torch.Tensor, torch.Tensor]] = []  # (params, fisher)
        self.buffer = ReplayBuffer(config.replay_capacity, config.input_dim)
        self.gen = torch.Generator().manual_seed(config.seed + 77)

    def accuracy(self, task: int) -> float:
        d = self.tasks[task]
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(d["x_test"]))
            pred = logits.argmax(dim=-1).numpy()
        return float((pred == d["y_test"]).mean())

    def _compute_fisher(self, task: int) -> torch.Tensor:
        d = self.tasks[task]
        x = torch.from_numpy(d["x_train"])
        y = torch.from_numpy(d["y_train"])
        params = list(self.model.parameters())
        fisher = [torch.zeros_like(p) for p in params]
        n_batches = 0
        bs = 128
        self.model.eval()
        for i in range(0, x.shape[0], bs):
            self.model.zero_grad(set_to_none=True)
            logp = F.log_softmax(self.model(x[i:i + bs]), dim=-1)
            nll = F.nll_loss(logp, y[i:i + bs], reduction="sum")  # sum over examples in batch
            nll.backward()
            for acc, p in zip(fisher, params):
                if p.grad is not None:
                    acc += p.grad.detach() ** 2
            n_batches += 1
        return torch.cat([f.reshape(-1) / max(1, n_batches) for f in fisher])

    def ewc_penalty(self) -> torch.Tensor:
        if not self.ewc_tasks:
            return torch.tensor(0.0)
        cur = torch.cat([p.reshape(-1) for p in self.model.parameters()])
        pen = torch.tensor(0.0)
        for params, fisher in self.ewc_tasks:
            pen = pen + (fisher * (cur - params) ** 2).sum()
        return 0.5 * self.config.ewc_lambda * pen

    def train_task(self, task: int, method: str) -> dict[str, Any]:
        cfg = self.config
        if method not in ("naive", "replay", "ewc", "replay_ewc"):
            raise ValueError(f"unknown method: {method}")
        use_replay = method in ("replay", "replay_ewc")
        use_ewc = method in ("ewc", "replay_ewc")
        d = self.tasks[task]
        x_cur = torch.from_numpy(d["x_train"])
        y_cur = torch.from_numpy(d["y_train"])
        self.model.train()
        losses: list[float] = []
        for step in range(cfg.steps_per_task):
            idx = torch.randint(0, x_cur.shape[0], (cfg.batch_size,), generator=self.gen)
            xb, yb = x_cur[idx], y_cur[idx]
            if use_replay and self.buffer.size > 0:
                xr, yr = self.buffer.sample(cfg.replay_batch_size, self.gen)
                xb = torch.cat([xb, xr], dim=0)
                yb = torch.cat([yb, yr], dim=0)
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(xb), yb)
            if use_ewc:
                loss = loss + self.ewc_penalty()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            losses.append(float(loss.detach()))
        after_train: dict[str, Any] = {"train_loss_last50": float(np.mean(losses[-50:]))}
        if use_ewc:
            fisher = self._compute_fisher(task)
            params = torch.cat([p.detach().reshape(-1).clone() for p in self.model.parameters()])
            self.ewc_tasks.append((params, fisher))
            after_train["ewc_tasks"] = len(self.ewc_tasks)
        if use_replay:
            per_cap = max(1, cfg.replay_capacity // cfg.n_tasks)
            # Add a deterministic slice of the current task after training it.
            self.buffer.add_task_data(d["x_train"], d["y_train"], per_task_cap=per_cap)
            # Also reset the model's view of old data only through buffer.
            after_train["replay_size"] = self.buffer.size
        return after_train

    def run(self, method: str) -> dict[str, Any]:
        cfg = self.config
        n = cfg.n_tasks
        R = np.full((n, n), np.nan, dtype=np.float64)
        future_before = np.full((n, n), np.nan, dtype=np.float64)
        train_log: dict[str, Any] = {}
        for t in range(n):
            # accuracy on every task before training task t (for forward transfer)
            for j in range(t, n):
                future_before[t, j] = self.accuracy(j)
            train_log[f"task_{t}"] = self.train_task(t, method)
            for j in range(t + 1):
                R[t, j] = self.accuracy(j)
        final_accs = R[n - 1, :n]
        forgetting = []
        for j in range(n - 1):
            best_j = np.nanmax(R[: n - 1, j]) if n > 1 else R[0, j]
            forgetting.append(float(best_j - R[n - 1, j]))
        bwt = float(np.mean([R[n - 1, j] - R[j, j] for j in range(n - 1)])) if n > 1 else 0.0
        fwt_terms = []
        for t in range(1, n):
            # zero-shot accuracy on task t after training tasks 0..t-1 minus
            # accuracy at initialization (before any task was trained)
            fwt_terms.append(float(future_before[t, t] - future_before[0, t]))
        params = sum(p.numel() for p in self.model.parameters())
        weights_bytes = int(params * 4)  # fp32 weights
        ewc_state_bytes = int(2 * 4 * params * len(self.ewc_tasks)) if method in ("ewc", "replay_ewc") else 0
        replay_bytes = int(self.buffer.nbytes) if method in ("replay", "replay_ewc") else 0
        memory_bytes = weights_bytes + replay_bytes + ewc_state_bytes
        result = {
            "method": method,
            "config_hash": config_hash(cfg),
            "config": asdict(cfg),
            "accuracy_matrix": [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in R],
            "final_per_task_accuracy": [round(float(v), 4) for v in final_accs],
            "average_accuracy": round(float(np.mean(final_accs)), 4),
            "forgetting": round(float(np.mean(forgetting)), 4),
            "max_task_forgetting": round(float(np.max(forgetting)), 4),
            "backward_transfer": round(float(bwt), 4),
            "forward_transfer": round(float(np.mean(fwt_terms)), 4) if fwt_terms else 0.0,
            "memory_bytes": memory_bytes,
            "weights_bytes": weights_bytes,
            "replay_buffer_bytes": replay_bytes,
            "ewc_state_bytes": ewc_state_bytes,
            "train_log": train_log,
        }
        return result


def run_continual_benchmark(config: ContinualConfig | None = None, methods: list[str] | None = None) -> dict[str, Any]:
    cfg = config or ContinualConfig()
    methods = methods or ["naive", "replay", "ewc", "replay_ewc"]
    t0 = time.time()
    task_data = [make_task_data(cfg, t) for t in range(cfg.n_tasks)]
    results: dict[str, Any] = {}
    for method in methods:
        tm = time.time()
        learner = ContinualLearner(cfg, task_data)
        res = learner.run(method)
        res["seconds"] = round(time.time() - tm, 3)
        results[method] = res
    return {
        "benchmark": "continual_learning",
        "config": asdict(cfg),
        "config_hash": config_hash(cfg),
        "total_seconds": round(time.time() - t0, 3),
        "methods": results,
    }
