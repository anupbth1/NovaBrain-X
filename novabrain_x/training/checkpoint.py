"""Atomic checkpoint save/load with full training-state round-trip.

A checkpoint contains: model weights, optimizer state, scheduler state, AMP
scaler state, global step, model/training configs, RNG states (Python, NumPy,
torch CPU and CUDA when available) and the latest validation metrics.  Writes
go to a temporary file in the same directory and are then atomically replaced,
so a crash cannot leave a half-written ``latest.pt``.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from novabrain_x.config import ModelConfig
from novabrain_x.model import NovaBrainX

CHECKPOINT_VERSION = "novabrain_x.ckpt.v1"


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    if torch.cuda.is_available():
        try:
            state["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:  # pragma: no cover - CUDA not present on target machine
            state["cuda"] = None
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.cpu().to(torch.uint8)
        torch.set_rng_state(torch_state)
    if state.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except Exception:  # pragma: no cover
            pass


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def save_checkpoint(
    path: str | Path,
    *,
    model: NovaBrainX,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: Any,
    step: int,
    model_config: ModelConfig,
    train_config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> None:
    payload = {
        "format": CHECKPOINT_VERSION,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "model_config": model_config.to_dict(),
        "train_config": dict(train_config),
        "rng": capture_rng_state(),
        "metrics": dict(metrics or {}),
    }
    atomic_torch_save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    # PyTorch >= 2.6 defaults weights_only=True which rejects config/RNG payloads;
    # checkpoints are local user-owned files, so full unpickling is intentional.
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older torch without weights_only
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint format in {path}: {payload.get('format') if isinstance(payload, dict) else type(payload)}")
    return payload


def build_model_from_config(model_config: ModelConfig | dict[str, Any]) -> NovaBrainX:
    cfg = model_config if isinstance(model_config, ModelConfig) else ModelConfig.from_dict(model_config)
    return NovaBrainX(cfg)


def load_model_from_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    *,
    strict: bool = True,
) -> tuple[NovaBrainX, dict[str, Any]]:
    payload = load_checkpoint(path, map_location=map_location)
    model = build_model_from_config(payload["model_config"])
    model.load_state_dict(payload["model"], strict=strict)
    model.eval()
    return model, payload


def load_training_state(
    path: str | Path,
    *,
    model: NovaBrainX,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: Any,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore optimizer/scheduler/scaler/step/RNG and validate model config."""
    payload = load_checkpoint(path, map_location=map_location)
    saved_model_cfg = payload.get("model_config")
    if saved_model_cfg != model.cfg.to_dict():
        raise ValueError(
            "checkpoint model configuration does not match current model configuration; "
            "refusing to resume with mismatched architecture"
        )
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    restore_rng_state(payload.get("rng"))
    return payload
