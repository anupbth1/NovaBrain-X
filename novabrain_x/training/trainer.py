"""Training loop for NovaBrain-X (CPU and CUDA; AMP on CUDA only).

Features: causal next-token LM objective, pre-shifted labels with
``ignore_index=-100``, gradient accumulation, AdamW with separate decay/no-decay
groups, warmup + cosine/linear/constant LR schedule, gradient clipping, mixed
precision (``none``/``bf16``/``fp16``; CUDA only), deterministic data sampling
keyed by global step, validation, JSONL logging, atomic checkpointing and
exact resume (model/optimizer/scheduler/scaler/step/RNG).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from novabrain_x.config import ModelConfig, TrainConfig, save_configs
from novabrain_x.model import NovaBrainX

from .checkpoint import load_training_state, save_checkpoint
from .data import PackedTokenData

_DECAY_EXCLUDED_SUFFIXES = ("decay_raw", "surprise_scale")


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device: {requested}")


def resolve_mixed_precision(device: torch.device, requested: str) -> tuple[str, torch.dtype | None]:
    """Return ``(precision, autocast_dtype)``.  AMP is CUDA-only by design."""
    if requested == "none":
        return "none", None
    if device.type != "cuda":
        raise ValueError(
            f"mixed_precision={requested!r} requires CUDA; on CPU use mixed_precision='none' "
            "(autocast/AMP paths on CPU are intentionally not enabled in this project)"
        )
    if requested == "auto":
        if torch.cuda.is_bf16_supported():
            return "bf16", torch.bfloat16
        return "fp16", torch.float16
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but this CUDA device does not support it")
        return "bf16", torch.bfloat16
    if requested == "fp16":
        return "fp16", torch.float16
    raise ValueError(f"unknown mixed_precision: {requested}")


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in lname
            or name.startswith("embedding.")
            or any(name.endswith(sfx) for sfx in _DECAY_EXCLUDED_SUFFIXES)
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8)


def lr_multiplier(step: int, max_steps: int, warmup_steps: int, min_lr_ratio: float, scheduler: str) -> float:
    """LR factor for LambdaLR ``last_epoch`` = ``step`` (0-based epoch count).

    The first optimizer step (``last_epoch == 0``) is treated as schedule step
    1, so with warmup ``W`` the first W optimizer steps ramp linearly to 1.0 and
    step ``max_steps`` lands exactly on ``min_lr_ratio`` for cosine/linear.
    """
    s = int(step) + 1
    if warmup_steps > 0 and s <= warmup_steps:
        return float(s) / float(warmup_steps)
    if scheduler == "constant":
        return 1.0
    denom = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(s - warmup_steps) / float(denom)))
    if scheduler == "cosine":
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if scheduler == "linear":
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)
    raise ValueError(f"unknown scheduler: {scheduler}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig) -> torch.optim.lr_scheduler.LambdaLR:
    fn = lambda step: lr_multiplier(  # noqa: E731
        step, cfg.max_steps, cfg.warmup_steps, cfg.min_lr_ratio, cfg.scheduler
    )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=fn)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        *,
        verbose: bool = False,
    ):
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.verbose = verbose

        # Programmatic aux overrides (YAML path already merges them in load_config).
        if train_cfg.aux_weights:
            merged = dict(model_cfg.aux_weights)
            merged.update(train_cfg.aux_weights)
            # Re-validate through ModelConfig
            model_cfg.aux_weights = ModelConfig(aux_weights=merged).aux_weights

        if train_cfg.num_threads > 0:
            torch.set_num_threads(int(train_cfg.num_threads))
        self.device = resolve_device(train_cfg.device)
        self.precision, self.amp_dtype = resolve_mixed_precision(self.device, train_cfg.mixed_precision)

        data_dir = Path(train_cfg.data_dir) if train_cfg.data_dir else (
            Path(train_cfg.train_bin).parent if train_cfg.train_bin else Path("")
        )
        if not str(data_dir):
            raise ValueError("TrainConfig requires data_dir (or train_bin) pointing to a prepared dataset")
        self.data_dir = data_dir
        self.val_data: PackedTokenData | None = None
        self.train_data: PackedTokenData | None = None
        self._setup_data()

        self.run_dir = Path(train_cfg.out_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.checkpoint_dir = self.run_dir

        # Seed before model construction so fresh runs are reproducible.
        _seed_everything(train_cfg.seed)
        self.model = NovaBrainX(model_cfg).to(self.device)
        self.optimizer = build_optimizer(self.model, train_cfg)
        self.scheduler = build_scheduler(self.optimizer, train_cfg)
        use_fp16 = self.precision == "fp16"
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        else:  # pragma: no cover - older torch fallback
            self.scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
        self.use_amp = self.amp_dtype is not None

        self.start_step = 0
        self.best_val_loss = float("inf")
        self.last_metrics: dict[str, Any] = {}
        self.resume_path: Path | None = None
        self._resumed = False
        self._resolve_resume()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _setup_data(self) -> None:
        self.train_data = PackedTokenData(self.data_dir, split="train")
        manifest = self.train_data.manifest
        tok_vocab = int(manifest.get("vocab_size", 0))
        if tok_vocab != self.model_cfg.vocab_size:
            raise ValueError(
                f"dataset tokenizer vocab_size={tok_vocab} does not match model vocab_size={self.model_cfg.vocab_size}"
            )
        span = self.train_cfg.seq_len + 1
        if len(self.train_data) < span:
            raise ValueError(
                f"training split has {len(self.train_data)} tokens, need at least seq_len+1={span}"
            )
        if "val" in manifest["splits"] and manifest["splits"]["val"]["tokens"] >= span:
            self.val_data = PackedTokenData(self.data_dir, split="val")
        else:
            raise ValueError(
                "validation split is missing or shorter than seq_len+1; prepare a dataset with held-out documents"
            )

    def _resolve_resume(self) -> None:
        cfg = self.train_cfg
        candidate: Path | None = None
        if cfg.resume == "auto":
            cand = self.checkpoint_dir / "latest.pt"
            if cand.exists():
                candidate = cand
        elif cfg.resume:
            candidate = Path(cfg.resume)
            if candidate.is_dir():
                candidate = candidate / "latest.pt"
            if not candidate.exists():
                raise FileNotFoundError(f"resume checkpoint not found: {candidate}")
        if candidate is None:
            self._write_metrics_header_mode("w")
            return
        payload = load_training_state(
            candidate,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
        )
        self.start_step = int(payload["step"])
        # The saved LR at the end of step ``start_step`` was computed with the
        # *old* max_steps/warmup if those changed between runs (e.g. extending a
        # short run).  Recompute the multiplier for the next optimizer step with
        # the current schedule so resume matches an uninterrupted run exactly.
        if self.start_step > 0:
            mult = lr_multiplier(
                self.start_step, cfg.max_steps, cfg.warmup_steps, cfg.min_lr_ratio, cfg.scheduler
            )
            for group, base_lr in zip(self.optimizer.param_groups, self.scheduler.base_lrs):
                group["lr"] = base_lr * mult
            if hasattr(self.scheduler, "_last_lr"):
                self.scheduler._last_lr = [group["lr"] for group in self.optimizer.param_groups]
        saved_metrics = payload.get("metrics") or {}
        self.best_val_loss = float(saved_metrics.get("best_val_loss", float("inf")))
        self.last_metrics = dict(saved_metrics.get("last_metrics") or {})
        self.resume_path = candidate
        self._resumed = True
        self._write_metrics_header_mode("a")
        if self.start_step > self.train_cfg.max_steps:
            raise ValueError(
                f"resume checkpoint step {self.start_step} exceeds max_steps {self.train_cfg.max_steps}"
            )

    def _write_metrics_header_mode(self, mode: str) -> None:
        # Open now to validate permissions; training appends entries.
        with self.metrics_path.open(mode, encoding="utf-8"):
            pass

    def _log_metrics(self, entry: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
        if self.verbose:
            parts = [f"step {entry['step']}/{self.train_cfg.max_steps}"]
            for key in ("train_loss", "val_loss", "val_ppl", "lr", "grad_norm", "tokens_per_s"):
                if key in entry and entry[key] is not None:
                    value = entry[key]
                    parts.append(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}")
            print(" | ".join(parts), flush=True)

    @property
    def tokens_per_step(self) -> int:
        c = self.train_cfg
        return c.batch_size * c.grad_accum_steps * c.seq_len

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype if self.amp_dtype is not None else torch.float32,
            enabled=self.use_amp,
        )

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(self.device, non_blocking=False)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(
        self,
        *,
        data: PackedTokenData | None = None,
        eval_batches: int | None = None,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seed: int | None = None,
        model: NovaBrainX | None = None,
    ) -> dict[str, Any]:
        data = data or self.val_data
        if data is None:
            raise ValueError("no validation data available")
        model = model or self.model
        cfg = self.train_cfg
        eval_batches = int(eval_batches if eval_batches is not None else cfg.eval_batches)
        batch_size = int(batch_size if batch_size is not None else cfg.batch_size)
        seq_len = int(seq_len if seq_len is not None else cfg.seq_len)
        seed = int(seed if seed is not None else cfg.seed)
        was_training = model.training
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        try:
            for idx in range(eval_batches):
                inputs, labels = data.batch_tensors(idx, batch_size, seq_len, seed, device=self.device)
                with self._autocast():
                    out = model(inputs, labels=labels)
                if out.lm_loss is None:
                    continue
                valid = int((labels != -100).sum().item())
                loss_val = float(out.lm_loss.detach().float().item())
                if not math.isfinite(loss_val):
                    raise FloatingPointError(f"non-finite validation loss at batch {idx}: {loss_val}")
                total_loss += loss_val * valid
                total_tokens += valid
        finally:
            model.train(was_training)
        mean_loss = total_loss / max(1, total_tokens)
        ppl = math.exp(mean_loss) if mean_loss < 50.0 else None
        return {
            "loss": mean_loss,
            "ppl": ppl,
            "batches": eval_batches,
            "tokens": total_tokens,
            "seq_len": seq_len,
            "split": data.split,
        }

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self) -> dict[str, Any]:
        cfg = self.train_cfg
        assert self.train_data is not None
        save_configs(self.run_dir / "config.yaml", self.model_cfg, cfg)
        metrics: dict[str, Any] = {
            "best_val_loss": self.best_val_loss,
            "last_metrics": self.last_metrics,
        }
        session_start = time.perf_counter()
        start_tokens = self.start_step * self.tokens_per_step
        use_fp16 = self.precision == "fp16"
        new_entries: list[dict[str, Any]] = []

        if self.start_step >= cfg.max_steps:
            # Nothing to do; still return consistent paths/metrics.
            pass

        for step in range(self.start_step + 1, cfg.max_steps + 1):
            step_start = time.perf_counter()
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            lm_sum = 0.0
            aux_sum = 0.0
            ponder_sum = 0.0
            aux_seen = 0
            for micro in range(cfg.grad_accum_steps):
                data_step = (step - 1) * cfg.grad_accum_steps + micro
                inputs, labels = self.train_data.batch_tensors(
                    data_step, cfg.batch_size, cfg.seq_len, cfg.seed, device=self.device
                )
                with self._autocast():
                    out = self.model(inputs, labels=labels)
                    if out.loss is None:
                        raise RuntimeError("model returned no loss during training")
                    scaled_loss = out.loss / float(cfg.grad_accum_steps)
                if not bool(torch.isfinite(scaled_loss.detach()).all()):
                    raise FloatingPointError(f"non-finite loss at step {step}, micro-batch {micro}")
                if use_fp16:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                loss_sum += float(out.loss.detach().float().item())
                if out.lm_loss is not None:
                    lm_sum += float(out.lm_loss.detach().float().item())
                if out.aux_loss is not None:
                    aux_sum += float(out.aux_loss.detach().float().item())
                    aux_seen += 1
                if out.ponder_cost is not None:
                    ponder_sum += float(out.ponder_cost.detach().float().item())

            if use_fp16:
                self.scaler.unscale_(self.optimizer)
            params = [p for group in self.optimizer.param_groups for p in group["params"] if p.grad is not None]
            if cfg.grad_clip > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip).item())
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float("inf")).item())
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step {step}: {grad_norm}")

            if use_fp16:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()

            lr = float(self.optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - session_start
            wall = time.perf_counter() - step_start
            tokens_seen = step * self.tokens_per_step
            entry: dict[str, Any] = {
                "step": step,
                "train_loss": loss_sum / cfg.grad_accum_steps,
                "lm_loss": lm_sum / cfg.grad_accum_steps,
                "aux_loss": (aux_sum / aux_seen) if aux_seen else None,
                "ponder_cost": ponder_sum / cfg.grad_accum_steps,
                "grad_norm": grad_norm,
                "lr": lr,
                "tokens_seen": tokens_seen,
                "tokens_per_s": self.tokens_per_step / max(wall, 1e-9),
                "elapsed_s": elapsed,
                "epochs_done": tokens_seen / max(1, len(self.train_data)),
                "precision": self.precision,
                "device": self.device.type,
            }

            do_eval = (step % cfg.eval_interval == 0) or (step == cfg.max_steps)
            if do_eval:
                val = self.evaluate()
                entry["val_loss"] = val["loss"]
                entry["val_ppl"] = val["ppl"]
                if val["loss"] < self.best_val_loss:
                    self.best_val_loss = val["loss"]
                    metrics["best_val_loss"] = self.best_val_loss
                    save_checkpoint(
                        self.checkpoint_dir / "best.pt",
                        model=self.model, optimizer=self.optimizer, scheduler=self.scheduler, scaler=self.scaler,
                        step=step, model_config=self.model_cfg,
                        train_config=cfg.to_dict(),
                        metrics={**metrics, "last_metrics": entry, "val": val},
                    )
                entry["best_val_loss"] = self.best_val_loss

            if step % cfg.log_interval == 0 or do_eval or step == 1:
                self._log_metrics(entry)
                new_entries.append(entry)
            self.last_metrics = entry
            metrics["last_metrics"] = entry

            if step % cfg.save_interval == 0 or step == cfg.max_steps:
                save_checkpoint(
                    self.checkpoint_dir / "latest.pt",
                    model=self.model, optimizer=self.optimizer, scheduler=self.scheduler, scaler=self.scaler,
                    step=step, model_config=self.model_cfg,
                    train_config=cfg.to_dict(),
                    metrics={**metrics, "val": val if do_eval else None},
                )

        # Always leave latest.pt and final.pt at max_steps, even if nothing ran.
        final_step = max(self.start_step, cfg.max_steps) if self.start_step < cfg.max_steps else self.start_step
        if self.start_step < cfg.max_steps and (cfg.max_steps % cfg.save_interval != 0):
            save_checkpoint(
                self.checkpoint_dir / "latest.pt",
                model=self.model, optimizer=self.optimizer, scheduler=self.scheduler, scaler=self.scaler,
                step=cfg.max_steps, model_config=self.model_cfg, train_config=cfg.to_dict(), metrics=metrics,
            )
        if self.start_step < cfg.max_steps:
            save_checkpoint(
                self.checkpoint_dir / "final.pt",
                model=self.model, optimizer=self.optimizer, scheduler=self.scheduler, scaler=self.scaler,
                step=cfg.max_steps, model_config=self.model_cfg, train_config=cfg.to_dict(), metrics=metrics,
            )

        summary = {
            "out_dir": str(self.run_dir),
            "start_step": self.start_step,
            "final_step": cfg.max_steps if self.start_step < cfg.max_steps else self.start_step,
            "resumed_from": str(self.resume_path) if self.resume_path else None,
            "best_val_loss": self.best_val_loss,
            "last_metrics": self.last_metrics,
            "latest_checkpoint": str(self.checkpoint_dir / "latest.pt"),
            "final_checkpoint": str(self.checkpoint_dir / "final.pt"),
            "best_checkpoint": str(self.checkpoint_dir / "best.pt"),
            "new_entries": new_entries,
            "elapsed_s": time.perf_counter() - session_start,
            "device": self.device.type,
            "precision": self.precision,
        }
        with (self.run_dir / "train_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return summary
