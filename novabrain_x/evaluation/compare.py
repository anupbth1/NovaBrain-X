"""Equal-budget comparison: NovaBrain-X vs attention Transformer vs GRU.

All three models are trained from scratch with the *same* loop code, the same
optimizer/schedule/clipping settings, the same deterministic batches (same
seed/data indices), the same number of optimizer steps and the same number of
tokens seen.  Baseline hidden sizes are searched to approximately match the
instantiated NovaBrain-X parameter count.  This is an equal-token / equal-step
/ near-equal-parameter comparison on a small CPU-scale synthetic corpus, NOT a
claim about large-scale language-modelling performance.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import psutil
import torch

from novabrain_x.baselines import BaselineGRULM, BaselineTransformerLM
from novabrain_x.config import ModelConfig, TrainConfig, save_configs
from novabrain_x.evaluation.lm_eval import evaluate_lm
from novabrain_x.model import NovaBrainX
from novabrain_x.training.data import PackedTokenData
from novabrain_x.training.trainer import build_optimizer, build_scheduler, lr_multiplier, resolve_device
from novabrain_x.utils.report import parameter_report


def unique_param_count(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def find_closest(model_factory, target: int) -> tuple[torch.nn.Module, int]:
    best_model = None
    best_count = -1
    best_diff = None
    for spec in model_factory():
        model = spec()
        count = unique_param_count(model)
        diff = abs(count - target)
        if best_diff is None or diff < best_diff:
            best_model, best_count, best_diff = model, count, diff
    assert best_model is not None
    return best_model, best_count


def match_transformer(target: int, vocab_size: int, seq_len: int) -> tuple[BaselineTransformerLM, dict[str, Any]]:
    def factory():
        for d in (32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160):
            heads = 4 if d % 4 == 0 else (2 if d % 2 == 0 else 1)
            for layers in (1, 2, 3):
                for mult in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
                    ffn = max(16, int(d * mult) // 8 * 8)
                    yield lambda d=d, layers=layers, heads=heads, ffn=ffn: BaselineTransformerLM(
                        vocab_size=vocab_size, d_model=d, n_layers=layers, n_heads=heads,
                        ffn_hidden=ffn, max_seq_len=seq_len,
                    )

    model, count = find_closest(factory, target)
    return model, {
        "d_model": model.d_model, "n_layers": len(model.blocks), "n_heads": model.blocks[0].attn.n_heads,
        "ffn_hidden": model.blocks[0].mlp.fc1.out_features, "max_seq_len": model.max_seq_len,
        "parameters": count, "abs_param_diff_vs_nova": abs(count - target),
    }


def match_gru(target: int, vocab_size: int) -> tuple[BaselineGRULM, dict[str, Any]]:
    def factory():
        for d in range(8, 257, 4):
            for layers in (1, 2):
                yield lambda d=d, layers=layers: BaselineGRULM(
                    vocab_size=vocab_size, d_model=d, n_layers=layers
                )

    model, count = find_closest(factory, target)
    return model, {
        "d_model": model.d_model, "n_layers": model.gru.num_layers,
        "parameters": count, "abs_param_diff_vs_nova": abs(count - target),
    }


def _token_weights(dtype: Any) -> torch.Tensor:
    return dtype


def train_equal_budget(
    model: torch.nn.Module,
    name: str,
    train_cfg: TrainConfig,
    data_dir: str | Path,
    *,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train any causal LM exposing ``forward(input_ids, labels=...)``."""
    cfg = train_cfg
    device = resolve_device("cpu")
    torch.manual_seed(cfg.seed)
    import numpy as np
    import random

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    train_data = PackedTokenData(data_dir, split="train")
    val_data = PackedTokenData(data_dir, split="val")
    model = model.to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    process = psutil.Process()
    session_start = time.perf_counter()
    time_to_first_step = None
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * cfg.seq_len
    last_train_loss = None

    for step in range(1, cfg.max_steps + 1):
        step_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(cfg.grad_accum_steps):
            data_step = (step - 1) * cfg.grad_accum_steps + micro
            inputs, labels = train_data.batch_tensors(
                data_step, cfg.batch_size, cfg.seq_len, cfg.seed, device=device
            )
            out = model(inputs, labels=labels)
            loss = out.loss if out.loss is not None else out.lm_loss
            if loss is None:
                raise RuntimeError(f"{name}: model returned no loss")
            scaled = loss / float(cfg.grad_accum_steps)
            if not bool(torch.isfinite(scaled.detach()).all()):
                raise FloatingPointError(f"{name}: non-finite loss at step {step}")
            scaled.backward()
            loss_sum += float(loss.detach().float().item())
        params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if cfg.grad_clip > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip).item())
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float("inf")).item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"{name}: non-finite grad norm at step {step}")
        optimizer.step()
        scheduler.step()
        step_wall = time.perf_counter() - step_start
        if time_to_first_step is None:
            time_to_first_step = time.perf_counter() - session_start
        last_train_loss = loss_sum / cfg.grad_accum_steps
        if step == 1 or step % cfg.log_interval == 0 or step == cfg.max_steps:
            history.append(
                {
                    "step": step,
                    "train_loss": last_train_loss,
                    "grad_norm": grad_norm,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "tokens_per_s": tokens_per_step / max(step_wall, 1e-9),
                    "elapsed_s": time.perf_counter() - session_start,
                }
            )
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val = evaluate_lm(
                model, val_data, batch_size=cfg.batch_size, seq_len=cfg.seq_len,
                eval_batches=cfg.eval_batches, seed=cfg.seed, device=device,
            )
            val_history.append({"step": step, **val})
            if verbose:
                print(f"[{name}] step {step}/{cfg.max_steps} train_loss={last_train_loss:.4f} "
                      f"val_loss={val['loss']:.4f} ppl={val['perplexity']}", flush=True)

    final_val = val_history[-1]
    result = {
        "name": name,
        "parameters": unique_param_count(model),
        "steps": cfg.max_steps,
        "batch_size": cfg.batch_size,
        "seq_len": cfg.seq_len,
        "tokens_seen": cfg.max_steps * tokens_per_step,
        "final_train_loss": last_train_loss,
        "val_loss": final_val["loss"],
        "val_perplexity": final_val["perplexity"],
        "val_next_token_accuracy": final_val["next_token_accuracy"],
        "train_wall_s": time.perf_counter() - session_start,
        "tokens_per_s": (cfg.max_steps * tokens_per_step) / max(time.perf_counter() - session_start, 1e-9),
        "time_to_first_step_s": time_to_first_step,
        "peak_rss_mb": process.memory_info().rss / (1024 * 1024),
        "history": history,
        "val_history": val_history,
        "device": "cpu",
    }
    return result


def run_comparison(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    out_dir: str | Path,
    *,
    verbose: bool = False,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # All models must see the same data; ensure vocab matches manifest.
    train_data = PackedTokenData(train_cfg.data_dir, split="train")
    vocab = int(train_data.manifest["vocab_size"])
    if vocab != model_cfg.vocab_size:
        raise ValueError(f"dataset vocab {vocab} != model vocab {model_cfg.vocab_size}")

    nova = NovaBrainX(model_cfg)
    nova_params = parameter_report(nova)["trainable_parameters"]
    transformer, transformer_info = match_transformer(nova_params, vocab, train_cfg.seq_len)
    gru, gru_info = match_gru(nova_params, vocab)

    save_configs(out_dir / "nova_config.yaml", model_cfg, train_cfg)
    results = []
    if verbose:
        print(f"NovaBrain-X parameters: {nova_params:,}; best transformer: {transformer_info['parameters']:,}; "
              f"best GRU: {gru_info['parameters']:,}", flush=True)
    results.append(train_equal_budget(NovaBrainX(model_cfg), "novabrain_x", train_cfg, train_cfg.data_dir, verbose=verbose))
    results.append(train_equal_budget(transformer, "transformer_attention_baseline", train_cfg, train_cfg.data_dir, verbose=verbose))
    results.append(train_equal_budget(gru, "gru_baseline", train_cfg, train_cfg.data_dir, verbose=verbose))

    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": "cpu",
            "cuda_available": torch.cuda.is_available(),
            "cpu_count": psutil.cpu_count(logical=True),
            "torch_num_threads": torch.get_num_threads(),
        },
        "protocol": {
            "equal_optimizer_steps": train_cfg.max_steps,
            "equal_tokens_seen": train_cfg.max_steps * train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len,
            "same_data_seed_and_indices": True,
            "same_optimizer_schedule_clip": True,
            "nova_training_loss_includes_ponder_cost": True,
            "nova_eval_loss_is_lm_only": True,
            "nova_ponder_cost_weight": model_cfg.ponder_cost_weight,
            "note": "Small CPU-scale comparison; not evidence at 20M/100M scale.",
        },
        "nova_model_config": model_cfg.to_dict(),
        "training_config": train_cfg.to_dict(),
        "baseline_architectures": {"transformer": transformer_info, "gru": gru_info},
        "results": results,
    }
    with (out_dir / "comparison.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    lines = [
        "# Equal-budget baseline comparison (measured)",
        "",
        f"Created: {payload['created_utc']} | device: cpu | torch {payload['environment']['torch']}",
        "",
        "| model | parameters | steps | tokens seen | val loss | val ppl | train wall (s) | tokens/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        ppl = f"{row['val_perplexity']:.2f}" if row["val_perplexity"] is not None else "n/a"
        lines.append(
            f"| {row['name']} | {row['parameters']:,} | {row['steps']:,} | {row['tokens_seen']:,} | "
            f"{row['val_loss']:.4f} | {ppl} | {row['train_wall_s']:.2f} | {row['tokens_per_s']:.1f} |"
        )
    lines += ["", "Protocol: same prepared dataset, batch size, sequence length, deterministic batch indices, optimizer, LR schedule, clipping, steps and tokens for all models. Baselines are baseline-only code and are not part of NovaBrain-X."]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
