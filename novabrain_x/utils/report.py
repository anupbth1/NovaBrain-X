"""Exact parameter accounting and analytic parameter formulas.

Parameter counts are always derived from an *instantiated* PyTorch model so
that tied weights and auxiliary heads are counted exactly once.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch.nn as nn


def _human(num: float) -> str:
    if num >= 1e6:
        return f"{num / 1e6:.3f}M"
    if num >= 1e3:
        return f"{num / 1e3:.2f}K"
    return str(int(num))


def parameter_report(model: nn.Module) -> dict[str, Any]:
    """Return exact unique/trainable/buffer counts and a per-prefix breakdown."""
    cfg = getattr(model, "cfg", None)
    n_blocks = cfg.n_blocks if cfg is not None and hasattr(cfg, "n_blocks") else 0

    seen: dict[int, int] = {}
    tied: dict[int, list[str]] = {}
    trainable = 0
    non_trainable = 0
    total_named = 0
    groups: "OrderedDict[str, dict[str, int]]" = OrderedDict()

    def group_for(name: str) -> str:
        if name.startswith("embedding."):
            return "embedding (tied with lm_head)" if (cfg is not None and cfg.tie_embeddings) else "embedding"
        if name.startswith("lm_head."):
            return "lm_head (tied with embedding)" if (cfg is not None and cfg.tie_embeddings) else "lm_head"
        if name.startswith("stem_conv."):
            return "stem_conv"
        if name.startswith("blocks."):
            parts = name.split(".")
            sub = parts[2] if len(parts) > 2 else "other"
            if sub in ("norm1", "norm2"):
                sub = "norms"
            if sub == "ffn":
                sub = "ffn_swiglu"
            elif sub == "state":
                sub = "state_update_engine"
            elif sub == "temporal":
                sub = "causal_temporal_mixer"
            elif sub == "binding":
                sub = "holographic_binding_engine"
            elif sub == "gate_proj":
                sub = "engine_gates"
            return f"core_blocks.{sub}"
        if name.startswith("final_norm."):
            return "final_norm"
        if name.startswith("refiner."):
            return "latent_refiner"
        if name.startswith("memory_gate."):
            return "memory_fusion_gate"
        if name.startswith("aux_heads."):
            return "auxiliary_heads"
        return "other"

    for name, param in model.named_parameters(remove_duplicate=False):
        total_named += param.numel()
        key = id(param)
        if key in seen:
            tied.setdefault(key, []).append(name)
            continue
        seen[key] = param.numel()
        tied.setdefault(key, []).append(name)
        if param.requires_grad:
            trainable += param.numel()
        else:
            non_trainable += param.numel()
        group = group_for(name)
        entry = groups.setdefault(group, {"params": 0, "tensors": 0, "trainable": 0})
        entry["params"] += param.numel()
        entry["tensors"] += 1
        entry["trainable"] += param.numel() if param.requires_grad else 0

    unique_total = sum(seen.values())
    buffers = {
        name: list(buf.shape) for name, buf in model.named_buffers()
    }
    buffer_numel = sum(int(buf.numel()) for buf in model.buffers())
    tied_groups = [
        {"names": names, "numel_each": seen[key]}
        for key, names in tied.items()
        if len(names) > 1
    ]
    saved_by_tying = total_named - unique_total

    # Per-block aggregate (divided by n_blocks) for documentation tables.
    block_groups: dict[str, int] = {}
    for group, entry in groups.items():
        if group.startswith("core_blocks."):
            block_groups[group.split(".", 1)[1]] = entry["params"]

    return {
        "total_parameters_unique": unique_total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": non_trainable,
        "named_parameters_sum_without_dedup": total_named,
        "saved_by_weight_tying": saved_by_tying,
        "tied_weight_groups": tied_groups,
        "buffers": buffers,
        "buffer_numel": buffer_numel,
        "groups": dict(groups),
        "per_block_groups": block_groups,
        "n_blocks": n_blocks,
    }


def format_parameter_report(report: dict[str, Any]) -> str:
    lines = []
    lines.append(f"unique trainable parameters : {report['trainable_parameters']:,} "
                 f"({_human(report['trainable_parameters'])})")
    lines.append(f"unique total parameters     : {report['total_parameters_unique']:,} "
                 f"({_human(report['total_parameters_unique'])})")
    lines.append(f"non-trainable parameters    : {report['non_trainable_parameters']:,}")
    lines.append(f"named-parameter sum (naive) : {report['named_parameters_sum_without_dedup']:,}")
    lines.append(f"saved by weight tying       : {report['saved_by_weight_tying']:,}")
    lines.append(f"buffers (non-parametric)    : {report['buffer_numel']:,} elements")
    lines.append("")
    lines.append(f"{'group':38s} {'params':>14s} {'tensors':>8s}")
    lines.append("-" * 64)
    for group, entry in report["groups"].items():
        lines.append(f"{group:38s} {entry['params']:>14,d} {entry['tensors']:>8d}")
    if report["tied_weight_groups"]:
        lines.append("")
        lines.append("tied parameter groups:")
        for item in report["tied_weight_groups"]:
            lines.append(f"  {item['names']}  -> {item['numel_each']:,} unique elements")
    return "\n".join(lines)


def analytic_parameter_counts(cfg) -> dict[str, int]:
    """Closed-form parameter count for :class:`NovaBrainX` (bias-free unless noted)."""
    d, f, V, N = cfg.d_model, cfg.ffn_hidden, cfg.vocab_size, cfg.n_blocks
    K = cfg.conv_kernel
    nb = len(cfg.dilations)
    r = cfg.state_decay_rank
    rh = cfg.refine_hidden

    embedding = V * d  # tied with lm_head
    stem = d * 4  # depthwise conv kernel 4

    # State Update Engine: u, gate(+b), read gate(+b), out, decay down/up, decay_raw
    sue = 4 * d * d + 2 * d * r + 3 * d
    # dt_conv layers (3 branches)
    t_conv = nb * d * K
    t_gate = d * nb + nb + d * d + d  # branch gate + feat gate (w,b)
    t_out = d * d
    temporal = t_conv + t_gate + t_out
    # Holographic Binding Engine
    binding = 5 * d * d + d + d + d + 1  # 5 linears (role,filler,query,read_gate(+b),out)
    # correction: read_gate has bias d; write_proj d+1; decay_proj d+1; surprise_scale 1
    binding = 5 * d * d + d + (d + 1) + (d + 1) + 1
    # Engine gates (d -> 3d, bias 3d)
    engine_gates = 3 * d * d + 3 * d
    # SwiGLU FFN
    ffn = 3 * d * f
    block = sue + temporal + binding + engine_gates + ffn
    blocks = N * block

    # Latent refiner: SwiGLU cell + RMSNorm (affine) + 2-layer halting head (64 hidden)
    refiner_cell = 3 * d * rh
    halt_hidden = 64
    refiner_halt = d * halt_hidden + halt_hidden + halt_hidden + 1
    refiner = refiner_cell + d + refiner_halt

    rms = 2 * N * d + d  # norm1, norm2 per block (affine) + final norm
    memory = (cfg.memory_dim * 2 * d + d * d + d) if cfg.use_memory_interface else 0

    aux = 0
    if cfg.use_aux_heads:
        aux = (
            2 * d * d  # state_proj + assoc_proj
            + 2 * (d + 1)  # retrieval + verifier heads
            + (d * 8 + 8)  # planner head
            + (d * 6 + 6)  # tool head
        )

    total = embedding + stem + blocks + refiner + rms + memory + aux
    return {
        "embedding_tied": embedding,
        "stem": stem,
        "per_block_state_update_engine": sue,
        "per_block_causal_temporal_mixer": temporal,
        "per_block_holographic_binding_engine": binding,
        "per_block_engine_gates": engine_gates,
        "per_block_ffn_swiglu": ffn,
        "per_block_total": block,
        "core_blocks_total": blocks,
        "latent_refiner": refiner,
        "rms_norms": rms,
        "memory_fusion_gate": memory,
        "auxiliary_heads": aux,
        "total": total,
    }
