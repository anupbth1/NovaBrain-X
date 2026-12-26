"""Small CPU benchmarking helpers (latency, throughput, memory).  Numbers are
always measured locally and reported with the hardware/environment."""

from __future__ import annotations

import platform
import time
from typing import Any

import psutil
import torch

from novabrain_x.config import ModelConfig
from novabrain_x.model import NovaBrainX
from novabrain_x.utils.report import parameter_report


def environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
    }


def benchmark_model(
    cfg: ModelConfig,
    *,
    batch_size: int = 1,
    seq_len: int = 64,
    iters: int = 2,
    warmup: int = 1,
    incremental_tokens: int = 8,
) -> dict[str, Any]:
    """Measure full-sequence forward and incremental step throughput on CPU."""
    process = psutil.Process()
    rss_before = process.memory_info().rss
    torch.manual_seed(0)
    model = NovaBrainX(cfg)
    report = parameter_report(model)
    model.eval()
    rss_after_model = process.memory_info().rss
    input_ids = torch.randint(3, cfg.vocab_size, (batch_size, seq_len))
    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids)
        full_times = []
        for _ in range(iters):
            start = time.perf_counter()
            out = model(input_ids)
            full_times.append(time.perf_counter() - start)
        logits_shape = list(out.logits.shape)
        # Incremental decode of a short continuation from a fresh state.
        state = model.init_state(batch_size)
        token = torch.randint(3, cfg.vocab_size, (batch_size,))
        for _ in range(warmup):
            _, state = model.step(token, state)
        state = model.init_state(batch_size)
        start = time.perf_counter()
        for _ in range(incremental_tokens):
            _, state = model.step(token, state)
        inc_time = time.perf_counter() - start
        rss_after_run = process.memory_info().rss
    mean_full = sum(full_times) / len(full_times)
    tokens = batch_size * seq_len
    return {
        "environment": environment_info(),
        "model": f"{cfg.vocab_size} vocab, d={cfg.d_model}, blocks={cfg.n_blocks}, ffn={cfg.ffn_hidden}",
        "parameters_unique": report["trainable_parameters"],
        "batch_size": batch_size,
        "seq_len": seq_len,
        "logits_shape": logits_shape,
        "forward_latency_s_mean": mean_full,
        "forward_tokens_per_s": tokens / max(mean_full, 1e-9),
        "forward_includes_first_call_warmup_removed": warmup > 0,
        "incremental_tokens": incremental_tokens,
        "incremental_step_ms_mean": 1000.0 * inc_time / max(1, incremental_tokens),
        "incremental_batch_tokens_per_s": batch_size * incremental_tokens / max(inc_time, 1e-9),
        "rss_before_model_mb": rss_before / (1024 ** 2),
        "rss_after_model_mb": rss_after_model / (1024 ** 2),
        "rss_after_forward_mb": rss_after_run / (1024 ** 2),
        "device": "cpu",
    }
