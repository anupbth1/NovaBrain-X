"""Language-model evaluation on packed token splits (perplexity / accuracy)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from novabrain_x.training.data import IGNORE_INDEX, PackedTokenData


@torch.no_grad()
def evaluate_lm(
    model,
    data: PackedTokenData,
    *,
    batch_size: int = 4,
    seq_len: int = 128,
    eval_batches: int = 4,
    seed: int = 1234,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compute token-level cross-entropy, perplexity and next-token accuracy.

    Uses the same deterministic window sampling as training (but with a
    fixed eval seed).  Eval batches are numbered ``0 .. eval_batches-1``.
    """
    device = torch.device(device)
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    correct = 0
    try:
        for idx in range(eval_batches):
            inputs, labels = data.batch_tensors(idx, batch_size, seq_len, seed, device=device)
            logits = model(inputs).logits
            flat_logits = logits.reshape(-1, logits.shape[-1]).float()
            flat_labels = labels.reshape(-1)
            valid = flat_labels != IGNORE_INDEX
            n_valid = int(valid.sum().item())
            nll = F.cross_entropy(flat_logits, flat_labels, ignore_index=IGNORE_INDEX, reduction="sum")
            total_nll += float(nll.item())
            total_tokens += n_valid
            preds = flat_logits.argmax(dim=-1)
            correct += int(((preds == flat_labels) & valid).sum().item())
    finally:
        model.train(was_training)
    mean_loss = total_nll / max(1, total_tokens)
    return {
        "split": data.split,
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss < 50.0 else None,
        "next_token_accuracy": correct / max(1, total_tokens),
        "tokens": total_tokens,
        "eval_batches": eval_batches,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "seed": seed,
    }


def compare_ppl(loss: float) -> float | None:
    return math.exp(loss) if loss < 50.0 else None
