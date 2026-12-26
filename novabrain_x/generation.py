"""Autoregressive decoding with the incremental recurrent state.

Generation uses the token-by-token path (:meth:`NovaBrainX.step`) so each new
token costs O(1) engine state instead of re-encoding the whole prefix.  All
sampling randomness comes from an explicit ``torch.Generator`` so seeded
generation is deterministic across runs on the same device/dtype.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from novabrain_x.model import NovaBrainX


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    do_sample: bool = True
    seed: int | None = 1234
    stop_token_ids: tuple[int, ...] = ()


def _apply_repetition_penalty(logits: torch.Tensor, generated: torch.Tensor, penalty: float) -> torch.Tensor:
    if penalty == 1.0:
        return logits
    logits = logits.clone()
    for row in range(logits.shape[0]):
        seen = torch.unique(generated[row])
        vals = logits[row, seen]
        logits[row, seen] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    logits = logits.clone()
    if top_k and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        # keep the smallest prefix whose mass reaches top_p (at least one token)
        remove = cumulative - probs > top_p
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model: NovaBrainX,
    input_ids: torch.Tensor,
    cfg: GenerationConfig | None = None,
    *,
    memory_vectors: torch.Tensor | None = None,
    memory_mask: torch.Tensor | None = None,
    return_metadata: bool = False,
):
    """Generate continuations for a ``[B, T_prompt]`` batch.

    The model is switched to eval mode for the duration of the call, and its
    previous training flag is restored afterwards.  Returns generated ids
    ``[B, T_prompt + n_new]`` (including the prompt).
    """
    cfg = cfg or GenerationConfig()
    if input_ids.ndim != 2 or input_ids.shape[1] < 1:
        raise ValueError("input_ids must have shape [B, T>=1]")
    if cfg.max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if cfg.temperature < 0:
        raise ValueError("temperature must be >= 0 (0 means greedy)")

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        prompt = input_ids.to(device)
        batch = prompt.shape[0]
        state = model.init_state(batch)
        # Prefill: feed the prompt except the final token, then the final token.
        for t in range(prompt.shape[1]):
            logits, state = model.step(
                prompt[:, t], state, memory_vectors, memory_mask
            )
        generated = prompt
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        stop_ids = list(cfg.stop_token_ids) or [model.cfg.eos_token_id]

        gen = None
        if cfg.seed is not None:
            gen = torch.Generator(device=logits.device)
            gen.manual_seed(int(cfg.seed))

        generated_tokens: list[torch.Tensor] = []
        for _ in range(cfg.max_new_tokens):
            step_logits = logits.float()
            if cfg.repetition_penalty != 1.0:
                step_logits = _apply_repetition_penalty(step_logits, generated, cfg.repetition_penalty)
            if cfg.temperature == 0.0 or not cfg.do_sample:
                next_ids = step_logits.argmax(dim=-1)
            else:
                step_logits = step_logits / float(cfg.temperature)
                step_logits = _filter_logits(step_logits, cfg.top_k, cfg.top_p)
                probs = torch.softmax(step_logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            # Once a row has emitted a stop token, keep it fixed (pad) to make
            # the result deterministic and independent of later sampling.
            next_ids = torch.where(finished, torch.full_like(next_ids, model.cfg.pad_token_id), next_ids)
            generated = torch.cat((generated, next_ids.unsqueeze(1)), dim=1)
            generated_tokens.append(next_ids)
            for stop_id in stop_ids:
                finished = finished | (next_ids == stop_id)
            logits, state = model.step(next_ids, state, memory_vectors, memory_mask)
            if bool(finished.all()):
                break
        if return_metadata:
            return generated, {"generated_tokens": len(generated_tokens), "finished": finished.tolist()}
        return generated
    finally:
        model.train(was_training)
