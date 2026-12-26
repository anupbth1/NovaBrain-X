"""NovaBrain-X neural core.

Data flow (training uses the fully parallel path; generation uses per-token
incremental state)::

    token ids [B, T]
      -> tied token embedding [B, T, D]
      -> causal-conv input stem (residual)                  [B, T, D]
      -> N_B CoreBlocks:
             x = x + sum_i sigmoid(gate_i) * Engine_i(RMSNorm(x))
             x = x + SwiGLU(RMSNorm(x))
         engines: State Update Engine, Causal Temporal Mixer, Holographic Binding
      -> final RMSNorm
      -> LatentRefiner (iterative refinement + per-position adaptive halting)
      -> optional MemoryFusionGate (external-memory conditioning)
      -> tied LM head -> logits [B, T, V]

There is NO Transformer self-attention, NO MoE, NO expert/token routing, and
no absolute positional embedding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from novabrain_x.associative_engine import BindingState
from novabrain_x.config import ModelConfig
from novabrain_x.core.block import CoreBlock, CoreBlockState
from novabrain_x.core.memory_interface import MemoryFusionGate
from novabrain_x.core.norms import RMSNorm
from novabrain_x.core.refinement import LatentRefiner
from novabrain_x.state_engine import SelectiveState
from novabrain_x.temporal_engine import CausalConv1d, CausalConvState
from novabrain_x.training.auxiliary import AuxiliaryHeads


@dataclass(slots=True)
class ModelState:
    """Complete incremental inference state (constant size per token)."""

    stem: CausalConvState
    blocks: tuple[CoreBlockState, ...]


@dataclass
class NovaBrainXOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    aux_losses: dict[str, torch.Tensor] = field(default_factory=dict)
    ponder_cost: torch.Tensor | None = None
    state: ModelState | None = None


class NovaBrainX(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if not isinstance(cfg, ModelConfig):
            raise TypeError("NovaBrainX expects a ModelConfig")
        self.cfg = cfg
        d = cfg.d_model

        self.embedding = nn.Embedding(cfg.vocab_size, d, padding_idx=cfg.pad_token_id)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[cfg.pad_token_id].zero_()

        self.stem_conv = CausalConv1d(d, kernel_size=4, dilation=1)
        self.blocks = nn.ModuleList([CoreBlock(cfg, layer_idx=i) for i in range(cfg.n_blocks)])
        self.final_norm = RMSNorm(d, cfg.rms_eps)
        self.refiner = LatentRefiner(
            d,
            cfg.refine_hidden,
            train_steps=cfg.reasoning_steps,
            max_steps=cfg.max_reasoning_steps,
            halt_threshold=cfg.halt_threshold,
            eps=cfg.rms_eps,
        )
        self.memory_gate = (
            MemoryFusionGate(d, cfg.memory_dim) if cfg.use_memory_interface else None
        )

        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        if cfg.tie_embeddings:
            # Weight tying: lm_head.weight and embedding.weight are the same Parameter.
            self.lm_head.weight = self.embedding.weight
        else:
            if cfg.pad_token_id < cfg.vocab_size:
                with torch.no_grad():
                    self.lm_head.weight[cfg.pad_token_id].zero_()

        self.aux_heads = AuxiliaryHeads(d) if cfg.use_aux_heads else None

    # ------------------------------------------------------------------
    # Parallel (training / full-sequence) path
    # ------------------------------------------------------------------
    def _encode(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (pre-memory hidden states, ponder cost or None)."""
        x = self.embedding(input_ids) * math.sqrt(self.cfg.d_model)
        x = x + self.stem_conv(F.silu(x))
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.refiner(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        memory_vectors: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        aux: dict | None = None,
    ) -> NovaBrainXOutput:
        """Causal forward pass.

        ``labels`` (optional) must be *already shifted* next-token targets with
        the same shape as ``input_ids``; positions equal to ``-100`` are ignored.
        """
        hidden, ponder_cost = self._encode(input_ids)
        if self.memory_gate is not None:
            hidden = self.memory_gate(hidden, memory_vectors, memory_mask)
        logits = self.lm_head(hidden)

        lm_loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            if bool((labels != -100).any()):
                lm_loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
            else:
                lm_loss = logits.sum() * 0.0

        raw_aux: dict[str, torch.Tensor] = {}
        aux_loss = None
        if self.aux_heads is not None and aux is not None:
            aux_loss, raw_aux = self.aux_heads(
                hidden,
                input_ids,
                aux,
                self.cfg.aux_weights,
                self.embedding.weight,
                pad_id=self.cfg.pad_token_id,
            )

        loss = None
        if lm_loss is not None or aux_loss is not None:
            loss = logits.new_zeros(())
            if lm_loss is not None:
                loss = loss + lm_loss
            if aux_loss is not None:
                loss = loss + aux_loss
            if self.training and ponder_cost is not None:
                loss = loss + self.cfg.ponder_cost_weight * ponder_cost.to(loss.dtype)

        return NovaBrainXOutput(
            logits=logits,
            loss=loss,
            lm_loss=lm_loss,
            aux_loss=aux_loss,
            aux_losses=raw_aux,
            ponder_cost=ponder_cost,
        )

    # ------------------------------------------------------------------
    # Incremental (inference) path
    # ------------------------------------------------------------------
    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> ModelState:
        params = next(self.parameters())
        device = params.device if device is None else torch.device(device)
        dtype = params.dtype if dtype is None else dtype
        return ModelState(
            stem=self.stem_conv.init_state(batch_size, device, dtype),
            blocks=tuple(block.init_state(batch_size, device, dtype) for block in self.blocks),
        )

    def reset_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> ModelState:
        """Return a fresh zero-initialised recurrent state (alias of ``init_state``)."""
        return self.init_state(batch_size, device=device, dtype=dtype)

    def step(
        self,
        token_ids: torch.Tensor,
        state: ModelState,
        memory_vectors: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ModelState]:
        """Consume one token per batch row and return logits for the next token.

        Always uses hard per-position halting (inference semantics), even if the
        module is in training mode.
        """
        if token_ids.ndim == 2:
            token_ids = token_ids[:, -1]
        if token_ids.ndim != 1:
            raise ValueError("step expects token ids with shape [B] or [B, 1]")
        x = self.embedding(token_ids) * math.sqrt(self.cfg.d_model)
        stem_out, new_stem = self.stem_conv.step(F.silu(x), state.stem)
        x = x + stem_out

        new_blocks = []
        for block, block_state in zip(self.blocks, state.blocks):
            x, new_block_state = block.step(x, block_state)
            new_blocks.append(new_block_state)

        x = self.final_norm(x)
        x = self.refiner.forward_hard(x.unsqueeze(1)).squeeze(1)
        if self.memory_gate is not None:
            x = self.memory_gate(x.unsqueeze(1), memory_vectors, memory_mask).squeeze(1)
        logits = self.lm_head(x)
        return logits, ModelState(stem=new_stem, blocks=tuple(new_blocks))

    def forward_incremental(
        self,
        input_ids: torch.Tensor,
        memory_vectors: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        state: ModelState | None = None,
        return_state: bool = False,
    ):
        """Process a sequence token-by-token with recurrent state (inference)."""
        batch, length = input_ids.shape
        if state is None:
            state = self.init_state(batch)
        outputs = []
        for t in range(length):
            logits_t, state = self.step(
                input_ids[:, t], state, memory_vectors, memory_mask
            )
            outputs.append(logits_t)
        logits = torch.stack(outputs, dim=1)
        if return_state:
            return logits, state
        return logits
