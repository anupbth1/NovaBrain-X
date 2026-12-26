"""Configuration dataclasses and YAML loading for NovaBrain-X.

All hyper-parameters are explicit.  Unknown YAML keys are rejected so a typo
cannot silently fall back to a default configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Optional auxiliary objectives.  Every weight defaults to 0.0: the heads and
# losses exist and are unit-tested, but they are NOT active by default because
# none of them has been validated at scale.
AUX_NAMES: tuple[str, ...] = (
    "state_pred",
    "assoc",
    "retrieval",
    "planner",
    "verification",
    "tool_use",
)


def _default_aux_weights() -> dict[str, float]:
    return {name: 0.0 for name in AUX_NAMES}


@dataclass
class ModelConfig:
    """Architecture configuration of the NovaBrain-X neural core.

    There is no absolute positional embedding table.  The architecture is
    position-free (local causal convolutions + input-dependent recurrences),
    so the same weights can process sequences longer than those seen during
    training (e.g. train at 512, extend to 2048) subject to memory.
    ``max_position_embeddings`` is only a generation guard-rail.
    """

    vocab_size: int = 32000
    d_model: int = 512
    n_blocks: int = 12
    ffn_hidden: int = 2048
    conv_kernel: int = 5
    dilations: tuple[int, ...] = (1, 2, 4)
    state_decay_rank: int = 32
    refine_hidden: int = 1024
    reasoning_steps: int = 2
    max_reasoning_steps: int = 4
    halt_threshold: float = 0.9
    ponder_cost_weight: float = 0.001
    dropout: float = 0.0
    rms_eps: float = 1e-6
    tie_embeddings: bool = True
    use_memory_interface: bool = True
    memory_dim: int = 128
    use_aux_heads: bool = True
    aux_weights: dict[str, float] = field(default_factory=_default_aux_weights)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    max_position_embeddings: int = 2048

    def __post_init__(self) -> None:
        if isinstance(self.dilations, list):
            self.dilations = tuple(int(d) for d in self.dilations)
        if isinstance(self.dilations, int):
            self.dilations = (self.dilations,)
        if self.vocab_size < 8:
            raise ValueError("vocab_size must be >= 8")
        if self.d_model <= 0 or self.d_model % 2 != 0:
            raise ValueError("d_model must be a positive even integer (FFT binding)")
        if self.n_blocks <= 0:
            raise ValueError("n_blocks must be positive")
        if self.ffn_hidden <= 0 or self.refine_hidden <= 0:
            raise ValueError("ffn_hidden and refine_hidden must be positive")
        if self.conv_kernel < 1:
            raise ValueError("conv_kernel must be >= 1")
        if not self.dilations or any(d < 1 for d in self.dilations):
            raise ValueError("dilations must be a non-empty tuple of positive ints")
        if self.state_decay_rank <= 0:
            raise ValueError("state_decay_rank must be positive")
        if self.reasoning_steps < 1:
            raise ValueError("reasoning_steps must be >= 1")
        if self.max_reasoning_steps < self.reasoning_steps:
            raise ValueError("max_reasoning_steps must be >= reasoning_steps")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 < self.halt_threshold <= 1.0:
            raise ValueError("halt_threshold must be in (0, 1]")
        if self.ponder_cost_weight < 0.0:
            raise ValueError("ponder_cost_weight must be >= 0")
        if self.memory_dim <= 0:
            raise ValueError("memory_dim must be positive")
        if self.max_position_embeddings < 2:
            raise ValueError("max_position_embeddings must be >= 2")

        merged = _default_aux_weights()
        unknown = set(self.aux_weights) - set(AUX_NAMES)
        if unknown:
            raise ValueError(f"unknown auxiliary objective(s): {sorted(unknown)}")
        for name, value in self.aux_weights.items():
            value = float(value)
            if value < 0.0:
                raise ValueError(f"aux weight '{name}' must be >= 0")
            merged[name] = value
        self.aux_weights = merged

        for token_name in ("pad_token_id", "bos_token_id", "eos_token_id"):
            token_id = int(getattr(self, token_name))
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"{token_name}={token_id} outside vocabulary")
            setattr(self, token_name, token_id)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dilations"] = list(self.dilations)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(**dict(data))


@dataclass
class TrainConfig:
    """Training / optimisation configuration (CPU and CUDA)."""

    data_dir: str = ""
    train_bin: str = ""
    val_bin: str = ""
    seq_len: int = 512
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 100
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 10
    scheduler: str = "cosine"
    mixed_precision: str = "none"  # none | auto | bf16 | fp16
    device: str = "auto"  # auto | cpu | cuda
    seed: int = 42
    eval_interval: int = 50
    eval_batches: int = 4
    log_interval: int = 10
    save_interval: int = 50
    out_dir: str = "checkpoints/run"
    resume: str = ""  # "" = fresh, "auto" = latest.pt in out_dir, or path
    num_threads: int = 0
    aux_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        if self.batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("batch_size and grad_accum_steps must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.lr <= 0.0 or self.weight_decay < 0.0 or self.grad_clip < 0.0:
            raise ValueError("invalid optimisation hyper-parameter")
        if self.scheduler not in ("cosine", "linear", "constant"):
            raise ValueError(f"unknown scheduler: {self.scheduler}")
        if self.mixed_precision not in ("none", "auto", "bf16", "fp16"):
            raise ValueError(f"unknown mixed_precision: {self.mixed_precision}")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"unknown device: {self.device}")
        if self.eval_interval < 1 or self.save_interval < 1 or self.log_interval < 1:
            raise ValueError("interval settings must be >= 1")
        if self.eval_batches < 1:
            raise ValueError("eval_batches must be >= 1")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps]")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        unknown = set(self.aux_weights) - set(AUX_NAMES)
        if unknown:
            raise ValueError(f"unknown auxiliary objective(s): {sorted(unknown)}")
        self.aux_weights = {k: float(v) for k, v in self.aux_weights.items()}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    """Load a YAML config file with ``model:`` and ``training:`` sections."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping: {path}")
    unknown_sections = set(raw) - {"model", "training"}
    if unknown_sections:
        raise ValueError(f"unknown config section(s): {sorted(unknown_sections)}")
    model_data = dict(raw.get("model") or {})
    train_data = dict(raw.get("training") or {})
    if "aux_weights" in train_data:
        merged = dict(model_data.get("aux_weights") or {})
        merged.update(train_data.pop("aux_weights") or {})
        model_data["aux_weights"] = merged
    model_cfg = ModelConfig.from_dict(model_data)
    train_cfg = TrainConfig(**train_data)
    return model_cfg, train_cfg


def save_configs(path: str | Path, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_cfg.to_dict(),
        "training": {k: v for k, v in train_cfg.to_dict().items() if k != "aux_weights"},
    }
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
