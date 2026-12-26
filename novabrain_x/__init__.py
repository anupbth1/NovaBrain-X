"""NovaBrain-X: an experimental low-compute recurrent / associative LM.

The neural core (``NovabrainX``) contains **no Transformer self-attention** and
**no MoE / expert routing**.  Deterministic orchestration (external memory,
planner/verifier/retry controller, tools) lives in separate subpackages.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import AUX_NAMES, ModelConfig, TrainConfig, load_config, save_configs  # noqa: F401
from .model import ModelState, NovaBrainX, NovaBrainXOutput  # noqa: F401

__all__ = [
    "__version__",
    "AUX_NAMES",
    "ModelConfig",
    "TrainConfig",
    "load_config",
    "save_configs",
    "NovaBrainX",
    "NovaBrainXOutput",
    "ModelState",
]
