"""Comparison baselines ONLY -- deliberately outside the NovaBrain-X core.

* :class:`BaselineTransformerLM` uses causal self-attention
  (``F.scaled_dot_product_attention``) and learned positional embeddings.
* :class:`BaselineGRULM` uses a standard GRU.

Neither is imported by ``novabrain_x.model``, ``novabrain_x.core`` or the
engine subpackages.  They exist to compare against NovaBrain-X under equal
data and optimisation budgets (see ``novabrain_x.evaluation.compare``).
"""

from .gru import BaselineGRULM  # noqa: F401
from .transformer import BaselineOutput, BaselineTransformerLM  # noqa: F401

__all__ = ["BaselineTransformerLM", "BaselineGRULM", "BaselineOutput"]
