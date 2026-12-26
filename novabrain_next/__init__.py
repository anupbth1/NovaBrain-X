"""NovaBrainNext: compact, experimentally evaluated cognitive architecture.

This package is intentionally isolated from the original ``novabrain_x`` package.
Every capability lives in its own module with a measurable benchmark; see the
top-level ``NOVABRAIN_NEXT_*.md`` documents for design and evidence.
"""

from .core import (
    DeltaAssociativeCell,
    GRUCellWrapper,
    HybridAssociativeCell,
    RecurrentLM,
    SelectiveMultiScaleCell,
    count_parameters,
)

__all__ = [
    "DeltaAssociativeCell",
    "GRUCellWrapper",
    "HybridAssociativeCell",
    "RecurrentLM",
    "SelectiveMultiScaleCell",
    "count_parameters",
]
__version__ = "0.1.0"
