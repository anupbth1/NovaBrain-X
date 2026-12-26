"""External, non-parametric long-term memory (separate from model weights)."""

from .embedding import (  # noqa: F401
    HashedNgramEmbedder,
    content_tokens,
    lexical_coverage,
    normalize_text,
)
from .store import (  # noqa: F401
    MemoryBackend,
    MemoryRecord,
    SQLiteMemoryStore,
    SearchHit,
)

__all__ = [
    "HashedNgramEmbedder",
    "content_tokens",
    "lexical_coverage",
    "normalize_text",
    "MemoryBackend",
    "MemoryRecord",
    "SQLiteMemoryStore",
    "SearchHit",
]
