from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novabrain_x import ModelConfig, NovaBrainX  # noqa: E402
from novabrain_x.tokenizer import ByteTokenizer  # noqa: E402
from novabrain_x.training.data import (  # noqa: E402
    deduplicate_and_split,
    prepare_packed_dataset,
)


@pytest.fixture(autouse=True)
def _deterministic_seed():
    torch.manual_seed(0)
    yield


@pytest.fixture
def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        d_model=16,
        n_blocks=2,
        ffn_hidden=32,
        conv_kernel=3,
        dilations=(1, 2),
        state_decay_rank=4,
        refine_hidden=24,
        reasoning_steps=2,
        max_reasoning_steps=3,
        memory_dim=8,
        max_position_embeddings=64,
    )


@pytest.fixture
def tiny_model(tiny_cfg) -> NovaBrainX:
    return NovaBrainX(tiny_cfg)


@pytest.fixture
def tiny_packed_data(tmp_path: Path):
    """Small deterministic packed dataset (byte tokenizer, 260 vocab)."""
    docs = []
    for i in range(60):
        words = [
            "amber", "otter", "quiet", "harbor", "lantern", "bridge", "forest", "garden", "river", "meadow",
            "clockmaker", "notebook", "compass", "signal", "morning", "evening", "window", "basket", "silver", "kettle",
        ]
        text = f"Document {i}: " + " ".join(words[(i + j) % len(words)] for j in range(18 + (i % 7))) + "."
        docs.append({"id": f"doc_{i}", "text": text})
    split = deduplicate_and_split(docs, val_fraction=0.2, test_fraction=0.05, seed=123)
    out = tmp_path / "packed"
    tokenizer = ByteTokenizer()
    manifest = prepare_packed_dataset(split.train, split.val, tokenizer, out, test_docs=split.test, seed=123)
    assert manifest["leakage"]["ok"]
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
