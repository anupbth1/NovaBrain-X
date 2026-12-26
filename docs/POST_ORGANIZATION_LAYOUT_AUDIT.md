# NovaBrain-X + NovaBrainNext — Post-Organization Layout Audit

## Actual Project Directory Ownership

### Root Level (`C:\project16`)

| Directory | Contents | Key Files |
|-----------|----------|-----------|
| `novabrain_x/` | NovaBrain-X source directory (19 .py files) | `__init__.py`, `model.py`, `config.py`, `tokenizer.py`, `generation.py` |
| `NovaBrainNext/` | NovaBrainNext package | `novabrain_next/`, `novabrain_x_inspect/`, `experiments/`, `colab_eval/`, `checkpoints/`, `artifacts/`, `data/`, `configs/`, `scripts/`, `tests/`, `docs/` |
| `data/` | Project data directories | `pilot_bpe/`, `raw/`, `simplewiki_32k/`, `compare_byte/`, `diverse_32k/`, `tokenizers/`, `synthetic/`, `clean/` |
| `configs/` | Configuration files | 5 files |
| `scripts/` | Utility scripts | 12 .py files |
| `tests/` | Test directories | 8 .py files (conftest.py + 7 test files) |
| `checkpoints/` | Checkpoint storage | pilot_20m/, tiny_smoke/ |
| `artifacts/` | Experiment artifacts | Phase 2 and Phase 2.4 subdirectories |
| `docs/` | Documentation | phase4 subdirectories, architecture, etc. |
| `experiments/` | Experiment directories | pilot_20m_checkpoint.pt, novabrain_x_simplewiki_20m/ |

### `C:\project16\novabrain_x/`

**Actual role**: Root-level NovaBrain-X source code directory.

**Contents**:
- `19 .py files` including `model.py`, `config.py`, `tokenizer.py`, `generation.py`
- Subdirectories: `associative_engine/`, `baselines/`, `cli/`, `core/`, `evaluation/`, `memory/`, `reasoning/`, `state_engine/`, `temporal_engine/`, `tools/`, `training/`, `utils/`
- `__init__.py` (725 bytes) — provides package entry point
- `pyproject.toml` (688 bytes) — package configuration
- `requirements.txt` (102 bytes) — dependencies

**Import structure**:
- `from novabrain_x import model` — works from root with sys.path
- `from novabrain_x.model import NovaBrainX` — works
- `from novabrain_x import config` — works
- `from novabrain_x import tokenizer` — works

### `C:\project16\NovaBrainNext\novabrain_next/`

**Actual role**: NovaBrainNext core package (5 .py files: agent.py, continual_learning.py, core.py, env.py, memory.py).

**Contents**:
- `__init__.py` (664 bytes) — package entry point
- `agent.py` (27137 bytes) — agent framework
- `continual_learning.py` (13415 bytes) — continual learning support
- `core.py` (12145 bytes) — core functionality
- `env.py` (10117 bytes) — environment utilities
- `memory.py` (35394 bytes) — memory systems
- `planning.py` (19561 bytes) — planning module
- `tasks.py` (4164 bytes) — task definitions
- `world_model.py` (26112 bytes) — world model implementation

**Import structure**:
- `import novabrain_next` — works fresh Python process
- `from novabrain_next import core` — works
- `from novabrain_next import agent` — works

### `C:\project16\NovaBrainNext\novabrain_x_inspect/`

**Actual role**: Inspected/doc-source directory for NovaBrain-X. Contains NO source files directly — all source is under `novabrain_x_inspect/novabrain_x/`.

**Contents**:
- `README.md` (6600 bytes) — project overview
- `audit_report.md` (32663 bytes) — audit report
- `configs/` — YAML config files (pilot_20m.yaml, novabrain_x_100m.yaml, tiny_compare.yaml, tiny_test.yaml)
- `docs/` — organized documentation: architecture/, benchmarks/, limitations/, phase2_baseline/, phase2_tokenizer/, plan/, progress/, research/, training/
- `novabrain_x/` — **actual NovaBrain-X source** (19 .py files including model.py, config.py, tokenizer.py)
- `pyproject.toml` (688 bytes)
- `requirements.txt` (102 bytes)
- `scripts/` — 10 utility scripts
- `tests/` — 8 test files (conftest.py, test_cli_eval.py, test_memory_tools.py, test_model_core.py, test_phase2_data.py, test_reasoning.py, test_training.py)

**Key finding**: `novabrain_x_inspect` was described as containing source code, but actual source is in the nested `novabrain_x/` subdirectory. The outer directory contains docs, configs, and tests.

### `C:\project16\NovaBrainNext\novabrain_x_inspect\novabrain_x/`

**Actual role**: The real NovaBrain-X source code inside the inspect directory (19 .py files matching the root `novabrain_x/`).

**Contents** (same 19 .py files as root novabrain_x):
- `model.py` — NovaBrain-X neural core
- `config.py` — Configuration dataclasses
- `tokenizer.py` — BPE tokenizer
- `generation.py` — Text generation
- `associative_engine/` — Holographic and other modules
- `baselines/` — GRU and transformer baselines
- `cli/` — CLI main.py and init
- `core/` — block.py, memory_interface.py, norms.py, refinement.py, scan.py
- `evaluation/` — benchmark.py, compare.py, lm_eval.py, memory_eval.py
- `generation.py`
- `memory/` — embedding.py, store.py
- `reasoning/` — controller.py, planner.py, types.py, understand.py, verifier.py
- `state_engine/` — selective_state.py
- `tools/` — base.py, calculator.py, python_sandbox.py, terminal.py, web_search.py
- `training/` — auxiliary.py, checkpoint.py, data.py, ingect.py, trainer.py
- `utils/` — report.py

**Import structure** (verified working):
- `from novabrain_x_inspect.novabrain_x import model` — works
- `from novabrain_x_inspect.novabrain_x.model import NovaBrainX` — works
- `from novabrain_x_inspect.novabrain_x import config` — works
- `from novabrain_x_inspect.novabrain_x import tokenizer` — works

### Root-Level Directories

#### `data/`
- `pilot_bpe/` — manifest.json, train.bin (386892 bytes), val.bin (35992 bytes), test.bin (9160 bytes), tokenizer.json (vocab_size=2048)
- `raw/` — empty
- `simplewiki_32k/` — train.bin (19483072 bytes), val.bin (1804428 bytes), test.bin (404084 bytes), manifest.json
- `compare_byte/` — manifest.json, train.bin (241044 bytes), test.bin (19332 bytes), val.bin (61472 bytes)
- `diverse_32k/` — manifest.json, train.bin (3006356 bytes), test.bin (80932 bytes), val.bin (335492 bytes)
- `tokenizers/` — byte.json (91 bytes), pilot_bpe.json (58332 bytes), simplewiki_bpe32k.json, synthetic_bpe32k.json
- `synthetic/` — corpus JSONL files
- `clean/` — pilot_corpus_ingested.jsonl

#### `configs/`
- 5 configuration files (no .py files)

#### `scripts/`
- 12 .py files: benchmark_cpu_step.py, check_packed_leakage.py, dataset_stats.py, extract_wikipedia.py, generate_data.py, plus 6 more

#### `tests/`
- 8 .py files: conftest.py, test_cli_eval.py, test_memory_tools.py, test_model_core.py, test_phase2_data.py, test_reasoning.py, test_training.py
- Plus __pycache__

#### `checkpoints/`
- `pilot_20m/` — pilot repro checkpoints
- `tiny_smoke/` — tiny smoke checkpoints

#### `artifacts/`
- Phase 2 subdirectories: compare_byte, diverse_32k, simplewiki, tiny_byte, tokenizers, smoke
- Phase 2.4 subdirectories: phase2_4, phase2_4_1, phase2_4_2, phase2_4_2_1, phase2_4_2_2, phase2_4_2_4, phase2_4_2_4_1

#### `docs/`
- Phase 4 subdirectories: 1_ablations, 2_long_horizon, 3_memory_transfer, 4_world_model, 5_adversarial
- Architecture, benchmarks, limitations docs
- Various MD files

#### `experiments/`
- `pilot_20m_checkpoint.pt` — preserved baseline CharLM pilot (epoch 5, train_loss=0.9931, val_loss=3.9764)
- `novabrain_x_simplewiki_20m/` — trained experiment directory

#### `NovaBrainNext/colab_eval/`
- `novabrain_x_20m_eval.ipynb` — Colab evaluation notebook (12 cells)
- `novabrain_x_20m_eval_bundle.zip` — ZIP bundle for Drive upload

## Suspicious Path Investigation

**Path**: `NovaBrainNext/phase4/environments/__init__.py`

**Result**: This file does **NOT exist**. The path was likely a formatting artifact from a previous report, not an actual file in the project. No leading space or special character issue to investigate.

## Package `__init__.py` Status

All key packages have `__init__.py`:

| Package | `__init__.py` | Size |
|---------|--------------|------|
| `novabrain_x` (root) | ✅ Exists | 725 bytes |
| `novabrain_next` | ✅ Exists | 664 bytes |
| `novabrain_x_inspect/novabrain_x` | ✅ Exists | 725 bytes |

## Summary

The project has two main roots:
1. `C:\project16\novabrain_x/` — original NovaBrain-X source
2. `C:\project16\NovaBrainNext/` — NovaBrainNext package containing novabrain_x_inspect (which nests the actual novabrain_x source) plus novabrain_next core

All imports verified working. No circular imports. All `__init__.py` files in place. The `phase4/environments/__init__.py` suspicious path does not exist.