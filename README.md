# NovaBrain

**Unified Dual-Engine AI Research Platform**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/release/python-3100-rc1/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub stars](https://img.shields.io/github/stars/anupbth1/NovaBrain-X.svg?style=social)](https://github.com/anupbth1/NovaBrain-X)
[![GitHub forks](https://img.shields.io/github/forks/anupbth1/NovaBrain-X.svg?style=social)](https://github.com/anupbth1/NovaBrain-X)

---

## 📡 Quick Links

- [Documentation](docs/) — Organization, compatibility, and research reports
- [Import Compatibility Audit](docs/IMPORT_COMPATIBILITY_REPORT.md)
- [Final Unification Report](FINAL_UNIFICATION_AND_CLEANUP_REPORT.md)
- [Colab Evaluation Notebook](colab/novabrain_x_20m_eval.ipynb)
- [GitHub Repository](https://github.com/anupbth1/NovaBrain-X)

---

## 🧠 Project Overview

NovaBrain is an **open-source research platform** combining two complementary AI engine architectures under a single monorepo:

| Engine | Focus | Files |
|--------|-------|-------|
| **NovaBrain-X** | Neural language-model prototype | 73 Python source files |
| **NovaBrainNext** | Cognitive-system experiments | Modular cognitive architecture |

**Key Philosophy:** Inspectable components, reproducible experiments, and careful reporting. This is **not** a production-ready AI assistant, nor does it claim frontier-model performance. No pretrained weights or training datasets are distributed.

---

## 🔧 Quick Start

### Prerequisites

- Python **3.10+**
- PyTorch installation suitable for your platform — [official PyTorch instructions](https://pytorch.org/get-started/locally/)
- Optional: `psutil` for memory-aware operations

### Installation

```bash
# Install from this repository
python -m pip install -e .

# Or install core dependencies manually
python -m pip install numpy pyyaml pytest
```

### Basic Usage

```bash
# Show available NovaBrain-X commands
python -m novabrain_x --help

# Inspect pilot model configuration
python -m novabrain_x inspect --config configs/pilot_20m.yaml

# Run small CPU benchmark
python -m novabrain_x benchmark --config configs/pilot_20m.yaml \
  --batch-size 1 --seq-len 32 --iters 1 --warmup 0
```

---

## 📦 Repository Structure

```text
NovaBrain/
├── novabrain_x/        # Neural language-model prototype
│   ├── model.py        # Core recurrent language model
│   ├── config.py       # YAML configuration schemas
│   ├── tokenizer.json  # BPE tokenizer (vocab_size=2048)
│   ├── generation.py   # Incremental text generation
│   ├── training/       # Training utilities
│   ├── evaluation/     # Benchmarking and comparison
│   ├── memory/         # Memory system implementations
│   ├── reasoning/      # Question answering and reasoning
│   ├── tools/          # Utility modules (calculator, web search, sandbox)
│   └── ...
├── novabrain_next/     # Cognitive-system experiments
│   ├── agent.py        # Permissioned agent architecture
│   ├── core.py         # Recurrent language model core
│   ├── memory.py       # Working and long-term memory
│   ├── planning.py     # Planning and action selection
│   ├── world_model.py  # Learned world model
│   ├── tasks.py        # Task definitions
│   └── ...
├── configs/            # YAML configurations (pilot_20m.yaml, novabrain_x_100m.yaml)
├── experiments/        # Experiment metadata and logs
├── docs/               # Research reports and documentation
├── tests/              # Test suites (neural and cognitive tracks)
├── tokenizer.json      # Shared BPE tokenizer
├── pyproject.toml      # Package configuration
├── .gitignore          # Exclusion patterns (checkpoints, caches, datasets)
└── colab/              # Google Colab evaluation notebook
```

---

## 📚 Documentation

Included docs (Phase 1–4.6 research reports):

- [Final Unification and Cleanup Report](FINAL_UNIFICATION_AND_CLEANUP_REPORT.md)
- [Import Compatibility Audit](docs/IMPORT_COMPATIBILITY_REPORT.md)
- [Post-Organization Validation Report](docs/POST_ORGANIZATION_VALIDATION_REPORT.md)
- [Phase 4 Final Report](docs/phase4/PHASE4_FINAL_REPORT.md)
- [20M SimpleWiki Experiment Report](experiments/novabrain_x_simplewiki_20m/final_report.md)
- [Colab Evaluation Notebook](colab/novabrain_x_20m_eval.ipynb)

---

## ⚠️ Scope & Limitations

**This is a research codebase only:**

- ❌ Not a hosted service or production AI assistant
- ❌ No pretrained model weights distributed
- ❌ No training datasets included (prepare your own)
- ❌ Configurations ≠ evidence of trained models
- ⚠️ Results specific to published protocols; not general performance guarantees

**Supported use cases:**

- ✅ Inspectable neural/cognitive component research
- ✅ Reproducible experiment protocols
- ✅ Modular architecture exploration
- ✅ Educational and evaluation purposes

---

## 🧪 Testing

```bash
# Run test suites
python -m pytest tests/root tests/novabrain_next -q
```

*Note: Some retained tests assume legacy paths or fixtures not present in this snapshot. Report results with exact configuration, dataset provenance, and execution environment.*

---

## 🤝 Contributing

Issues and pull requests are welcome. When submitting experiments, include:

1. Exact configuration used
2. Dataset provenance and preprocessing
3. Execution environment (OS, Python version, PyTorch version)
4. Evaluation procedure and metrics
5. Reproducible results with associated reports

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for full terms.

---

## 📬 Contact & Repository

- **GitHub:** [anupbth1/NovaBrain-X](https://github.com/anupbth1/NovaBrain-X)
- **Source:** `C:\project16\NovaBrain`
- **Research Platform:** Unified dual-engine AI architecture

---

*This project is maintained as a curated monorepo consolidating NovaBrain-X and NovaBrainNext source code, documentation, and tests. Original project directories at `C:\project16\novabrain_x/` and `C:\project16\NovaBrainNext/` remain completely untouched.*