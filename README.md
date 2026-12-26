# NovaBrain

**An experimental AI research platform exploring recurrent language models, associative memory, and modular cognitive systems.**

NovaBrain brings two complementary research tracks into one repository: **NovaBrain-X**, a recurrent and associative neural language-model prototype, and **NovaBrainNext**, a collection of modular cognitive-system experiments. The project focuses on inspectable components, reproducible experiments, and careful reporting rather than production-ready or frontier-model claims.

> **Project status:** Experimental research software. The neural and cognitive packages are maintained as separate tracks; this repository does not claim to provide a single, production-ready end-to-end agent. Training datasets and model checkpoints are not included.

## Research tracks

### NovaBrain-X — neural language-model prototype

The PyTorch-based neural core explores selective recurrent state, causal temporal mixing, and associative binding. Its core model is designed without Transformer self-attention or mixture-of-experts routing. The package also includes training and evaluation utilities, incremental generation, a command-line interface, and separate memory, reasoning, and permissioned-tool components.

### NovaBrainNext — cognitive-system experiments

An independent set of experiments covering recurrent model cells, working and long-term memory, planning, learned world models, continual learning, and permissioned agents. These modules are research components, not a claim that every capability is integrated into one runtime.

## Get started

Use Python 3.10 or newer. Install a PyTorch build suitable for your machine using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining Python dependencies:

```bash
python -m pip install numpy pyyaml psutil pytest
```

Run commands from the repository root:

```bash
# Show available NovaBrain-X commands
python -m novabrain_x --help

# Inspect the pilot model configuration and parameter count
python -m novabrain_x inspect --config configs/pilot_20m.yaml

# Run a small CPU benchmark
python -m novabrain_x benchmark --config configs/pilot_20m.yaml --batch-size 1 --seq-len 32 --iters 1 --warmup 0
```

Training requires a prepared tokenized dataset. The example configurations expect data under `data/pilot_bpe`, which is intentionally not bundled in this repository; prepare your own dataset and update the configuration before training.

## Repository map

| Path | Purpose |
| --- | --- |
| `novabrain_x/` | Neural model, training, evaluation, generation, memory, reasoning, and tools |
| `novabrain_next/` | Cognitive architecture and learning experiments |
| `configs/` | Pilot and larger-model YAML configurations |
| `experiments/` | Experiment configuration, training log, and report |
| `tests/` | Neural-engine and cognitive-track tests |
| `docs/` | Organization, compatibility, validation, and Phase 4 research reports |
| `colab/` | Evaluation notebook |

## Testing

Run the repository test suites with:

```bash
python -m pytest tests/root tests/novabrain_next -q
```

Some retained tests still assume legacy repository paths or experiment fixtures that are not present in this snapshot, so the full suite may report failures unrelated to the runnable CLI checks above.

## Documentation and results

- [Final unification and cleanup report](FINAL_UNIFICATION_AND_CLEANUP_REPORT.md)
- [Import compatibility audit](docs/IMPORT_COMPATIBILITY_REPORT.md)
- [Post-organization validation report](docs/POST_ORGANIZATION_VALIDATION_REPORT.md)
- [Phase 4 final report](docs/phase4/PHASE4_FINAL_REPORT.md)
- [20M SimpleWiki experiment report](experiments/novabrain_x_simplewiki_20m/final_report.md)
- [20M evaluation notebook](colab/novabrain_x_20m_eval.ipynb)

Experiment reports describe their own datasets, training budgets, and limitations. Treat measured results as specific to those protocols; they are not general performance guarantees.

## Scope and limitations

- This is a research codebase, not a hosted service or production-ready AI assistant.
- No pretrained model weights or training corpus are distributed here.
- The 20M and 100M YAML files are configurations; a configuration is not evidence that a model has been fully trained or benchmarked.
- Reproduce results with the associated experiment report and record hardware, data, and training settings when sharing new measurements.

## Contributing

Focused issues and pull requests are welcome. For experiments, include the exact configuration, dataset provenance, execution environment, and evaluation procedure so results can be interpreted and reproduced.
