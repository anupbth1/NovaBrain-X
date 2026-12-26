# NovaBrain Unified

## Project Structure

- `novabrain_x/`: Neural Engine (architecture, tokenizer, training, inference, generation, evaluation)
- `novabrain_next/`: Cognitive Engine (memory, reasoning, planning, world model, continual learning, agent)
- `integration/`: Integration layer connecting both engines
- `experiments/`: Experiment configurations and results
- `tests/`: Test suites
- `configs/`: Configuration YAML files
- `scripts/`: Utility scripts
- `docs/`: Research papers and documentation
- `colab/`: Colab evaluation notebooks
- `README.md`: This file

## Important Notes

- Model checkpoints (.pt, .pth, .ckpt) are excluded from Git
- Large raw datasets are excluded from Git
- Git LFS recommended for model weights
- See .gitignore for full exclusion list

## Included Documentation

The following documentation is included in the monorepo:

### Architecture and Design
- docs/ARCHITECTURE.md - NovaBrain neural architecture
- docs/AUDIT.md - System audit report
- docs/BENCHMARKS.md - Benchmark results
- docs/LIMITATIONS.md - Known limitations

### Phase 1–4.6 Research Documents
- docs/phase4_1/ – Phase 1 completion reports and evidence
- docs/phase4_2/ – Phase 2 methodology and results
- docs/phase4_3/ – Phase 3 integration reports
- docs/phase4_4/ – Phase 4 framework documents
- docs/phase4_6/ – Phase 6 adversarial analysis

### Experiment and Configuration
- docs/experiments/novabrain_x_simplewiki_20m/final_report.md – Experiment final report
- docs/configs/pilot_20m.yaml – Pilot configuration
- docs/configs/novabrain_x_100m.yaml – 100M configuration

### Governance and Process
- docs/EMPTY_DIRECTORY_CLEANUP_REPORT.md – Directory cleanup audit
- docs/POST_ORGANIZATION_LAYOUT_AUDIT.md – Layout audit
- docs/POST_ORGANIZATION_VALIDATION_REPORT.md – Validation report

### Research Papers and Reports (original locations preserved)
- Original Phase 1–4.6 documents remain at C:\project16\NovaBrainNext\docs\
- C:\project16\NovaBrainNext\registry.json – Experiment registry
- C:\project16\NovaBrainNext\baseline\NovaBrainX_source_snapshot.zip – Source snapshot

### Important Notes
- Checkpoint files (.pt, .pth, .ckpt, .safetensors) are excluded from Git
- Large raw datasets are excluded from Git
- See .gitignore for complete exclusion list
- Original project directories remain untouched at C:\project16\novabrain_x/ and C:\project16\NovaBrainNext/

