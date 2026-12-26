# Phase 4 Repository Organization Migration Map

## Overview

This map documents the old to new path migrations for the Phase 4 repository reorganization. All historical raw results are immutable and preserved at their original locations.

## Old → New Path Mappings

### Phase 4.1 Generalization

| Old Path | New Path | Status |
|----------|----------|--------|
| `docs/phase4_1/FINAL_PHASE4_1_FINAL_REPORT.md` | `docs/phase4/PHASE4_1_GENERALIZATION.md` | Migrated |
| `docs/phase4_1/aggregate_results.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/BUG_FIX_REPORT.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/COMPARATOR_RESULTS.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/FINAL_PHASE4_1_FINAL_REPORT.md` | `docs/phase4/PHASE4_1_GENERALIZATION.md` | (dual retention) |
| `docs/phase4_1/GENERALIZATION_TEST_PROTOCOL.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/INITIAL_AUDIT.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/replay_check.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/seed_audit.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_1/TEST_REPORT.md` | `docs/phase4/PHASE4_1_GENERALIZATION.md` | Migrated (section) |
| `docs/phase4_1/test_leakage.json` | `docs/phase4/common/` | Preserved (old path) |

### Phase 4.2 Long-Horizon Reasoning

| Old Path | New Path | Status |
|----------|----------|--------|
| `docs/phase4_2/ANTI_GAMING_AUDIT.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/CONDITION_RESOLUTION_REPORT.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/FINAL_PHASE4_2_REPORT.md` | `docs/phase4/PHASE4_2_LONG_HORIZON.md` | Migrated |
| `docs/phase4_2/HORIZON_COMPATIBILITY_MATRIX.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/INITIAL_AUDIT.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/LONG_HORIZON_SCENARIOS.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/METRICS_AND_STATISTICS.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/AGGREGATE_RESULTS.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/PHASE4_2_ANTI_GAMING_AUDIT.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/PHASE4_2_DESIGN.md` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/PHASE4_2_INVARIANT_AUDIT.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2/TEST_REPORT.md` | `docs/phase4/PHASE4_2_LONG_HORIZON.md` | Migrated (section) |
| `phase4_2/tests/test_*.py` | `tests/phase4/` | Moved (test discovery) |

### Phase 4.3 Memory Transfer

| Old Path | New Path | Status |
|----------|----------|--------|
| `docs/phase4_3/FINAL_PHASE4_3_REPORT.md` | `docs/phase4/PHASE4_3_MEMORY_TRANSFER.md` | Migrated |
| `docs/phase4_3/AGGREGATE_RESULTS.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_3/TRANSFER_RESULTS.md` | `docs/phase4/PHASE4_3_MEMORY_TRANSFER.md` | Migrated |
| `docs/phase4_3/TEST_REPORT.md` | `docs/phase4/PHASE4_3_MEMORY_TRANSFER.md` | Migrated (section) |
| `docs/phase4_3/RAW_RESULTS.jsonl` | `docs/phase4/common/` | Preserved (old path) (immutable) |
| `phase4_3/experiment.py` | `phase4_3/experiment.py` | Preserved (fix already applied) |
| `docs/phase4_3/POLICY_INTEGRATION_REPORT.md` | `docs/phase4/common/` | Preserved (old path) |

### Phase 4.4 World Model Reliability

| Old Path | New Path | Status |
|----------|----------|--------|
| `docs/phase4_2_4_2/PHASE4_2_4_2_INVARIANT_AUDIT.json` | `docs/phase4/common/` | Preserved (old path) |
| `docs/phase4_2_4_2/world_model.py` | `phase4/world_model/` | Moved (if needed for package compat) |
| `docs/phase4_2_4_2/evidence/` | `docs/phase4/evidence/` | Moved (if needed) |

### Phase 4.5 Safe Self-Improvement

| Old Path | New Path | Status |
|----------|----------|--------|
| `phase4_2_4_1/ tests/ test_*.py` | `tests/phase4/` | Moved (test discovery) |
| `phase4_2_4_1/ evidence/` | `docs/phase4/evidence/` | Moved (if needed) |

### Phase 4.6 Adversarial Robustness

| Old Path | New Path | Status |
|----------|----------|--------|
| `phase4_2_4_2/ tests/ test_*.py` | `tests/phase4/` | Moved (test discovery) |

## Common Preserved Files

All historical raw results and documentation not explicitly moved are preserved at their original locations under `docs/phase4_common/` or the original `phase4_*/` directories. No files are deleted.

### Immutable Files (never move)
- `NovaBrainNext/baseline/` — pre-Next snapshot and protection baseline
- `NovaBrainNext/verify_compat_report.json` — compatibility verification
- `NovaBrainNext/experiments/registry.json` — experiment registry (original 6 entries untouched)
- `NovaBrainNext/phase4_1/RAW_RESULTS.jsonl` — 40 episode records (Phase 4.3)
- `NovaBrainNext/phase4_2/AGGREGATE_RESULTS.json` — Phase 4.2 aggregates
- `NovaBrainNext/phase4_3/RAW_RESULTS.jsonl` — 40 episode records (Phase 4.3)
- `NovaBrainNext/docs/phase4_1/FINAL_PHASE4_1_FINAL_REPORT.md` — Phase 4.1 report
- `NovaBrainNext/docs/phase4_2/FINAL_PHASE4_2_REPORT.md` — Phase 4.2 report
- `NovaBrainNext/docs/phase4_3/FINAL_PHASE4_3_REPORT.md` — Phase 4.3 report
- `NovaBrainNext/docs/phase4_3/TRANSFER_RESULTS.md` — Transfer results
- `NovaBrainNext/docs/phase4_3/AGGREGATE_RESULTS.json` — Phase 4.3 aggregates
- `NovaBrainNext/docs/phase4_3/TEST_REPORT.md` — Phase 4.3 test report

## Canonical Entry Points

After migration, the canonical experiment entry points are:

- Phase 4.1: `docs/phase4/PHASE4_1_GENERALIZATION.md`
- Phase 4.2: `docs/phase4/PHASE4_2_LONG_HORIZON.md`
- Phase 4.3: `docs/phase4/PHASE4_3_MEMORY_TRANSFER.md`
- Phase 4.4: `docs/phase4/PHASE4_4_WORLD_MODEL.md`
- Phase 4.5: `docs/phase4/PHASE4_5_SAFE_IMPROVEMENT.md`
- Phase 4.6: `docs/phase4/PHASE4_6_ADVERSARIAL.md`

## Old-Path to New-Path Migration Commands

```bash
# Move Phase 4.1 generalization report
mv NovaBrainNext/docs/phase4_1/FINAL_PHASE4_1_FINAL_REPORT.md NovaBrainNext/docs/phase4/PHASE4_1_GENERALIZATION.md

# Move Phase 4.2 long-horizon report
mv NovaBrainNext/docs/phase4_2/FINAL_PHASE4_2_REPORT.md NovaBrainNext/docs/phase4/PHASE4_2_LONG_HORIZON.md

# Move Phase 4.3 memory transfer report
mv NovaBrainNext/docs/phase4_3/FINAL_PHASE4_3_REPORT.md NovaBrainNext/docs/phase4/PHASE4_3_MEMORY_TRANSFER.md

# Move Phase 4.4 world model results (create first)
mkdir -p NovaBrainNext/docs/phase4_4/
# (world model results created via experiment execution)

# Move TEST_REPORT sections to new phase docs
# (integration step, see INTEGRATION guide)

# Keep all original phase4_* directories intact for immutability
# New experiments go in phase4/ subdirectories
```

## Old-Path to New-Path Migration Checklist

- [ ] Preserve all original phase4_* directory contents (immutable)
- [ ] Create new phase4/ subdirectories for active work
- [ ] Move finished-phase docs to docs/phase4/ with new organization
- [ ] Update import paths in all Python files
- [ ] Update CLI commands and test discovery configuration
- [ ] Update documentation links in all files
- [ ] Verify all moved modules still import correctly
- [ ] Keep one canonical entry point for each experiment
- [ ] Maintain complete old-path to new-path migration map
- [ ] Verify all moved modules still import correctly
- [ ] Keep debug scripts in archive until purpose understood
- [ ] Do not delete duplicate implementations until compatibility verified