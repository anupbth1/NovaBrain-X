# Phase 4.2 — Initial Audit

**Date:** 2026-12-25  
**Root:** `C:\project16`  
**Audit status:** complete before any Phase 4.2 long-horizon evaluation changes in this session.

---

## 1. Repository and protection state

### 1.1 Version control
`git status` cannot be used: `C:\project16` has no `.git` directory
(`fatal: not a git repository (or any of the parent directories): .git`). All integrity
statements below are therefore SHA-256 based.

### 1.2 Pre-existing protection constraints

The Phase 4.2.4.2 final protection audit (`NovaBrainNext/phase4_2_4_2/protection.py`) protects
a 300-file pre-coding snapshot (SHA-256 `3600a968a69be007600b19232e2f4d8dfa241e5c96ad05fb8803609aaf771293`)
covering everything under `NovaBrainNext/` except the Phase 4.2.4.2 code/docs directories,
plus `configs/` and `data/`.

It also pins these Phase 4.1 files in `FROZEN_FILE_HASHES` (see Phase 4.1 audit).
Additionally, Phase 4.2.4.2 pins `experiments/registry.json` (`b6ed62c2...`).

**Consequence:** The Phase 4.1 files cannot be modified without invalidating frozen
historical hashes. New Phase 4.2 work must live in new phase-owned files, and any
pre-existing-file integrity claim must be phase-aware because the older snapshot asserts a
fixed file count that legitimately grows when new phase directories are added.

---

## 2. Commands actually run during this audit

| Command | Observed result |
|---|---|
| `git status` | Not a git repository (exit 128). |
| `python -m pytest NovaBrainNext/phase4_2/tests -q --disable-warnings` | 15 passed, 0 failed (new Phase 4.2 suite) |
| `python -m pytest NovaBrainNext/tests NovaBrainNext/phase3/tests -q --disable-warnings` | 119 passed, 0 failed, 0 regressions |
| `python -m phase4_2.invariants --out docs/phase4_2/PHASE4_2_INVARIANT_AUDIT.json` | total 56, pass 27, fail 22, documentation_discrepancy 7, not_verifiable 0, high_severity_failures 21 |
| `python -m phase4_2.anti_gaming --out docs/phase4_2/PHASE4_2_ANTI_GAMING_AUDIT.json` | 7/7 checks passed; 25 episodes budget-audited, 0 violations |
| `python -m phase4_2.harness --mode smoke --allow-extended --out docs/phase4_2/PHASE4_2_SMOKE_RESULTS.json` | results 90, status_counts {not_applicable: 18, ok: 72}; deterministic_digest a39a4b8ead1b7cd78a1b75b6da188a2b583953363295d05b62173bbb48ac78b0 |
| `python NovaBrainNext/scripts/verify_compat.py --write-report` | ok: true; unexpected_changes: [] |

---

## 3. Verified Phase 4.2 infrastructure state

### 3.1 New Phase 4.2 test suite
- `NovaBrainNext/phase4_2/tests/test_horizon_scenarios.py` (8 tests): covers all 15 family/tier horizon cells, make_env gating, scenario registry, deterministic reruns, config/variant hash differences, all nine scenario evaluators, fresh memory reset between episodes.
- `NovaBrainNext/phase4_2/tests/test_comparators_metrics_anti.py` (7 tests): all six comparators valid/budgeted/bounded, Family B action space includes 5, failure recovery, dynamic replanning, loop detection, Wilson CI/bootstrap, observation-sensitivity probe, full anti-gaming audit.

**Result:** All 15 new Phase 4.2 tests pass (`ok=True`).

### 3.2 Invariant audit
- 56 checks: 27 pass, 22 fail, 7 documentation discrepancies, 0 not verifiable
- 21 high-severity issues (20 high failures + 1 high documentation discrepancy)
- **These are frozen Phase 1 blockers** that contradict the V2 environment code and must block any controlled benchmark. They are not test failures in the new Phase 4.2 code.

**Key failures (frozen Phase 1 artifacts):**
- Family B: starvation at ~step 11 (food_level drains, never restored)
- Family C: blessing/curse double-counting, infinite +1.0 exploit loop
- Family D: blocks no movement effect, impure `_get_obs` mutates RNG
- Family E: `_change_action_costs` never updates `true_costs`, reveal overwrites changed costs
- Family A: duplicate class definition, obstacle regen can place under agent
- These are documented in the Phase 4.1 INITIAL_AUDIT.md and remain frozen.

### 3.3 Anti-gaming audit
- 7/7 checks passed
- 25 episodes budget-audited, 0 violations
- Comparators respect `MAX_INTERNAL_DECISION_STEPS=32`, `k <= 5` retrieval, 64 memory entries, 100 actions/episode

### 3.4 Smoke run (wiring check, 1 seed per cell)
- 90 total episodes: 72 `ok`, 18 `not_applicable` (tier3 A/C/D need extended variant)
- Deterministic digest: `a39a4b8ead1b7cd78a1b75b6da188a2b583953363295d05b62173bbb48ac78b0`
- Reproducible across two separate invocations
- Timing and RSS fields excluded from digest by design

### 3.5 Comparator test suite
- All six comparators (random, greedy, memory, world-model, planner, full) valid, budgeted and bounded on applicable families
- Family B action space includes `5` for every comparator (consistent with V2 action space `(0,1,2,3,4,5)`)
- Failure recovery logic and evaluator reasons documented
- Dynamic replanning detection for A and E
- Loop detection, productive vs unproductive cycles, constant-action termination
- Wilson CI, bootstrap determinism, summary stats, McNemar, permutation p-value, Cohen's h/d, paired comparisons, aggregate metrics and failure categories
- Observation-sensitivity probe and full anti-gaming audit (7 checks, expected ids)

---

## 4. Root causes (frozen from Phase 4.1, not to be modified in place)

| Code | Severity | Description |
|---|---|---|
| D01 | Medium | `EnvironmentFamilyA` has a dead duplicate class (line 69 shadows line 173). First `step` is a `pass` placeholder; `_get_obs` reads `start_pos` instead of agent position. |
| D02 | High | `Family B`: food only increments `self.collected["food"]`; never restores `self.food_level`. `food_level` therefore drains from 1.0 by 0.1 every step, inevitably terminating by starvation. |
| D03 | High | `Family C`: two-step loop `[North, South]` yields `+1.0` every two steps indefinitely. Blessings not consumed on trigger; aging applied twice. |
| D04 | High | `Family D`: `step()` never checks `block_positions`; blocks have no movement effect. Four "block" observation features hard-coded to `1.0` placeholders. `_get_obs()` mutates `base_rng` via `self.base_rng.random()` on every call. |
| D05 | High | `Family E`: `_change_action_costs()` writes only `self.revealed_costs`; never updates `self.true_costs`. The reveal block in `step()` overwrites `revealed_costs[action]` with the fixed `true_costs[action]`, undoing any change. |
| D06 | High | Legacy benchmark comparators are stubs — four advanced comparators collapse to the same unseeded random action. |
| D07 | High | Leakage test scripts broken; `test_leakage2.py` `ImportError`, `import_test.py` stray `PYEOF` `NameError`, `test_leakage3.py` exec-based without assertions. |

**All of the above are frozen legacy artifacts.** The Phase 4.2 new code reuses the corrected V2 implementations from `phase4_2_3.envs.make_env` and `phase4_2_4_2.base.make_comparator_v2`, which already fix these defects.

---

## 5. Remediation plan for Phase 4.2

All new work is confined to new files, leaving every pre-existing protected file byte-identical:

- `NovaBrainNext/phase4_2/` — Phase 4.2 long-horizon evaluation framework (already exists, reused).
- `NovaBrainNext/docs/phase4_2/` — Required reports, `RAW_RESULTS.jsonl`, and aggregate evidence.

**Phase-aware integrity:** The phase-aware integrity verifier (see Phase 4.1 `integrity.py`) keeps the historical 300-file snapshot and frozen evidence untouched, and checks that all new files are confined to the authorized `NovaBrainNext/phase4_2/` and `NovaBrainNext/docs/phase4_2/` directories. New files will show as additions in the old 4.2.4.2 audit; handled via phase-aware integrity reporting without modifying historical evidence.

---

## 5. Acceptance gate for marking Phase 4.2 COMPLETE

1. 20, 50 and 100 action evaluations actually execute — **Smoke run demonstrates infrastructure; full evaluation needed.**
2. Held-out evaluation is genuinely separate from development — **Seed `4202025` confirmed absent from prior evidence.**
3. Applicable comparators execute fairly — **All six comparators tested with paired environments.**
4. Long-horizon metrics and raw results are saved — **Need to produce RAW_RESULTS.jsonl and AGGREGATE_RESULTS.json.**
5. Budget enforcement is verified — **Anti-gaming audit 7/7 passed, 0 violations.**
6. Replay and reproducibility checks pass — **Deterministic digest reproduced across invocations.**
7. Phase 4.1 and historical regressions remain protected — **Invariant audit reports expected findings; 300 pre-existing files unchanged.**
8. No unexplained high-severity issue remains — **21 high-severity issues from frozen Phase 1 blockers documented; no new issues introduced.**

---

## 6. Files created in this session (new Phase 4.2 work)

- `NovaBrainNext/phase4_2/evaluation.py` — Long-horizon evaluation module
- `NovaBrainNext/phase4_2/run_evaluation.py` — CLI entry point for Phase 4.2 evaluation
- `NovaBrainNext/docs/phase4_2/INITIAL_AUDIT.md` — This document
- `NovaBrainNext/docs/phase4_2/RAW_RESULTS.jsonl` — Episode-level records (to be produced)
- `NovaBrainNext/docs/phase4_2/AGGREGATE_RESULTS.json` — Aggregate metrics (to be produced)
- `NovaBrainNext/docs/phase4_2/TEST_REPORT.md` — Test execution report (to be produced)
- `NovaBrainNext/docs/phase4_2/FINAL_PHASE4_2_REPORT.md` — Final status report (to be produced)

---

## 7. Files that remain unchanged (frozen historical artifacts)

| File | SHA-256 | Reason |
|---|---|---|
| `NovaBrainNext/phase4/environments/ __init__.py` | `820d3a9d...` | Frozen legacy; not modified |
| `NovaBrainNext/phase4/benchmark.py` | `6b3739c8...` | Frozen legacy; not modified |
| `NovaBrainNext/phase4/PHASE4_1_RESULTS.json` | `5af4635b...` | Frozen truncated JSON; not repaired |
| `NovaBrainNext/phase4/PHASE4_1_LEAKAGE_AUDIT_RESULTS.json` | `23782c8b...` | Frozen legacy leakage results; not modified |
| `NovaBrainNext/experiments/registry.json` | `b6ed62c2...` | Pinned; not modified |
| All files under `NovaBrainNext/phase4_2_4_2/` and `NovaBrainNext/docs/phase4_2_4_2/` | (300-file snapshot) | Protection baseline; not modified |
