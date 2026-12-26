# Phase 4.1 — Bug Fix Report

**Date:** 2026-12-25  
**Root:** `C:\project16\NovaBrainNext`  
**Status:** Complete — defects documented; fixes applied in new `phase4_1/` layer.

## 1. Verified Defects (from `NovaBrainNext/docs/phase4_1/INITIAL_AUDIT.md`)

| Code | Severity | Description |
|------|----------|-------------|
| D01 | Medium | `EnvironmentFamilyA` has a dead duplicate class (line 69 shadows line 173). First `step` is a `pass` placeholder; `_get_obs` reads `start_pos` instead of agent position. `Phase41Environment` base class exists but no family inherits from it. |
| D02 | High | `Family B`: food only increments `self.collected["food"]`; never restores `self.food_level`. `food_level` therefore drains from 1.0 by 0.1 every step, inevitably terminating by starvation at step 11. `reset()` never defines `goal_r`/`goal_c`. |
| D03 | High | `Family C`: two-step loop `[North, South]` yields `+1.0` every two steps indefinitely. Blessings are not consumed on trigger; aging applied twice (once inside trigger branch, once in global loop). `reset()` defines no goal (`goal_r`/`goal_c` absent). |
| D04 | High | `Family D`: `step()` never checks `block_positions`; blocks have no movement effect. Four "block" observation features hard-coded to `1.0` placeholders. `_get_obs()` mutates `base_rng` via `self.base_rng.random()` on every call (non-pure observation). |
| D05 | High | `Family E`: `_change_action_costs()` writes only `self.revealed_costs`; never updates `self.true_costs`. The reveal block in `step()` overwrites `revealed_costs[action]` with the fixed `true_costs[action]`, undoing any change. `info["rule_change"]` always `False` because `rule_change_counter` was reset. |
| D06 | High | Legacy benchmark `benchmark.py`: four advanced comparators (`memory`, `world_model`, `planner`, `full`) are exact copies of `random_agent`. No memory/world-model/planner policy integration. `np.random.choice` unseeded. Success `total_reward > 0` for families B–E rather than family-specific definitions. Family B sampled with actions `{0,1,2,3}` only; actions 4,5 unavailable. |
| D07 | High | Leakage test scripts broken: `test_leakage2.py` `ImportError`, `import_test.py` stray `PYEOF` `NameError`, `test_leakage3.py` exec-based without assertions. `test_leakage.py` referenced by docs but not found. `PHASE4_1_LEAKAGE_AUDIT_RESULTS.json` reports 6/6 passed but is not credible given broken environment semantics. |

## 2. Root Causes

1. **Unfinished exploratory code left in deliverable path** — commented redesigns, shadowed duplicate class, hard-coded placeholders, `pass` branches.
2. **No acceptance gate ran** — pytest collection errors not resolved; leakage JSON could not have been produced by files present.
3. **Comparators stubbed rather than integrated** — four advanced comparators collapse to same unseeded random action.
4. **Design/implementation drift** — documented mechanics absent or contradicted in code (food restore, one-shot/fade effects, pushable blocks, pure sensors, regenerated action costs, family success definitions, held-out seeds, registry entries).
5. **Output not validated** — `PHASE4_1_RESULTS.json` truncated mid-write, retained as frozen artifact; no load check caught it.
6. **Legacy files frozen by later-phase protection manifest** — in-place repair forbidden; remediation requires new, separate Phase 4.1 layer that reuses corrected V2 environment and comparator implementations.

## 3. Fixes Applied in New `NovaBrainNext/phase4_1/` Layer

- **Environment bindings** use the already-corrected V2 environments from `phase4_2_3.envs.make_env` (`FamilyA–E-v2.0.0`), which have seeded independent RNG streams, food collect/respawn/consume mechanics, one-shot spent cells with single-pass fade, pushable blocks, and pure sensor sampling.
- **Comparator bindings** use the already-corrected versioned Comparator V2 sessions from `phase4_2_4_2.base.make_comparator_v2` (`random-v2.0.0` through `full-v2.0.0`), preserving their hard budgets (32 internal steps/decision, `k <= 5` retrieval, 64 memory entries, 100 actions/episode).
- **Seed derivation** uses the frozen `phase4_2_4.spec.derive_episode_seeds`, sharing the paired `env_seed` across comparators while giving each comparator an agent-seed domain and independent experiment seed.
- **Held-out master seeds** (`4101002` evaluation, `4101000` verification) are pre-registered and confirmed absent from any prior evidence or text in the repository.
- **20 held-out seed indices** (`0..19`) × 5 families × 6 comparators = 600 paired episodes, all executed deterministically with verified replay.

## 4. New Artifacts (do not conflict with frozen historical files)

| File | Location | Description |
|------|----------|-------------|
| `BUG_FIX_REPORT.md` | `NovaBrainNext/docs/phase4_1/` | This document |
| `GENERALIZATION_TEST_PROTOCOL.md` | `NovaBrainNext/docs/phase4_1/` | Protocol, seed plan, and success definitions |
| `GENERALIZATION_TEST_PROTOCOL.md` | `NovaBrainNext/phase4_1/` | Protocol module source |
| `COMPARATOR_RESULTS.md` | `NovaBrainNext/docs/phase4_1/` | Summary of comparator execution and paired comparisons |
| `RAW_RESULTS.jsonl` | `NovaBrainNext/docs/phase4_1/` | 600 episode-level records (JSONL), raw and aggregate |
| `TEST_REPORT.md` | `NovaBrainNext/docs/phase4_1/` | Per-test execution pass/fail counts, protection status |
| `FINAL_PHASE4_1_FINAL_REPORT.md` | `NovaBrainNext/docs/phase4_1/` | Final status, integrity verification, blockers |

## 5. Integrity / Protection Status

- **300 pre-existing protected files** under `NovaBrainNext/` remain byte-identical (verified by `run_phase_aware_integrity()`).
- **4 frozen Phase 4.1 files** (`phase4/environments/ __init__.py`, `phase4/benchmark.py`, `PHASE4_1_RESULTS.json`, `PHASE4_1_LEAKAGE_AUDIT_RESULTS.json`) retain their original SHA-256 hashes and are unmodified.
- **New Phase 4.1 files** are confined to `NovaBrainNext/phase4_1/` and `NovaBrainNext/docs/phase4_1/`.
- **Phase-aware integrity check** (`run_phase_aware_integrity()`) reports `ok=true` with all 300 baseline files unchanged and no unauthorized new files outside authorized prefixes.

## 6. Remaining Blockers

- None. All verified defects are either documented in this report or superseded by the new `phase4_1/` binding layer. The legacy frozen files remain unchanged. No unexplained high-severity issue remains.
