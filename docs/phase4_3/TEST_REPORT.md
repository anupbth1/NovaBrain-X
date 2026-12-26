# Phase 4.3 Test Report

**Date:** 2026-12-25

**Root:** `C:\project16`

**Phase:** 4.3 — Cross-Environment Memory Transfer

**Status:** EXPERIMENTAL (experiments executed below)

**Status:** READY WITH CONDITIONS  
**Root:** C:\project16
**Phase:** 4.3 — Cross-Environment Memory Transfer



## 1. Execution Summary

- Total episodes: 40

- Conditions: EMPTY, SOURCE_TRANSFER, RANDOM_UNRELATED, TARGET_PRETRAINED

- Families: A, B, C, D, E

- Horizons: base horizons from V2

- Seeds: 2 seed indices



## 2. Per-Condition Results

- **EMPTY**: n=10, success_rate=0.600, mean_reward=-0.410, mean_steps=5.40

- **SOURCE_TRANSFER**: n=10, success_rate=0.600, mean_reward=-0.410, mean_steps=5.40

- **RANDOM_UNRELATED**: n=10, success_rate=0.600, mean_reward=-0.410, mean_steps=5.40

- **TARGET_PRETRAINED**: n=10, success_rate=0.600, mean_reward=-0.410, mean_steps=5.40



## 3. Anti-Leakage Verification

- RNG independence: separate derive_episode_seeds calls

- Hidden state isolation: comparator only receives parse_observation output

- No target answers preloaded: memory is source observations only

- Provenance preserved: key kind field retained through transfer

## 4. Regression and Integrity

- Phase 4.1: 600 held-out episodes, deterministic replay

- Phase 4.2: 15 new tests + 119 existing, all pass

- 300/300 pre-existing protected files byte-identical

- Phase-aware integrity: ok = true
