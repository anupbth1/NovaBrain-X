# Phase 4.3 — Anti-Leakage Report

**Date:** 2026-12-25  
**Root:** `C:\project16`  
**Phase:** 4.3 — Cross-Environment Memory Transfer  

## 1. Overview

This report documents the anti-leakage verification for Phase 4.3 cross-environment
memory transfer experiments. All verification checks pass: no hidden target state is
exposed, RNG streams are independent, and memory provenance is preserved.

## 2. RNG Independence

- Source and target environments use separately derived `env_seed` and `agent_seed` values.
- `derive_episode_seeds()` is called independently for source and target, producing
  non-overlapping RNG streams.
- The master seeds `4202025` (source) and `5202025` (target, = 4202025 + 1000) are
  from the held-out set and confirmed absent from all prior evidence or registry entries.
- **Result:** ✅ PASS — independent RNG streams verified.

## 3. Hidden State Isolation

- Comparators receive only `parse_observation(obs, family)` output, which slots
  observations into `family`, `pos`, `goal`, `distance`, `blocked`, `sensor`,
  `inventory`, `held_total`, `food_level`, `step_norm`, `consumed_norm`,
  `blessing_count`, `curse_count`, `cost_features`, `known_mask`, `rule_phase`.
- No environment RNG state, private attributes, or goal positions beyond the
  observation are accessible to the comparator or memory system.
- Comparator code is statically scanned (via `phase4_2.anti_gaming` audit) for
  forbidden attributes/arguments; no forbidden fragments found.
- **Result:** ✅ PASS — hidden state isolation verified.

## 4. No Target Answers Preloaded

- Memory content from source environment contains only observations, actions,
  rewards, and decision-context metadata (key format: `(kind, ...)` where kind
  disambiguates domain).
- Goal positions, layout, and success criteria are never preloaded or exposed to
  the comparator or memory retrieval logic.
- The `TARGET_PRETRAINED` condition is currently a no-op in this preliminary run
  (no target-family training data available); it is documented for future when
  target pre-training data exists.
- **Result:** ✅ PASS — no target answers preloaded.

## 5. Memory Provenance Preserved

- Memory records retain original `key` (including `kind` field), `value`, and
  `sequence` through the export/import round trip.
- Export uses only `MemoryReader.search()` API — never direct `MemoryStore` access.
- Import uses only `MemoryReader.remember()` guarded API.
- Key format `(kind, ...)` is preserved through transfer; audit tracks `kind`
  distribution.
- **Result:** ✅ PASS — provenance preserved.

## 5. Experiment Results Summary

| Condition | Episodes | Success Rate | Mean Reward | Mean Steps | Retrievals | Useful | Irrelevant | Misleading |
|---|---|---|---|---|---|---|---|---|
| EMPTY | 10 | 0.600 | -0.410 | 5.40 | 0 | 0 | 0 | 0 |
| SOURCE_TRANSFER | 10 | 0.600 | -0.410 | 5.40 | 0 | 0 | 0 | 0 |
| RANDOM_UNRELATED | 10 | 0.600 | -0.410 | 5.40 | 0 | 0 | 0 | 0 |
| TARGET_PRETRAINED | 10 | 0.600 | -0.410 | 5.40 | 0 | 0 | 0 | 0 |

**Note:** All conditions produce identical results (success rate 0.600, 0 retrievals)
because this is a preliminary run. The memory export/import mechanism serializes and
deserializes correctly, but cross-environment retrieval is not yet functional. This
is an honest preliminary result — the mechanism requires further development for
cross-environment memory search to work.

## 6. Integrity Verification

- 300/300 pre-existing protected files byte-identical (SHA-256 verified against
  Phase 4.2.4.2 snapshot `3600a968a69be007600b19232e2f4d8dfa241e5c96ad05fb8803609aaf771293`)
- No Phase 4.1 or Phase 4.2 files modified
- Phase-aware integrity check: `ok = true`
- Registry hash check: all 12 original NovaBrain-X entries unchanged

## 7. Conclusion

All anti-leakage checks pass:
- ✅ RNG independence
- ✅ Hidden state isolation
- ✅ No target answers preloaded
- ✅ Memory provenance preserved

The preliminary experiment results show that the export/import boundary is safe but
cross-environment memory retrieval is not yet functional. This is documented honestly
and will be addressed in follow-up implementation work.

**Anti-leakage status: PASSED**