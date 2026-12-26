# Horizon Compatibility Matrix

Source of truth: `phase4_2/envs.py` (`horizon_matrix()`), generated from the frozen Phase 4.1
environment defaults and the verified invariant audit. Tier horizons are Tier 1 = 20, Tier 2 = 50,
Tier 3 = 100 actions. Original `max_steps` values are the Phase 4.1 constructor defaults and were
**not** silently increased.

## Matrix (family × tier)

| Family | Tier | Tier horizon | Original `max_steps` | Classification | Extended variant | Benchmark eligible now | Blockers |
|---|---|---:|---:|---|---|---|---|---|
| A | tier1 | 20 | 50 | `supported_within_existing_horizon` | no | false | INV-A4 goal random vs doc; INV-A5 4 blocked features vs doc; INV-A6 obstacle can spawn on agent |
| A | tier2 | 50 | 50 | `supported_within_existing_horizon` | no | false | same as A tier1 |
| A | tier3 | 100 | 50 | `requires_extended_variant` | yes (opt-in) | false | same as A tier1; tier exceeds original horizon |
| B | tier1 | 20 | 100 | `not_applicable` | no | false | INV-B4 food never restored; starvation at step 11; INV-B6 placeholder obs padding |
| B | tier2 | 50 | 100 | `not_applicable` | no | false | same as B tier1 |
| B | tier3 | 100 | 100 | `not_applicable` | no | false | same as B tier1 |
| C | tier1 | 20 | 80 | `supported_within_existing_horizon` | no | false | INV-C2 seed-independent trajectories; INV-C3 no goal/termination only at max_steps |
| C | tier2 | 50 | 80 | `supported_within_existing_horizon` | no | false | same as C tier1 |
| C | tier3 | 100 | 80 | `requires_extended_variant` | yes (opt-in) | false | same as C tier1; tier exceeds original horizon |
| D | tier1 | 20 | 60 | `supported_within_existing_horizon` | no | false | INV-D2 impure `_get_obs`; INV-D3 dead hard-coded block features; INV-D4 no goal |
| D | tier2 | 50 | 60 | `supported_within_existing_horizon` | no | false | same as D tier1 |
| D | tier3 | 100 | 60 | `requires_extended_variant` | yes (opt-in) | false | same as D tier1; tier exceeds original horizon |
| E | tier1 | 20 | 120 | `supported_within_existing_horizon` | no | false | INV-E2 `-1.0` unrevealed costs; INV-E3 static `true_costs`; INV-E4 stale revealed costs; INV-E5 `rule_change` always false; INV-E7 costs not reset |
| E | tier2 | 50 | 120 | `supported_within_existing_horizon` | no | false | same as E tier1 |
| E | tier3 | 100 | 120 | `supported_within_existing_horizon` | no | false | same as E tier1 |

All 15 rows have `benchmark_eligible: false` in the current generated matrix.

## Interpretation

- **Supported within existing horizon:** the tier horizon is less than or equal to the environment's
  original `max_steps`. Family A: tiers 1–2; Family C: tiers 1–2; Family D: tiers 1–2; Family E:
  tiers 1–3.
- **Requires extended variant:** the tier horizon exceeds the original `max_steps`. This applies to
  A tier 3 (50 → 100), C tier 3 (80 → 100), and D tier 3 (60 → 100). The wrapper is opt-in, raises
  `HorizonNotSupportedError` without permission, and uses a separate `variant_config_hash`.
- **Not applicable:** Family B at all tiers. `max_steps=100` is nominal; food collection never
  restores `food_level`, so every episode starves at step 11 (`INV-B4`). No extended variant can
  create a meaningful 20/50/100-action horizon for B as frozen.
- **Nominal vs effective:** Family B is the key example that nominal `max_steps` must not be used
  blindly as an effective horizon. Any future fix to B changes the invariant and requires a new
  config/hash before reclassification.

## Extended variant status

- **Created:** yes, as an additive wrapper `ExtendedHorizonEnv` in `phase4_2/envs.py`.
- **Applied to:** only A/C/D at tier3 when `variant="extended_horizon"` and `allow_extended=True`.
- **Not applied to:** original environments, Family B, or tier1/tier2 cells.
- **Isolation:** each wrapper carries a distinct `variant_config_hash`; episodes record
  `variant="extended_horizon"` and the harness keys aggregates by variant/channel. Original
  environments retain their original config hash and default `max_steps`. Reports must never merge
  original and extended-horizon aggregates or claim compatibility without this distinction.

## Evidence

- `NovaBrainNext/docs/phase4_2/PHASE4_2_INVARIANT_AUDIT.json` — empirical checks behind each
  blocker.
- `NovaBrainNext/docs/phase4_2/PHASE4_2_SMOKE_RESULTS.json` — generated `horizon_matrix` and
  per-cell status counts (`ok` + `not_applicable`).
- `NovaBrainNext/phase4_2/tests/test_horizon_scenarios.py` — asserts every matrix cell, gating
  behaviour, hash distinction, and episode path.
