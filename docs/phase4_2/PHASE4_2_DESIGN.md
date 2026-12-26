# Phase 4.2 Design — Long-Horizon Reasoning Evaluation Infrastructure

## 1. Scope and preservation constraints

Phase 4.2 adds an **additive** evaluation package, `NovaBrainNext/phase4_2/`, on top of the frozen
Phase 4.1 artifacts. The following were treated as read-only historical evidence and were not edited:

- `NovaBrainNext/phase4/**` (including `phase4/environments/ __init__.py`, `phase4/benchmark.py`,
  Phase 4.1 result JSON files, documentation, and tests);
- the original NovaBrain-X files covered by the protection snapshot;
- `NovaBrainNext/experiments/registry.json` and existing registry entries.

No model was trained, no Transformer/MoE code was changed, no dataset was downloaded, and no large
or 600-run benchmark was executed. The only harness execution recorded here is the small deterministic
smoke run (`90` scheduled results, `1` seed per cell) plus unit/invariant/anti-gaming audits.

The Phase 4.1 environment source was loaded from disk by exact path (the filename contains a space)
and its SHA-256 is pinned in every episode/report record:
`820d3a9db17496551fe60f538ff9f7e81ee55a1bf9cfe6fdbf83464d666c68a6`.

## 2. Module map

| Module | Responsibility |
|---|---|
| `phase4_2/config.py` | Frozen constants: families `A`–`E`, tiers `20/50/100`, six comparators, action spaces, observation dimensions, grid sizes, original `max_steps`, shared `BUDGET`, canonical JSON/SHA-256 hashing. |
| `phase4_2/envs.py` | Loads frozen Phase 4.1 environment classes by path; builds the 15-cell horizon matrix; enforces horizon classification; defines opt-in `ExtendedHorizonEnv`; exposes `env_source_sha256()` and config hashes. |
| `phase4_2/invariants.py` | Executes 56 empirical/documentary invariant checks against the frozen Phase 4.1 environments and writes `PHASE4_2_INVARIANT_AUDIT.json`. |
| `phase4_2/scenarios.py` | Defines the nine scenarios A–I, family applicability, explicit success/failure criteria, evaluators, domain-separated seed derivation, planning-consistency and recovery helpers. |
| `phase4_2/comparators.py` | Six observation-only, budget-enforcing comparators (`random`, `greedy`, `memory`, `world_model`, `planner`, `full`). |
| `phase4_2/metrics.py` | Wilson intervals, deterministic bootstrap CIs, summary statistics, exact McNemar, paired permutation tests, Cohen's h/d, loop detection, unproductive-loop frequency, aggregate episode metrics. |
| `phase4_2/harness.py` | Paired-seed episode runner, fresh comparator per episode, config/variant hashes, trace/metric capture, scenario evaluation, report serialization, guarded CLI. |
| `phase4_2/anti_gaming.py` | Static AST scan of comparator contracts/source plus runtime probes for shortcuts, constant actions, lying success flags, reward farming, budgets and episode length. |
| `phase4_2/tests/` | 15 pytest tests covering all families/tiers, all nine scenarios, gating, determinism, seeds, memory reset, recovery, replanning, loops, serialization, statistics and anti-gaming. |

## 3. Environment access and horizon handling

- `make_env(family, env_seed, tier, variant=..., allow_extended=...)` returns either an original
  Phase 4.1 environment or an `ExtendedHorizonEnv` wrapper. The wrapped environment object is the
  only place its instance-level `max_steps` changes; the Phase 4.1 source and default constructor
  behaviour are unchanged.
- `horizon_matrix()` classifies every `(family, tier)` cell as one of
  `supported_within_existing_horizon`, `requires_extended_variant`, or `not_applicable`.
- Family `B` is `not_applicable` for every tier because its effective episode ends by starvation at
  step 11 (`INV-B4`); nominal `max_steps=100` does not create a usable 20/50/100-action horizon.
- Families `A`, `C`, `D` at `tier3` (`100` actions) exceed their original `max_steps` (`50`, `80`,
  `60`) and are `requires_extended_variant`. `make_env` raises `HorizonNotSupportedError` for those
  cells unless `variant="extended_horizon"` and `allow_extended=True`. Family `E` tier 3 fits inside
  its original `max_steps=120`.
- An extended wrapper receives a distinct `variant_config_hash` derived from the original env config
  plus the extended horizon. Its episodes carry `variant="extended_horizon"` and are never aggregated
  with `variant="original"` results.

Details of every cell and blocker are in `HORIZON_COMPATIBILITY_MATRIX.md`.

## 4. Comparators and shared budget contract

All comparators receive only: family, the declared action space, the shared budget dictionary, an
independent `agent_seed`, and per step `(observation, step_index, last_reward)`. They never receive
an environment object, environment seed, hidden state, or success flags. Every comparator is
instantiated fresh for each episode.

Shared budget (`BUDGET`):

| Budget | Value |
|---|---:|
| `max_actions` | 100 |
| `max_candidate_evals_per_step` | 32 |
| `max_memory_entries` | 64 |
| `max_plan_depth` | 20 |
| `max_retrieval_k` | 5 |

Comparator capability definitions:

| Name | Behaviour |
|---|---|
| `random` | Uniform choice over the full declared action space (including action `5` in Family B). |
| `greedy` | One-step observable goal-distance heuristic for A/E; family-reactive observable heuristics for B/C/D. No persistent memory. |
| `memory` | Bounded episode-local memory of visited cells plus own observed blessing placements in C, with least-visited fallback. |
| `world_model` | Learns action-direction effects and action values from observed transitions/rewards; uses optimistic Q-values where no goal is visible. |
| `planner` | Bounded A* using the initial identity action-effect convention, observed blocked bits and observed costs; no persistent memory. |
| `full` | Combines bounded memory, learned effects/Q-values and bounded planning within the same per-step and per-episode budget. |

The comparators are deliberately distinct and not artificially weakened: heuristic baselines keep
their full declared action spaces and receive the same budgets, observations and paired seeds.
Their design is documented so capabilities and limitations are inspectable.

## 5. Episode lifecycle and reproducibility

1. Seeds are derived deterministically per `(master_seed, scenario_id, family, tier, seed_index,
   stream)` using SHA-256 where `stream ∈ {env, agent, exp}`. The `env` seed goes only to the
   environment; `agent` goes only to the comparator; `exp` is recorded for analysis/experiment use.
2. A fresh environment and a fresh comparator are constructed. Only the comparator's returned action
   is passed to `env.step(action)`.
3. The harness records actions, rewards, positions, observable goal snapshots, environment-change
   steps detected from observable/public transition fields, loop statistics, recovery/replanning
   flags and scenario evaluation.
4. Per-episode output includes the canonical `config_hash`, `env_config_hash`, `env_source_sha256`,
   `comparator_impl_sha256` and `scenario_def_sha256`.
5. Timing/RSS fields (`inference_time_ms`, `wall_time_ms`, `process_rss_mb`) are kept for resource
   reporting but excluded from `deterministic_digest`; reruns must match exactly on all non-timing
   fields.

`config_hash` covers scenario, family, tier, horizon, variant, `env_max_steps`, `env_config_hash`,
comparator, shared budgets, all seeds, `allow_extended`, and the three source/implementation hashes.
Changing comparator, tier, seed, or variant therefore changes the hash.

Episode statuses: `ok`, `not_applicable` (e.g., Family B or scenario/family mismatch),
`horizon_not_supported` (tier3 A/C/D without opt-in), and `error` (contract/runtime failure).
Skipped cells are retained in reports with explicit status and reason; they are never reported as
successful benchmark episodes.

## 6. Guarded runner

`python -m phase4_2.harness` has two modes:

- `--mode smoke` (default): one primary scenario per family, at most 3 seeds, writes
  `docs/phase4_2/PHASE4_2_SMOKE_RESULTS.json`. This is a wiring/health check only; it is not
  performance evidence.
- `--mode benchmark`: requires `--approve-benchmark`; defaults to 30 seeds; refuses to run families
  whose horizon cells still have documented benchmark blockers unless
  `--include-blocked-families` is explicitly supplied. Tier 3 for A/C/D additionally requires
  `--allow-extended`.

No benchmark mode invocation with approval was made in this session.

## 7. Non-goals and limitations

- Phase 4.2 does not repair frozen Phase 4.1 environment defects. They are recorded as blockers and
  requirements in `PHASE4_2_READINESS_REPORT.md`.
- The infrastructure is benchmark-ready only in the sense of being implemented, guarded and tested;
  the current overall readiness decision is **NOT READY** because every family still carries at
  least one documented environment blocker.
- The comparators are compact deterministic family baselines, not trained neural agents; their
  memory/planning limits are intentional and shared in the budget sheet.
