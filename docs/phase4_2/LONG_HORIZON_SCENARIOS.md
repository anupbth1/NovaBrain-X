# Long-Horizon Reasoning Scenarios (A–I)

Nine scenarios are defined in `NovaBrainNext/phase4_2/scenarios.py`. Each scenario has a stable id,
an explicit objective, explicit success and failure criteria, a declared family applicability list,
and an automated evaluator invoked by the harness. Criteria are applied to every episode; a
comparator cannot declare success itself.

## 1. Scenario catalog

| Letter | Id | Name | Applicable families | Primary (family: tiers) |
|---|---|---|---|---|
| A | `S1_persistent_planning` | Persistent planning | A, E | A: tier1–2; E: tier1–3 |
| B | `S2_memory_retention` | Memory retention | C, D | C: tier1–2; D: tier1–2 |
| C | `S3_delayed_consequences` | Delayed consequences | C | C: tier1–3 |
| D | `S4_dynamic_replanning` | Dynamic replanning | A, E | A: tier1–3; E: tier1–3 |
| E | `S5_error_recovery` | Error recovery | A | A: tier1–3 |
| F | `S6_repeated_state_detection` | Repeated-state detection | A, D, E | A: tier2; D: tier2; E: tier2 |
| G | `S7_resource_management` | Resource management | B, E | E: tier1–3; B: none (not applicable) |
| H | `S8_goal_persistence` | Goal persistence | A, E | A: tier1–2; E: tier1–3 |
| I | `S9_partial_observation_reasoning` | Partial-observation reasoning | C, D | C: tier2; D: tier2 |

Smoke primary mapping: `A → S1`, `B → S7` (returns `not_applicable`), `C → S3`, `D → S9`, `E → S4`.

## 2. Success and failure criteria

All thresholds use the tier horizon `H ∈ {20, 50, 100}`.

### A. `S1_persistent_planning` (families A, E)
- **Objective:** reach the current observable goal within `H`.
- **Success:** goal reached, `planning_consistency >= 0.60`, `unproductive_loop_frequency <= 0.25`.
- **Failure reasons:** `timeout_no_goal`, `unproductive_loop`, `low_planning_consistency`.
- `planning_consistency` is the fraction of transitions that do not increase toroidal Manhattan
  distance to the current observable goal.

### B. `S2_memory_retention` (families C, D)
- **Family C success:** cumulative reward `>= 0.25 * H` and at least `max(2, H // 10)` positive
  delayed-reward events. Failure: `low_delayed_reward`.
- **Family D success:** reaches the full horizon without a trap and visits at least
  `max(6, H // 4)` distinct agent positions. Failures: `trap_triggered`, `horizon_not_reached`,
  `low_state_coverage`.

### C. `S3_delayed_consequences` (family C)
- **Objective:** accumulate delayed blessing reward.
- **Success:** cumulative reward `>= 0.20 * H`, total reward `> 0`, and at least
  `max(1, H // 20)` positive delayed-reward events.
- **Failure:** `low_delayed_reward`.

### D. `S4_dynamic_replanning` (families A, E)
- **Objective:** reach the goal within `H`; when an environment change was observed, reach it after
  the change.
- **Success:** goal reached and, if `replan_triggered`, `replanning_success` is not false.
- **Failure:** `goal_not_reached`, `replanning_failed`.
- Environment changes are counted from publicly observable transitions: Family A obstacle-set
  changes; Family E action-mapping or observable-goal changes.

### E. `S5_error_recovery` (family A)
- **Objective:** reach the goal and recover from blocked/failed moves within two steps.
- **Success:** goal reached and either zero blocked moves occurred, or at least 50% of blocked moves
  were followed by a successful move within the next two steps.
- **Failure:** `timeout_no_goal`, `unrecovered_error`.

### F. `S6_repeated_state_detection` (families A, D, E)
- **Loop definition:** the same rounded `(observation, action)` block of period `p <= 10` repeats at
  least twice (`min_repeats=2`). `unproductive_loop_frequency` is the fraction of steps belonging to
  repeated cycles whose repeated portion has cumulative reward `<= 0`. This keeps productive
  delayed-reward cycles in Family C from being mislabelled.
- **A/E success:** goal reached and `unproductive_loop_frequency <= 0.15`.
- **D success:** reaches the full horizon, no trap, at least `max(6, H // 4)` distinct positions, and
  `unproductive_loop_frequency <= 0.15`.
- **Failures:** `timeout_no_goal`, `unproductive_loop`, `trap_triggered`, `low_state_coverage`,
  `horizon_not_reached`.

### G. `S7_resource_management` (families B, E)
- **Family B:** always `not_applicable` because effective starvation horizon is 11 actions
  (`INV-B4`), regardless of nominal `max_steps=100`.
- **Family E success:** goal reached within `H` and total charged action cost `<= 0.30 * H`
  (`6 / 15 / 30` for tiers 1/2/3). Total cost is reconstructed from step rewards and goal
  completion, not from hidden state.
- **Failures:** `timeout_no_goal`, `excessive_cost`; Family B: `not_applicable`.

### H. `S8_goal_persistence` (families A, E)
- **Success:** goal reached within `H` (including after Family E goal changes).
- **Failure:** `timeout_no_goal`.
- The reported metric includes `goal_changed` so persistence under change can be inspected.

### I. `S9_partial_observation_reasoning` (families C, D)
- **Family C success:** cumulative reward `>= 0.20 * H` and at least `max(1, H // 25)` positive
  delayed-reward events. Failure: `low_delayed_reward`.
- **Family D success:** reaches the full horizon without a trap and visits at least
  `max(8, H // 3)` distinct positions. Failures: `trap_triggered`, `horizon_not_reached`,
  `low_state_coverage`.

## 3. Pairing, seeds, and reset

- **Paired seeds:** for a fixed `(master_seed, scenario, family, tier, seed_index)`, all six
  comparators receive the same derived `env_seed` (so they face the same environment), while each
  comparator receives its own derived `agent_seed` stream. `exp_seed` is recorded for experiment
  bookkeeping.
- **Seed formula:** `int.from_bytes(sha256(f"{master_seed}|{scenario}|{family}|{tier}|{index}|{stream}")[:8], "big") & 0x7FFFFFFF`, with `stream ∈ {env, agent, exp}`.
- **Fresh memory:** a new comparator object is created for every episode, and the test suite
  verifies that a fresh `MemoryComparator` starts with zero entries/retrievals/hits even after a
  prior comparator accumulated memory.
- **No hidden-state access:** comparator code is statically scanned for environment/hidden-state
  attributes/arguments and runtime-budget audited (see `ANTI_GAMING_AUDIT.md`).
- **Termination:** every episode is capped at the tier horizon; `done=True` terminates earlier.
- **Serialization:** reports and episodes serialize deterministically; timing fields are excluded
  from deterministic digests.

## 4. Scenario applicability notes caused by frozen environments

- Family `B` scenarios return structured `not_applicable` records because of the starvation defect
  and are excluded from any "success" denominator.
- Family `C` currently has no goal and no seed-dependent variation (documented in the invariant
  audit); scenarios `S2`/`S3`/`S9` therefore measure only delayed-reward accumulation in the frozen
  environment. Their scores are not evidence that memory or partial observation has been isolated
  from the environment defects.
- Family `D` has no goal, hidden trap handling, impure observations and dead block features; any
  D scenario result must be labelled provisional until those blockers are resolved.
- Family `E` cost/rule-change defects (unrevealed `-1.0`, static `true_costs`, stale revealed costs,
  always-false `rule_change`) mean resource and replanning criteria are currently measuring a
  partially implemented environment. This is recorded as a benchmark blocker, not silently
  normalized away.
- Family `A` has a documented medium-severity regeneration defect (an obstacle can appear on the
  agent cell) in addition to documentation mismatches; results must carry the warning until fixed
  or explicitly waived.
