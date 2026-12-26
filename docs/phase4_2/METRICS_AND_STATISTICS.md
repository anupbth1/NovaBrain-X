# Metrics and Statistics

All metric and statistical helpers are implemented in `NovaBrainNext/phase4_2/metrics.py` using
NumPy and the standard library only. Bootstrap and permutation procedures are deterministic under
an explicit seed. The harness aggregates only `status == "ok"` episodes and keeps original versus
extended-horizon variants separate through the report/record keys.

## 1. Required metrics and where they are recorded

| Metric | Recorded as | Definition / notes |
|---|---|---|
| Success rate | `success` per episode; aggregate `success` (`n`, `successes`, `success_rate`, `ci95_wilson`) | Binary outcome determined only by the scenario evaluator, never by the comparator. |
| Cumulative reward | `total_reward` per episode; aggregate `cumulative_reward` (`mean`, `median`, `std`, min/max, bootstrap CI) | Sum of per-step rewards over the episode. |
| Reward per action | `reward_per_action = total_reward / steps` | Also aggregated as `reward_per_action`. |
| Actions to completion | `actions_to_completion` (`goal_reached_step` or `null`) | Only defined for goal-reaching families; aggregation reports `n=0`/`null` when not applicable. Separate from `steps`. |
| Episode length | `steps`, `horizon`, `horizon_reached`, `terminated_by_env` | `steps <= horizon` enforced and tested. |
| Failure rate / categories | aggregate `failure_rate`, `failure_categories` | Derived from `failure_reason` for non-successful episodes; success episodes are not counted as a failure category. |
| Loop frequency | `loop_detected`, `loop_frequency`, `repeated_state_action_rate`, `repeated_state_rate`, `longest_cycle_period`, `detected_loops` | Fraction of steps in repeated `(observation, action)` cycles after each loop's first cycle. Harness uses `min_repeats=2`, `max_period=10`, observations rounded to 3 decimals. |
| Unproductive loop frequency | `unproductive_loop_frequency` | Repeated-cycle steps whose repeated portion has cumulative reward `<= 0`, divided by steps. Used by scenarios F and A. |
| Recovery | `recovery_success`, `recovery_rate`, `blocked_moves`; aggregate `recovery_success_rate` | Blocked/failed move recovered if a later move succeeds within the next 2 steps; `recovery_success` is defined when at least one error occurred (else `null`). |
| Replanning | `replan_triggered`, `replanning_success`, `env_change_steps`, `goal_changed`; aggregate `replanning_success_rate` | Triggered by observable environment changes; success is defined only when triggered. |
| Memory-use stats | `memory_retrievals`, `memory_hits`, `memory_entries_max`; aggregate `memory_hit_rate`, `memory_retrievals`, `memory_hits`, `memory_entries_max` | Bounded-memory comparator counts; non-memory comparators report zero entries. |
| Planning consistency | `planning_consistency` | Fraction of transitions not increasing toroidal Manhattan distance to the current observable goal; `null` if no goal. |
| State coverage | `unique_states` | Number of distinct post-step agent positions visited (initial position excluded unless revisited). |
| Resource/inference stats | `inference_time_ms`, `wall_time_ms`, `process_rss_mb`, `model_calls`, `candidate_evals`, `compute_units`, `max_candidate_evals_per_step_observed` | `compute_units` equals candidate evaluations (deterministic work proxy); timings are wall-clock and excluded from determinism digests. |

Aggregates include `n` for every statistic and report `null`/`n=0` rather than fabricating values
when a metric is undefined (e.g., actions-to-completion for Family C). Failure categories are
tallied from explicit non-success reasons.

## 2. Uncertainty and statistical tests

| Function | Method |
|---|---|
| `wilson_interval(k, n, z=1.96)` | 95% Wilson score interval for binomial success rates. |
| `bootstrap_ci(values, statistic, n_boot=1000, seed=0, alpha=0.05)` | Deterministic percentile bootstrap over episodes; used for mean by default (`describe`). |
| `describe(values)` | `n`, mean, median, sample std (`ddof=1`; `0.0` for `n=1`), min, max, 95% bootstrap CI. Returns `n=0` with nulls for empty input. |
| `mcnemar_exact(b, c)` | Two-sided exact McNemar test on paired discordant success counts. |
| `paired_permutation_pvalue(diffs, n_perm=2000, seed=0)` | Two-sided sign-flip permutation test for paired reward differences. |
| `cohens_h(p1, p2)` | Effect size for difference of proportions. |
| `paired_cohens_d(diffs)` | Paired standardized mean difference; returns `null` for `n<2`, `0.0` for zero variance with zero mean. |
| `paired_comparison(...)` | For identical seed indices: paired success rates, difference, McNemar, Cohen's h, reward means/difference, paired Cohen's d, and permutation p-value. |

The harness forms paired comparisons only over the intersection of seed indices available for both
comparators in the same `(scenario, family, tier)` cell. Pair seeds are shared by construction.
Bootstrap/permutation seeds are fixed for repeatability.

## 3. Reporting rules

- Always report `n`, uncertainty (CI where applicable), and spread (`std`) with rates/means.
- **Never** report 100% success without sample size and uncertainty; in particular the smoke run has
  `n=1` per cell and its `1.00` outcomes are wiring checks only, not performance evidence.
- Never aggregate `variant="original"` with `variant="extended_horizon"` results.
- Do not mix `ok` episodes with `not_applicable`, `horizon_not_supported`, or `error` records in
  metric denominators.
- Treat mismatched or absent seeds as excluded from paired tests rather than imputed.
- Report effect sizes and paired tests together with success/reward summaries; do not rely on
  unpaired comparisons when paired seeds exist.

## 4. Smoke-run observation (not evidence)

The saved smoke run (`PHASE4_2_SMOKE_RESULTS.json`, 1 seed per cell, 90 scheduled results: 72 `ok`,
18 `not_applicable`) is a wiring health check. It shows expected mechanical behavior such as:
`random` failing the A goal within horizon and showing negative reward, `memory`/`full` reaching C
thresholds while `planner` does not, and Family D episodes terminating at traps on seed 0. Because
`n=1`, bootstrap CIs collapse to points and paired p-values carry no inferential weight. No
conclusions about comparator superiority should be drawn from this smoke run. A controlled benchmark
is blocked (see readiness report).
