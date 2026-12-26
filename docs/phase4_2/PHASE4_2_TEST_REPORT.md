# Phase 4.2 Test Report

All commands were run from `C:\project16` unless a working directory is stated. No benchmark mode
was executed. No protected Phase 4.1 or original NovaBrain-X file was edited.

## 1. Summary

| Suite / check | Result | Counts |
|---|---|---|
| New Phase 4.2 tests (`NovaBrainNext/phase4_2/tests`) | **PASS** | 15 passed, 0 failed |
| Existing suites (`NovaBrainNext/tests` + `NovaBrainNext/phase3/tests`) | **PASS** | 119 passed, 0 failed, 0 regressions observed |
| Invariant audit (`phase4_2.invariants`) | **FAIL (expected findings)** | 56 checks: 27 pass, 22 fail, 7 documentation discrepancies, 0 not verifiable; 21 high-severity issues (20 high failures + 1 high documentation discrepancy) |
| Anti-gaming audit (`phase4_2.anti_gaming`) | **PASS** | 7/7 checks passed; 25 episodes budget-audited, 0 violations |
| Deterministic smoke run | **PASS (wiring only)** | 90 scheduled results: 72 `ok`, 18 `not_applicable`; digest stable |
| Compatibility gateway (`verify_compat.py --write-report`) | **PASS** | `ok: true`, unexpected changes `[]`; only allowed gateway report updated |

Existing-suite breakdown: `tests/test_novabrain_next.py` 16 + `tests/test_registry.py` 2 = 18; phase3
suites total 101 (12 + 22 + 11 + 7 + 10 + 6 + 11 + 11 + 4 + 7). Total 119. The collected Phase 4.2
suite is 7 tests in `test_comparators_metrics_anti.py` + 8 in `test_horizon_scenarios.py` = 15.

## 2. New Phase 4.2 test coverage

`test_horizon_scenarios.py` (8 tests):
- all 15 family/tier horizon cells and statuses, original `max_steps`, blockers, and
  `benchmark_eligible: false`;
- `make_env` gating: Family B raises `HorizonNotSupportedError` at all tiers; tier3 A/C/D raise
  without `allow_extended=True`, work only with the extended variant, expose the raised
  `max_steps`, produce a distinct `variant_config_hash`, and leave original environments/hashes
  unchanged;
- nine-scenario registry letters A–I, criteria present, domain-separated seed streams and seed
  independence;
- every family × tier episode path including structured skips;
- exact deterministic reruns (non-timing fields), seed independence for env/agent streams;
- config/variant hash differences and JSON serialization round-trip;
- all nine scenarios dispatch through their evaluators and produce structured evaluations;
- fresh memory reset between episodes and comparators.

`test_comparators_metrics_anti.py` (7 tests):
- all six comparators valid, budgeted and bounded on applicable families;
- Family B action space includes `5` for every comparator;
- failure recovery logic and evaluator reasons;
- dynamic replanning detection for A and E and evaluator behavior;
- loop detection, productive vs unproductive cycles, constant-action termination;
- Wilson CI, bootstrap determinism, summary stats, McNemar, permutation p-value, Cohen's h/d,
  paired comparisons, aggregate metrics and failure categories;
- observation-sensitivity probe and full anti-gaming audit (7 checks, expected ids).

## 3. Commands and observed outcomes

```powershell
# New Phase 4.2 tests
python -m pytest NovaBrainNext/phase4_2/tests -q --disable-warnings
# -> 15 passed

# Existing regression suites
python -m pytest NovaBrainNext/tests NovaBrainNext/phase3/tests -q --disable-warnings
# -> 119 passed

# Invariant audit (exits 1 because frozen Phase 4.1 blockers exist)
cd C:\project16\NovaBrainNext
python -m phase4_2.invariants --out docs/phase4_2/PHASE4_2_INVARIANT_AUDIT.json
# -> total 56, pass 27, fail 22, documentation_discrepancy 7, not_verifiable 0, high_severity_failures 21

# Anti-gaming audit
python -m phase4_2.anti_gaming --out docs/phase4_2/PHASE4_2_ANTI_GAMING_AUDIT.json
# -> 7 passed, 0 failed

# Smoke wiring run (1 seed; tier3 A/C/D opt-in)
python -m phase4_2.harness --mode smoke --allow-extended --out docs/phase4_2/PHASE4_2_SMOKE_RESULTS.json
# -> results 90, status_counts {not_applicable: 18, ok: 72}
# -> deterministic_digest a39a4b8ead1b7cd78a1b75b6da188a2b583953363295d05b62173bbb48ac78b0

# Guard check: unapproved benchmark is refused
python -m phase4_2.harness --mode benchmark --seeds 1
# -> exit 2: --mode benchmark requires --approve-benchmark

# Compatibility gateway
cd C:\project16
python NovaBrainNext\scripts\verify_compat.py --write-report
# -> ok: true; unexpected_changes: []; all_important_unchanged_except_documented: true
```

The smoke digest was reproduced across two separate invocations with identical output. Timing and
RSS fields are nondeterministic and are excluded from the digest by design. `inference_time_ms`,
`wall_time_ms`, and `process_rss_mb` remain in records for resource reporting.

## 4. Protection accounting

- Baseline created before implementation: `PHASE4_2_PROTECTION_BASELINE.json` — 121 files under
  `NovaBrainNext` (excluding caches and `docs/phase4_2`), 12 registry entries, original 6 protected
  NovaBrain-X hashes, `verify_compat ok=true`.
- Against that baseline: **120 unchanged, 1 changed, 0 missing**. The single change is
  `NovaBrainNext/baseline/compat_verification.json`, regenerated by the sanctioned
  `verify_compat.py --write-report` gateway. The separate gateway snapshot tracks 248 root-level
  files: 244 unchanged, 4 documented intentional historical changes, 0 missing, 0 unexpected
  changes; all 6 original protected NovaBrain-X files are unchanged and 0 unexpected new files
  appeared outside `NovaBrainNext`.
- `phase4_1` invariant: every baseline file under `NovaBrainNext/phase4/` is byte-unchanged. The
  original 6 registry entries are unchanged; Phase 4.2 did not modify `registry.json`.
- Registry baseline verification: 12 registry entries before and after; canonical SHA-256 hashes
  of each of the original 6 entries (`core`, `memory`, `world_model`, `planning`, `continual`,
  `agent`) match the baseline exactly.

## 5. Regression and risk notes

- No existing test regressed. Existing tests do not exercise the new Phase 4.2 modules; the new
  suite is the authoritative coverage for them.
- The invariant audit's failures are not test failures in the new code: they are empirical
  contradictions in frozen Phase 4.1 artifacts that must block a controlled benchmark.
- The smoke run is a wiring check (`n=1` per cell) and is not evidence of comparator performance or
  of environment validity.
