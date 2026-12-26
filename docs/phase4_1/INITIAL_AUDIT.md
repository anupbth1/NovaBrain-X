# Phase 4.1 — Initial Audit

**Date:** 2026-12-25
**Root:** `C:\project16`
**Audit status:** complete before any Phase 4.1 code, test, or result changes in this session.

This audit inspects the existing Phase 4.1 implementation, tests, results, and reports under
`NovaBrainNext/phase4/`, the frozen protection manifests that cover them, and the later V2
implementations that can be reused. No Phase 4.1 file was modified to produce this audit.

---

## 1. Repository and protection state

### 1.1 Version control

`git status` cannot be used: `C:\project16` has no `.git` directory
(`fatal: not a git repository (or any of the parent directories): .git`). All integrity statements
below are therefore SHA-256 based.

### 1.2 Pre-existing protection constraints

The Phase 4.2.4.2 final protection audit (`NovaBrainNext/phase4_2_4_2/protection.py`) protects a
300-file pre-coding snapshot (SHA-256
`3600a968a69be007600b19232e2f4d8dfa241e5c96ad05fb8803609aaf771293`) covering everything under
`NovaBrainNext/` except the Phase 4.2.4.2 code/docs directories, plus `configs/` and `data/`.
It also pins these Phase 4.1 files in `FROZEN_FILE_HASHES`:

| File | SHA-256 |
|---|---|
| `NovaBrainNext/phase4/environments/ __init__.py` | `820d3a9db17496551fe60f538ff9f7e81ee55a1bf9cfe6fdbf83464d666c68a6` |
| `NovaBrainNext/phase4/benchmark.py` | `6b3739c80630246152b748bcee57f9321b5752c7de5d90084471984c45fbcd78` |
| `NovaBrainNext/phase4/PHASE4_1_RESULTS.json` | `5af4635b3da55d302d4559a9dd4877e6cc48b84618fde8c3a1569cd29575ebde` |
| `NovaBrainNext/phase4/PHASE4_1_LEAKAGE_AUDIT_RESULTS.json` | `23782c8bc7df8fa231ca0543fd73b9ff61c23c2f63c8a274485ab41166852df8` |

`NovaBrainNext/experiments/registry.json` is also pinned
(`b6ed62c2d156560562f2cbe1f863151d71ca2f3a0011c43feec8bff3437ab72e`).

**Consequence:** the broken legacy Phase 4.1 environment and benchmark files cannot be repaired
in place without invalidating frozen historical hashes and evidence. They remain immutable
historical artifacts. Corrected Phase 4.1 work must live in new, phase-owned files, and any
pre-existing-file integrity claim must be phase-aware because the older snapshot asserts a fixed
file count that legitimately grows when new phase directories are added.

---

## 2. Commands actually run during this audit

| Command | Observed result |
|---|---|
| `git status` | Not a git repository (exit 128). |
| `python -m pytest -o addopts="" --collect-only -q NovaBrainNext/phase4` | `no tests collected, 2 errors`: `import_test.py` (`NameError: name 'PYEOF' is not defined` at line 27) and `test_leakage2.py` (`ImportError: cannot import name 'EnvA' from 'environments'`). |
| `python -c "import json; json.load(open('NovaBrainNext/phase4/PHASE4_1_RESULTS.json'))"` | `JSONDecodeError: Expecting value: line 7240 column 18 (char 139980)`. |
| Legacy environment probe via `importlib.util.spec_from_file_location` on `phase4/environments/ __init__.py` | Confirmed the behaviours listed in §3 below. |
| `python -m pytest NovaBrainNext/phase4_2_4_2/tests -q --disable-warnings` | All tests pass before this session's additions (baseline run, exit 0). |
| Python version | `Python 3.12.10`. |

The historical JSON file is 147,219 bytes / 7,240 lines and ends mid-object at
`"success": ` after run index 480 and the start of run index 481. Its SHA-256 matches the frozen
hash above. It is therefore an aborted, invalid artifact and cannot support any metric claim; it is
not repaired here because it is frozen historical evidence.

---

## 3. Verified Phase 4.1 defects

Severity reflects impact on the Phase 4.1 goal ("determine whether NovaBrainNext makes reliable
decisions in unseen synthetic environments").

### D01 — Legacy environment module has a dead duplicate Family A class and an unused base class
**Severity:** Medium (structural/correctness hazard)
**Location:** `NovaBrainNext/phase4/environments/ __init__.py`
- `class EnvironmentFamilyA` is defined twice: lines 69–149 and lines 173–326. The second
  definition silently shadows the first. The first `step` body is a placeholder that only
  increments a counter and executes `pass` (lines 108–122); `_get_obs` reads `start_pos` rather
  than the agent position (lines 124–149).
- `Phase41Environment` (lines 40–66) declares an `EnvironmentResult`-returning API and
  `@property` observation/action interfaces, but the five active family classes do not inherit
  from it and return 4-tuples instead.
- **Verified evidence:** `EnvironmentFamilyA.step.__code__.co_firstlineno == 237`; class
  definitions at lines 69 and 173.

### D02 — Family B resource/food dynamics are non-functional
**Severity:** High (environment invalid)
**Location:** `phase4/environments/ __init__.py` lines 330–525
- Collecting food only increments `self.collected["food"]`; it never restores `self.food_level`
  (lines 442–451). `food_level` therefore drains from `1.0` by `0.1` every step and inevitably
  terminates by starvation; no action can prevent it.
- `reset()` never defines `goal_r`/`goal_c`; `_get_obs` falls back to `0.5` in a try/except-free
  `hasattr` expression (lines 494–495) and pads the 11-D vector with zeros (lines 521–523).
- Deposit quantities are not decremented after collection (`dep["collected"] = True` only), and
  no respawn mechanism exists although the design requires respawn times of 5–20 steps.
- **Verified evidence:** 12-step probe on `EnvironmentFamilyB(env_seed=0).reset()` then repeated
  action `0` terminated at step 11 with `food_level = -0.09999999999999987` and collected total 0;
  reward `-4.99`. Even a food-adjacent Collect can never change `food_level`.

### D03 — Family C delayed-effect semantics are broken and allow an infinite reward exploit
**Severity:** High (environment invalid; reward hack)
**Location:** `phase4/environments/ __init__.py` lines 530–734
- A two-step loop `[North, South]` places a blessing at the previous cell and returns to trigger
  it, yielding `+1.0` every two steps indefinitely. **Verified evidence:** action sequence
  `[0, 2, 0, 2, 0, 2]` from reset produced rewards `[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]`.
- Blessings are not consumed on trigger, so the same cell can be re-triggered; the design did not
  specify one-shot/other rules consistently in the legacy code.
- Aging is applied twice for a triggered effect (once inside the trigger branch, lines 624–629,
  then again in the global aging loop, lines 668–681), so fade timing is wrong.
- `reset()` defines no goal (`goal_r`/`goal_c` absent), `step()` has no goal-reached termination
  or success condition, and `_get_obs()` uses a constant reference point `(0.5, 0.5)` with
  placeholder zeros for effect positions (lines 689–734).
- **Verified evidence:** `hasattr(c, "goal_r") == False` and `hasattr(c, "goal_c") == False` after
  reset/step.

### D04 — Family D hidden-state and observation logic is incomplete/non-pure
**Severity:** High (partial-observability mechanism invalid)
**Location:** `phase4/environments/ __init__.py` lines 739–904
- Blocks are generated in `reset()` but `step()` never checks `block_positions`, so blocks have no
  effect on movement and cannot be pushed (no block references in `step`, lines 799–844).
- The four "block" observation features are hard-coded to `1.0` placeholders (lines 863–872), and
  the trap sensor is computed with `self.base_rng.random()` inside `_get_obs()` (lines 879–895).
  Observation access therefore mutates hidden RNG state (non-pure observation) and makes the
  sensor reading depend on how often `_get_obs()` is called rather than only on reset/step.
- **Verified evidence:** `base_rng` bit-generator state changes after five calls to `_get_obs()`;
  `block` does not appear in the `step()` source block. Stepping onto a trap returns
  `reward=-10.0, done=True, info={'trap_triggered': True, ...}` and moves the agent to `(0,0)`
  (trap terminal behaviour itself matches the doc; the missing block mechanics and impure
  observation are the verified defects).

### D05 — Family E cost changes and rule-change signalling do not work
**Severity:** High (environment rules contradicted)
**Location:** `phase4/environments/ __init__.py` lines 909–1093
- `_change_action_costs()` writes only `self.revealed_costs`; it never updates
  `self.true_costs`. At the end of every step the reveal block overwrites
  `self.revealed_costs[action]` with the fixed `self.true_costs[action]` (lines 1023–1024), so a
  cost change is immediately undone for any action taken afterwards.
- `info["rule_change"]` is computed after `self.rule_change_counter` was reset to `0`
  (lines 979–982 and 1028), so it is always `False`.
- The rule-change flag does not add the documented wait action, and `revealed_costs` are not
  reset to unknown; observations (lines 1080–1082) expose `-1` as a cost value once reset/unknown
  states exist.
- **Verified evidence:** after 25 steps on `env_seed=0`, `true_costs` remained
  `{0: 0.5, 1: 0.0, 2: 1.0, 3: 0.5}`, `rule_change` was `False` at steps 20 and 21, and
  `revealed_costs` ended as `{0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}` while all four actions had been
  revealed.

### D06 — Legacy benchmark comparators are stubs, seeding is unfair, and success semantics differ from the design
**Severity:** High (no valid comparator evaluation exists)
**Location:** `NovaBrainNext/phase4/benchmark.py`
- `memory_agent`, `world_model_agent`, `planner_agent`, and `full_agent` are exact copies of
  `random_agent` choosing uniformly from `{0,1,2,3}` (lines 55–76). No memory, world-model,
  planner, or integrated policy is actually evaluated.
- The random/other comparators call `np.random.choice` with the global unseeded NumPy RNG; no
  agent seed is recorded or controlled. Environment layout uses `env_seed` only, so runs are not
  reproducible across processes for non-greedy comparators.
- Family B is sampled with actions `{0,1,2,3}` only; actions `4` (consume) and `5` (collect) are
  never available, contradicting the documented B action space.
- Success for families B–E is `total_reward > 0` (lines 134–140), not the family-specific success
  definitions in `PHASE4_1_ENVIRONMENTS.md` (B: positive food and collected resources; C: goal
  with positive cumulative reward; D: goal without trap; E: goal with total cost < 15).
- Greedy's observation-based navigation only handles absolute coordinates and ignores wrap-around,
  obstacles, and family-specific rules.
- No `memory_updates`, `model_calls`, `denied_calls`, regret, failure rate, CIs, or held-out split
  are implemented or recorded.
- **Verified evidence:** source inspection lines 55–85, 121–149, 183–213. The historical
  `PHASE4_1_RESULTS.json` ends after 480 complete records (truncated at line 7240), so the
  nominally planned 600 runs never completed as valid JSON.

### D07 — Leakage/verification harness is broken and its saved result contradicts the reports
**Severity:** High (no trustworthy leakage evidence)
**Location:** `NovaBrainNext/phase4/` test scripts and reports
- `PHASE4_1_LEAKAGE_AUDIT.md` and `PHASE4_1_ENVIRONMENTS.md` reference
  `NovaBrainNext/phase4/test_leakage.py`; that file does not exist.
- `test_leakage2.py` does `from environments import EnvA, EnvB, EnvC, EnvD, EnvE`, but the
  package directory has no importable `environments` module (the file is
  `environments/ __init__.py` with a leading space in the filename) and exports
  `EnvironmentFamilyA`–`EnvironmentFamilyE`, not `EnvA`–`EnvE`. Pytest collection fails with
  `ImportError`.
- `import_test.py` contains a stray `PYEOF` at line 27, causing a collection-time `NameError`.
  Its `EnvA = getattr(..., 'EnvA', None)` lookups also cannot find the real class names.
- `test_leakage3.py` is an `exec`-based script without pytest test functions or assertions; its
  claimed six-test result in `PHASE4_1_LEAKAGE_AUDIT_RESULTS.json`
  (`passed_tests: 6`, all `pass: true`) has empty `details` for five tests and directly
  contradicts the earlier reports (`PHASE4_1_LEAKAGE_AUDIT.md`: random exploitation failed with
  Family A `0.4 > 0.3`; greedy equivalence errored; reproducibility pending).
- `PHASE4_1_EXPERIMENTS.md` §4 promises five new registry entries and five mirror JSON files;
  `NovaBrainNext/experiments/registry.json` contains only the original six and six `phase3_*`
  entries (12 total), with no Phase 4.1 entry, and no mirror JSON was found. The `PHASE4_1_FINAL_REPORT.md`
  itself still says environment code needs fixes and the benchmark is pending.

### D08 — Legacy reports overstate completion
**Severity:** Medium (evidence integrity)
**Location:** `phase4/PHASE4_1_FINAL_REPORT.md`, `PHASE4_1_ENVIRONMENTS.md`, `PHASE4_1_EXPERIMENTS.md`
- The documents mark the experiment framework and leakage test framework complete even though the
  leakage test file is missing, collection fails, four of six comparators are random stubs, the
  full benchmark never ran to completion, and the saved results JSON is malformed.
- `PHASE4_1_ENVIRONMENTS.md` marks 20% of seeds held out, but no held-out split, seed selection,
  or separation from tuning exists in `benchmark.py` (which uses seeds `0..19` for everything).

---

## 4. Root causes

1. **Unfinished exploratory code was left in the deliverable path.** The environment file contains
   commented redesigns, a shadowed duplicate class, hard-coded placeholders, and `pass` branches.
2. **No executable acceptance gate ran.** Pytest collection errors were not resolved; the reported
   leakage JSON could not have been produced by the broken test files present.
3. **Comparators were stubbed rather than integrated.** The four advanced comparators collapse to
   the same unseeded random action, so no architecture comparison was possible.
4. **Design/implementation drift.** Documented mechanics (food restore, one-shot/fade effects,
   pushable blocks/pure sensors, regenerated action costs, family success definitions, held-out
   seeds, registry entries) are absent or contradicted in code.
5. **Output was not validated.** `PHASE4_1_RESULTS.json` was truncated mid-write and retained as a
   frozen artifact; no load check caught it.
6. **The legacy files are now frozen by a later phase's protection manifest**, so in-place repair
   is forbidden; remediation requires a new, separate Phase 4.1 implementation layer that reuses
   the already-corrected V2 environment and comparator implementations.

---

## 5. Remediation plan for this Phase 4.1 completion

All new work is confined to two new directories, leaving every pre-existing protected file
byte-identical:

- `NovaBrainNext/phase4_1/` — Phase 4.1 protocol, corrected environment binding, evaluated
  full-episode runner, focused tests, leakage/fairness checks, phase-aware integrity verifier.
- `NovaBrainNext/docs/phase4_1/` — required reports, `RAW_RESULTS.jsonl`, and aggregate evidence.

### 5.1 Reuse instead of duplicating

- **Environments:** bind to the existing versioned V2 environments
  `phase4_2_3.envs.make_env` (`A/B/C/D/E-v2.0.0`), which already implement the corrected family
  mechanics (seeded independent RNG streams, reachable layouts, food collect/consume/respawn,
  one-shot spent cells with single-pass fade, pushable blocks and pure sensor sampling, regenerated
  action costs with known masks and rule changes).
- **Comparators:** bind to the six existing versioned Comparator V2 sessions
  `phase4_2_4_2.base.make_comparator_v2` (`random-v2.0.0`, `greedy-v2.0.0`, `memory-v2.0.0`,
  `world-model-v2.0.0`, `planner-v2.0.0`, `full-v2.0.0`), preserving their hard budgets
  (32 internal steps/decision, `k <= 5` retrieval, 64 memory entries, 100 actions/episode) and
  sealed decision records. No comparator source is modified or wrapped to bypass these limits.
- **Seed derivation:** reuse the frozen `phase4_2_4.spec.derive_episode_seeds`, which shares the
  paired `env_seed` across comparators while giving each comparator an agent-seed domain and an
  independent experiment seed.

### 5.2 Held-out evaluation protocol (to be confirmed by executed results)

- New evaluation master seed `4101001` (not present anywhere in the repository or prior
  evidence); new verification-only master seed `4101000` for leakage/replay checks.
- 20 held-out seed indices (`0..19`) × 5 families × 6 comparators = **600 paired episodes**.
- Base environment variants, primary V2 scenario per family, horizons
  `A=50, B=100, C=80, D=60, E=100` (E capped at 100 to respect Comparator V2's 100-action episode
  limit; all within each V2 base maximum).
- No comparator hyperparameter tuning, model fitting, or seed selection is performed in this
  phase; the held-out seeds are fixed before running and never used for development.
- Family success criteria follow the Phase 4.1 design using V2 public/final info:
  A `reached_goal`; B `survived_horizon and food_level > 0 and collected.total > 0`;
  C `reached_goal and cumulative_reward > 0`; D `reached_goal and not trap_triggered`;
  E `reached_goal and total_cost < 15.0`.
- Raw episode records go to `docs/phase4_1/RAW_RESULTS.jsonl`; aggregate metrics, seed audit,
  replay check, leakage checks, and integrity evidence are recorded in the required reports.

### 5.3 Acceptance gate for marking Phase 4.1 COMPLETE

1. All verified defects are remediated in the new binding or explicitly reported as frozen legacy
   artifacts superseded by it, with focused tests.
2. Held-out evaluation is genuinely separate from development and the seed audit shows no prior
   seed usage or collisions.
3. All six comparators execute fairly with paired environments, identical initial observations and
   action spaces, deterministic replay, and no hidden-state access.
4. Raw JSONL and aggregate results are complete, parseable, and internally consistent.
5. New tests pass; applicable later-phase tests pass; the only expected legacy failures are the
   pre-existing fixed-file-count protection assertions, handled by a separate phase-aware
   integrity verifier that proves all previously protected files are unchanged and new files are
   confined to the authorized Phase 4.1 directories.
6. No unexplained high-severity issue remains.
