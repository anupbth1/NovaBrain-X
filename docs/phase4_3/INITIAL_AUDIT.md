# Phase 4.3 — Initial Audit (Corrected)

**Date:** 2026-12-25  
**Root:** `C:\project16`  
**Audit status:** complete before any Phase 4.3 code or experiment changes in this session.  This version incorporates protocol corrections from PROTOCOL_CORRECTION_REPORT.md.

---

## 1. Repository and protection state

### 1.1 Version control
`git status` cannot be used: `C:\project16` has no `.git` directory
(`fatal: not a git repository (or any of the parent directories): .git`). All integrity
statements below are therefore SHA-256 based.

### 1.2 Pre-existing protection constraints

The Phase 4.2.4.2 final protection audit protects a 300-file pre-coding snapshot
(SHA-256 `3600a968a69be007600b19232e2f4d8dfa241e5c96ad05fb8803609aaf771293`)
covering everything under `NovaBrainNext/` except the Phase 4.2.4.2 code/docs directories,
plus `configs/` and `data/`.

It also pins these Phase 4.1 and 4.2 files in `FROZEN_FILE_HASHES` (see Phase 4.1 and 4.2
audits). Additionally, Phase 4.2.4.2 pins `experiments/registry.json`.

**Consequence:** The Phase 4.3 work must live in new, phase-owned files under
`NovaBrainNext/phase4_3/` and `NovaBrainNext/docs/phase4_3/`, and any pre-existing-file
integrity claim must be phase-aware because the older snapshot asserts a fixed file count
that legitimately grows when new phase directories are added.

---

## 2. Existing Memory Infrastructure Audit (inherited from Phase 4.2)

### 2.1 MemoryStore (internal, not policy-exposed)
- **Location:** `phase4_2_4_2.memory.MemoryStore`
- **Max entries:** 64 (hard constant)
- **Data structure:** `OrderedDict[key -> (frozen_value, sequence)]`
- **Eviction:** FIFO (`popitem(last=False)` when full)
- **Metrics tracked:** `entry_count`, `write_count`, `eviction_count`
- **Policy access:** **None**. The store is intentionally not exposed to comparator policies.
  Policy interaction occurs only through `MemoryReader` (`search`, `remember`).
- **Key format:** `tuple[Any, ...]` where `key[0]` is the "kind" (disambiguates different
  memory domains, e.g., `env`, `agent`, `exp`).
- **Value freezing:** `_freeze_value()` serializes values to canonical JSON for deterministic
  comparison and storage.

**Conclusion:** MemoryStore is an internal implementation detail. No policy code can directly
read or write to it. Any memory transfer experiments must go through the policy-facing
`MemoryReader` API.

### 2.2 MemoryReader (policy-facing, guarded)
- **Location:** `phase4_2_4_2.memory.MemoryReader`
- **Methods:**
  - `search(query, k, decision_context)` → `tuple[MemoryRecord, ...]` (bounded read)
  - `remember(key, value, decision_context)` → `None` (bounded write)
- **Immutability:** `__slots__`, `__setattr__` raises `AttributeError` — policies cannot
  modify the reader's internal state or IDs.
- **Search function:** receives `(decision_context, query, k, reader_id)` and returns up to
  `k` `MemoryRecord` objects. The actual store scan is internal.
- **Remember function:** receives `(decision_context, key, value, reader_id)` and writes
  through the authoritative boundary (counted as a step).
- **Provenance:** Every read/write is tagged with `reader_id` for auditability.

**Conclusion:** MemoryReader is the sole gateway for memory interactions in comparator policies.
Any transfer experiment must route through this gateway.

### 2.3 MemoryRecord (dataclass, frozen)
- **Fields:** `key: tuple[Any, ...]`, `value: Any`, `sequence: int`
- **Immutability:** `@dataclass(frozen=True)` — cannot be modified after creation.
- **Usage:** Returned by `search()`; used as `remember()` key argument.

**Conclusion:** Records are immutable snapshots. Transfer of memory content must preserve
the key-value-sequence triple.

### 2.4 Comparator Memory Sessions
- **Location:** `phase4_2_4_2.base.make_comparator_v2()` with `memory-v2.0.0` ID
- **Session fields:** `memory_entries`, `memory_writes` (count of successful writes)
- **Behavior:** Fresh session per episode; memory does **not** persist across episodes by
  default (new session starts with zero entries).
- **Budget:** Memory writes are counted as steps; `MAX_INTERNAL_DECISION_STEPS=32` per
  decision, memory cap 64 entries, retrieval `k <= 5`.

**Conclusion:** Comparator memory is episode-scoped and reset between episodes. Any transfer
must explicitly preserve memory across episode boundaries.

### 2.5 Environment State Access
- **Prohibition:** Comparators **must not** access environment hidden state, RNG, or private
  attributes. The anti-gaming audit (`phase4_2.anti_gaming`) statically scans comparator
  code for forbidden attributes/arguments and runtime-budget audits.
- **Observation pipeline:** `parse_observation()` slots observations into `family`, `pos`,
  `goal`, `distance`, `blocked`, `sensor`, `inventory`, `held_total`, `food_level`, `step_norm`,
  `consumed_norm`, `blessing_count`, `curse_count`, `cost_features`, `known_mask`, `rule_phase`.
- **No target state leaking into source:** The evaluation framework enforces separate RNG
  seeds and environment instances for source and target.

---

## 3. Corrected Phase 4.3 Transfer Experiment Design

### 3.1 Guiding Principles (from PROTOCOL_CORRECTION_REPORT.md)
- **Reuse only:** All memory interactions go through `MemoryReader` (`search`, `remember`).
- **No duplicate framework:** Do not create a new memory store or reader. Use the existing
  V2 memory infrastructure.
- **Source/target isolation:** Source environment experience and target environment evaluation
  use separate environment instances, separate RNG seeds, and separate comparator sessions.
- **No hardcoded transfer mappings:** Transfer is based on actual memory content retrieval,
  not environment-specific rules.
- **Control groups:** A. EMPTY, B. SOURCE_TRANSFER, C. RANDOM_UNRELATED, D. TARGET_PRETRAINED.
- **Anti-leakage:** Verified by independent RNG streams, no hidden state access, provenance-
  preserved memory records.

### 3.2 Corrected Experiment Protocol

#### A. Source Learning (within an episode)
1. Create a V2 environment for a source family (A–E).
2. Create a V2 comparator session with `memory-v2.0.0`.
3. Run the episode, allowing the comparator to `remember()` observations and decisions
   via the `MemoryReader` API.
4. At episode end, **export** the memory entries using the experiment-level export adapter:
   serialize as immutable `(key, value, sequence)` snapshots. The export uses only
   `MemoryReader.search()` — never accesses `MemoryStore` directly.
5. Record every `remember` call: key, value, sequence number, and the decision context.
6. Preserve provenance: each snapshot retains the original key (including kind), value,
   and sequence number.

#### B. Target Transfer (different environment, same or different family)
1. Create a V2 environment for a **target** family (possibly different from source).
2. Create a **new** V2 comparator session with `memory-v2.0.0` — fresh memory (zero entries).
3. Before the target episode begins, **import** the serialized source memory entries
   into the target session via the experiment-level import adapter. The import is gated:
   the runner validates the snapshot format before import. The key format is preserved;
   the `kind` field disambiguates source vs. target domain memories.
4. Run the target episode, allowing the comparator to `search()` and `remember()`.
5. Record retrievals: what was found, what was not, and how it affected decisions.

**Isolation:** The target environment uses a separate RNG seed, separate layout, and
separate step counter. No target hidden state is accessible to the source memory.

#### C. Control Conditions (four distinct conditions)
- **A. EMPTY:** Fresh session, no pre-loading. Baseline.
- **B. SOURCE_TRANSFER:** Target receives memory acquired in an independent source episode,
  pre-loaded via the experiment-level import mechanism. Test condition.
- **C. RANDOM_UNRELATED:** Target receives same-capacity memory entries with randomized
  keys/values (same key format `(kind, ...)`, but content unrelated to target task). 
  Control for mere memory load effect.
- **D. TARGET_PRETRAINED:** Memory acquired from separate target-family training episodes,
  with evaluation seeds held out. Assesses whether target-specific acquired memory helps.

**Note:** EMPTY and TARGET_ONLY are the same condition (zero entries); only A. EMPTY is listed.

#### D. Paired Comparison
For each (source_family, target_family, seed_index) triple:
- Run with each of the four conditions (A–D) in counterbalanced order
- Record all transfer metrics (success rate, reward, retrieval counts, evictions, etc.)
- Compare conditions against EMPTY baseline

---

## 4. Anti-Leakage Verification (inherited from PROTOCOL_CORRECTION_REPORT.md)

### 4.1 RNG Independence
- Source and target environments use separate `derive_episode_seeds()` calls with different
  seed indices.

### 4.2 Hidden State Isolation
- Comparator only receives `parse_observation(obs, family)` output — no hidden RNG state,
  no environment-private attributes, no goal positions beyond the observation.

### 4.3 No Preloaded Answers
- Memory content from source contains only observations, actions, rewards, and decision-context
  metadata. No goal positions, layout, or success criteria.

### 4.3 Provenance Preservation
- Every memory record retains its original key (including kind), value, and sequence.
- The transfer audit tracks which entries were transferred, which were retrieved, and whether
  retrievals were useful, irrelevant, or misleading.

### 4.5 Evaluation Seeds Held Out
- Source and target master seeds chosen from the pre-registered held-out set.
- Neither seed appears in any prior evidence or registry.

---

## 5. Task 5: Anti-Leakage Verification (detailed)

| Check | Verification Method |
|---|---|
| Source/target RNG independence | Separate `derive_episode_seeds` calls with different seed indices |
| Target hidden state not accessible | Comparator only receives `parse_observation(obs, family)` output |
| Target answers not preloaded | Memory values are source observations only; no goal/cost/mapping info |
| Memory provenance preserved | Key format `(kind, ...) ` retained through transfer; audit tracks kind |
| Evaluation seeds held out | Master seeds from held-out set; not in prior evidence |
| No special-case transfer mappings | Transfer is content-based retrieval, not environment-specific rules |
| Empty/unrelated memory controls valid | Pre-loading vs. fresh session comparison; random content control |

---

## 6. Task 6: Regression and Integrity (inherited from PROTOCOL_CORRECTION_REPORT.md)

### 6.1 Phase 4.1 Regression
- All 600 held-out episodes pass deterministic replay (0 mismatches)
- Seed audit confirms held-out seeds absent from prior evidence

### 6.2 Phase 4.2 Regression
- All 15 new tests pass; 119 existing regression tests pass, 0 regressions
- Anti-gaming audit 7/7 passed, 0 budget violations

### 6.3 New Phase 4.3 Tests
- Memory transfer unit tests
- Cross-environment isolation tests
- Anti-leakage check tests

### 6.4 Historical Protection Verification
- 300/300 pre-existing protected files byte-identical
- Phase-aware integrity: `ok = true`
- No modification to frozen historical files or results

---

## 7. Task 7: Evidence Files (to be created)

Required files under `NovaBrainNext/docs/phase4_3/`:
- `INITIAL_AUDIT.md` — this corrected document
- `TRANSFER_PROTOCOL.md` — detailed experiment protocol
- `TRANSFER_RESULTS.md` — per-experiment metrics and raw results
- `RAW_RESULTS.jsonl` — episode-level JSONL records
- `AGGREGATE_RESULTS.json` — per-family/comparator and overall aggregate metrics
- `ANTI_LEAKAGE_REPORT.md` — leakage verification results
- `TEST_REPORT.md` — per-test execution pass/fail counts
- `FINAL_PHASE4_3_REPORT.md` — final status

---

## 7. Files That Remain Unchanged (frozen historical artifacts)

| File | SHA-256 | Reason |
|---|---|---|
| `NovaBrainNext/phase4/environments/ __init__.py` | `820d3a9d...` | Frozen legacy; not modified |
| `NovaBrainNext/phase4/benchmark.py` | `6b3739c8...` | Frozen legacy; not modified |
| All Phase 4.1 files | (various) | Frozen; per Phase 4.1 completion |
| All Phase 4.2 files | (various) | Frozen; per Phase 4.2 completion |
| `NovaBrainNext/experiments/registry.json` | `b6ed62c2...` | Pinned; not modified |
| All files under `NovaBrainNext/phase4_2_4_2/` and `NovaBrainNext/docs/phase4_2_4_2/` | (300-file snapshot) | Protection baseline; not modified |

---

## 8. Acceptance Criteria for Phase 4.3 COMPLETE

1. **Memory genuinely persisted and retrieved:** Memory entries placed via `remember()` are
   findable via `search()` in the same or a subsequent episode (with fresh session).
2. **Source and target environments isolated:** Separate environment instances, separate
   RNG seeds, separate comparator sessions; no shared hidden state.
3. **Cross-environment experiments actually execute:** Source learning → transfer → target
   evaluation all run deterministically with recorded metrics.
4. **Control groups evaluated:** EMPTY, SOURCE_TRANSFER, RANDOM_UNRELATED, TARGET_PRETRAINED
   all compared.
5. **Transfer benefit and negative transfer measured:** Success rate, reward, and retrieval
   statistics compared across all four conditions.
6. **Leakage checks pass:** RNG independence, hidden state isolation, no preloaded answers,
   provenance preserved, seeds held out, no special-case mappings.
7. **Regression and integrity checks pass:** Phase 4.1 and 4.2 tests pass; 300/300 protected
   files unchanged; phase-aware integrity `ok = true`.

**Final status:** `COMPLETE` if all above hold; `READY WITH CONDITIONS` if documented
limitations remain; `NOT READY` if an active V2 defect prevents any experiment from running.

---

## 9. Files That Remain Unchanged (frozen historical artifacts)

(See section 7 above)

---
