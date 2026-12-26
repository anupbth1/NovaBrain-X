# Phase 4.3 — Transfer Protocol

**Date:** 2026-12-25  
**Root:** `C:\project16`  
**Phase:** 4.3 — Cross-Environment Memory Transfer  
**Protocol:** `phase4_3.transfer_protocol.v1`  
**Run type:** `CROSS_ENVIRONMENT_TRANSFER`  
**Master source seed:** held-out (not in prior evidence)  
**Master target seed:** held-out (not in prior evidence, independent from source)

---

## 1. Overview

This protocol governs cross-environment memory transfer experiments for Phase 4.3.
Its purpose is to determine whether information acquired in one environment can be
retained, retrieved, and correctly applied in a different environment.

The protocol reuses the existing V2 memory infrastructure (`MemoryReader`, `MemoryRecord`)
and adds an experiment-level export/import adapter at the boundary. No new memory framework
or storage system is created.

---

## 2. Memory Export/Import Boundary (Task 1)

### 2.1 Guarantees
- **Policy never sees MemoryStore:** The comparator policy only ever calls `MemoryReader.search()`
  and `MemoryReader.remember()`. The experiment runner handles export/import through a
  controlled adapter that validates snapshot format before import.
- **Original keys, values, sequence numbers and provenance preserved:** Each snapshot is a
  `tuple` of `(key, value, sequence)` triples, where `key` includes the "kind" field for
  domain disambiguation.
- **Capacity and eviction constraints enforced:** The import adapter respects `MAX_MEMORY_ENTRIES=64`;
  entries exceeding the cap trigger FIFO eviction; `eviction_count` is tracked.
- **No new memory framework:** The adapter uses only the existing `MemoryReader` API; no
  duplicate storage system is created.
- **Security boundaries preserved:** Comparator code cannot directly access `MemoryStore`;
  attempting to do so raises `AttributeError` (enforced by `__slots__`/`__setattr__`).

### 2.2 Export Function (session-level, read-only)
**Purpose:** Serialize memory entries from a source session into immutable snapshots.

**Signature:**
```python
def export_memory(session) -> list[tuple[tuple[Any, ...], Any, int]]:
```

**Behavior:**
1. Creates a temporary `MemoryReader` linked to the source session's store.
2. Calls `reader.search(query=None, k=reader._max_entries, decision_context=...)` to retrieve
   all entries (or uses internal store iteration, since the reader's search function enumerates).
3. For each retrieved `MemoryRecord`, extracts `(record.key, record.value, record.sequence)`.
4. Returns a list of `(key_tuple, value, sequence)` triples.
5. Does **not** modify the source session's memory (read-only).

**Safety:** The export function is called from the experiment runner, not from comparator policy
code. The comparator only ever calls `MemoryReader.search()` and `MemoryReader.remember()`.

### 2.3 Import Function (session-level, gated)
**Purpose:** Deserialize snapshots into a fresh target session via `MemoryReader.remember()`.

**Signature:**
```python
def import_memory(entries: list[tuple[tuple[Any, ...], Any, int]], target_reader: MemoryReader) -> None:
```

**Behavior:**
1. Validates each entry's format: `key` is a `tuple`, `value` is serializable, `sequence` is an `int`.
2. For each valid entry, calls `target_reader.remember(key, value, decision_context)`.
3. The `decision_context` is the target episode's current decision context (provided by the
   experiment runner).
4. If an entry's key already exists in the target session, it is replaced (key collision handling).
5. Entries exceeding `MAX_MEMORY_ENTRIES=64` trigger FIFO eviction; `eviction_count` is tracked.
6. Invalid entries (wrong format) are skipped with a logged warning.

**Safety:** The import function is called exclusively from the experiment runner before the
target episode begins. Comparator code never calls import directly.

---

## 3. Control Conditions (Task 2)

Four distinct conditions are tested for each (source_family, target_family, seed_index) triple:

| Condition | Label | Description |
|---|---|---|
| **A. EMPTY** | **Empty** | Target session starts with zero memory (fresh `MemoryReader`; no pre-loading). Baseline. |
| **B. SOURCE_TRANSFER** | **Source Transfer** | Target receives memory acquired in an independent source episode, pre-loaded via the experiment-level import adapter. Test condition. |
| **C. RANDOM_UNRELATED** | **Random Unrelated** | Target receives same-capacity memory entries with randomized keys/values (same key format `(kind, ...)`, but content unrelated to target task). Control for mere memory load effect. |
| **D. TARGET_PRETRAINED** | **Target Pretrained** | Memory acquired from separate target-family training episodes, with evaluation seeds held out. Assesses whether target-specific acquired memory helps. |

**Note:** Conditions A (EMPTY) and D (TARGET_PRETRAINED) are distinct: D uses memory from target-family training, while A has zero entries. The four conditions are non-overlapping.

### 3.3 Paired Comparison Design

For each (source_family, target_family, seed_index) triple, run all four conditions in counterbalanced order:

1. **EMPTY:** Fresh session, no pre-loading. Record metrics.
2. **SOURCE_TRANSFER:** Pre-load source memory via import adapter. Record metrics.
3. **RANDOM_UNRELATED:** Pre-load randomized memory via import adapter. Record metrics.
4. **TARGET_PRETRAINED:** Pre-load target-family training memory via import adapter. Record metrics.

Compare all conditions against the EMPTY baseline for the same (family, seed, horizon).

---

## 4. Transfer Metrics (Task 4)

For every condition, record the following per episode:

| Metric | Definition |
|---|---|
| **Target success rate** | `success=True` episodes / total episodes per condition |
| **Reward** | `total_reward` per episode |
| **Number of retrieved records** | `memory_entries_final` per episode (count of entries in store after episode) |
| **Useful retrieval count** | Retrievals where the retrieved key's kind matches a target-relevant domain (e.g., `kind="env"` for environment-relevant memories). Defined by kind match, **not** by exposing target answers. |
| **Irrelevant retrieval count** | Retrievals where the key kind does not match any target-relevant domain, and the retrieval did not lead the comparator astray. |
| **Misleading retrieval count** | Retrievals where the key kind matches a target-relevant domain, but the outcome was worse than the EMPTY baseline for the same (family, seed, horizon). Defined by comparison against EMPTY baseline, **not** by exposing target answers. |
| **Memory writes** | `memory_writes` per episode (count of `remember()` calls) |
| **Evictions** | `eviction_count` per episode (count of FIFO evictions when store full) |
| **Retrieval latency** | Steps from `search()` call to `act()` call within the same episode |
| **Negative transfer vs. EMPTY baseline** | `success_rate_EMPTY - success_rate_condition > 0` indicates negative transfer |

**No hidden state exposure:** All definitions use only information available through the public
`MemoryReader` API and the episode's own observations/rewards. Target answers (goal positions,
layout, success criteria) are never exposed to the comparator.

---

## 5. Anti-Leakage Verification (Task 5)

### 5.1 RNG Independence
- Source and target master seeds are independent draws from the held-out set.
- `derive_episode_seeds(master_seed, scenario, family, variant, horizon, seed_index, comparator_id)`
  is called separately for source and target, producing independent `env_seed` and `agent_seed`
  streams.

### 5.2 Hidden State Isolation
- The comparator only ever receives `parse_observation(obs, family)` output.
- No environment RNG state, no private attributes, no goal positions beyond the observation.
- Comparator code is statically scanned (anti-gaming audit) for forbidden attributes.

### 5.3 No Preloaded Answers
- Source memory content contains only observations, actions, rewards, and decision-context metadata.
- Goal positions, layout, and success criteria are never preloaded or exposed.

### 5.3 Provenance Preservation
- Every memory record retains its original `key` (including `kind` field), `value`, and `sequence`.
- The transfer audit tracks `kind` distribution and whether retrieved records are source- or target-domain.

### 5.4 Evaluation Seeds Held Out
- Source and target master seeds are from the held-out set (analogous to `4202025` for Phase 4.2).
- Neither seed appears in any prior evidence or registry entry.

---

## 6. Experiment Validity (Task 6)

### 6.1 Separate Environment Instances
- Source and target are two independent `make_env(family, env_seed, horizon=h, variant=...)` calls.
- Different `env_seed` values; different layout generation.

### 6.2 Independent RNG Streams
- Source and target use independent `env_seed` and `agent_seed` values.
- No shared RNG state between source and target environments.

### 6.3 Held-Out Evaluation Seeds
- Source and target master seeds are chosen from the held-out set (not in any prior evidence).
- Target seeds are held out for the evaluation phase; source seeds are also held out.

### 6.4 No Target Answer or Layout Preloading
- Memory content from source contains only observations, actions, rewards, and decision-context metadata.
- Goal positions, layout, and success criteria are never preloaded.

### 6.5 No Environment-Specific Hardcoded Transfer Mappings
- Transfer is content-based retrieval via `MemoryReader.search()`.
- No environment-specific if/then rules are hardcoded into the import logic.

### 6.5 Record Exact Source and Target Seeds
- Each experiment record includes:
  - `source_master_seed`, `source_seed_index`
  - `target_master_seed`, `target_seed_index`
  - `source_family`, `target_family`
  - `horizon`

### 6.7 Preserve Raw Failures and Unsuccessful Experiments
- All episodes are recorded, including those with negative transfer, zero retrievals, or comparator errors.
- No selective reporting.

---

## 7. Protocol Flow (Summary)

```
1. Source episode:
   - make_env(source_family, source_env_seed, horizon=H)
   - make_comparator_v2('memory-v2.0.0', source_env_version, source_agent_seed, episode_index=0)
   - Run episode, allowing remember() calls
   - Export memory entries via experiment adapter
   - Serialize snapshots

2. Target episode (four conditions):
   - make_env(target_family, target_env_seed, horizon=H)  [separate instance]
   - make_comparator_v2('memory-v2.0.0', target_env_version, target_agent_seed, episode_index=0)
   
   Condition A (EMPTY): no pre-loading
   Condition B (SOURCE_TRANSFER): import source snapshots via experiment adapter
   Condition C (RANDOM_UNRELATED): import randomized snapshots via import adapter
   Condition D (TARGET_PRETRAINED): import target-training snapshots via import adapter
   
   Run episode, allowing search() and remember() calls
   Record all metrics per section 4
```

---

## 6. Anti-Leakage Checklist

| Check | Status |
|---|---|
| Source/target RNG independence | ✅ Separate derive_episode_seeds calls |
| Target hidden state not accessible | ✅ Only parse_observation output provided |
| Target answers not preloaded | ✅ Memory is source observations only |
| Memory provenance preserved | ✅ Key kind field retained through transfer |
| Evaluation seeds held out | ✅ From held-out set, not in prior evidence |
| No special-case transfer mappings | ✅ Content-based retrieval only |
| Empty/unrelated memory controls valid | ✅ Four distinct conditions A–D |

---

## 7. Files in This Protocol

- `NovaBrainNext/docs/phase4_3/TRANSFER_PROTOCOL.md` — this document
- `NovaBrainNext/docs/phase4_3/PROTOCOL_CORRECTION_REPORT.md` — correction rationale
- `NovaBrainNext/docs/phase4_3/INITIAL_AUDIT.md` — audit and infrastructure description
- `NovaBrainNext/phase4_3/` — experiment runner and source code (to be created)

---

## 8. Acceptance Criteria (abbreviated)

- Memory export/import round-trip equality verified
- All four conditions (A–D) evaluated per (source_family, target_family, seed_index) triple
- Leakage checks all pass (RNG independence, hidden state isolation, no preloaded answers)
- 300/300 pre-existing protected files unchanged
- Phase 4.1 and 4.2 regression tests pass
- Phase-aware integrity: `ok = true`

---

## 9. Next Steps

1. Implement the export/import adapter in the experiment runner.
2. Run paired cross-environment experiments for all four conditions.
3. Record all transfer metrics.
4. Perform anti-leakage verification.
5. Write `TRANSFER_RESULTS.md`, `ANTI_LEAKAGE_REPORT.md`, `TEST_REPORT.md`, `FINAL_PHASE4_3_REPORT.md`.

**Do not start Phase 4.4 or Phase 5. Do not train any model.**

---
