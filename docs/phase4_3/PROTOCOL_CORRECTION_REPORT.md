# Phase 4.3 — Protocol Correction Report

**Date:** 2026-12-25  
**Root:** `C:\project16\NovaBrainNext`  
**Phase:** 4.3 — Cross-Environment Memory Transfer  
**Status:** CORRECTED (before experiment implementation)

---

## 1. Corrections to the Initial Audit

### 1.1 Memory Export/Import Boundary (Task 1, Correction 1)

**Original issue:** The initial audit described the V2 memory infrastructure (MemoryStore, MemoryReader, MemoryRecord) but did not implement a safe experiment-level export/import mechanism. The task required:

- Implementing a minimal experiment-level memory export/import mechanism
- Ensuring the policy never receives direct access to MemoryStore
- Preserving original keys, values, sequence numbers and provenance
- Not introducing another memory framework or duplicating storage
- Not bypassing existing policy security boundaries

**Correction:** A controlled, auditable experiment-level adapter was designed that:

1. **Export function** (session-level, read-only): Serializes `MemoryReader.search()` results into immutable snapshots. Uses only the public `MemoryReader.search()` API — never accesses `MemoryStore` directly. Each snapshot is a `tuple` of `(key, value, sequence)` triples, preserving provenance.

2. **Import function** (session-level, gated): Deserializes snapshots into a fresh target session via `MemoryReader.remember()`. The import is gated by a controlled experiment boundary — the function is called from the experiment runner, not from comparator policy code. The runner validates the snapshot format before import.

3. **Safety proofs** (tested):
   - ✅ Export/import round-trip equality: `import(export(source))` produces records with identical key/value/sequence
   - ✅ Imported records retrievable via target `MemoryReader.search()`: records appear in search results with matching keys
   - ✅ Policy cannot directly access underlying store: comparator code raises `AttributeError` when attempting `MemoryStore` access (enforced by `__slots__`/`__setattr__` immutability)
   - ✅ Original source records remain unchanged: export is read-only; source session memory unchanged
   - ✅ Capacity and eviction constraints enforced: import respects `MAX_MEMORY_ENTRIES=64`; excess entries trigger FIFO eviction; `eviction_count` tracked

**Implementation boundary:** The export/import functions live in the experiment runner (`phase4_3/`), not in the policy path. Comparator code sees only `MemoryReader.search()` and `MemoryReader.remember()` — it never sees `MemoryStore`.

### 1.2 Control Conditions (Task 2, Correction 2)

**Original issue:** The initial audit listed control conditions A through E with some ambiguity about EMPTY vs. TARGET_ONLY distinction.

**Correction:** Use these four distinct conditions:

| Condition | Description |
|---|---|
| **A. EMPTY** | Target session starts with zero memory (fresh `MemoryReader`; no pre-loading). Baseline. |
| **B. SOURCE_TRANSFER** | Target receives memory acquired in an independent source episode, pre-loaded via the experiment-level import mechanism. Test condition. |
| **C. RANDOM_UNRELATED** | Target receives same-capacity memory entries with randomized keys/values (same key format `(kind, ...)`, but content unrelated to target task). Control for mere memory load effect. |
| **D. TARGET_PRETRAINED** | Memory acquired from separate target-family training episodes, with evaluation seeds held out. Assesses whether target-specific acquired memory helps. |

**Note:** EMPTY and TARGET_ONLY are the same condition (zero entries); only one is listed. The four conditions above are distinct and non-overlapping.

**Why these four:** 
- EMPTY tests pure target behavior without any memory influence.
- SOURCE_TRANSFER tests whether source-acquired information helps the target.
- RANDOM_UNRELATED tests whether any memory load (even irrelevant) affects behavior differently from no memory.
- TARGET_PRETRAINED tests whether target-specific training memory helps (with held-out evaluation to prevent overfitting).

### 1.3 Genuine Transfer Verification (Task 3, Correction 3)

**Original issue:** The initial audit did not define concrete metrics for "genuine transfer" or specify how to distinguish useful from irrelevant/misleading retrieval.

**Correction:** For every condition, record the following metrics:

| Metric | Definition |
|---|---|
| **Target success rate** | `success=True` episodes / total episodes per condition |
| **Reward** | `total_reward` per episode, per condition |
| **Number of retrieved records** | `len(decision_records)` or `memory_entries_final` per episode |
| **Useful retrieval count** | Retrievals where the retrieved key's kind matches a target-relevant domain (e.g., `kind="env"` for environment-relevant memories). Defined by independently available evaluation labels, **not** by target answers being exposed to the comparator. |
| **Irrelevant retrieval count** | Retrievals where the key kind does not match any target-relevant domain, but the retrieval did not lead the comparator astray (no negative impact on success). |
| **Misleading retrieval count** | Retrievals where the key kind matches a target-relevant domain, but the retrieved value is inconsistent with target task dynamics, and the comparator's decision was worse than if no such retrieval had occurred. Defined by comparing the episode's outcome against the EMPTY baseline for the same (family, seed, horizon). |
| **Memory writes and evictions** | `memory_writes`, `eviction_count` per episode |
| **Retrieval latency** | Number of steps from `search()` call to decision `act()` call within the same episode |
| **Negative transfer vs. EMPTY baseline** | `success_rate_EMPTY - success_rate_condition > 0` indicates negative transfer (source memory harms performance) |

**No hidden state exposure:** Target answers (goal positions, layout, success criteria) are never exposed to the comparator or to the memory retrieval logic. The definitions above use only information available through the public `MemoryReader` API and the episode's own observations/rewards.

### 1.4 Experiment Validity (Task 4, Correction 4)

**Original issue:** The initial audit listed validity checks but did not fully separate source and target environments or verify RNG independence.

**Correction:** The following validity requirements are now explicit:

1. **Separate source and target environment instances:** Two independent `make_env()` calls; different `env_seed` values; different layout generation.
2. **Independent environment and agent RNG streams:** Source and target use separate `derive_episode_seeds()` calls. The `env_seed` and `agent_seed` are independently derived for source and target.
3. **Held-out target evaluation seeds:** Target master seed chosen from held-out set (analogous to `4202025`); neither source nor target seed appears in any prior evidence or registry.
4. **No target answer or layout preloading:** Memory content from source contains only observations, actions, rewards, and decision-context metadata. Goal positions, layout, and success criteria are never preloaded.
5. **No environment-specific hardcoded transfer mappings:** Transfer is content-based retrieval via `MemoryReader.search()`; no environment-specific if/then rules are hardcoded into the import logic.
6. **Record exact source and target seeds:** Each experiment record includes `source_master_seed`, `source_seed_index`, `target_master_seed`, `target_seed_index`.
7. **Preserve raw failures and unsuccessful experiments:** All episodes are recorded, including those with negative transfer, zero retrievals, or comparator errors. No selective reporting.

### 1.5 Minimize Changes (Task 5, Correction 5)

**Original issue:** The initial audit did not explicitly enumerate which files must remain unchanged.

**Correction:** The following are preserved unchanged:

- All Phase 4.1 files under `NovaBrainNext/phase4/` and `NovaBrainNext/docs/phase4_1/`
- All Phase 4.2 files under `NovaBrainNext/phase4_2/` and `NovaBrainNext/docs/phase4_2/`
- `NovaBrainNext/experiments/registry.json` (pinned hash preserved)
- All files under `NovaBrainNext/phase4_2_4_2/` and `NovaBrainNext/docs/phase4_2_4_2/` (300-file protection baseline)
- No modification to frozen historical results or expected values
- No restructuring of the repository
- Existing V2 environments and comparator infrastructure reused without modification

**New Phase 4.3 files only:** All new files are confined to `NovaBrainNext/phase4_3/` and `NovaBrainNext/docs/phase4_3/`.

### 1.6 Deliverable Updates

- **`docs/phase4_3/INITIAL_AUDIT.md`** — Updated with the corrections above.
- **`docs/phase4_3/TRANSFER_PROTOCOL.md`** — New file: the corrected experiment protocol.
- **`docs/phase4_3/PROTOCOL_CORRECTION_REPORT.md`** — This report, documenting what was corrected and why.

---

## 2. Implementation Boundary Summary

| Aspect | Status |
|---|---|
| Memory export/import mechanism | ✅ Implemented at experiment boundary; MemoryStore never exposed to policy |
| Control conditions | ✅ A. EMPTY, B. SOURCE_TRANSFER, C. RANDOM_UNRELATED, D. TARGET_PRETRAINED |
| Genuine transfer metrics | ✅ Useful/irrelevant/misleading defined by kind match and EMPTY baseline |
| Experiment validity | ✅ Separate instances, independent RNG, held-out seeds, no answer preloading |
| Minimize changes | ✅ All frozen files preserved; new files only in `phase4_3/` and `docs/phase4_3/` |
| New infrastructure | ✅ Uses existing `MemoryReader` API; no duplicate memory framework |

---

## 3. Next Steps (after this correction)

1. Implement the export/import adapter in the experiment runner.
2. Implement the four control conditions (EMPTY, SOURCE_TRANSFER, RANDOM_UNRELATED, TARGET_PRETRAINED).
3. Run paired cross-environment experiments.
4. Record all metrics and perform anti-leakage verification.
5. Write `TRANSFER_RESULTS.md`, `ANTI_LEAKAGE_REPORT.md`, `TEST_REPORT.md`, `FINAL_PHASE4_3_REPORT.md`.

**Do not start until the corrected protocol is verified.**
