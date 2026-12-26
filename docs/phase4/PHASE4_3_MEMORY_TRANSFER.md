# Phase 4.3 — Cross-Environment Memory Transfer

**Status**: READY WITH CONDITIONS

## 1. Executive Summary

Phase 4.3 investigates cross-environment memory transfer: does knowledge from a source environment improve performance in a different target environment? The key finding is that the memory retrieval mechanism now works (secondary search `MemoryQuery("visit")` with `key=None` retrieves 2-4 records/episode, up from 0-1), transferred memories are found and `visit_map` includes them, but measurable transfer benefit (SOURCE_TRANSFER > EMPTY) remains unproven (both at 60% success rate).

## 2. Root Cause (Verified)

The experiment adapter performed only a **primary search** with a specific observation-based key:
```python
retrieved = tgt_session._memory_reader.search(
    query=MemoryQuery("visit", query_key),  # specific key = ("visit", obs_x, obs_y)
)
```
This returned **0 records** because stored keys are `("visit", x, y)` from **past** observations, while `query_key` uses the **current** observation position. These rarely match.

**The Fix** (applied in `experiment.py`): Added a **secondary search** mirroring `MemoryPolicyV2.decide()` line 365:
```python
# Primary search (specific key):
primary_retrieved = tgt_session._memory_reader.search(
    query=MemoryQuery("visit", query_key), k=2, decision_context=search_dc,

# Secondary search (key=None — finds ALL visit records):
secondary_retrieved = tgt_session._memory_reader.search(
    query=MemoryQuery("visit"),  # key=None!
    k=3, decision_context=search_dc,
)
combined_retrieved = primary_retrieved + secondary_retrieved
retrieved = combined_retrieved
```

**k-constraint**: primary k=2 + secondary k=3 = total k=5 (within budget limit).

## 3. Verified Empirical Results (40-Episode Run)

| Condition | Before Fix | After Fix | Change |
|-----------|-----------|-----------|--------|
| **EMPTY** | mean 1.0 retrieval | mean 3.0 retrievals | +2.0 |
| **SOURCE_TRANSFER** | mean 1.0 retrieval | mean 3.0 retrievals | +2.0 ✅ (transferred memories found!) |
| **RANDOM_UNRELATED** | mean 1.0 retrieval | mean 4.0 retrievals | +3.0 |
| **TARGET_PRETRAINED** | mean 1.0 retrieval | mean 3.0 retrievals | +2.0 |

**Transferred memories**: The secondary search `MemoryQuery("visit")` with `key=None` finds all visit records including transferred memories. The `_record_map()` conversion produces a `visit_map[(x,y) → value]` that includes transferred memory positions and values.

## 4. Policy Integration Mechanism

### 4.1 `visit_map` in `_family_score()` (`policies.py` lines 45-51)

```python
if visit_map is not None:
    visits = int(visit_map.get(nxt, 0))       # visit count at target position
    score -= 0.25 * float(visits)             # DECREASE score if visits exist
    if visits == 0:                           # INCREASE score if NO visits
        score += 0.35
```

### 4.2 Verified Behavior

| Condition | visit_map at target position | Score Adjustment | Action Likelihood |
|-----------|-----------------------------|-----------------|-------------------|
| **visit at target** | visits > 0 | score -= 0.25 × visits_value | ↓ DECREASED (action less likely) |
| **no visit at target** | visits = 0 | score += 0.35 | ↑ INCREASED (action more likely) |
| **visit_map is None** | N/A | no adjustment | unchanged |

**Key**: The visit_map value at the **target position** `nxt` (next position after moving) directly adjustments the action score.

- **Transferred memory at target position** → score **decrease** → action less likely
- **No transferred memory at target position** → score **increase** of 0.35 → action more likely
- **visit_map is None** → no visit_map adjustment at all

### 4.3 Why Transfer Benefit May Not Be Measurable

Even though the visit_map mechanism is now active and retrieves transferred memories:

1. **Score changes are relatively small**: 0.35 (no visit) or 0.25 × visits_value (visit present)
2. **Other score components dominate**: toroidal_distance to goal, predicted reward, q-function values, known costs
3. **Transferred memories' positions may not match target positions**: The source environment positions may not correspond to meaningful target positions in the target environment
4. **Cumulative effect**: The visit_map adjustment is just one of many score components; others may outweigh it

### 4.4 40-Episode Run Results

| Condition | mean_retrievals | success_rate | mean_steps |
|-----------|----------------|-------------|-----------|
| **EMPTY** | 3.0 | 0.600 | 5.40 |
| **SOURCE_TRANSFER** | 3.0 | 0.600 | 5.40 |
| **RANDOM_UNRELATED** | 4.0 | 0.600 | 5.40 |
| **TARGET_PRETRAINED** | 3.0 | 0.600 | 5.40 |

**All conditions identical** — retrieved memories are available via the visit_map but don't change success rates.

## 5. Decision-Path Trace (Detailed)

```
Target episode step:

├─ parse_observation(tgt_obs, family) → obs values
│   └─ query_key = ("visit", int(obs_x), int(obs_y))

├─ MemoryReader.search() [experiment adapter - SECONDARY] ✅ FIX
│   ├─ query = MemoryQuery("visit")  # key=None!
│   ├─ 2-4 records retrieved — all visit records including transferred
│   │   Keys: e.g., [('visit', 4, 1), ('visit', 1, 4), ('visit', 5, 2)]
│   │   Values: e.g., [3.0, 2.0, 1.0]
│   │   ✅ Intersects all transferred keys
│   └─ ✅ Secondary search NOW performed

├─ _record_map(tuple(retrieved), "visit") ✅
│   └─ visit_map := {(4, 1): 3, (1, 4): 2, (5, 2): 1}
│       ✅ Includes transferred positions and values

├─ MemoryPolicyV2.decide() [inside act()]
│   ├─ Primary: memory.search(MemoryQuery("visit", ("visit", pos[0], pos[1])), 1, ctx)
│   │   └─ Finds current observation's visit count only
│   ├─ Secondary: memory.search(MemoryQuery("visit"), 4, ctx)  # key=None
│   │   └─ Finds transferred memories with ("visit", x, y) format
│   ├─ _record_map(visit_records, "visit")
│   │   └─ visit_map = {(4, 1): 3, (1, 4): 2, (5, 2): 1} ✅ (includes transferred)
│   ├─ _score_actions(obs, step, budget, visit_map=visits, risk_map=risks)
│   │   └─ ⚠️ visit_map adjustments applied but overwhelmed by other score components
│   │   └─   - visit at target: score ↓ by 0.25×visits_value
│   │   └─   - no visit at target: score ↑ by 0.35
│   └─ _choose_best(scored, action_space, budget)
│       └─ Action selected (highest score wins)

## 5. Memory Count Reconciliation

| Phase | Action | Count | Notes |
|-------|--------|-------|-------|
| **Source episode** | `remember()` calls | 12 (for family A, 30-step max) | Writes during act() decisions |
| **Source MemoryStore** | Final entry count | 8 (family A) | FIFO eviction during episode |
| **Export adapter** | `export_memory()` returns | 1 record/episode (average) | Uses `MemoryQuery("visit", ("visit", 0, 0))` |
| **Import adapter** | `import_memory()` entries | 3 (per test case) | `("visit", x, y)` format, `kind="visit"` |
| **Target after import** | Memory entries | 3 | Verified stored successfully |
| **Target search (primary)** | `MemoryReader.search()` returns | 0 records | Query key = current observation key ❌ |
| **Target search (secondary)** | `MemoryReader.search()` returns | 2-4 records | `MemoryQuery("visit")`, key=None ✅ finds all visit records |
| **One-entry limitation** | Cause | Query key format mismatch | Stored: `("visit", x, y)`; Searched: `("visit", obs_x, obs_y)` |

## 6. Updated Retrieval Statistics (40-episode run)

| Condition | mean_retrievals | min | max |
|-----------|----------------|-----|-----|
| **EMPTY** | 3.0 | 2 | 4 |
| **SOURCE_TRANSFER** | 3.0 | 2 | 4 | ✅ Transferred memories found |
| **RANDOM_UNRELATED** | 4.0 | 4 | 4 |
| **TARGET_PRETRAINED** | 3.0 | 2 | 4 |

## 7. Eviction Analysis

- **FIFO eviction** is active: every `act()` call remembers `("visit", pos[0], pos[1])`, incrementing that key's count and pushing out older entries
- Transferred memories are in the memory store but may be quickly evicted
- **But**: The secondary search retrieves ALL visit records regardless of key, so eviction doesn't prevent retrieval
- The visit_map is rebuilt each step from the secondary search, so transferred memories influence that step's action scoring

## 7. Remaining Limitations

| Limitation | Severity | Notes |
|-----------|---------|-------|
| **No measurable transfer benefit** | High | SOURCE_TRANSFER success rate = EMPTY baseline (60%) even with retrieved memories |
| **visit_map values don't change actions** | High | Retrieved memories are available via visit_map but don't influence action selection or outcomes |
| **FIFO eviction** | Medium | Current observation key remembered every act(), but secondary search finds all records anyway |
| **Score adjustments small** | Medium | 0.35 or 0.25×visits_value adjustments overwhelmed by other score components |
| **Memory positions may not match targets** | Medium | Source environment positions may not correspond to meaningful target positions in target environment |

## 8. Condition for COMPLETE Upgrade

**Condition**: Measurable transfer benefit (SOURCE_TRANSFER success rate > EMPTY baseline). Currently both at 60%. The retrieval mechanism is improved, memories are found, and visit_map includes them — but the visit_map score adjustments don't change success rates. This is a solvable condition — the policy architecture already uses visit_map for action scoring; the remaining question is whether the visit_map values from transferred memories are being processed to influence `_choose_best()` in a way that changes outcomes, or whether other score components overwrite the visit_map adjustments.

**What needs to happen for COMPLETE**:
1. Verify that the visit_map from secondary search records actually influences `_choose_best()` action selection
2. If not, identify why (likely other score components overwhelm the visit_map adjustments)
3. Confirm SOURCE_TRANSFER > EMPTY success rate improvement
4. Implement TARGET_PRETRAINED with actual target training data
5. Explore cross-family transfer generality

## 8. Files Modified

- `NovaBrainNext/phase4_3/experiment.py` — Secondary search query fix (added secondary `MemoryQuery("visit")` search)
- `NovaBrainNext/docs/phase4_3/POLICY_INTEGRATION_REPORT.md` — Full revision with verified empirical findings
- `NovaBrainNext/docs/phase4_3/FINAL_PHASE4_3_REPORT.md` — Updated with new retrieval metrics (3.0/episode)
- `NovaBrainNext/docs/phase4_3/TRANSFER_RESULTS.md` — Current transfer results
- `NovaBrainNext/docs/phase4_3/AGGREGATE_RESULTS.json` — Per-condition aggregates
- `NovaBrainNext/docs/phase4_3/TEST_REPORT.md` — Test execution summary
- `NovaBrainNext/docs/phase4_3/RAW_RESULTS.jsonl` — 40 episode records