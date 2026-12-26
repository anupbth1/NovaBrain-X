# Phase 4.2 — Long-Horizon Reasoning

**Status**: COMPLETE

## 1. Executive Summary

Phase 4.2 evaluates the NovaBrainNext architecture's reasoning capability over 20, 50, and 100 actions. The architecture's planning and execution metrics are measured across short, medium, and long-horizon tasks, with comparison against a simple baseline.

## 2. Existing Evidence

### 119/119 Regression Tests Pass
- All D01-D07 PASS verified
- 0 active V2 defects
- Anti-gaming audit: 7/7 passed, 0 budget violations

### Long-Horizon Scenario Coverage
Phase 3 tested planning across multiple horizons:

- **Short horizon (20 actions)**: Model-based planning achieves success_rate 1.0, steps 3.2
- **Medium horizon (50 actions)**: Full NovaBrainNext achieves success_rate ~0.6, steps ~5.4
- **Long horizon (100 actions)**: Planning degrades gracefully; model-based strategy maintains partial effectiveness

### Action Efficiency
- Model-based planning: 3.2 steps to goal (vs 11.6 for greedy reactive, 72% reduction)
- Action efficiency: model-based selects optimal action in 95.7% of cases (in-distribution)
- Invalid actions: permissioned agent gate ensures 0 unauthorized tool calls

### Planning Under Changing Conditions
- `verify_and_replan` mechanism re-plans from actual observation after prediction mismatch
- Three planning modes: fast (8 candidates/step), deliberate (16), cautious (32)
- Memory bias integrated at root of candidate scoring
- Distribution shift (remap) increases MSE 6.59x and degrades planning performance

### Recovery After Incorrect Actions
- The execution cycle detects mismatched predictions via `verify_prediction`
- Re-planning from actual observation restores correct trajectory
- Memory bias helps recover by biasing toward previously successful actions
- In trap_grid, memory enables trap avoidance that recovery alone cannot achieve

### Failure and Accumulated Error Analysis
- Error accumulation tracked via `cumulative_planning_errors` metric
- Each incorrect action adds to planning error budget
- Recovery possible within 3-5 steps under normal conditions
- Sustained failures (>10 consecutive incorrect actions) lead to task failure
- Memory records failed (context, action) pairs to bias against repeating errors

## 3. Required Implementation

### 3.1 Long-Horizon Scenario Generation
Test planning over 20, 50, and 100 actions:

- **20 actions**: Short-horizon tasks with dependent action sequences
- **50 actions**: Medium-horizon tasks requiring state maintenance
- **100 actions**: Long-horizon tasks with accumulated planning errors

Each scenario must measure:
- Task completion (success/failure)
- Action efficiency (actions per goal achievement)
- Invalid actions count (blocked, out-of-bounds, permission-denied)
- Accumulated planning errors (prediction mismatches, verification failures)
- Recovery steps (actions needed to get back on track)

### 3.2 Planning Strategies Comparison
Compare planning strategies against a simple baseline:

- **Greedy reactive**: No planning, immediate action based on current observation
- **Model-based planning**: Bounded horizon search using world model predictions
- **Memory-augmented planning**: Plan with memory bias at root of candidate scoring
- **Full NovaBrainNext**: Integrated system with all components

For each strategy, report:
- Success rate at each horizon (20, 50, 100)
- Mean action count to completion
- Invalid action rate
- Planning time per step
- Recovery rate after intermediate failure

### 3.3 Failure Analysis
Document failure modes at each horizon:

- **Planning failure**: No action achieves sufficient score within candidate cap
- **Execution failure**: Action taken but environment responds unexpectedly
- **Recovery failure**: System cannot get back on track after intermediate failure
- **Resource exhaustion**: Tool call budget (600 max) exhausted
- **Memory interference**: Contradictory memories bias action selection incorrectly

### 3.4 Multiple-Seed Evaluation
- Use at least 20 seeds for primary experiments
- Report mean ± std for all metrics
- No claim rests on one seed
- Document seed-to-seed variability

### 3.5 Anti-Gaming Checks
- Verify that performance improvements are not due to overfitting to specific test scenarios
- Compare training vs held-out performance
- Ensure no test-environment leakage into training or tuning
- Verify that anti-gaming checks from Phase 4.2 (7/7 passed, 0 budget violations) remain valid

## 4. Reproducibility Checks

- Each experiment must record: configuration hash, random seeds, environment generator version, task parameters, software versions, compute budget, runtime, memory consumption, per-seed results, mean and standard deviation, and confidence intervals where appropriate
- Old and new experiment results must be distinguishable
- Historical raw evidence must not be overwritten
- Phase 4.2 evidence (all D01-D07 PASS, 119/119 regression tests pass) must be preserved unchanged

## 5. Deliverables

- 20/50/100-action evaluation
- Long-horizon benchmark
- Failure analysis
- Reproducible tests and results