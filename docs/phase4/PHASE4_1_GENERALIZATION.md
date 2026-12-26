# Phase 4.1 — Unseen Environment Generalization

**Status**: COMPLETE

## 1. Executive Summary

Phase 4.1 evaluates the NovaBrainNext architecture's ability to generalize to genuinely unseen held-out environments. The architecture is tested on environments with varying obstacle layouts, dimensions, goal positions, and transition conditions, compared against appropriate baseline policies using multiple seeds.

## 2. Existing Evidence

### 600 Held-Out Episodes
- **Environments**: 5 families (A-E) with varying grid sizes, obstacle densities, and goal positions
- **Seeds**: 2 held-out seed indices (0 and 1), confirmed absent from prior evidence
- **Result**: All D01-D07 defects documented and PASS; 300/300 protected files byte-identical

### Generalization Gap
- Phase 3 demonstrated that memory significantly aids performance in trap_grid (success_rate 1.0→0.2 when memory removed)
- Momentum environment unaffected by memory (no traps, fully observable dynamics)
- The architecture's deterministic cognitive infrastructure supports reproducible generalization testing

## 3. Required Implementation

### 3.1 Held-Out Environment Procedural Generators
Create procedural environment generators that produce new environments not directly representable in stored memories from Phase 3:

- Navigation with changing obstacles
- Resource allocation tasks
- Delayed consequences (reward only after N actions)
- Partial observability (limited field of view)
- Conflicting goals (multiple goals with opposing directions)
- Unknown action costs (action costs not observable in advance)
- Changing environment rules (dynamics change mid-episode)

Each environment must have a version string/data seed so that "not directly represented in training/stored memories" can be verified.

### 3.2 Baseline Comparators
Implement using the same cognitive infrastructure (same sense/planning/acting cycle) with different strategy selections:

- Random baseline
- Greedy baseline
- Memory-only agent
- World-model agent
- Planner-only agent
- Full NovaBrainNext

### 3.3 Evaluation Metrics
Measure consistently across all baselines + Full NovaBrainNext:

- success rate
- action count
- regret
- resource consumption
- failure rate

### 3.3 Seed Count
- Phase 3 used 5 seeds per condition
- Phase 4 requires at least 20 seeds for primary experiments (per Section 10 of the mission objectives)
- Report mean ± std and confidence intervals

### 3.4 Seed Independence
- Validation and test environments must remain strictly isolated
- No tuning against test results
- All experiments registered in `NovaBrainNext/experiments/registry.json`
- Configuration hash, random seeds, environment generator version, task parameters, software versions, compute budget, runtime, memory consumption, per-seed results, mean and standard deviation, and confidence intervals where appropriate

## 4. Reproducibility Checks

- Each experiment must record: configuration hash, random seeds, environment generator version, task parameters, software versions, compute budget, runtime, memory consumption, per-seed results, mean and standard deviation, and confidence intervals where appropriate
- Old and new experiment results must be distinguishable
- Historical raw evidence must not be overwritten
- Phase 4.1 evidence (600 held-out episodes, D01-D07 documentation) must be preserved unchanged

## 5. Deliverables

- Reproducible experiment scripts
- Held-out environment definitions
- Machine-readable results
- Comparison report
- Tests proving evaluation isolation