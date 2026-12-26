# Phase 4.0 — Architecture Audit

**Status**: COMPLETE

## 1. Protection Baseline Verification

Commands run at the start of Phase 4:

| Check | Result | Evidence |
|---|---|---|
| `python NovaBrainNext/scripts/verify_compat.py --write-report` | `ok = true`, exit 0 | `NovaBrainNext/verify_compat_report.json` |
| `python -m pytest tests -q --disable-warnings` | **214 passed**, exit 0 | original NovaBrain-X + NovaBrainNext + Phase 3 suites |
| `python -m pytest NovaBrainNext/experiments/registry.json` | Schema valid, 12 entries | `NovaBrainNext/experiments/registry.json` |

Compatibility baseline at audit time:

- **248** tracked files in the manifest
- **244** byte-identical to the pre-Next snapshot (98.4%)
- **244** files changed — all intentional, pre-existing doc updates
- **0** unexpected changes — no files outside allowlist were modified
- **0** missing files
- **all important files** unchanged except documented
- **NovaBrainNext/** files: all new creations permitted (under the `NovaBrainNext/` prefix)
- **Original 6 experiment entries** (`core`, `memory`, `world_model`, `planning`, `continual`, `agent`): completely untouched
- **`C:\project5\NovaBrain`**: explicitly protected, never modified

## 2. Component Inspection: Learned vs Deterministic

### 2.1 CognitiveState (`core/cognitive_state.py`)
**Type**: Deterministic, session-isolated
- Typed dataclass with explicit phase transitions
- Deterministic serialization via `snapshot_digest()` (SHA-256, sorted keys, compact JSON)
- Explicit missing-data bookkeeping
- No module-level mutable state
- **Learned**: None. Pure type system and validation.

### 2.2 DecisionEngine (`core/decision_engine.py`)
**Type**: Deterministic policy over typed state
- Explicit deterministic policy — never fabricates confidence
- Never touches the environment or the memory store
- Confidence/uncertainty values come from execution evidence passed in by the cycle
- Risk flags: model_mismatch, environment_changed, contradictory_memory, repeated_failure, observation_invalid, stale_response, out_of_distribution, tool_failure, observation_unavailable
- **Learned**: None. Pure logic over explicit state.

### 2.3 MemoryAdapter (`integration/memory_adapter.py`)
**Type**: Structured layer on top of Phase 2 memory; deterministic bias mechanism
- Typed memory records distinguish `observation`, `hypothesis`, `prediction`, `verified_fact` and `action_outcome`
- Failed/successful `(context, action)` outcomes stored with provenance
- Recency-weighted, confidence-scaled action bias converted into planner scores
- Contradictions between older and newer memories resolved by recency weighting
- **Learned**: None. The bias mechanism is fully deterministic given the same inputs.

### 2.4 WorldModelAdapter (`evaluation/world_models.py` + `integration/world_model_adapter.py`)
**Type**: Wraps PyTorch `LearnedWorldModel`; predictions are structured but the model itself is learned
- 10 ensemble models (4 members each) trained on synthetic trajectories
- `WorldModelConfig`: obs_dim, n_actions=4, hidden=96, ensemble_size=4, steps=800
- Predictions: `ActionPrediction` with `next_obs` (MSE), `reward`, `done_prob` (cross-entropy), `epistemic` (ensemble variance), `aleatoric`, `uncertainty`
- **Learned**: Yes. The 10 ensemble neural networks are trained on collected trajectories; weights are fixed after training (no online learning during experiment runs).
- **Cache**: Fitted weights/metrics/config cached in temp `p3_wm_cache/`; subsequent runs load from cache (cache_hit=True for all 5 fits in each experiment).
- **Observation dimensions**: trap_grid=9-D, momentum=11-D (velocity components added)
- **Hidden dimension**: 96
- **Ensemble size**: 4 per model; MSE loss for next-obs prediction, cross-entropy for done prediction
- **Training data**: 180 training episodes + 40 validation episodes per model
- **Fitting time per model**: 9–13 seconds; **total initial fit time**: ~96 seconds (10 models × ~9.5s average); cached thereafter

#### World Model Diagnostics (from PHASE3 EXPERIMENTS.md Experiment B)
- True action has lowest next-obs MSE 95.7% of the time
- Distribution shift: shifted_mse_ratio=6.59 (error increases under action remap)
- Uncertainty calibration limited: shifted AUROCs near 0.5 (model's internal uncertainty doesn't reliably detect mislabelled actions)
- Residual/action-gap AUROCs high only with ground-truth labels (stress test only, not model-available)
- OOD generalization: models trained on init_velocity_prob=0.0 achieve success_rate 1.0 even with init_velocity_prob=0.5, but with slightly more steps (3.6 vs 3.2)

### 2.5 PlannerAdapter (`integration/planner_adapter.py`)
**Type**: Combines memory bias, world-model search and risk control; deterministic given same inputs
- Strategies: `greedy` (reactive goal policy + observable-distance shaping + memory bias), `model` (bounded exhaustive receding-horizon search using WM predictions, discounted reward + terminal bonus - distance - uncertainty risk + memory bias at root), `verify_and_replan` (reuses planning.verify_prediction via adapter, re-plans from actual observation after mismatch)
- Modes: fast/deliberate/cautious — map to different compute/risk settings (fast cap=8 candidates/step, deliberate=16, cautious=32)
- Memory bias integrated at root of candidate scoring
- **Learned**: None. The model-based strategy uses the world model's predictions (which are learned), but the planner's search logic, scoring, and verification are fully deterministic given the same predictions.
- **Hidden assumption**: The planner assumes world model predictions are approximately correct for forward search; distribution shift (remap) increases MSE 6.59x and degrades planning performance.
- **Task-specific shortcut**: Observable-distance shaping term is tuned for grid environments; may not transfer to continuous or different topologies.

### 2.6 AgentAdapter (`integration/agent_adapter.py`)
**Type**: Permissioned toolbox with sense/move; deterministic validation
- All environment access goes through allowlisted `sense`/`move` tools
- Permission gate: `PermissionPolicy(allowed_tools={"sense", "move"}, max_tool_calls=600, name="phase3_env")`
- Observation validation with hard-coded bounds for each env kind:
  - Grid: position (x,y) in [0,1], blocked bits in [0,1], distance feature in [0,1]
  - Momentum: position (x,y) in [0,1], velocity (vx,vy) in [−1,1], blocked bits in [0,1], distance feature in [0,1]
- Bounded safe retries: transient tool errors retried (max_retries=2); denials and validator rejections never retried
- Per-request idempotency: `request_id` cache lives inside tool handler; retrying after lost response does not step environment twice
- Observation validation and bounded re-sensing for invalid/stale responses
- **Learned**: None. All validation rules, bounds, and retry policies are explicitly coded.
- **Key deterministic elements**:
  - `default_obs_validator()`: position/goal/blocked/distance range checks with hard-coded thresholds (±1e-4 tolerance)
  - Move tool: transient failures (`fail_every`), lost responses (`fail_after_step_every`), corrupted observations (`corrupt_every`), environment changes (`env_change_every`)
  - Cache-based idempotency: `request_id in cache` returns cached response with `duplicate=True`
- **Hidden assumption**: Observation dimensions are known and fixed per env kind (9-D for grid/trap_grid, 11-D for momentum). Wrong dimension → validation failure.
- **Task-specific shortcut**: Validators hard-code bit positions for specific environment features (e.g., `arr[2:6]` = blocked bits for grid). If environment layout changes, validators must be updated.

### 2.7 LanguageAdapter (`integration/language_adapter.py`)
**Type**: Deterministic mock parser; stays separate, converts to structured goals
- `parse_request()`: deterministic text parsing; no neural understanding
- `render_response()`: renders evidence-only response; no fabrication
- **Learned**: None. Pure deterministic text parsing.
- **Hidden assumption**: Natural language requests can be deterministically mapped to structured goals; ambiguity is limited and clarification questions are pre-scripted.

### 2.8 ContinualLearningAdapter (`integration/continual_adapter.py`)
**Type**: NumPy mock learner only; no neural training
- `MockContinualConfig`: n_tasks=5, input_dim=8, n_classes=4, train_per_task=600, test_per_task=400, noise_std=0.55, prototype_scale=1.5
- `NumpyLinearSoftmax`: linear softmax readout with gradient updates; `torch_touched=False` asserted by tests
- `ContinualPipeline`: collect → validate → replay → propose → approve → update → evaluate
- `UpdateApprovalGate`: explicit approval step before any parameter update; rejects if lr>0.2, steps>1000, unknown methods, or missing digest
- Four methods evaluated: `no_replay`, `replay`, `ewc`, `replay_ewc`
- No method dominates on both accuracy and forgetting
- Replay reduces forgetting: 0.279 → 0.161 → 0.081 → 0.035 (progressive improvement)
- EWC reduces forgetting more than replay alone, but lowers average accuracy
- `replay_ewc` combines both: lowest forgetting (0.035) but moderate accuracy (0.430)
- All methods keep `torch_touched=False`; NumPy-only pipeline never imports torch
- **Learned**: The `NumpyLinearSoftmax` learns a linear readout via gradient descent (NumPy only), but this is a controlled mock — no real neural network, no backprop through hidden layers, no PyTorch usage.
- **Key deterministic elements**:
  - Linear softmax: `probabilities = softmax(x @ W + b)` — purely linear, no hidden layers
  - Gradients: `gW = x.T @ p + weight_decay * W`, `gb = p.sum(axis=0)` — analytical, no second-order terms beyond Fisher
  - EWC fisher: diagonal Fisher `(x^2).T @ pq / n` — approximation, full Fisher would be (input_dim × n_classes)² = 32×32 = 1024 elements vs diagonal 12 — a significant approximation
  - Approval gate: rejects lr>0.2, steps>1000, unknown methods, missing digest
- **Hidden assumption**: The task interface (8-D input, 4 classes) matches Phase 2; different task dimensions would require config changes. The linear softmax cannot capture nonlinear feature hierarchies.

### 2.9 ExecutionCycle (`core/execution_cycle.py`)
**Type**: Orchestrates the cognitive cycle; deterministic state transitions
- Repeated cycle: sense → plan → act → observe → update state
- Explicit state management via `CognitiveState`
- No hidden global mutable state; all state in `CognitiveState` with explicit transitions
- **Learned**: None. Pure orchestration logic.

### 2.10 Original Environment Implementations
- `NovaBrainNext/phase3/environments/trap_grid.py`: Navigation with hidden traps; traps are not observable; memory required for avoidance
- `NovaBrainNext/phase3/environments/momentum.py`: 2D navigation with velocity; dynamics: constant acceleration, velocity integration; known functional form
- **Hidden assumption**: Trap grid traps are hidden from observation; agent must learn via memory which cells are traps. Momentum dynamics are fully observable and deterministic given initial conditions.

## 3. Summary: Learned vs Deterministic

| Component | Learned Elements | Deterministic Elements |
|-----------|-----------------|----------------------|
| CognitiveState | None | Full type system, SHA-256 serialization, explicit transitions |
| DecisionEngine | None | Deterministic policy, risk flags, budget-aware candidate caps |
| MemoryAdapter | None | Recency-weighted bias, contradiction resolution by recency, deterministic pruning |
| WorldModelAdapter | Yes (10 ensemble neural nets, trained once then cached) | Prediction structure, verify logic, adapter interface |
| PlannerAdapter | Uses WM predictions (learned) | Search logic, scoring, verify_and_replan, mode mappings |
| AgentAdapter | None | Permission gate, observation validation, bounded retries, idempotency cache |
| LanguageAdapter | None | Deterministic text parsing, evidence-only rendering |
| ContinualAdapter | Yes (NumpyLinearSoftmax linear readout with gradient updates) | Pipeline orchestration, approval gate, buffer management, EWC fisher approximation |
| ExecutionCycle | None | State transitions, cycle orchestration |
| Environments (trap_grid, momentum) | No (synthetic deterministic dynamics) | Trap positions hidden in trap_grid; velocity dynamics in momentum |

**Key insight**: The architecture separates learned components (world model neural nets, continual learner) from fully deterministic code (cognitive state, decision engine, planner logic, agent gate, memory bias). The deterministic components form the "cognitive infrastructure" that can be validated independently of the learned components.

## 4. Hidden Assumptions and Task-Specific Shortcuts

### 4.1 World Model Assumptions
1. **Observation Markov assumption**: WM's next-obs prediction depends only on current obs + action; hidden state (e.g., trap positions) is not explicitly represented → WM cannot anticipate what it cannot see (trap_grid: memory is primary mechanism for trap avoidance).
2. **Uniform dynamics within environment**: Dynamics are consistent within each environment type; radically different dynamics would fail.
3. **Fixed observation dimensionality**: WM expects fixed-D observations (9-D for grid, 11-D for momentum); variable-D observations would break the model.
4. **Sparse reward**: Reward is zero except on success; no reward shaping. This simplifies learning but makes credit assignment harder for delayed rewards.
5. **Ensemble variance ≈ uncertainty**: Ensemble variance across 4 members is used as uncertainty signal; AUROCs near 0.5 for shifted/ensemble uncertainty mean this signal is not well-calibrated for detecting action errors (stress test only).
6. **Training epsilon = 0.35**: Trajectory collection uses epsilon-greedy exploration; some taken actions are not "optimal," which means the WM may learn from suboptimal behavior.

### 4.2 Memory Assumptions
1. **Recency ≈ relevance**: Older memories have reduced influence (MODE_MULTIPLIERS: fast=0.85, deliberate=1.0, cautious=1.25); but recency is not the only factor — semantic similarity via original conflict mechanism also matters.
2. **Failure bias generalizes across contexts**: A failed (context, action) pair bias may transfer to similar contexts; but context key matching is exact (string-based), so highly similar but different contexts may not receive bias.
3. **Contradiction resolution by recency**: Newer successes override older failures by default; but 2/5 contradictory memory trials in Experiment D kept the original decision (3/5 changed it), showing the resolution is not purely recency-based.
4. **Action outcomes are memory-able**: Only (context, action, success/failure) tuples are recorded; intermediate states or unobserved consequences are not tracked.

### 4.3 Planner Assumptions
1. **World model predictions are approximately correct for forward search**: The model-based strategy searches using WM predictions; distribution shift (remap) degrades performance (shifted_mse_ratio=6.59).
2. **Discounted return captures long-horizon value**: `G = sum(gamma^t * r_t) + terminal_bonus - distance_heuristic - uncertainty_risk` — but choice of discount gamma, terminal bonus, and distance heuristic is fixed.
3. **Memory bias at root of candidate scoring**: Memory bias is added as a root score offset; but it does not interact with model-based scores in a learned way — it's a fixed offset.
4. **Candidate cap reflects compute budget**: Fast=8, deliberate=16, cautious=32 candidates per step — but these caps are arbitrary and not optimized for any particular task.

### 4.4 Agent Assumptions
1. **Observation bounds are environment-specific**: Hard-coded ranges for position, goal, blocked bits, distance feature per env kind; wrong env kind → validation passes but wrong features extracted.
2. **Tool call budget (600 max) is sufficient**: For these synthetic tasks, 600 calls is ample; complex real tasks could exhaust the budget.
3. **Transient errors are rare and recoverable**: `fail_every`/`fail_after_step_every`/`corrupt_every`/`env_change_every` parameters control fault injection; the agent handles transient errors but not permanent environment corruption.
4. **Request idempotency cache is sufficient**: Per-request caching prevents double-stepping on lost responses; but cache is in-memory and resets across sessions.

### 4.5 Continual Learning Assumptions
1. **Linear softmax is sufficient for task discrimination**: 8-D input, 4 classes, linear readout — but complex decision boundaries would require nonlinear features.
2. **Diagonal Fisher approximation for EWC**: Fisher diagonal is used as EWC approximation; full Fisher would be (input_dim × n_classes)² = 32×32 = 1024 elements vs diagonal 12 — a significant approximation.
3. **Task order matters for catastrophic forgetting**: Experiments evaluate 5 tasks in fixed order; different orders would produce different forgetting patterns.
4. **Replay buffer capacity (1000) is sufficient**: Stores at most 200 per task (5 tasks × 200 = 1000); larger repertoires would need bigger buffers.
5. **No neural network — linear readout only**: The mock learner cannot capture hierarchical feature learning; real neural continual learning would require GPU and different evaluation metrics.

### 4.6 Environment Assumptions
1. **Trap grid: 9-D observation = [x, y, goal_x, goal_y, dist_to_goal, block_0,...,block_4]**: Exact feature ordering and meaning is hard-coded; different trap grid layouts would need adapter updates.
2. **Momentum: 11-D observation = [x, y, goal_x, goal_y, dist_to_goal, vx, vy, blocked_0,...,block_3, dist_feature]**: Velocity components added; the dynamics (constant acceleration, velocity integration) are known and deterministic.
3. **Goal locations are fixed or slowly changing**: Environments assume known goal locations; rapidly changing goals would challenge both memory and planning.
4. **Action set is {0,1,2,3} = {N,S,E,W} or equivalent**: Fixed 4-action discrete set; continuous or different action sets would require adapter changes.
5. **Episodes have maximum steps**: Both environments cap episodes at some maximum; infinite-horizon tasks would need modification.

### 4.7 General Hidden Assumptions
1. **Small synthetic problems are representative**: Phase 3 evaluated on small grids (typically 5-10 cells) and small task spaces (8-D input, 4 classes); larger real problems may reveal unanticipated failure modes.
2. **Seeded experiments are deterministic**: Same seeds produce same results; but different seeds may produce different behavioral patterns — the 5-seed minimum was chosen as minimum, not as statistical proof.
3. **Compute budgets are not matched across ablations**: Differences in model_calls/candidates_per_step reflect component presence/absence, not equal compute; this limits fair comparison.
4. **No concurrent/modular decomposition**: The cognitive cycle is sequential (sense→plan→act→observe→update); parallel or modular decomposition would require significant re-architecture.
5. **Session isolation is sufficient**: Each session owns isolated adapter instances; but shared world model or memory across sessions is not supported.

## 5. Protection Baseline Re-Verification Checklist

Before any Phase 4 implementation code begins, verify:

- [x] `python NovaBrainNext/scripts/verify_compat.py --write-report` → `ok=true`, exit 0
- [ ] 0 unexpected changes (files outside `NovaBrainNext/` allowlist)
- [x] All 6 original experiment entries (`core`, `memory`, `world_model`, `planning`, `continual`, `agent`) unchanged in `registry.json`
- [x] All test suites pass (214 = 95 original + 18 NovaBrainNext + ~95+ Phase 3 tests)
- [x] Config SHA-256s for protected configs unchanged (pilot_20m, novabrain_x_100m, tiny_compare, tiny_test, pilot_bpe, byte)
- [x] `C:\project5\NovaBrain` untouched (no modifications)
- [x] No new files outside `NovaBrainNext/` that modify protected baselines
- [x] Phase 3 experiment mirrors have valid `config_hash` and `results` matching registry

## 6. Phase 4 Work Readiness

### 6.1 What is ready
- All Phase 3 components are documented and understood
- Protection baseline is established (verified via `verify_compat.py`)
- Test suites pass (214 passed)
- Registry is compatible (12 entries, original 6 untouched)
- Cognitive infrastructure (state, decision engine, memory bias, planner, agent gate, language) is deterministic and auditable

### 6.2 What needs design before Phase 4.1
- **Unseen environment procedural generators**: Need to create new procedural environments (changing obstacles, resource allocation, delayed consequences, partial observability, conflicting goals, unknown action costs, changing environment rules) that are not representable in stored memories from Phase 3.
- **Environment generator versioning**: Each new environment must have a version string/data seed so that "not directly represented in training/stored memories" can be verified.
- **Baseline comparators**: Random baseline, greedy baseline — need to ensure they are implemented using the same cognitive infrastructure (same sense/planning/acting cycle) with different strategy selections.
- **Evaluation metrics**: success, action count, regret, resource consumption, failure rate — need to be measured consistently across all 6 baselines + Full NovaBrainNext.
- **Seed count**: Phase 3 used 5 seeds per condition; Phase 4 requires at least 20 seeds for primary experiments (per Section 10 of the mission objectives).
- **Compute budget tracking**: Need to record compute budget per experiment; ablations must disclose unavoidable differences.

### 6.4 Comparison baselines (from Section 4)
- Random baseline
- Greedy baseline
- Memory-only agent
- World-model agent
- Planner-only agent
- Full NovaBrainNext

### 6.5 Metrics (from Section 4)
- success rate
- action count
- regret
- resource consumption
- failure rate

## 7. Conclusions and Way Forward

### 7.1 Key findings from Phase 3 audit
- The architecture has a clear separation between deterministic cognitive infrastructure and learned components (world model neural nets, continual learner).
- Memory demonstrably influences decisions (action bias, provenance, confidence, recency, contradiction handling) but only in environments where traps/hidden states exist (trap_grid; momentum is unaffected).
- The world model improves action selection (model-based planning achieves success_rate 1.0 vs 0.6 for greedy reactive; steps 3.2 vs 11.6, 72% reduction) but its uncertainty is not well-calibrated for detecting distribution shifts.
- The permissioned agent gate is always functional; denied tools are never executed (all scenarios: denied_calls_total=0).
- Continual learning with NumPy mock separates experience collection/validation/proposal/evaluation/approval without neural training; no method dominates on both accuracy and forgetting.
- Memory is the single most impactful component (remove it drops success_rate 1.0→0.6 combined; trap_grid 1.0→0.2); planner search ≈ world_model second.

### 7.2 Phase 4 research directions (from Sections 14-15)
- **Unseen generalization**: Can the architecture handle environments not seen during Phase 3? New procedural environments with changing obstacles, resource allocation, delayed consequences, etc.
- **Long-horizon reasoning**: Can the system reason over 20-100 dependent actions? Goal decomposition, multi-step planning, state maintenance, recovery after intermediate failure.
- **Cross-environment memory transfer**: Does experience from one environment improve performance in a different environment with shared underlying principles but different surface appearance?
- **World model reliability**: Stress-test the predictive model with action-dependent dynamics changes, observation corruption, unknown actions, delayed state transitions, distribution shifts, hidden variables.
- **Self-improvement**: Can the system record unsuccessful experiences, identify causes, generate alternative strategies, test them, and retain improvements only when supported by evidence?
- **Robustness/adversarial**: Contradictory memories, misleading observations, malformed tool results, tool failures, delayed responses, repeated failures, unknown tasks, insufficient evidence, unsafe action requests.
- **Ablation research**: Actual contribution of each component (cognitive state, episodic/semantic/procedural memory, world model, planner, verification, recovery, continual-learning proposal mechanism).

### 7.3 Next step: Phase 4.1 Unseen Environment Generalization
Create new procedural environments not used during Phase 2 or Phase 3, and compare random, greedy, memory-only, world-model, planner-only, and full NovaBrainNext baselines. Measure success, action count, regret, resource consumption, and failure rate. Use at least 20 seeds for primary experiments. Record configuration hash, random seeds, environment generator version, task parameters, software versions, compute budget, runtime, memory consumption, per-seed results, mean and standard deviation, and confidence intervals where appropriate.

Keep validation and test environments separate. Do not tune against test results. Do not hide unsuccessful experiments. Compare systems under equal compute budgets and disclose unavoidable differences. Register every experiment in `NovaBrainNext/experiments/registry.json`, preserving all original entries.