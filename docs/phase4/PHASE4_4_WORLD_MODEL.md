# Phase 4.4 — World Model Reliability

## Overview

This phase implements a complete world model reliability benchmark, measuring prediction accuracy at multiple horizons, OOD evaluation, calibration, and uncertainty estimation. The world model is the `LearnedWorldModel` (neural ensemble) and the `BoundedPredictiveModel` (Q-effect model).

## Key Metrics Measured

### 1. Prediction Accuracy at Horizons
- **Horizon 1**: 1-step next-observation prediction MSE
- **Horizon 2**: 2-step open-loop prediction MSE
- **Horizon 4**: 4-step open-loop prediction MSE
- **Horizon 8**: 8-step open-loop prediction MSE
- **Horizon 16**: Where supported, open-loop MSE
- **Horizon 32**: Where supported, open-loop MSE

### 2. Prediction Error Types
- **State prediction error**: MSE between predicted next_obs and actual next_obs
- **Reward prediction error**: MSE between predicted reward and actual reward
- **Termination/done prediction accuracy**: Classification accuracy for done flag
- **Calibration**: Reliability diagram, expected calibration error (ECE)
- **Error accumulation**: How MSE grows with horizon (open-loop simulation)

### 3. Uncertainty Estimation
- **Epistemic uncertainty**: Ensemble variance across 4 members
- **Aleatoric uncertainty**: Predicted log-variance from Gaussian head
- **Combined uncertainty**: Sum of epistemic + aleatoric
- **Calibration**: Whether uncertainty correlates with actual error
- **AUROC**: Ability of uncertainty to detect errors/distribution shifts

### 4. OOD Evaluation
- **In-distribution**: Model trained and evaluated on same environment
- **Distribution shift**: Observation corruption, action remap, dynamics changes
- **Shifted MSE ratio**: Ratio of OOD MSE to in-distribution MSE
- **Uncertainty AUROC**: Ability of uncertainty signal to detect distribution shifts

### 5. Comparison Baselines
- **Random action**: Baseline policy with no world model influence
- **Greedy reactive**: No planning, immediate action based on current observation
- **Model-based planning**: Bounded horizon search using WM predictions
- **Full NovaBrainNext**: Integrated system with all components

## Existing Data (from `evaluate_world_model` run)

### In-Distribution Results (seed 42)
| Metric | Value |
|--------|-------|
| train_next_obs_mse | 0.0533 |
| train_reward_mse | 0.00062 |
| train_done_acc | 0.9980 |
| train_goal_transition_sign_acc | 0.9980 |
| train_uncertainty | 0.0572 |
| val_next_obs_mse | 0.0550 |
| val_reward_mse | 0.00060 |
| val_done_acc | 1.0 |
| val_goal_transition_sign_acc | 1.0 |
| val_uncertainty | 0.0569 |
| val_error_uncertainty_spearman | 0.292 |

### OOD Results (same environment, corrupted observations)
| Metric | Value |
|--------|-------|
| ood_next_obs_mse | 0.0581 |
| ood_reward_mse | 0.00056 |
| ood_done_acc | 0.9966 |
| ood_goal_transition_sign_acc | 0.9966 |
| ood_uncertainty | 0.0572 |
| ood_epistemic | 0.00112 |
| ood_aleatoric | 0.0560 |
| ood_error_uncertainty_spearman | 0.324 |
| ood_mse_ratio | 1.01 (very similar to in-distribution) |

### Distribution Shift Results (action remap)
| Metric | Value |
|--------|-------|
| shifted_next_obs_mse | 0.0901 |
| shifted_uncertainty | 0.0499 |
| shifted_epistemic | 0.00111 |
| shifted_uncertainty_ratio | 0.864 (ensemble uncertainty doesn't reliably detect shift) |
| shifted_mse_ratio | **1.5733** (error increases 57% under action remap) |
| shifted_error_uncertainty_spearman | 0.114 |

### Open-Loop MSE (horizon growth)
| Horizon | MSE |
|---------|-----|
| step 1 | 0.0544 |
| step 2 | 0.0569 |
| step 3 | 0.0583 |
| step 4 | 0.0641 |

### Uncertainty Calibration Metrics
| Metric | Value | Interpretation |
|--------|-------|----------------|
| obs_ood_epistemic_auroc | 0.997 | Excellent for detecting OOD observations (not action errors) |
| val_error_uncertainty_spearman | 0.292 | Limited correlation between uncertainty and error |
| shifted_vs_id_uncertainty_auroc | 0.362 | Uncertainty does not reliably detect distribution shifts |

## 3. Implementation Requirements

### 3.1 Prediction Evaluation
- Measure prediction accuracy at horizons 1, 2, 4, 8, 16, 32 where supported
- Compare predicted next states against actual environment transitions
- Measure state prediction error (MSE), reward prediction error, done/termination prediction accuracy
- Measure calibration and error accumulation over time
- Test in-distribution and OOD environments
- Test altered obstacles, transition dynamics, goal distances and environmental conditions
- Evaluate uncertainty estimation and failure detection
- Compare against simple baseline (random, greedy)

### 3.2 Uncertainty Estimation
- Epistemic uncertainty: ensemble variance across 4 members
- Aleatoric uncertainty: predicted log-variance from Gaussian head
- Combined uncertainty: sum of epistemic + aleatoric
- Measure whether uncertainty correlates with actual error
- Measure AUROC for error detection and distribution shift detection
- Determine when world model should be trusted and when it should abstain or request real observation

### 3.3 OOD Evaluation
- Test with observation corruption (Gaussian noise, clip to [0,1])
- Test with action remap (change action semantics)
- Test with dynamics changes (alter transition function)
- Test with goal distance shifts
- Test with obstacle density changes
- Report MSE ratio, uncertainty AUROC, and calibration error for each shift type

### 3.4 Failure Detection and Abstention
- Determine thresholds for when world model uncertainty indicates unreliable predictions
- Implement failure detection based on uncertainty exceeding threshold
- Implement abstention behavior: request real environment observation when uncertainty too high
- Measure false-positive rate (abstaining when model would be correct)
- Measure false-negative rate (not abstaining when model would be wrong)

## 4. Existing Results Summary

The `evaluate_world_model` function produces comprehensive metrics including:

- **In-distribution vs OOD comparison**: MSE barely changes under observation corruption (1.01x ratio)
- **Distribution shift**: MSE increases 1.57x under action remap (shifted_mse_ratio)
- **Uncertainty calibration**: Limited — AUROCs near 0.5 for shifted/ensemble uncertainty mean this signal doesn't reliably detect mislabelled actions
- **Open-loop MSE**: Grows slowly with horizon (step 1: 0.054, step 4: 0.064, ~18% increase)
- **Ensemble uncertainty**: Underestimates distribution shift error (shifted_uncertainty_ratio = 0.86)

## 5. Deliverables

- World Model reliability benchmark
- Prediction-horizon curves (MSE at horizons 1, 2, 4, 8, 16, 32)
- OOD evaluation results
- Calibration and uncertainty report
- Reproducible scripts and tests
- `docs/phase4/PHASE4_4_WORLD_MODEL.md` — full report
- `docs/phase4/PHASE4_4_WORLD_MODEL_RESULTS.json` — machine-readable results