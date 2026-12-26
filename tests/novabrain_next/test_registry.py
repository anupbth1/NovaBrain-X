"""Validate the NovaBrainNext experiment registry contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "experiments" / "registry.json"
EXPECTED = {"core", "memory", "world_model", "planning", "continual", "agent"}


def _hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def test_registry_has_all_experiments_with_valid_config_hashes():
    assert REGISTRY.exists(), "run scripts/run_experiments.py first"
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert reg["schema"] == "novabrain_next.experiments.v1"
    assert EXPECTED.issubset(set(reg["experiments"]))
    for name, entry in reg["experiments"].items():
        assert entry["config_hash"] == _hash(entry["config"]), name
        assert entry["seeds"], name
        assert entry["duration_seconds"] > 0, name
        assert "results" in entry, name
        # Per-experiment file mirrors the registry entry.
        file_entry = json.loads((REGISTRY.parent / f"{name}.json").read_text(encoding="utf-8"))
        assert file_entry["config_hash"] == entry["config_hash"]
        assert file_entry["results"] == entry["results"]


def test_registry_headline_metrics_are_present_and_sane():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))["experiments"]
    core = reg["core"]["results"]
    for task in ("associative_recall", "sequence_copy"):
        for cell, m in core[task]["cells"].items():
            assert 0.0 <= m["answer_accuracy" if task == "associative_recall" else "copy_accuracy"] <= 1.0
            assert m["val_loss"] > 0
    mem = reg["memory"]["results"]
    assert mem["denoising_encoder"]["learned_retrieval_accuracy"] > mem["denoising_encoder"]["raw_cue_retrieval_accuracy"]
    wm = reg["world_model"]["results"]["metrics"]
    for key in ("id_next_obs_mse", "ood_next_obs_mse", "obs_ood_epistemic_auroc", "val_done_acc", "open_loop_mse_step4"):
        assert key in wm
    plan = reg["planning"]["results"]["main"]
    for key in ("model_planner_adaptive", "model_planner_exhaustive", "random_policy", "greedy_goal", "oracle_bfs_upper_bound"):
        assert 0.0 <= plan[key]["success_rate"] <= 1.0
    assert "slip_0.2" in reg["planning"]["results"]
    cont = reg["continual"]["results"]
    assert set(cont["methods"]) == {"naive", "replay", "ewc", "replay_ewc"}
    for m in cont["methods"].values():
        assert 0.0 <= m["average_accuracy"] <= 1.0 and m["forgetting"] >= 0.0
    assert len(cont["ewc_lambda_sweep"]) == 4
    agent = reg["agent"]["results"]
    assert agent["permission_suite"]["all_passed"] is True
    assert agent["permission_suite"]["total"] == 14
    assert 0.0 <= agent["normal_navigation"]["success_rate"] <= 1.0
    assert 0.0 <= agent["tool_fault_recovery"]["success_rate"] <= 1.0
