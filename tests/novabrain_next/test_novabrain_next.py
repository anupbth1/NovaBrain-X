"""Tests for the isolated NovaBrainNext prototypes (CPU-only, small budgets)."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

from novabrain_next.agent import (
    AgentConfig,
    GridNavigationAgent,
    PermissionPolicy,
    PermissionedToolbox,
    SandboxWorkspace,
    WorkspaceAssistant,
    make_grid_toolbox,
    run_permission_suite,
)
from novabrain_next.continual_learning import ContinualConfig, config_hash, run_continual_benchmark
from novabrain_next.core import RecurrentLM, count_parameters, train_sequence_cell
from novabrain_next.env import EnvConfig, GridWorldEnv, collect_trajectories
from novabrain_next.memory import (
    AssociativeMemory,
    CognitiveMemorySystem,
    HashedLexicalEncoder,
    LearnedDenoisingEncoder,
    WorkingMemory,
    make_denoising_data,
    train_denoising_encoder,
)
from novabrain_next.planning import (
    PlanningConfig,
    evaluate_planner,
    greedy_goal_action,
    run_policy_episode,
    verify_prediction,
)
from novabrain_next.tasks import (
    AR_SPEC,
    AssociativeRecallSpec,
    ar_answer_accuracy,
    copy_accuracy,
    make_associative_recall_batch,
    make_sequence_copy_batch,
)
from novabrain_next.world_model import (
    LearnedWorldModel,
    WorldModelConfig,
    evaluate_world_model,
    make_ood_env_config,
    project_observation,
)


# ---------------------------------------------------------------------------
# core / tasks
# ---------------------------------------------------------------------------
def test_recurrent_lm_cells_forward_and_param_counting():
    x = torch.randint(0, 12, (2, 5))
    for cell in ("gru", "multiscale", "delta", "hybrid"):
        model = RecurrentLM(vocab_size=12, d_model=16, cell_type=cell)
        logits = model(x)
        assert logits.shape == (2, 5, 12)
        assert torch.isfinite(logits).all()
        n_unique = sum(p.numel() for p in model.parameters())
        assert n_unique == count_parameters(model)


def test_tasks_deterministic_and_accuracies():
    spec = AssociativeRecallSpec(n_keys=4, n_vals=4, pairs=2)
    a_in, a_lab = make_associative_recall_batch(8, seed=1, spec=spec)
    b_in, b_lab = make_associative_recall_batch(8, seed=1, spec=spec)
    assert torch.equal(a_in, b_in) and torch.equal(a_lab, b_lab)
    assert a_in.shape == (8, spec.length - 1)
    # Correct labels as logits must give perfect answer accuracy.
    logits = torch.nn.functional.one_hot(a_lab, num_classes=spec.vocab_size).float()
    assert ar_answer_accuracy(logits, a_lab, spec) == 1.0
    c_in, c_lab = make_sequence_copy_batch(8, n_symbols=4, length=4, seed=3)
    assert c_in.shape == (8, 10)
    assert copy_accuracy(torch.nn.functional.one_hot(c_lab, num_classes=7).float(), c_lab, n_symbols=4, length=4) == 1.0


def test_train_sequence_cell_runs_and_learns_tiny_ar():
    spec = AssociativeRecallSpec(n_keys=4, n_vals=4, pairs=2)
    model, res = train_sequence_cell(
        "delta",
        lambda s: make_associative_recall_batch(24, seed=s, spec=spec),
        lambda: make_associative_recall_batch(48, seed=777, spec=spec),
        vocab_size=spec.vocab_size,
        d_model=24,
        steps=20,
        lr=3e-3,
        seed=0,
        cell_kwargs={"key_dim": 12},
    )
    assert len(res.train_losses) == 20
    assert math.isfinite(res.val_loss)
    with torch.no_grad():
        vinp, vlab = make_associative_recall_batch(48, seed=123, spec=spec)
        acc = ar_answer_accuracy(model(vinp), vlab, spec)
    assert 0.0 <= acc <= 1.0


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
def test_hashed_encoder_deterministic_and_normalized():
    enc = HashedLexicalEncoder(16)
    a = enc.encode("grid navigation obstacle")
    b = enc.encode("grid navigation obstacle")
    assert a.shape == (16,)
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-4


def test_learned_encoder_and_denoising_retrieval():
    encoder, report = train_denoising_encoder(seed=0, n_concepts=8, dim=16, hidden_dim=24, steps=40)
    assert isinstance(encoder, LearnedDenoisingEncoder)
    assert report["params"] == sum(p.numel() for p in encoder.parameters())
    _, _, qx, qy, concepts = make_denoising_data(8, 16, seed=0)
    out = encoder.encode_tensor(torch.from_numpy(qx))
    assert out.shape == qx.shape
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)
    assert float(np.mean(np.sum(out * qy, axis=-1))) > 0.3


def test_working_memory_capacity_read_and_eviction():
    rng = np.random.default_rng(0)
    wm = WorkingMemory(capacity=3, dim=8)
    keys = []
    for i in range(3):
        k = rng.normal(size=8).astype(np.float32)
        v = rng.normal(size=8).astype(np.float32)
        r = wm.write(k, v, salience=1.0 if i < 2 else 0.25)
        assert r["slot"] == i
        keys.append((k, v))
    assert wm.occupancy() == 3
    for k, v in keys:
        got, chosen, weights = wm.read(k, top_k=1)
        assert float(got @ (v / np.linalg.norm(v))) > 0.99
    # Overload: least salient slot (slot 2) is replaced.
    k_new = rng.normal(size=8).astype(np.float32)
    v_new = rng.normal(size=8).astype(np.float32)
    r = wm.write(k_new, v_new, salience=0.9)
    assert r["slot"] == 2
    got, _, _ = wm.read(k_new, top_k=1)
    assert float(got @ (v_new / np.linalg.norm(v_new))) > 0.99


def test_associative_memory_delta_reads_written_values():
    rng = np.random.default_rng(1)
    mem = AssociativeMemory(key_dim=32, value_dim=32)
    pairs = []
    for _ in range(4):
        k = rng.normal(size=32).astype(np.float32)
        v = rng.normal(size=32).astype(np.float32)
        mem.write(k, v)
        pairs.append((k, v))
    assert mem.writes == 4
    assert mem.M.shape == (32, 32)
    for k, v in pairs:
        read = mem.read(k)
        assert float(read @ (v / np.linalg.norm(v))) > 0.9


def test_cognitive_memory_consolidation_conflict_and_procedure():
    cm = CognitiveMemorySystem(dim=16, working_capacity=4, encoder=HashedLexicalEncoder(16).encode)
    for i in range(4):
        cm.remember("grid navigation task avoid obstacles goal", importance=0.9, step=i)
    out = cm.consolidate(step=5, min_events=2, similarity=0.8)
    assert len(out["summaries"]) == 1
    assert cm.episodic.episodes[0].consolidated
    cm.add_fact("France", "capital", "Paris", confidence=0.9, step=6)
    conflict = cm.add_fact("France", "capital", "Lyon", confidence=0.5, step=7)
    assert conflict["conflicts"]
    winner = cm.semantic.query(subject="France", relation="capital")[0]
    resolved = cm.semantic.resolve_conflict(winner.id, reason="confidence")
    assert len(resolved) == 1
    assert [f.object for f in cm.semantic.query(subject="France", relation="capital")] == ["Paris"]
    cm.register_procedure("nav", "grid navigation", ["sense", "move"], step=8)
    cm.record_outcome("nav", True, step=9)
    cm.record_outcome("nav", False, step=10)
    assert cm.procedural.procedures["nav"].success_rate == pytest.approx(0.5)
    stats = cm.stats()
    assert stats["procedures"] == 1 and stats["episodes"] == 4


# ---------------------------------------------------------------------------
# environment / world model / planning
# ---------------------------------------------------------------------------
def test_env_reset_step_clone_and_oracle():
    env = GridWorldEnv(EnvConfig(), seed=0)
    obs = env.reset()
    assert obs.shape == (9,)
    assert np.allclose(obs[[0, 1]], [env.row / (env.size - 1), env.col / (env.size - 1)])
    assert np.allclose(obs[[6, 7]], [env.goal_row / (env.size - 1), env.goal_col / (env.size - 1)])
    a = env.optimal_first_action()
    assert a in (0, 1, 2, 3)
    clone = env.clone()
    o1, r1, d1, i1 = env.step(a)
    o2, r2, d2, i2 = clone.step(a)
    assert (env.row, env.col) == (clone.row, clone.col)
    assert np.allclose(o1, o2)
    assert r1 == pytest.approx(r2)
    assert d1 == d2


def test_collect_trajectories_and_project_observation():
    traj = collect_trajectories(6, env_config=EnvConfig(), seed=0)
    assert traj["obs"].shape[-1] == 9
    assert traj["obs"].shape[0] == traj["next_obs"].shape[0] == traj["actions"].shape[0] == traj["rewards"].shape[0] == 6
    assert traj["obs"].ndim == 3 and traj["obs"].shape[1] == EnvConfig().max_steps
    obs = traj["next_obs"].reshape(-1, 9)[:5].copy()
    assert np.isfinite(obs).all()
    noisy = obs.copy()
    noisy[:, 2:6] = 0.499  # should threshold
    noisy[:, 0] = 5.0
    proj = project_observation(noisy, goal=obs[0, 6:8])
    assert np.all(proj[:, 2:6] == 0.0)
    assert np.all(proj[:, 0] == 1.0)
    assert np.allclose(proj[:, 8], 0.5 * (np.abs(proj[:, 0] - proj[:, 6]) + np.abs(proj[:, 1] - proj[:, 7])))


def test_world_model_tiny_fit_predict_and_evaluate():
    cfg = WorldModelConfig(hidden=24, ensemble_size=2, steps=30, batch_size=32, n_train_episodes=10, n_val_episodes=3, seed=0)
    wm = LearnedWorldModel(cfg)
    metrics = wm.fit(EnvConfig())
    assert math.isfinite(metrics["val_next_obs_mse"])
    env = GridWorldEnv(EnvConfig(), seed=123)
    obs = env.reset()
    pred = wm.predict(np.stack([obs] * 4), np.arange(4))
    assert pred["next_obs"].shape == (4, 9)
    assert pred["reward"].shape == (4,)
    assert pred["uncertainty"].shape == (4,)
    assert np.all((pred["done_prob"] >= 0) & (pred["done_prob"] <= 1))
    single = wm.predict(obs, 0)
    assert single["next_obs"].shape == (9,)
    assert not np.allclose(pred["next_obs"][0], obs)  # residual head is active
    out = evaluate_world_model(WorldModelConfig(hidden=16, ensemble_size=2, steps=15, batch_size=16, n_train_episodes=6, n_val_episodes=2, seed=0))
    assert "id_next_obs_mse" in out["metrics"]
    assert "obs_ood_epistemic_auroc" in out["metrics"]
    assert make_ood_env_config().size == 8


def test_planner_verification_and_episode_evaluation():
    v = verify_prediction(np.zeros(9), np.zeros(9), threshold=0.1)
    assert not v["mismatch"] and v["surprise"] == 0.0
    v2 = verify_prediction(np.zeros(9), np.ones(9), threshold=0.1)
    assert v2["mismatch"] and v2["surprise"] == pytest.approx(1.0)
    cfg = WorldModelConfig(hidden=16, ensemble_size=2, steps=12, batch_size=16, n_train_episodes=6, n_val_episodes=2, seed=0)
    wm = LearnedWorldModel(cfg)
    wm.fit(EnvConfig())
    res = evaluate_planner(wm, planner_config=PlanningConfig(horizon=2, adaptive=True), episodes=2, include_fixed_planner=True)
    for key in ("model_planner_adaptive", "model_planner_exhaustive", "random_policy", "greedy_goal", "oracle_bfs_upper_bound"):
        assert key in res
        assert 0.0 <= res[key]["success_rate"] <= 1.0
        assert res[key]["episodes"] == 2
    # Greedy chooses an unblocked direction.
    env = GridWorldEnv(EnvConfig(), seed=0)
    obs = env.reset()
    a = greedy_goal_action(obs)
    assert a in range(4) and obs[2 + a] < 0.5
    ep = run_policy_episode(GridWorldEnv(EnvConfig(), seed=0), lambda o, r: a, seed=0)
    assert ep["steps"] >= 1


# ---------------------------------------------------------------------------
# continual learning
# ---------------------------------------------------------------------------
def test_continual_learning_small_benchmark_contract():
    cfg = ContinualConfig(n_tasks=3, train_per_task=60, test_per_task=40, steps_per_task=12, hidden_dim=16, replay_capacity=120)
    assert config_hash(cfg) == config_hash(ContinualConfig(n_tasks=3, train_per_task=60, test_per_task=40, steps_per_task=12, hidden_dim=16, replay_capacity=120))
    out = run_continual_benchmark(cfg, methods=["naive", "replay", "ewc"])
    assert set(out["methods"]) == {"naive", "replay", "ewc"}
    for method, res in out["methods"].items():
        assert len(res["accuracy_matrix"]) == 3
        assert len(res["final_per_task_accuracy"]) == 3
        assert 0.0 <= res["average_accuracy"] <= 1.0
        assert -1.0 <= res["backward_transfer"] <= 1.0
        assert res["config_hash"] == config_hash(cfg)
        if method in ("replay", "ewc"):
            assert res["memory_bytes"] > res["weights_bytes"]
        else:
            assert res["memory_bytes"] == res["weights_bytes"]


# ---------------------------------------------------------------------------
# autonomous agent / permissions
# ---------------------------------------------------------------------------
def test_permission_suite_all_pass():
    out = run_permission_suite()
    assert out["all_passed"], [c for c in out["checks"] if not c["passed"]]
    assert out["passed"] == out["total"] == 14


def test_workspace_assistant_sums_sandbox_files(tmp_path):
    ws = SandboxWorkspace(tmp_path / "box")
    (tmp_path / "box" / "a.txt").write_text("1, 2 three 4", encoding="utf-8")
    (tmp_path / "box" / "b.txt").write_text("5\n6", encoding="utf-8")
    tb = PermissionedToolbox(PermissionPolicy(allowed_tools={"fs_list", "fs_read", "fs_write"}, max_tool_calls=20, name="assistant"))
    ws.install(tb)
    out = WorkspaceAssistant(tb, ws).sum_numbers_to_answer()
    assert out["ok"] and out["total"] == 18 and out["verified"]
    assert (tmp_path / "box" / "answer.txt").read_text(encoding="utf-8") == "18"
    # Budget enforcement through the gate.
    tb2 = PermissionedToolbox(PermissionPolicy(allowed_tools={"fs_list"}, max_tool_calls=1, name="one"))
    ws.install(tb2)
    assert tb2.execute("fs_list", {"path": "."}).ok
    denied = tb2.execute("fs_list", {"path": "."})
    assert denied.denied and denied.reason == "budget_exhausted"


def test_grid_agent_loop_with_tiny_model_and_retry():
    cfg = WorldModelConfig(hidden=16, ensemble_size=2, steps=12, batch_size=16, n_train_episodes=6, n_val_episodes=2, seed=0)
    wm = LearnedWorldModel(cfg)
    wm.fit(EnvConfig())
    planner = __import__("novabrain_next.planning", fromlist=["ModelBasedPlanner"]).ModelBasedPlanner(
        wm, PlanningConfig(horizon=1, adaptive=True)
    )
    env = GridWorldEnv(EnvConfig(), seed=31_000)
    tb = make_grid_toolbox(env)
    cm = CognitiveMemorySystem(dim=16, working_capacity=3, encoder=HashedLexicalEncoder(16).encode)
    agent = GridNavigationAgent(tb, planner, config=AgentConfig(max_steps=2, max_retries=2), memory=cm)
    res = agent.run_episode()
    assert res["steps"] <= 2
    assert res["tool_failures"] == 0 and res["denied_calls"] == 0
    assert res["memory_hits"] == 0  # no prior grid episodes yet
    assert len(tb.audit) >= res["steps"] + 1
    assert cm.procedural.procedures[GridNavigationAgent.procedure_name].success_count + cm.procedural.procedures[GridNavigationAgent.procedure_name].failure_count == 1
    # Second episode can recall the first episodic memory.
    env2 = GridWorldEnv(EnvConfig(), seed=31_001)
    agent2 = GridNavigationAgent(make_grid_toolbox(env2), planner, config=AgentConfig(max_steps=1), memory=cm)
    res2 = agent2.run_episode()
    assert res2["memory_hits"] >= 1
    # Transient motor fault: move #2 fails, retry (#3) succeeds.
    env3 = GridWorldEnv(EnvConfig(), seed=5)
    env3.reset()
    tb3 = make_grid_toolbox(env3, PermissionPolicy(allowed_tools={"sense", "move"}, max_tool_calls=20, name="fault"), fail_every=2)
    assert tb3.execute("move", {"direction": 0}).ok  # attempt 1
    agent3 = GridNavigationAgent(tb3, planner, config=AgentConfig(max_retries=2))
    r, stats = agent3._call_with_retry("move", {"direction": 0})  # attempt 2 fails, attempt 3 succeeds
    assert r.ok and stats == {"failures": 1, "retries": 1}
    # Privileged oracle is registered but denied.
    denied = tb3.execute("oracle_bfs", {})
    assert denied.denied and denied.reason == "tool_not_allowed"
