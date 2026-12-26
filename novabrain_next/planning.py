"""Model-based planning, simulation, verification and recovery for NovaBrainNext.

The planner uses a learned world model (``world_model.LearnedWorldModel``) to
imagine candidate action sequences from the current observation, scores them by
predicted discounted reward minus an uncertainty penalty, and executes only the
first action of the best candidate (receding-horizon / MPC control).

Adaptive computation
--------------------
With ``adaptive=True`` the search is an uncertainty-aware beam search with an
early stop: all four one-step actions are expanded, then all alive prefixes
are extended (for horizons <= 3, where batches are cheap and pruning would
remove goal-directed paths before reward is informative); beyond horizon 3
only the top ``beam_width`` prefixes by current score are extended from depth
2 onward.  Expansion stops as soon as a prefix is confidently predicted to
terminate at the goal.  A prefix is not extended after a predicted
termination.  Candidates evaluated per decision are recorded.  With
``adaptive=False`` every alive prefix is expanded exhaustively to the horizon
(no early stop, no pruning), which is the fixed-compute baseline.

Scoring
-------
Each step contributes discounted predicted reward plus a terminal bonus times
predicted goal probability.  Candidate prefixes are ranked by that score minus
a path-average uncertainty penalty and minus a planner heuristic
(``distance_heuristic_weight`` times the imagined final Manhattan distance to
the observed goal coordinates).  The heuristic uses only fields that are part
of the observation; it is a hand-designed planning heuristic, not a learned
value function, and is documented as such.

Verification and recovery
-------------------------
``verify_prediction`` compares the model's prediction for the executed action
with the observation that actually followed (mean squared error = surprise).
``run_episode`` marks a ``mismatch`` when surprise exceeds
``surprise_threshold`` and always re-plans from the real observation on the
next step, so unexpected transitions (slips, model error) are recovered from
instead of being silently trusted.

No environment internals (obstacle map, BFS oracle) are used by the planner.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from .env import ACTIONS, EnvConfig, GridWorldEnv
from .world_model import LearnedWorldModel, project_observation


@dataclass(frozen=True)
class PlanningConfig:
    horizon: int = 3
    beam_width: int = 2
    adaptive: bool = True
    gamma: float = 0.97
    uncertainty_penalty: float = 0.1
    terminal_bonus: float = 0.9
    done_prob_threshold: float = 0.5
    distance_heuristic_weight: float = 0.3
    surprise_threshold: float = 0.15
    seed: int = 0


@dataclass
class PlanResult:
    action: int
    action_name: str
    score: float
    horizon_used: int
    candidates_evaluated: int
    model_calls: int
    predicted_success_prob: float
    predicted_return: float
    path_uncertainty: float
    predicted_next_obs: list[float]
    best_actions: list[int] = field(default_factory=list)
    predicted_sequence: list[int] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action, "action_name": self.action_name, "score": self.score,
            "horizon_used": self.horizon_used,
            "candidates_evaluated": self.candidates_evaluated,
            "model_calls": self.model_calls,
            "predicted_success_prob": self.predicted_success_prob,
            "predicted_return": self.predicted_return,
            "path_uncertainty": self.path_uncertainty,
            "best_actions": list(self.best_actions),
            "predicted_sequence": list(self.predicted_sequence),
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class _Prefix:
    actions: tuple[int, ...]
    obs: np.ndarray
    score: float
    predicted_return: float
    path_uncertainty: float
    done_prob: float
    succeed_prob: float
    alive: bool


class ModelBasedPlanner:
    """Receding-horizon planner over the learned world model."""

    def __init__(self, world_model: LearnedWorldModel, config: PlanningConfig | None = None):
        self.model = world_model
        self.config = config or PlanningConfig()

    def _step_score(self, reward: float, done_prob: float, uncertainty: float) -> float:
        c = self.config
        # uncertainty is applied as a path-average risk penalty in _rank_score
        return float(reward + c.terminal_bonus * done_prob)

    def _rank_score(self, prefix: _Prefix) -> float:
        c = self.config
        n = max(1, len(prefix.actions))
        # Risk penalty averaged over planned steps (independent of horizon).
        risk = c.uncertainty_penalty * (prefix.path_uncertainty / n)
        # Observable goal-distance heuristic on the last imagined state.  The
        # row/col and goal coordinates are part of the observation; this is a
        # planner heuristic, not extra environment access.
        last = prefix.obs
        dist = float(abs(last[0] - last[6]) + abs(last[1] - last[7]))
        heuristic = c.distance_heuristic_weight * (c.gamma ** len(prefix.actions)) * dist
        return float(prefix.score - risk - heuristic)

    def plan(self, obs: np.ndarray) -> PlanResult:
        t0 = time.perf_counter()
        c = self.config
        obs = np.asarray(obs, dtype=np.float32)
        root = _Prefix(
            actions=(), obs=obs, score=0.0, predicted_return=0.0, path_uncertainty=0.0,
            done_prob=0.0, succeed_prob=0.0, alive=True,
        )
        frontier = [root]
        all_prefixes: list[_Prefix] = []
        candidates_evaluated = 0
        model_calls = 0
        for depth in range(1, c.horizon + 1):
            if not frontier:
                break
            expand: list[tuple[_Prefix, int]] = []
            for prefix in frontier:
                for a in range(4):
                    expand.append((prefix, a))
            if not expand:
                break
            obs_batch = np.stack([p.obs for p, _ in expand], axis=0)
            act_batch = np.array([a for _, a in expand], dtype=np.int64)
            pred = self.model.predict(obs_batch, act_batch)
            model_calls += 1
            candidates_evaluated += len(expand)
            next_frontier: list[_Prefix] = []
            for i, (prefix, a) in enumerate(expand):
                reward = float(pred["reward"][i])
                done_p = float(pred["done_prob"][i])
                unc = float(pred["uncertainty"][i])
                # Keep imagined rollouts on the valid observation manifold so
                # fractional predictions do not compound across steps.
                nxt = project_observation(pred["next_obs"][i], goal=obs[6:8])
                new_prefix = _Prefix(
                    actions=prefix.actions + (a,),
                    obs=nxt,
                    score=prefix.score + (c.gamma ** depth) * self._step_score(reward, done_p, unc),
                    predicted_return=prefix.predicted_return + (c.gamma ** depth) * reward,
                    path_uncertainty=prefix.path_uncertainty + unc,
                    done_prob=max(prefix.done_prob, done_p),
                    succeed_prob=max(prefix.succeed_prob, done_p),
                    alive=done_p < c.done_prob_threshold,
                )
                next_frontier.append(new_prefix)
                all_prefixes.append(new_prefix)
            if not next_frontier:
                break
            alive = [p for p in next_frontier if p.alive]
            if c.adaptive:
                # Adaptive early stop: a confident predicted-success path was
                # already found, so do not spend compute on deeper rollouts.
                terminal_best = [p for p in next_frontier if p.done_prob >= c.done_prob_threshold]
                if terminal_best and max(self._rank_score(p) for p in terminal_best) > 0.0:
                    break
                # For horizons up to 3, expand all alive prefixes: batches are
                # cheap and naive beam pruning removes goal-directed paths
                # before any reward is predicted.  Beyond 3 steps, keep only
                # the best ``beam_width`` prefixes to bound the 4^H growth.
                if c.horizon > 3 and depth >= 2:
                    alive = sorted(alive, key=lambda p: (-self._rank_score(p), p.actions))
                    alive = alive[: max(1, c.beam_width)]
            frontier = alive
        if not all_prefixes:
            # Degenerate fallback (should not happen): choose action 0.
            result = PlanResult(
                action=0, action_name=ACTIONS[0], score=0.0, horizon_used=0,
                candidates_evaluated=candidates_evaluated, model_calls=model_calls,
                predicted_success_prob=0.0, predicted_return=0.0, path_uncertainty=0.0,
                predicted_next_obs=obs.tolist(),
            )
            result.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return result
        # A path the model predicts will terminate is preferred (the terminal
        # bonus usually makes it score highest too); among candidates pick the
        # highest risk-adjusted predicted score.
        terminal = [p for p in all_prefixes if p.done_prob >= c.done_prob_threshold]
        pool = terminal if terminal else all_prefixes
        best = max(pool, key=lambda p: (self._rank_score(p), p.succeed_prob, -len(p.actions), tuple(-a for a in p.actions)))
        first = best.actions[0]
        # One-step prediction of the chosen action for verification.
        one = self.model.predict(obs, np.array([first]))
        result = PlanResult(
            action=int(first),
            action_name=ACTIONS[first],
            score=self._rank_score(best),
            horizon_used=len(best.actions),
            candidates_evaluated=int(candidates_evaluated),
            model_calls=int(model_calls),
            predicted_success_prob=float(best.succeed_prob),
            predicted_return=float(best.predicted_return),
            path_uncertainty=float(best.path_uncertainty / max(1, len(best.actions))),
            predicted_next_obs=[float(x) for x in np.atleast_2d(one["next_obs"])[0]],
            best_actions=list(best.actions),
            predicted_sequence=list(best.actions),
        )
        result.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return result

    def act(self, obs: np.ndarray) -> PlanResult:
        return self.plan(obs)


def verify_prediction(predicted_next_obs: Any, actual_next_obs: Any, threshold: float = 0.15) -> dict[str, Any]:
    """Compare one-step prediction with reality; returns surprise and mismatch flag."""
    pred = np.asarray(predicted_next_obs, dtype=np.float32)
    act = np.asarray(actual_next_obs, dtype=np.float32)
    surprise = float(((pred - act) ** 2).mean())
    return {"surprise": surprise, "mismatch": bool(surprise > threshold)}


# ---------------------------------------------------------------------------
# Baselines (no learned model)
# ---------------------------------------------------------------------------
def random_policy(obs: np.ndarray, rng: np.random.Generator | None = None) -> int:
    rng = rng or np.random.default_rng(0)
    return int(rng.integers(0, 4))


def greedy_goal_action(obs: np.ndarray) -> int:
    """Move toward the observed goal coordinates, respecting only local blocked bits.

    This baseline decodes the normalised row/column and goal coordinates that
    are visibly part of the observation.  It has no model, no look-ahead and no
    memory, and can get stuck behind obstacles.
    """
    o = np.asarray(obs, dtype=np.float32)
    row, col, blocked = float(o[0]), float(o[1]), o[2:6]
    gr, gc = float(o[6]), float(o[7])
    dr, dc = gr - row, gc - col
    vert = 2 if dr > 0 else 0  # down / up
    horiz = 1 if dc > 0 else 3  # right / left
    order: list[int] = []
    if abs(dr) >= abs(dc):
        order.append(vert)
        if abs(dc) > 1e-6:
            order.append(horiz)
    else:
        order.append(horiz)
        if abs(dr) > 1e-6:
            order.append(vert)
    for a in order:
        if blocked[a] < 0.5:
            return a
    # Goal direction blocked: try any unblocked direction.
    for a in range(4):
        if blocked[a] < 0.5:
            return a
    return int(order[0])


# ---------------------------------------------------------------------------
# Closed-loop evaluation
# ---------------------------------------------------------------------------
def run_episode(
    env: GridWorldEnv,
    policy: Callable[[np.ndarray, np.random.Generator], Any] | ModelBasedPlanner,
    *,
    seed: int = 0,
    slip_prob: float = 0.0,
    surprise_threshold: float = 0.15,
) -> dict[str, Any]:
    """Run one episode; policy is a planner or a ``(obs, rng) -> int`` callable."""
    rng = np.random.default_rng(seed)
    obs = env.reset()
    total_reward = 0.0
    decisions = 0
    chosen = 0
    elapsed_ms = 0.0
    surprises: list[float] = []
    mismatches = 0
    slips = 0
    while not env.done:
        if isinstance(policy, ModelBasedPlanner):
            res = policy.plan(obs)
            intended = res.action
            elapsed_ms += res.elapsed_ms
            chosen += res.candidates_evaluated
            last_plan_result = res
        else:
            intended = int(policy(obs, rng))
            res = None
        decisions += 1
        executed = intended
        slipped = False
        if slip_prob > 0.0 and rng.random() < slip_prob:
            other = int(rng.integers(0, 3))
            executed = (intended + 1 + other) % 4
            slipped = executed != intended
        if slipped:
            slips += 1
        nxt, reward, done, info = env.step(executed)
        total_reward += float(reward)
        if isinstance(policy, ModelBasedPlanner) and res is not None:
            v = verify_prediction(res.predicted_next_obs, nxt, surprise_threshold)
            surprises.append(v["surprise"])
            if v["mismatch"]:
                mismatches += 1
        obs = nxt
    return {
        "success": bool(env.done and (env.row, env.col) == (env.goal_row, env.goal_col)),
        "steps": env.steps,
        "total_reward": total_reward,
        "decisions": decisions,
        "candidates_evaluated": chosen,
        "policy_ms": elapsed_ms,
        "mean_surprise": float(np.mean(surprises)) if surprises else None,
        "mismatches": mismatches,
        "slips": slips,
    }


def run_policy_episode(
    env: GridWorldEnv,
    policy_fn: Callable[[np.ndarray, np.random.Generator], int],
    *,
    seed: int = 0,
    slip_prob: float = 0.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    obs = env.reset()
    total_reward = 0.0
    decisions = 0
    slips = 0
    while not env.done:
        intended = int(policy_fn(obs, rng))
        executed = intended
        if slip_prob > 0.0 and rng.random() < slip_prob:
            executed = (intended + 1 + int(rng.integers(0, 3))) % 4
            slips += int(executed != intended)
        obs, reward, done, _ = env.step(executed)
        total_reward += float(reward)
        decisions += 1
    return {
        "success": bool(env.done and (env.row, env.col) == (env.goal_row, env.goal_col)),
        "steps": env.steps,
        "total_reward": total_reward,
        "decisions": decisions,
        "slips": slips,
    }


def _summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    succ = [e for e in episodes if e["success"]]
    out: dict[str, Any] = {
        "episodes": n,
        "success_rate": round(len(succ) / max(1, n), 4),
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 3),
        "mean_reward": round(float(np.mean([e["total_reward"] for e in episodes])), 4),
    }
    ms = [e["policy_ms"] for e in episodes if e.get("policy_ms") is not None]
    if ms:
        out["mean_policy_ms_per_episode"] = round(float(np.mean(ms)), 3)
        out["mean_policy_ms_per_decision"] = round(float(np.sum(ms) / max(1, sum(e["decisions"] for e in episodes))), 4)
        out["mean_candidates_per_decision"] = round(float(np.sum([e["candidates_evaluated"] for e in episodes]) / max(1, sum(e["decisions"] for e in episodes))), 2)
        surprises = [e["mean_surprise"] for e in episodes if e.get("mean_surprise") is not None]
        if surprises:
            out["mean_surprise"] = round(float(np.mean(surprises)), 5)
        out["mismatch_rate_per_decision"] = round(float(sum(e["mismatches"] for e in episodes) / max(1, sum(e["decisions"] for e in episodes))), 4)
    out["slips"] = int(sum(e["slips"] for e in episodes))
    return out


def evaluate_planner(
    world_model: LearnedWorldModel,
    *,
    env_config: EnvConfig | None = None,
    planner_config: PlanningConfig | None = None,
    episodes: int = 30,
    episode_seed: int = 7000,
    slip_prob: float = 0.0,
    include_random: bool = True,
    include_greedy: bool = True,
    include_oracle: bool = True,
    include_fixed_planner: bool = False,
) -> dict[str, Any]:
    cfg = env_config or EnvConfig()
    pcfg = planner_config or PlanningConfig()
    results: dict[str, Any] = {"config": asdict(pcfg), "episodes": episodes, "slip_prob": slip_prob}

    def fresh(ep: int) -> GridWorldEnv:
        return GridWorldEnv(cfg, seed=episode_seed + ep)

    planner = ModelBasedPlanner(world_model, pcfg)
    planner_eps = [
        run_episode(fresh(ep), planner, seed=episode_seed * 13 + ep, slip_prob=slip_prob, surprise_threshold=pcfg.surprise_threshold)
        for ep in range(episodes)
    ]
    results["model_planner_adaptive"] = _summarize(planner_eps)

    if include_fixed_planner:
        fixed_cfg = PlanningConfig(**{**asdict(pcfg), "adaptive": False, "horizon": pcfg.horizon})
        fixed = ModelBasedPlanner(world_model, fixed_cfg)
        fixed_eps = [
            run_episode(fresh(ep), fixed, seed=episode_seed * 13 + ep, slip_prob=slip_prob, surprise_threshold=pcfg.surprise_threshold)
            for ep in range(episodes)
        ]
        results["model_planner_exhaustive"] = _summarize(fixed_eps)
    if include_random:
        r_eps = [
            run_policy_episode(fresh(ep), lambda o, r: random_policy(o, r), seed=episode_seed * 17 + ep, slip_prob=slip_prob)
            for ep in range(episodes)
        ]
        results["random_policy"] = _summarize(r_eps)
    if include_greedy:
        g_eps = [
            run_policy_episode(fresh(ep), lambda o, r: greedy_goal_action(o), seed=episode_seed * 19 + ep, slip_prob=slip_prob)
            for ep in range(episodes)
        ]
        results["greedy_goal"] = _summarize(g_eps)
    if include_oracle:
        o_eps = []
        for ep in range(episodes):
            env = fresh(ep)
            env.reset()
            obs = env.observation()
            total = 0.0
            decisions = 0
            while not env.done:
                a = env.optimal_first_action()
                a = int(a if a is not None else 0)
                obs, r, d, _ = env.step(a)
                total += float(r)
                decisions += 1
            o_eps.append({"success": (env.row, env.col) == (env.goal_row, env.goal_col), "steps": env.steps, "total_reward": total, "decisions": decisions, "slips": 0})
        results["oracle_bfs_upper_bound"] = _summarize(o_eps)
    return results
