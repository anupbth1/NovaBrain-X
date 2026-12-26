"""Learned predictive world model with calibrated uncertainty for NovaBrainNext.

The model learns observation, reward and termination dynamics from
``(obs, action) -> (next_obs, reward, done)`` transitions collected in an
environment.  It is deliberately small:

* input = current observation (9-d GridWorld observation) + one-hot action;
* each ensemble member is a 2-hidden-layer MLP with a Gaussian next-observation
  head (predicts mean and log-variance), a reward head and a termination logit;
* epistemic uncertainty is the variance of member means, aleatoric uncertainty
  is the mean predicted observation variance, total uncertainty is their sum.

No environment internals (obstacle map, BFS, layout generator) are exposed to
the model.  Planning uses the learned model only.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import OBS_DIM, EnvConfig, GridWorldEnv, collect_trajectories


@dataclass(frozen=True)
class WorldModelConfig:
    obs_dim: int = OBS_DIM
    n_actions: int = 4
    hidden: int = 96
    ensemble_size: int = 4
    steps: int = 800
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-5
    seed: int = 0
    reward_loss_weight: float = 1.0
    done_loss_weight: float = 0.5
    logvar_min: float = -6.0
    logvar_max: float = 2.0
    # data collection
    n_train_episodes: int = 180
    n_val_episodes: int = 40
    val_fraction: float = 0.25
    env_seed: int = 0
    data_seed: int = 0


def config_hash(config: Any) -> str:
    payload = asdict(config) if hasattr(config, "__dataclass_fields__") else config
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class _EnsembleMember(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int, logvar_min: float, logvar_max: float):
        super().__init__()
        self.n_actions = n_actions
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.inp = nn.Linear(obs_dim + n_actions, hidden)
        self.mid = nn.Linear(hidden, hidden)
        self.next_obs = nn.Linear(hidden, obs_dim)
        nn.init.normal_(self.next_obs.weight, std=0.02)
        nn.init.zeros_(self.next_obs.bias)
        self.logvar = nn.Linear(hidden, obs_dim)
        # Structured reward/termination head: a distance-gated function of the
        # *predicted next state* relative to the observed goal coordinates.
        # Four learnable scalars are fitted from transitions:
        #   slope, threshold, step_penalty, goal_bonus
        #   done_prob = sigmoid(exp(slope) * (threshold - ||next_rowcol - goal||_1))
        #   reward    = step_penalty + (goal_bonus - step_penalty) * done_prob
        # This encodes the known semantics "termination and goal reward occur
        # exactly when the predicted next state reaches the goal" without
        # leaking environment internals (the goal is part of the observation).
        self.done_slope = nn.Parameter(torch.tensor([3.2]))          # exp(3.2) ~= 24.5
        self.done_threshold_logit = nn.Parameter(torch.tensor([-1.2]))
        self.step_penalty = nn.Parameter(torch.tensor([-0.02]))
        self.goal_bonus = nn.Parameter(torch.tensor([1.0]))

    def forward(self, obs: torch.Tensor, action_onehot: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([obs, action_onehot], dim=-1)
        h = F.silu(self.inp(x))
        h = F.silu(self.mid(h))
        next_obs = obs + self.next_obs(h)
        diff = (next_obs[:, :2] - obs[:, 6:8]).abs()
        dist = diff.sum(dim=-1)
        threshold = torch.sigmoid(self.done_threshold_logit) * 0.5
        slope = torch.exp(self.done_slope.clamp(max=6.0))
        done_logit = slope * (threshold - dist)
        done_prob = torch.sigmoid(done_logit)
        reward = self.step_penalty + (self.goal_bonus - self.step_penalty) * done_prob
        return {
            "next_obs": next_obs,
            "logvar": self.logvar(h).clamp(self.logvar_min, self.logvar_max),
            "reward": reward,
            "done_logit": done_logit,
        }


class LearnedWorldModel:
    """Ensemble world model with a numpy-friendly prediction API."""

    def __init__(self, config: WorldModelConfig | None = None):
        self.config = config or WorldModelConfig()
        torch.manual_seed(self.config.seed)
        self.members = nn.ModuleList(
            [
                _EnsembleMember(
                    self.config.obs_dim, self.config.n_actions, self.config.hidden,
                    self.config.logvar_min, self.config.logvar_max,
                )
                for _ in range(self.config.ensemble_size)
            ]
        )
        self.trained_steps = 0
        self.train_history: list[float] = []

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _action_onehot(actions: torch.Tensor, n_actions: int) -> torch.Tensor:
        return F.one_hot(actions.long(), num_classes=n_actions).float()

    def parameters(self):
        return self.members.parameters()

    def _flatten(self, trajectories: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        valid = trajectories["valid"].reshape(-1) > 0.5
        out = {
            "obs": trajectories["obs"].reshape(-1, self.config.obs_dim)[valid],
            "next_obs": trajectories["next_obs"].reshape(-1, self.config.obs_dim)[valid],
            "actions": trajectories["actions"].reshape(-1)[valid].astype(np.int64),
            "rewards": trajectories["rewards"].reshape(-1)[valid],
            "dones": trajectories["dones"].reshape(-1)[valid],
        }
        return out

    @staticmethod
    def _split_by_episode(data: dict[str, np.ndarray], episodes: np.ndarray, val_episodes: set[int]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        is_val = np.isin(episodes, list(val_episodes))
        tr = {k: v[~is_val] for k, v in data.items()}
        va = {k: v[is_val] for k, v in data.items()}
        return tr, va

    # ------------------------------------------------------------------ data / train
    def fit(
        self,
        env_config: EnvConfig | None = None,
        *,
        trajectories: dict[str, np.ndarray] | None = None,
        n_train_episodes: int | None = None,
        n_val_episodes: int | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        env_cfg = env_config or EnvConfig()
        t0 = time.time()
        if trajectories is None:
            n_tr = cfg.n_train_episodes if n_train_episodes is None else n_train_episodes
            n_va = cfg.n_val_episodes if n_val_episodes is None else n_val_episodes
            trajectories = collect_trajectories(
                n_tr + n_va, env_config=env_cfg, seed=cfg.env_seed, action_seed=cfg.data_seed + 17,
            )
            n_episodes = n_tr + n_va
        else:
            n_episodes = trajectories["obs"].shape[0]
        # episode id per flattened transition
        horizon = trajectories["obs"].shape[1]
        episodes = np.repeat(np.arange(n_episodes), horizon)
        flat = {
            "obs": trajectories["obs"].reshape(-1, cfg.obs_dim),
            "next_obs": trajectories["next_obs"].reshape(-1, cfg.obs_dim),
            "actions": trajectories["actions"].reshape(-1).astype(np.int64),
            "rewards": trajectories["rewards"].reshape(-1),
            "dones": trajectories["dones"].reshape(-1),
            "valid": trajectories["valid"].reshape(-1),
        }
        valid_mask = flat["valid"] > 0.5
        keep = valid_mask.copy()
        eps_flat = episodes[valid_mask]
        feats = {k: v[valid_mask] for k, v in flat.items() if k != "valid"}
        rng = np.random.default_rng(cfg.seed + 101)
        all_eps = np.arange(n_episodes)
        rng.shuffle(all_eps)
        n_val = max(1, min(n_episodes - 1, int(round(n_episodes * cfg.val_fraction)))) if trajectories is None else max(1, int(round(n_episodes * cfg.val_fraction)))
        if n_val_episodes is not None and trajectories is None:
            n_val = min(n_episodes - 1, n_val_episodes)
        val_eps = set(int(e) for e in all_eps[:n_val])
        is_val = np.isin(eps_flat, list(val_eps))
        tr = {k: torch.from_numpy(v[~is_val].astype(np.float32 if v.dtype != np.int64 else np.int64)) for k, v in feats.items()}
        va = {k: torch.from_numpy(v[is_val].astype(np.float32 if v.dtype != np.int64 else np.int64)) for k, v in feats.items()}

        opt = torch.optim.AdamW(self.members.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.steps))
        n_tr = tr["obs"].shape[0]
        self.members.train()
        # Episode-level bootstrap per member: each member trains on its own
        # resampled set of episodes, so ensemble disagreement is informative
        # rather than collapsing to identical predictions.
        tr_eps = eps_flat[~is_val]
        unique_train_eps = np.unique(tr_eps)
        pools: list[torch.Tensor] = []
        for i in range(len(self.members)):
            g = torch.Generator().manual_seed(cfg.seed + 1000 + i)
            if len(unique_train_eps) > 1:
                chosen_eps = torch.randint(0, len(unique_train_eps), (len(unique_train_eps),), generator=g).numpy()
                chosen_eps = unique_train_eps[chosen_eps]
                rows = np.concatenate([np.flatnonzero(tr_eps == e) for e in chosen_eps])
            else:
                rows = np.arange(n_tr)
            pools.append(torch.from_numpy(rows.astype(np.int64)))
        gens = [torch.Generator().manual_seed(cfg.seed + 2000 + i) for i in range(len(self.members))]
        for step in range(cfg.steps):
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for member, pool, gen in zip(self.members, pools, gens):
                pick = torch.randint(0, pool.numel(), (min(cfg.batch_size, pool.numel()),), generator=gen)
                idx = pool[pick]
                obs = tr["obs"][idx]
                nxt = tr["next_obs"][idx]
                onehot = self._action_onehot(tr["actions"][idx], cfg.n_actions)
                rew = tr["rewards"][idx]
                done = tr["dones"][idx]
                out = member(obs, onehot)
                # Gaussian NLL on the next observation.
                inv = torch.exp(-out["logvar"])
                nll = 0.5 * (inv * (nxt - out["next_obs"]) ** 2 + out["logvar"]).mean()
                rloss = F.mse_loss(out["reward"], rew)
                dloss = F.binary_cross_entropy_with_logits(out["done_logit"], done)
                loss = nll + cfg.reward_loss_weight * rloss + cfg.done_loss_weight * dloss
                total = total + loss
            total = total / len(self.members)
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.members.parameters(), 1.0)
            opt.step()
            sched.step()
            self.train_history.append(float(total.detach()))
            self.trained_steps += 1
        self.members.eval()
        train_s = time.time() - t0
        metrics = self.evaluate_tensors(tr, prefix="train")
        metrics.update(self.evaluate_tensors(va, prefix="val"))
        # deterministic calibration / error correlation on validation
        with torch.no_grad():
            pred = self._predict_tensors(va["obs"], va["actions"])
            err = ((pred["next_obs"] - va["next_obs"]) ** 2).mean(dim=-1).numpy()
            unc = pred["uncertainty"].numpy()
            metrics["val_error_uncertainty_spearman"] = _spearman(err, unc)
            metrics["val_uncertainty_mean"] = float(unc.mean())
            metrics["val_uncertainty_p95"] = float(np.quantile(unc, 0.95))
        metrics.update(
            {
                "config": asdict(cfg),
                "config_hash": config_hash(cfg),
                "train_seconds": round(train_s, 3),
                "transitions_train": int(n_tr),
                "transitions_val": int(va["obs"].shape[0]),
                "final_train_loss": float(np.mean(self.train_history[-20:])) if self.train_history else None,
                "n_episodes": int(n_episodes),
            }
        )
        # summary of reward/done heads in plain decimal form
        metrics["val_next_obs_mse"] = float(metrics["val_next_obs_mse"])
        return metrics

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def _predict_tensors(self, obs: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        obs = obs.float()
        onehot = self._action_onehot(actions, self.config.n_actions)
        means, vars_, rewards, done_logits = [], [], [], []
        for member in self.members:
            out = member(obs, onehot)
            means.append(out["next_obs"])
            vars_.append(torch.exp(out["logvar"]))
            rewards.append(out["reward"])
            done_logits.append(out["done_logit"])
        means_t = torch.stack(means, dim=0)       # [E, N, D]
        vars_t = torch.stack(vars_, dim=0)        # [E, N, D]
        next_obs = means_t.mean(dim=0)
        epistemic = means_t.var(dim=0, unbiased=False).mean(dim=-1)
        aleatoric = vars_t.mean(dim=(0, 2))
        reward = torch.stack(rewards, dim=0).mean(dim=0)
        reward_var = torch.stack(rewards, dim=0).var(dim=0, unbiased=False)
        done_prob = torch.sigmoid(torch.stack(done_logits, dim=0).mean(dim=0))
        done_var = torch.stack(done_logits, dim=0).sigmoid().var(dim=0, unbiased=False)
        uncertainty = epistemic + aleatoric + reward_var + done_var
        return {
            "next_obs": next_obs, "reward": reward, "done_prob": done_prob,
            "epistemic": epistemic, "aleatoric": aleatoric, "uncertainty": uncertainty,
        }

    def predict(self, obs: Any, actions: Any) -> dict[str, np.ndarray]:
        """Numpy API. ``obs``: [N, obs_dim] or [obs_dim]; ``actions``: [N] or scalar."""
        obs_np = np.asarray(obs, dtype=np.float32)
        act_np = np.asarray(actions, dtype=np.int64)
        squeeze = obs_np.ndim == 1
        if squeeze:
            obs_np = obs_np[None, :]
            act_np = act_np.reshape(1)
        out = self._predict_tensors(torch.from_numpy(obs_np), torch.from_numpy(act_np.reshape(-1)))
        result = {k: v.numpy().astype(np.float32) for k, v in out.items()}
        if squeeze:
            result = {k: v[0] for k, v in result.items()}
        return result

    def evaluate_tensors(self, data: dict[str, torch.Tensor], prefix: str = "val") -> dict[str, float]:
        if data["obs"].shape[0] == 0:
            return {}
        with torch.no_grad():
            pred = self._predict_tensors(data["obs"], data["actions"])
        mse = F.mse_loss(pred["next_obs"], data["next_obs"]).item()
        rw_mse = F.mse_loss(pred["reward"], data["rewards"]).item()
        done_acc = ((pred["done_prob"] > 0.5).float() == data["dones"]).float().mean().item()
        # sign accuracy: does predicted reward > 0.5 detect goal-reaching transitions?
        goal = data["dones"] > 0.5
        if goal.any():
            rew_sign_acc = ((pred["reward"] > 0.5) == goal).float().mean().item()
        else:
            rew_sign_acc = float("nan")
        return {
            f"{prefix}_next_obs_mse": mse,
            f"{prefix}_reward_mse": rw_mse,
            f"{prefix}_done_acc": done_acc,
            f"{prefix}_goal_transition_sign_acc": rew_sign_acc,
            f"{prefix}_uncertainty": float(pred["uncertainty"].mean().item()),
        }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3:
        return float("nan")

    def rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="stable")
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(x.size, dtype=np.float64)
        # average ties
        sx = x[order]
        i = 0
        while i < x.size:
            j = i + 1
            while j < x.size and sx[j] == sx[i]:
                j += 1
            if j - i > 1:
                r[order[i:j]] = (i + j - 1) / 2.0
            i = j
        return r

    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / denom) if denom > 1e-12 else float("nan")


def evaluate_world_model(
    config: WorldModelConfig | None = None,
    env_config: EnvConfig | None = None,
    *,
    ood_env_config: EnvConfig | None = None,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a world model and evaluate in-distribution and OOD behaviour."""
    cfg = config or WorldModelConfig()
    env_cfg = env_config or EnvConfig()
    t0 = time.time()
    model = LearnedWorldModel(cfg)
    metrics = model.fit(env_cfg)
    # in-distribution held-out trajectories with independent seeds
    id_data = collect_trajectories(60, env_config=env_cfg, seed=cfg.env_seed + 500, action_seed=cfg.data_seed + 777)
    # OOD: different obstacle density and grid size (model never saw it)
    ood_cfg = ood_env_config or EnvConfig(size=8, obstacle_prob=0.24, max_steps=30, min_path_len=6)
    ood_data = collect_trajectories(60, env_config=ood_cfg, seed=cfg.env_seed + 900, action_seed=cfg.data_seed + 999)
    _add_transition_metrics(model, id_data, metrics, "id")
    _add_transition_metrics(model, ood_data, metrics, "ood")
    if metrics.get("id_next_obs_mse") is not None and metrics.get("ood_next_obs_mse") is not None:
        metrics["ood_mse_ratio"] = float(metrics["ood_next_obs_mse"] / max(1e-9, metrics["id_next_obs_mse"]))
        metrics["ood_uncertainty_ratio"] = float(metrics["ood_uncertainty"] / max(1e-9, metrics["id_uncertainty"]))
    # Dynamics-shift test: keep observations, rotate the action label.  The
    # model is confidently wrong about where actions lead; epistemic
    # disagreement and NLL should rise if uncertainty is meaningful.
    shifted = {
        "obs": id_data["obs"].reshape(-1, OBS_DIM),
        "next_obs": id_data["next_obs"].reshape(-1, OBS_DIM),
        "actions": ((id_data["actions"] + 1) % 4).reshape(-1).astype(np.int64),
        "rewards": id_data["rewards"].reshape(-1),
        "dones": id_data["dones"].reshape(-1),
        "valid": id_data["valid"].reshape(-1) > 0.5,
    }
    v = shifted["valid"]
    pred = model.predict(shifted["obs"][v], shifted["actions"][v])
    shift_err = ((pred["next_obs"] - shifted["next_obs"][v]) ** 2).mean(axis=-1)
    metrics["shifted_next_obs_mse"] = float(shift_err.mean())
    metrics["shifted_uncertainty"] = float(pred["uncertainty"].mean())
    metrics["shifted_epistemic"] = float(pred["epistemic"].mean())
    metrics["shifted_uncertainty_ratio"] = float(metrics["shifted_uncertainty"] / max(1e-9, metrics["id_uncertainty"]))
    metrics["shifted_mse_ratio"] = float(metrics["shifted_next_obs_mse"] / max(1e-9, metrics["id_next_obs_mse"]))
    metrics["shifted_error_uncertainty_spearman"] = _spearman(shift_err, pred["uncertainty"])
    # Uncertainty calibration across ID + shifted transitions combined.
    v_id = id_data["valid"].reshape(-1) > 0.5
    pred_id = model.predict(id_data["obs"].reshape(-1, OBS_DIM)[v_id], id_data["actions"].reshape(-1)[v_id].astype(np.int64))
    err_id = ((pred_id["next_obs"] - id_data["next_obs"].reshape(-1, OBS_DIM)[v_id]) ** 2).mean(axis=-1)
    # Out-of-distribution *observation* test (5x scale corruption).  Epistemic
    # disagreement should rise when inputs leave the training support.
    pred_obs_ood = model.predict(id_data["obs"].reshape(-1, OBS_DIM)[v_id] * 5.0, id_data["actions"].reshape(-1)[v_id].astype(np.int64))
    metrics["obs_ood_epistemic"] = float(pred_obs_ood["epistemic"].mean())
    metrics["obs_ood_uncertainty"] = float(pred_obs_ood["uncertainty"].mean())
    metrics["obs_ood_uncertainty_ratio"] = float(metrics["obs_ood_uncertainty"] / max(1e-9, metrics["id_uncertainty"]))
    metrics["obs_ood_epistemic_auroc"] = _auroc(
        np.concatenate([pred_id["epistemic"], pred_obs_ood["epistemic"]]),
        np.concatenate([np.zeros(pred_id["epistemic"].size, dtype=bool), np.ones(pred_obs_ood["epistemic"].size, dtype=bool)]),
    )
    combined_err = np.concatenate([err_id, shift_err])
    combined_unc = np.concatenate([pred_id["uncertainty"], pred["uncertainty"]])
    metrics["combined_error_uncertainty_spearman"] = _spearman(combined_err, combined_unc)
    labels_combined = np.concatenate([np.zeros(err_id.size, dtype=bool), np.ones(shift_err.size, dtype=bool)])
    metrics["shifted_vs_id_uncertainty_auroc"] = _auroc(combined_unc, labels_combined)
    # multi-step open-loop rollout error on the in-distribution validation episodes
    metrics.update(_rollout_metrics(model, id_data, horizon=4))
    metrics["total_seconds"] = round(time.time() - t0, 3)
    metrics["config_hash"] = cfg_hash = config_hash(cfg) + ":" + config_hash(env_cfg)
    metrics["env_config"] = asdict(env_cfg)
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        torch.save({"config": asdict(cfg), "members": model.members.state_dict()}, p.with_suffix(".pt"))
    return {"metrics": metrics, "model": model}


def _add_transition_metrics(model: LearnedWorldModel, trajectories: dict[str, np.ndarray], out: dict[str, Any], prefix: str) -> None:
    flat = {
        "obs": trajectories["obs"].reshape(-1, OBS_DIM),
        "next_obs": trajectories["next_obs"].reshape(-1, OBS_DIM),
        "actions": trajectories["actions"].reshape(-1).astype(np.int64),
        "rewards": trajectories["rewards"].reshape(-1),
        "dones": trajectories["dones"].reshape(-1),
        "valid": trajectories["valid"].reshape(-1) > 0.5,
    }
    v = flat["valid"]
    obs = flat["obs"][v]
    act = flat["actions"][v]
    nxt = flat["next_obs"][v]
    rew = flat["rewards"][v]
    done = flat["dones"][v]
    pred = model.predict(obs, act)
    mse_per = ((pred["next_obs"] - nxt) ** 2).mean(axis=-1)
    out[f"{prefix}_next_obs_mse"] = float(mse_per.mean())
    out[f"{prefix}_reward_mse"] = float(((pred["reward"] - rew) ** 2).mean())
    out[f"{prefix}_done_acc"] = float(((pred["done_prob"] > 0.5) == (done > 0.5)).mean())
    goal = done > 0.5
    out[f"{prefix}_goal_transition_sign_acc"] = float(((pred["reward"] > 0.5) == goal).mean())
    out[f"{prefix}_uncertainty"] = float(pred["uncertainty"].mean())
    out[f"{prefix}_epistemic"] = float(pred["epistemic"].mean())
    out[f"{prefix}_aleatoric"] = float(pred["aleatoric"].mean())
    out[f"{prefix}_error_uncertainty_spearman"] = _spearman(mse_per, pred["uncertainty"])


def _rollout_metrics(model: LearnedWorldModel, trajectories: dict[str, np.ndarray], horizon: int = 4) -> dict[str, float]:
    """Open-loop imagination error: feed predicted obs back for ``horizon`` steps."""
    obs = trajectories["obs"].copy()
    actions = trajectories["actions"]
    next_obs = trajectories["next_obs"]
    valid = trajectories["valid"] > 0.5
    n_episodes, T, _ = obs.shape
    per_step = [[] for _ in range(horizon)]
    for start in range(0, max(0, T - horizon)):
        cur = obs[:, start].copy()
        mask = valid[:, start:start + horizon].all(axis=1)
        # only roll out where every step is real
        for k in range(horizon):
            pred = model.predict(cur, actions[:, start + k].astype(np.int64))
            cur = pred["next_obs"]
            err = ((cur - next_obs[:, start + k]) ** 2).mean(axis=-1)
            per_step[k].extend(err[mask].tolist())
    out = {}
    for k in range(horizon):
        out[f"open_loop_mse_step{k + 1}"] = float(np.mean(per_step[k])) if per_step[k] else float("nan")
    return out


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC of ``scores`` for binary ``labels`` (ties count as 0.5)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (pos.size * neg.size))


def project_observation(obs: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
    """Project an imagined observation onto the valid GridWorld observation manifold.

    The observation format is known to the agent: normalised row/col in [0,1],
    four binary blocked indicators, goal coordinates and the normalised
    Manhattan distance.  The learned model predicts blocked bits as
    probabilities; feeding fractional averages back into a second rollout step
    pushes the model off the training manifold and causes coordinate drift.
    Projection thresholds those bits and recomputes the distance feature from
    the predicted row/col and goal, exactly as a valid environment observation
    would.  It uses no hidden environment state.
    """
    out = np.array(obs, dtype=np.float32, copy=True)
    if out.ndim == 1:
        out[:2] = np.clip(out[:2], 0.0, 1.0)
        out[2:6] = (out[2:6] >= 0.5).astype(np.float32)
        if goal is not None:
            out[6:8] = np.asarray(goal, dtype=np.float32)
        out[8] = 0.5 * (abs(float(out[0]) - float(out[6])) + abs(float(out[1]) - float(out[7])))
    else:
        out[:, :2] = np.clip(out[:, :2], 0.0, 1.0)
        out[:, 2:6] = (out[:, 2:6] >= 0.5).astype(np.float32)
        if goal is not None:
            out[:, 6:8] = np.asarray(goal, dtype=np.float32)
        out[:, 8] = 0.5 * (np.abs(out[:, 0] - out[:, 6]) + np.abs(out[:, 1] - out[:, 7]))
    return out


def make_ood_env_config() -> EnvConfig:
    return EnvConfig(size=8, obstacle_prob=0.24, max_steps=30, min_path_len=6)
