"""Small deterministic grid-world environments for world-model and planning tests.

The environment is intentionally tiny so experiments run on CPU in seconds.
It has stochastic layouts and local egocentric observations (the agent sees
adjacent blocked cells and the goal coordinates, but not the full obstacle
map), so learning a transition model requires both action semantics and
maintaining state across an episode.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

ACTIONS = ("up", "right", "down", "left")
ACTION_DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
OBS_DIM = 9


@dataclass
class EnvConfig:
    size: int = 6
    max_steps: int = 24
    obstacle_prob: float = 0.14
    min_path_len: int = 4
    step_penalty: float = -0.02
    goal_reward: float = 1.0


def _url_cleanup() -> None:  # pragma: no cover - placeholder keeps module import cheap
    pass


class GridWorldEnv:
    """Grid navigation with obstacles, goal reward and local observations.

    State observation vector (9 floats in ``[0, 1]`` except step penalty is not
    observed)::

        [row/(H-1), col/(W-1),
         blocked_up, blocked_right, blocked_down, blocked_left,
         goal_row/(H-1), goal_col/(W-1), manhattan/(H+W-2)]

    Blocked bits include walls and obstacles.  The full obstacle map is not
    observed; layouts are generated with rejection sampling until a path of at
    least ``min_path_len`` exists and start != goal.
    """

    def __init__(self, config: EnvConfig | None = None, seed: int = 0):
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.obstacles = np.zeros((self.config.size, self.config.size), dtype=bool)
        self.row = self.col = 0
        self.goal_row = self.goal_col = 0
        self.steps = 0
        self.layout_seed = 0
        self.reset()

    @property
    def size(self) -> int:
        return self.config.size

    @property
    def done(self) -> bool:
        return self._done

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def _blocked(self, r: int, c: int) -> bool:
        return (not self._in_bounds(r, c)) or bool(self.obstacles[r, c])

    def shortest_path_length(self, start: tuple[int, int] | None = None,
                             goal: tuple[int, int] | None = None) -> int | None:
        sr, sc = (self.row, self.col) if start is None else start
        gr, gc = (self.goal_row, self.goal_col) if goal is None else goal
        if self._blocked(sr, sc) or self._blocked(gr, gc):
            return None
        q = deque([(sr, sc, 0)])
        seen = {(sr, sc)}
        while q:
            r, c, d = q.popleft()
            if (r, c) == (gr, gc):
                return d
            for dr, dc in ACTION_DELTAS:
                nr, nc = r + dr, c + dc
                if (nr, nc) not in seen and not self._blocked(nr, nc):
                    seen.add((nr, nc))
                    q.append((nr, nc, d + 1))
        return None

    def _generate_layout(self) -> None:
        cfg = self.config
        for _attempt in range(2000):
            obstacles = self.rng.random((cfg.size, cfg.size)) < cfg.obstacle_prob
            free = [(r, c) for r in range(cfg.size) for c in range(cfg.size) if not obstacles[r, c]]
            if len(free) < 4:
                continue
            start = free[int(self.rng.integers(0, len(free)))]
            goal = free[int(self.rng.integers(0, len(free)))]
            if start == goal:
                continue
            self.obstacles = obstacles
            self.row, self.col = start
            self.goal_row, self.goal_col = goal
            dist = self.shortest_path_length(start, goal)
            if dist is not None and dist >= cfg.min_path_len:
                self.layout_seed = int(self.rng.integers(0, 2**31 - 1))
                return
        raise RuntimeError("could not sample a solvable grid layout")

    def reset(self) -> np.ndarray:
        self._generate_layout()
        self.steps = 0
        self._done = False
        return self.observation()

    def observation(self) -> np.ndarray:
        s = max(1, self.size - 1)
        blocked = [
            1.0 if self._blocked(self.row + dr, self.col + dc) else 0.0
            for dr, dc in ACTION_DELTAS
        ]
        manhattan = abs(self.row - self.goal_row) + abs(self.col - self.goal_col)
        vec = np.array(
            [
                self.row / s, self.col / s, *blocked,
                self.goal_row / s, self.goal_col / s, manhattan / max(1, 2 * (self.size - 1)),
            ],
            dtype=np.float32,
        )
        return vec

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        action = int(action)
        if action not in range(4):
            raise ValueError(f"invalid action {action}; expected 0..3")
        if self._done:
            return self.observation(), 0.0, True, {"already_done": True}
        dr, dc = ACTION_DELTAS[action]
        nr, nc = self.row + dr, self.col + dc
        moved = not self._blocked(nr, nc)
        if moved:
            self.row, self.col = nr, nc
        self.steps += 1
        if (self.row, self.col) == (self.goal_row, self.goal_col):
            reward = float(self.config.goal_reward)
            self._done = True
            info = {"success": True, "moved": moved}
        else:
            reward = float(self.config.step_penalty)
            if self.steps >= self.config.max_steps:
                self._done = True
                info = {"success": False, "moved": moved, "timeout": True}
            else:
                info = {"success": False, "moved": moved}
        return self.observation(), reward, self._done, info

    def clone(self) -> "GridWorldEnv":
        """Copy the current environment state (used only for evaluation/rollouts)."""
        other = GridWorldEnv.__new__(GridWorldEnv)
        other.config = self.config
        other.rng = np.random.default_rng(self.layout_seed)
        other.obstacles = self.obstacles.copy()
        other.row, other.col = self.row, self.col
        other.goal_row, other.goal_col = self.goal_row, self.goal_col
        other.steps = self.steps
        other._done = self._done
        other.layout_seed = self.layout_seed
        return other

    def optimal_first_action(self) -> int | None:
        """Shortest-path first action (evaluation oracle, never used by planner)."""
        if self.done:
            return None
        q = deque()
        parent: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {(self.row, self.col): None}
        q.append((self.row, self.col))
        goal = (self.goal_row, self.goal_col)
        while q:
            r, c = q.popleft()
            if (r, c) == goal:
                break
            for a, (dr, dc) in enumerate(ACTION_DELTAS):
                nr, nc = r + dr, c + dc
                if (nr, nc) not in parent and not self._blocked(nr, nc):
                    parent[(nr, nc)] = ((r, c), a)
                    q.append((nr, nc))
        if goal not in parent:
            return None
        node = goal
        last_a = None
        while parent[node] is not None:
            prev, a = parent[node]  # type: ignore[misc]
            if prev == (self.row, self.col):
                last_a = a
                break
            node = prev
        return last_a

    def state_key(self) -> tuple[int, int, int, int, int]:
        return (self.layout_seed, self.row, self.col, self.goal_row, self.goal_col)

    def render(self) -> str:
        rows = []
        for r in range(self.size):
            line = []
            for c in range(self.size):
                if (r, c) == (self.row, self.col):
                    line.append("A")
                elif (r, c) == (self.goal_row, self.goal_col):
                    line.append("G")
                elif self.obstacles[r, c]:
                    line.append("#")
                else:
                    line.append(".")
            rows.append("".join(line))
        return "\n".join(rows)


def random_policy(env: GridWorldEnv, rng: np.random.Generator) -> int:
    return int(rng.integers(0, 4))


def collect_trajectories(
    n_episodes: int, *, env_config: EnvConfig | None = None, seed: int = 0,
    action_seed: int = 1001, epsilon_exploration: float = 0.35,
) -> dict[str, np.ndarray]:
    """Collect fixed-length trajectories with a mixed random/greedy behavior policy.

    Pure uniform-random actions waste most episodes without reaching goals.
    Mixing in a shortest-path oracle with probability ``1-epsilon`` yields
    sufficient reward/done examples for learning; evaluation always uses
    independent random-policy rollouts.
    """
    cfg = env_config or EnvConfig()
    env = GridWorldEnv(cfg, seed=seed)
    rng = np.random.default_rng(action_seed)
    horizon = cfg.max_steps
    obs = np.zeros((n_episodes, horizon, OBS_DIM), dtype=np.float32)
    actions = np.zeros((n_episodes, horizon), dtype=np.int64)
    next_obs = np.zeros((n_episodes, horizon, OBS_DIM), dtype=np.float32)
    rewards = np.zeros((n_episodes, horizon), dtype=np.float32)
    dones = np.zeros((n_episodes, horizon), dtype=np.float32)
    valid = np.zeros((n_episodes, horizon), dtype=np.float32)
    for ep in range(n_episodes):
        cur = env.reset()
        for t in range(horizon):
            a = env.optimal_first_action() if rng.random() > epsilon_exploration else int(rng.integers(0, 4))
            if a is None:
                a = int(rng.integers(0, 4))
            nxt, r, d, _ = env.step(a)
            obs[ep, t] = cur
            actions[ep, t] = a
            next_obs[ep, t] = nxt
            rewards[ep, t] = r
            dones[ep, t] = 1.0 if d else 0.0
            valid[ep, t] = 1.0
            cur = nxt
            if d:
                break
    return {
        "obs": obs, "actions": actions, "next_obs": next_obs,
        "rewards": rewards, "dones": dones, "valid": valid,
    }
