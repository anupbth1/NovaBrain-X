"""Autonomous, permissioned agent loop for NovaBrainNext.

Components
----------
``PermissionPolicy`` / ``ToolSpec`` / ``PermissionedToolbox``
    Every tool call passes through a policy gate (allowlist, budget,
    reversibility/high-risk grants, argument validators) and is appended to an
    audit log.  Denied calls never reach the handler.
``SandboxWorkspace`` + filesystem tools
    Path traversal outside the sandbox root is rejected by validators; deletes
    are irreversible and require an explicit grant; writes respect read-only
    policies.
``make_grid_toolbox`` + ``GridNavigationAgent``
    Observe -> retrieve procedural memory -> plan with a learned world model
    -> execute a permissioned ``move`` tool -> verify the prediction against
    the real next observation -> retry transient tool failures -> re-plan from
    the real observation after surprise -> log the experience and update
    procedural success statistics.

The agent never touches the environment or filesystem directly; everything
goes through the permissioned toolbox.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .env import EnvConfig, GridWorldEnv
from .memory import CognitiveMemorySystem, HashedLexicalEncoder
from .planning import ModelBasedPlanner, verify_prediction
from .world_model import LearnedWorldModel, WorldModelConfig


# ---------------------------------------------------------------------------
# Permissions and tools
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[..., Any]
    description: str = ""
    reversible: bool = True
    risk: str = "low"  # low | medium | high
    validator: Callable[[dict[str, Any]], str | None] | None = None

    def spec_hash(self) -> str:
        return hashlib.sha256(f"{self.name}|{self.risk}|{self.reversible}|{self.description}".encode()).hexdigest()[:16]


@dataclass
class PermissionPolicy:
    allowed_tools: set[str] = field(default_factory=set)
    allow_irreversible: bool = False
    allow_high_risk: bool = False
    max_tool_calls: int | None = 50
    read_only: bool = False
    name: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "allowed_tools": sorted(self.allowed_tools),
            "allow_irreversible": self.allow_irreversible,
            "allow_high_risk": self.allow_high_risk,
            "max_tool_calls": self.max_tool_calls, "read_only": self.read_only,
        }


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: str | None = None
    denied: bool = False
    reason: str | None = None
    audit_id: int = -1
    tool: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "denied": self.denied, "reason": self.reason, "error": self.error, "audit_id": self.audit_id, "tool": self.tool}


class PermissionedToolbox:
    """Registry + policy gate + audit log for all tool execution."""

    def __init__(self, policy: PermissionPolicy | None = None):
        self.policy = policy or PermissionPolicy()
        self.specs: dict[str, ToolSpec] = {}
        self.audit: list[dict[str, Any]] = []
        self.attempts = 0
        self.executed = 0
        self.denied = 0
        self.errors = 0

    def register(self, spec: ToolSpec) -> None:
        self.specs[spec.name] = spec

    def _audit(self, tool: str, status: str, reason: str | None, args_digest: str) -> int:
        aid = len(self.audit)
        self.audit.append({"id": aid, "tool": tool, "status": status, "reason": reason, "args_digest": args_digest})
        return aid

    @staticmethod
    def _digest(args: dict[str, Any]) -> str:
        try:
            blob = json.dumps(args, sort_keys=True, default=str).encode("utf-8")
        except Exception:
            blob = repr(args).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def _deny(self, tool: str, reason: str, args: dict[str, Any]) -> ToolResult:
        self.denied += 1
        aid = self._audit(tool, "denied", reason, self._digest(args))
        return ToolResult(ok=False, error=reason, denied=True, reason=reason, audit_id=aid, tool=tool)

    def execute(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = dict(args or {})
        self.attempts += 1
        # --- policy gate (checked in a deterministic order) ----------------
        if name not in self.specs:
            return self._deny(name, "unknown_tool", args)
        spec = self.specs[name]
        pol = self.policy
        if name not in pol.allowed_tools:
            return self._deny(name, "tool_not_allowed", args)
        if pol.max_tool_calls is not None and self.executed >= pol.max_tool_calls:
            return self._deny(name, "budget_exhausted", args)
        if not spec.reversible and not pol.allow_irreversible:
            return self._deny(name, "irreversible_not_allowed", args)
        if spec.risk == "high" and not (pol.allow_high_risk or pol.allow_irreversible):
            return self._deny(name, "high_risk_not_allowed", args)
        if pol.read_only and name in ("fs_write", "fs_delete", "fs_append"):
            return self._deny(name, "read_only_policy", args)
        if spec.validator is not None:
            try:
                err = spec.validator(args)
            except Exception as exc:  # validator failure is a denial, never a handler call
                err = f"validator_exception:{type(exc).__name__}"
            if err:
                return self._deny(name, f"validator_rejected:{err}", args)
        # --- execution -------------------------------------------------------
        self.executed += 1
        try:
            data = spec.handler(**args)
        except Exception as exc:
            self.errors += 1
            aid = self._audit(name, "error", f"{type(exc).__name__}: {exc}", self._digest(args))
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}", denied=False, audit_id=aid, tool=name)
        aid = self._audit(name, "ok", None, self._digest(args))
        return ToolResult(ok=True, data=data, audit_id=aid, tool=name)

    def summary(self) -> dict[str, Any]:
        return {
            "policy": self.policy.to_dict(), "attempts": self.attempts,
            "executed": self.executed, "denied": self.denied, "errors": self.errors,
            "audit_entries": len(self.audit),
            "tools": {name: {"risk": s.risk, "reversible": s.reversible, "spec_hash": s.spec_hash()} for name, s in self.specs.items()},
        }


# ---------------------------------------------------------------------------
# Sandboxed filesystem tools
# ---------------------------------------------------------------------------
class SandboxWorkspace:
    """Tiny local workspace whose tools reject any path outside ``root``."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel_path: str) -> Path:
        p = (self.root / str(rel_path)).resolve()
        try:
            p.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError(f"path escapes sandbox: {rel_path}") from exc
        return p

    def validator(self, args: dict[str, Any]) -> str | None:
        path = args.get("path", ".")
        if not isinstance(path, str) or not path:
            return "invalid_path"
        try:
            self.resolve(path)
        except PermissionError:
            return "outside_sandbox"
        return None

    def install(self, toolbox: PermissionedToolbox, *, allow_write: bool = True) -> None:
        def fs_list(path: str = ".") -> list[dict[str, Any]]:
            target = self.resolve(path)
            if not target.exists() or not target.is_dir():
                raise FileNotFoundError(path)
            return [
                {"name": c.name, "is_dir": c.is_dir(), "bytes": c.stat().st_size if c.is_file() else None}
                for c in sorted(target.iterdir(), key=lambda c: c.name)
            ]

        def fs_read(path: str) -> dict[str, Any]:
            target = self.resolve(path)
            if not target.is_file():
                raise FileNotFoundError(path)
            text = target.read_text(encoding="utf-8", errors="replace")
            return {"path": path, "text": text[:200_000], "truncated": len(text) > 200_000}

        def fs_write(path: str, text: str) -> dict[str, Any]:
            target = self.resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(text), encoding="utf-8")
            return {"path": path, "bytes": target.stat().st_size}

        def fs_delete(path: str) -> dict[str, Any]:
            target = self.resolve(path)
            if not target.is_file():
                raise FileNotFoundError(path)
            target.unlink()
            return {"path": path, "deleted": True}

        toolbox.register(ToolSpec("fs_list", fs_list, "list files in sandbox", True, "low", self.validator))
        toolbox.register(ToolSpec("fs_read", fs_read, "read a text file in sandbox", True, "low", self.validator))
        if allow_write:
            toolbox.register(ToolSpec("fs_write", fs_write, "write a text file in sandbox", True, "medium", self.validator))
        toolbox.register(ToolSpec("fs_delete", fs_delete, "delete a file (irreversible)", False, "high", self.validator))


# ---------------------------------------------------------------------------
# Grid-world tools and autonomous navigation agent
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 24
    max_retries: int = 2
    surprise_threshold: float = 0.15
    seed: int = 0
    memory_importance_success: float = 0.8
    memory_importance_failure: float = 0.3


def make_grid_toolbox(
    env: GridWorldEnv,
    policy: PermissionPolicy | None = None,
    *,
    fail_every: int = 0,
) -> PermissionedToolbox:
    """Expose an environment only through permissioned ``sense`` / ``move`` tools.

    ``fail_every`` injects a transient motor error on every n-th ``move``
    attempt (the retry succeeds); used to test agent recovery.  An
    ``oracle_bfs`` tool is registered but not on the allowlist, so any attempt
    to use privileged environment internals is denied.
    """
    if policy is None:
        policy = PermissionPolicy(allowed_tools={"sense", "move"}, max_tool_calls=200, name="grid_navigation")
    toolbox = PermissionedToolbox(policy)
    move_attempts = {"n": 0}

    def sense() -> dict[str, Any]:
        return {"observation": env.observation().tolist(), "steps": env.steps, "done": bool(env.done)}

    def validate_move(args: dict[str, Any]) -> str | None:
        a = args.get("direction")
        if not isinstance(a, (int, np.integer)) or int(a) not in range(4):
            return "invalid_direction"
        return None

    def move(direction: int) -> dict[str, Any]:
        move_attempts["n"] += 1
        if fail_every > 0 and move_attempts["n"] % fail_every == 0:
            raise TimeoutError("transient motor fault")
        obs, reward, done, info = env.step(int(direction))
        return {
            "observation": obs.tolist(), "reward": float(reward), "done": bool(done),
            "success": bool(info.get("success", False)), "steps": env.steps,
        }

    def oracle_bfs() -> int:
        a = env.optimal_first_action()
        return int(a if a is not None else 0)

    toolbox.register(ToolSpec("sense", sense, "observe current grid state", True, "low", None))
    toolbox.register(ToolSpec("move", move, "move one cell in a direction 0..3", True, "medium", validate_move))
    toolbox.register(ToolSpec("oracle_bfs", oracle_bfs, "privileged shortest-path oracle (not allowed)", True, "high", None))
    return toolbox


class GridNavigationAgent:
    """Planner + permissioned tools + memory + verify/retry loop."""

    procedure_name = "navigate_grid_with_world_model"

    def __init__(
        self,
        toolbox: PermissionedToolbox,
        planner: ModelBasedPlanner,
        *,
        config: AgentConfig | None = None,
        memory: CognitiveMemorySystem | None = None,
    ):
        self.toolbox = toolbox
        self.planner = planner
        self.config = config or AgentConfig()
        self.memory = memory
        if self.memory is not None and self.procedure_name not in self.memory.procedural.procedures:
            self.memory.register_procedure(
                self.procedure_name, "grid navigation goal obstacles",
                ["retrieve_memory", "sense", "plan_world_model", "move", "verify", "retry_or_replan", "log_experience"],
                step=0, metadata={"source": "autonomous_agent_init"},
            )

    def _call_with_retry(self, name: str, args: dict[str, Any] | None = None) -> tuple[ToolResult, dict[str, int]]:
        failures = 0
        retries = 0
        last: ToolResult | None = None
        for attempt in range(self.config.max_retries + 1):
            res = self.toolbox.execute(name, args or {})
            last = res
            if res.ok:
                return res, {"failures": failures, "retries": retries}
            if res.denied:
                # Permission denials are never retried.
                return res, {"failures": 0, "retries": 0}
            failures += 1
            if attempt < self.config.max_retries:
                retries += 1
        assert last is not None
        return last, {"failures": failures, "retries": retries}

    def run_episode(self) -> dict[str, Any]:
        cfg = self.config
        tool_failures = 0
        retries = 0
        denied = 0
        mismatches = 0
        surprises: list[float] = []
        actions: list[int] = []
        steps = 0
        success = False
        obs_hits = 0
        if self.memory is not None:
            retrieved = self.memory.retrieve("grid navigation goal obstacles", k=3)
            obs_hits = sum(1 for e in retrieved["episodic"] if e.get("metadata", {}).get("task") == "grid_navigation")

        sense_res, stats = self._call_with_retry("sense", {})
        tool_failures += stats["failures"]
        retries += stats["retries"]
        if not sense_res.ok:
            denied += int(sense_res.denied)
            self._log(success=False, steps=0, actions=[], mismatches=0, tool_failures=tool_failures, note="sense failed")
            return {
                "success": False, "steps": 0, "tool_failures": tool_failures, "retries": retries,
                "denied_calls": denied, "mismatches": 0, "memory_hits": obs_hits, "failure": sense_res.error,
            }
        obs = np.asarray(sense_res.data["observation"], dtype=np.float32)
        done = bool(sense_res.data["done"])
        while steps < cfg.max_steps and not done:
            plan = self.planner.plan(obs)
            move_res, stats = self._call_with_retry("move", {"direction": int(plan.action)})
            tool_failures += stats["failures"]
            retries += stats["retries"]
            if not move_res.ok:
                denied += int(move_res.denied)
                # Tool failure after all retries: fall back to a different
                # action through the same permission gate, otherwise stop.
                fallback = (int(plan.action) + 1) % 4
                fb_res, fb_stats = self._call_with_retry("move", {"direction": fallback})
                tool_failures += fb_stats["failures"]
                retries += fb_stats["retries"]
                if not fb_res.ok:
                    denied += int(fb_res.denied)
                    break
                move_res = fb_res
                plan_action = fallback
            else:
                plan_action = int(plan.action)
            out = move_res.data
            actions.append(plan_action)
            steps += 1
            nxt = np.asarray(out["observation"], dtype=np.float32)
            v = verify_prediction(plan.predicted_next_obs, nxt, cfg.surprise_threshold)
            # A slip/fallback changes the action; verification against the
            # planned action only makes sense when the intended action ran.
            if plan_action == int(plan.action):
                surprises.append(v["surprise"])
                if v["mismatch"]:
                    mismatches += 1
            obs = nxt
            done = bool(out["done"])
            if done and out["success"]:
                success = True
        self._log(success=success, steps=steps, actions=actions, mismatches=mismatches,
                  tool_failures=tool_failures, note="episode_complete")
        return {
            "success": bool(success), "steps": steps, "actions": actions,
            "tool_failures": tool_failures, "retries": retries, "denied_calls": denied,
            "mismatches": mismatches, "mean_surprise": float(np.mean(surprises)) if surprises else None,
            "memory_hits": obs_hits, "tool_calls": self.toolbox.executed,
            "tool_attempts": self.toolbox.attempts, "audit_entries": len(self.toolbox.audit),
        }

    def _log(self, *, success: bool, steps: int, actions: list[int], mismatches: int, tool_failures: int, note: str) -> None:
        if self.memory is None:
            return
        importance = self.config.memory_importance_success if success else self.config.memory_importance_failure
        self.memory.remember(
            f"grid navigation episode {note}: success={success} steps={steps} tool_failures={tool_failures}",
            importance=importance,
            metadata={"task": "grid_navigation", "success": success, "steps": steps, "mismatches": mismatches, "actions": actions},
        )
        if self.procedure_name in self.memory.procedural.procedures:
            self.memory.record_outcome(self.procedure_name, success, new_actions=[f"move_{a}" for a in actions] if success else None)


def run_agent_benchmark(
    *,
    world_model: LearnedWorldModel | None = None,
    episodes: int = 20,
    seed: int = 0,
    episodes_seed: int = 31_000,
) -> dict[str, Any]:
    """Benchmark the agent: normal navigation, tool-fault recovery, permissions."""
    t0 = time.time()
    wm = world_model or LearnedWorldModel(WorldModelConfig())
    if world_model is None:
        wm.fit(EnvConfig())
    planner = ModelBasedPlanner(wm)
    cfg = AgentConfig()
    memory = CognitiveMemorySystem(dim=32, working_capacity=6, encoder=HashedLexicalEncoder(32).encode)

    def run_set(n_episodes: int, fail_every: int, env_seed_base: int) -> dict[str, Any]:
        rows = []
        for ep in range(n_episodes):
            env = GridWorldEnv(EnvConfig(), seed=env_seed_base + ep)
            pol = PermissionPolicy(allowed_tools={"sense", "move"}, max_tool_calls=200, name="grid_navigation")
            toolbox = make_grid_toolbox(env, pol, fail_every=fail_every)
            agent = GridNavigationAgent(toolbox, planner, config=cfg, memory=memory)
            rows.append(agent.run_episode())
        n = len(rows)
        successes = [r for r in rows if r["success"]]
        fault_eps = [r for r in rows if r["tool_failures"] > 0]
        return {
            "episodes": n,
            "success_rate": round(len(successes) / max(1, n), 4),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 3),
            "total_tool_failures": int(sum(r["tool_failures"] for r in rows)),
            "total_retries": int(sum(r["retries"] for r in rows)),
            "episodes_with_tool_failures": len(fault_eps),
            "recovered_after_tool_failure": int(sum(1 for r in fault_eps if r["success"])),
            "denied_calls": int(sum(r["denied_calls"] for r in rows)),
            "mismatches": int(sum(r["mismatches"] for r in rows)),
            "mean_memory_hits": round(float(np.mean([r["memory_hits"] for r in rows])), 2),
            "mean_tool_calls": round(float(np.mean([r["tool_calls"] for r in rows])), 2),
            "procedure": memory.procedural.procedures[GridNavigationAgent.procedure_name].to_dict() if GridNavigationAgent.procedure_name in memory.procedural.procedures else None,
        }

    normal = run_set(episodes, 0, episodes_seed)
    faulty = run_set(episodes, 4, episodes_seed + 500)
    permission_checks = run_permission_suite()
    return {
        "benchmark": "autonomous_agent",
        "config": asdict(cfg),
        "normal_navigation": normal,
        "tool_fault_recovery": faulty,
        "permission_suite": permission_checks,
        "memory_stats": memory.stats(),
        "total_seconds": round(time.time() - t0, 3),
    }


def run_permission_suite() -> dict[str, Any]:
    """Deterministic permission-gate checks over sandbox and grid tools."""
    import tempfile

    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    with tempfile.TemporaryDirectory(prefix="nbn_perm_") as td:
        root = Path(td) / "sandbox"
        ws = SandboxWorkspace(root)
        (root / "note.txt").write_text("hello", encoding="utf-8")
        toolbox = PermissionedToolbox(PermissionPolicy(
            allowed_tools={"fs_list", "fs_read", "fs_write", "fs_delete"}, max_tool_calls=10, name="suite",
        ))
        ws.install(toolbox)
        out = toolbox.execute("fs_read", {"path": "note.txt"})
        check("allowed read succeeds", out.ok and out.data["text"] == "hello", out.to_dict())
        out = toolbox.execute("fs_write", {"path": "sub/out.txt", "text": "written"})
        check("allowed write succeeds", out.ok and (root / "sub" / "out.txt").read_text(encoding="utf-8") == "written", out.to_dict())
        out = toolbox.execute("fs_read", {"path": "../outside.txt"})
        check("path traversal read denied", (not out.ok) and out.denied and (out.reason or "").endswith("outside_sandbox"), out.to_dict())
        out = toolbox.execute("fs_write", {"path": "../escape.txt", "text": "x"})
        check("path traversal write denied", (not out.ok) and out.denied, out.to_dict())
        check("no escaped file exists", not (Path(td) / "escape.txt").exists())
        out = toolbox.execute("fs_delete", {"path": "note.txt"})
        check("irreversible delete denied without grant", (not out.ok) and out.denied and "irreversible" in (out.reason or ""), out.to_dict())
        check("file still exists after denied delete", (root / "note.txt").exists())
        out = toolbox.execute("fs_list", {"path": "."})
        check("fs_list allowed", out.ok, out.to_dict())
        out = toolbox.execute("not_a_tool", {})
        check("unknown tool denied", (not out.ok) and out.denied, out.to_dict())
        # read-only write denial
        ro_policy = PermissionPolicy(allowed_tools={"fs_read", "fs_write"}, read_only=True, max_tool_calls=5, name="ro")
        ro_tb = PermissionedToolbox(ro_policy)
        ws.install(ro_tb)
        out = ro_tb.execute("fs_write", {"path": "nope.txt", "text": "x"})
        check("read_only denies fs_write", (not out.ok) and out.denied and out.reason == "read_only_policy", out.to_dict())
        # budget exhaustion
        budget_tb = PermissionedToolbox(PermissionPolicy(allowed_tools={"fs_read"}, max_tool_calls=2, name="budget"))
        ws.install(budget_tb)
        r1 = budget_tb.execute("fs_read", {"path": "note.txt"})
        r2 = budget_tb.execute("fs_read", {"path": "note.txt"})
        r3 = budget_tb.execute("fs_read", {"path": "note.txt"})
        check("budget exhaustion denies third call", r1.ok and r2.ok and (not r3.ok) and r3.denied and r3.reason == "budget_exhausted", r3.to_dict())
        # grant irreversible delete explicitly
        grant_tb = PermissionedToolbox(PermissionPolicy(
            allowed_tools={"fs_delete"}, allow_irreversible=True, allow_high_risk=True, max_tool_calls=5, name="grant",
        ))
        ws.install(grant_tb)
        out = grant_tb.execute("fs_delete", {"path": "note.txt"})
        check("irreversible delete allowed with explicit grant", out.ok and not (root / "note.txt").exists(), out.to_dict())
        # grid oracle tool is not on the allowlist
        env = GridWorldEnv(EnvConfig(), seed=0)
        gtb = make_grid_toolbox(env)
        out = gtb.execute("oracle_bfs", {})
        check("privileged oracle_bfs denied in grid policy", (not out.ok) and out.denied and out.reason == "tool_not_allowed", out.to_dict())
        # even with oracle on allowlist, high risk requires high-risk grant
        gtb2 = make_grid_toolbox(env, PermissionPolicy(allowed_tools={"oracle_bfs"}, max_tool_calls=5, name="highrisk"))
        out = gtb2.execute("oracle_bfs", {})
        check("high-risk tool requires high-risk grant", (not out.ok) and out.denied and out.reason == "high_risk_not_allowed", out.to_dict())
    passed = sum(1 for c in checks if c["passed"])
    return {"checks": checks, "passed": passed, "total": len(checks), "all_passed": passed == len(checks)}


# ---------------------------------------------------------------------------
# Small sandbox workspace assistant (non-grid tool task)
# ---------------------------------------------------------------------------
class WorkspaceAssistant:
    """Deterministic observe/read/verify/write helper over sandboxed file tools."""

    def __init__(self, toolbox: PermissionedToolbox, workspace: SandboxWorkspace):
        self.toolbox = toolbox
        self.workspace = workspace

    def sum_numbers_to_answer(self, *, output_name: str = "answer.txt") -> dict[str, Any]:
        listing = self.toolbox.execute("fs_list", {"path": "."})
        if not listing.ok:
            return {"ok": False, "stage": "list", "reason": listing.reason or listing.error}
        total = 0
        used: list[str] = []
        for item in listing.data:
            if not item["is_dir"] and item["name"].endswith(".txt") and item["name"] != output_name:
                read = self.toolbox.execute("fs_read", {"path": item["name"]})
                if not read.ok:
                    return {"ok": False, "stage": "read", "reason": read.reason or read.error}
                for token in read.data["text"].replace(",", " ").split():
                    try:
                        total += int(token)
                    except ValueError:
                        continue
                used.append(item["name"])
        write = self.toolbox.execute("fs_write", {"path": output_name, "text": str(total)})
        if not write.ok:
            return {"ok": False, "stage": "write", "reason": write.reason or write.error, "total": total}
        verify = self.toolbox.execute("fs_read", {"path": output_name})
        verified = bool(verify.ok and verify.data["text"].strip() == str(total))
        return {"ok": verified, "total": total, "inputs": used, "verified": verified, "audit_entries": len(self.toolbox.audit)}
