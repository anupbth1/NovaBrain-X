"""Restricted Python tool (AST allowlist + isolated subprocess + timeout).

SECURITY NOTE: this is a best-effort language-level sandbox for experiments,
not a hardened OS/container sandbox.  It blocks imports, dunder attributes,
file/network builtins and class definitions, and enforces wall-clock timeout
and output caps, but a determined attacker should be assumed able to exhaust
memory or CPU within the timeout.  Do not expose to untrusted users.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .base import PermissionPolicy, ToolResult

_RUNNER = Path(__file__).with_name("_sandbox_runner.py")


class PythonSandboxTool:
    name = "python"
    description = "Execute restricted Python (no imports, no file/network access, timeout enforced)."

    def __init__(
        self,
        policy: PermissionPolicy,
        timeout_s: float = 3.0,
        max_output_chars: int = 8000,
    ):
        self.policy = policy
        self.timeout_s = float(timeout_s)
        self.max_output_chars = int(max_output_chars)

    def run(self, code: str) -> ToolResult:
        try:
            self.policy.require(self.name)
        except PermissionError as exc:
            return ToolResult(tool=self.name, ok=False, error=f"permission denied: {exc}")
        if not isinstance(code, str):
            return ToolResult(tool=self.name, ok=False, error="code must be a string")
        env = {
            "PYTHONIOENCODING": "utf-8",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PATH": os.environ.get("PATH", ""),
            "TEMP": os.environ.get("TEMP", ""),
        }
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", str(_RUNNER)],
                input=json.dumps({"code": code}),
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                env=env,
                cwd=str(_RUNNER.parent),
                creationflags=creationflags,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                tool=self.name,
                ok=False,
                error=f"timeout after {self.timeout_s:.2f}s",
                metadata={"timeout_s": self.timeout_s},
            )
        except OSError as exc:
            return ToolResult(tool=self.name, ok=False, error=f"failed to start sandbox: {exc}")

        raw_out = (proc.stdout or "").strip()
        if len(raw_out) > 200_000:
            return ToolResult(tool=self.name, ok=False, error="sandbox response too large")
        try:
            payload: dict[str, Any] = json.loads(raw_out) if raw_out else {"ok": False, "error": "empty sandbox response"}
        except json.JSONDecodeError:
            return ToolResult(
                tool=self.name,
                ok=False,
                error=f"sandbox returned invalid output (rc={proc.returncode})",
                metadata={"stderr": (proc.stderr or "")[:500]},
            )
        if not payload.get("ok"):
            return ToolResult(
                tool=self.name,
                ok=False,
                error=str(payload.get("error", "execution failed")),
                metadata={"returncode": proc.returncode},
            )
        stdout = str(payload.get("stdout", ""))
        result = payload.get("result")
        truncated = False
        if len(stdout) > self.max_output_chars:
            stdout = stdout[: self.max_output_chars]
            truncated = True
        output_parts = []
        if stdout:
            output_parts.append(stdout.rstrip("\n"))
        if result is not None:
            output_parts.append(f"result: {result}")
        if truncated:
            output_parts.append("[output truncated]")
        return ToolResult(
            tool=self.name,
            ok=True,
            output="\n".join(output_parts) if output_parts else "",
            truncated=truncated,
            metadata={"timeout_s": self.timeout_s},
        )
