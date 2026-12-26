"""Argv-only terminal tool with an explicit executable allowlist.

Design constraints:

* never runs through a shell (``shell=False``);
* executable must be listed in ``policy.allowed_terminal_commands``;
* arguments are passed as a list, never a command string;
* shell metacharacters are rejected outright as defence-in-depth;
* default working directory is a dedicated scratch directory, not the project;
* wall-clock timeout and output cap.

This is still a real local process with the user's OS permissions, so only
allow executables you trust (e.g. ``echo``/``python``) and never expose it to
untrusted input.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from .base import PermissionPolicy, ToolResult

_METACHARS = set("&|;<>`$(){}\n\r\x00")


class TerminalTool:
    name = "terminal"
    description = "Run an allowed executable with argv (no shell), timeout and output cap."

    def __init__(
        self,
        policy: PermissionPolicy,
        timeout_s: float = 5.0,
        max_output_chars: int = 8000,
    ):
        self.policy = policy
        self.timeout_s = float(timeout_s)
        self.max_output_chars = int(max_output_chars)
        if policy.terminal_workdir:
            self.workdir = Path(policy.terminal_workdir)
            self.workdir.mkdir(parents=True, exist_ok=True)
        else:
            self.workdir = Path(tempfile.gettempdir()) / "novabrain_x_terminal_scratch"
            self.workdir.mkdir(parents=True, exist_ok=True)

    def run(self, command: str, args: Sequence[str] | None = None) -> ToolResult:
        try:
            self.policy.require(self.name)
        except PermissionError as exc:
            return ToolResult(tool=self.name, ok=False, error=f"permission denied: {exc}")
        if not isinstance(command, str) or not command.strip():
            return ToolResult(tool=self.name, ok=False, error="command must be a non-empty string")
        command = command.strip()
        if command in self.policy.allowed_terminal_commands:
            pass
        elif Path(command).name in self.policy.allowed_terminal_commands:
            command = Path(command).name
        else:
            return ToolResult(
                tool=self.name,
                ok=False,
                error=(
                    f"executable '{command}' is not in allowed_terminal_commands "
                    f"{sorted(self.policy.allowed_terminal_commands)}"
                ),
            )
        if any(ch in _METACHARS for ch in command):
            return ToolResult(tool=self.name, ok=False, error="command contains forbidden shell metacharacters")
        arg_list: list[str] = []
        if args is not None:
            if isinstance(args, (str, bytes)):
                return ToolResult(tool=self.name, ok=False, error="args must be a list of strings, not a string")
            for arg in args:
                if not isinstance(arg, (str, int, float)):
                    return ToolResult(tool=self.name, ok=False, error="all args must be strings/numbers")
                text = str(arg)
                if any(ch in _METACHARS for ch in text):
                    return ToolResult(tool=self.name, ok=False, error="argument contains forbidden shell metacharacters")
                arg_list.append(text)

        executable = shutil.which(command)
        if executable is None:
            return ToolResult(tool=self.name, ok=False, error=f"executable not found on PATH: {command}")

        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": os.environ.get("TEMP", ""),
            "HOME": str(self.workdir),
            "USERPROFILE": str(self.workdir),
        }
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.run(
                [executable, *arg_list],
                shell=False,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout_s,
                cwd=str(self.workdir),
                env=env,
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
            return ToolResult(tool=self.name, ok=False, error=f"failed to launch: {exc}")

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        truncated = False
        if len(stdout) > self.max_output_chars:
            stdout = stdout[: self.max_output_chars]
            truncated = True
        if len(stderr) > self.max_output_chars:
            stderr = stderr[: self.max_output_chars]
            truncated = True
        return ToolResult(
            tool=self.name,
            ok=proc.returncode == 0,
            output=stdout,
            error=(stderr.strip() or f"exit code {proc.returncode}") if proc.returncode != 0 else None,
            truncated=truncated,
            metadata={
                "command": command,
                "args": arg_list,
                "returncode": proc.returncode,
                "workdir": str(self.workdir),
                "stderr": stderr[:500],
            },
        )
