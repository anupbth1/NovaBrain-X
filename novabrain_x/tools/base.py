"""Permissioned tool interface.

Tools are ordinary deterministic Python functions wrapped with:

* an explicit :class:`PermissionPolicy` -- **deny by default**; every tool must
  be allowed by name before it can run;
* timeouts and output caps;
* structured :class:`ToolResult` values with provenance metadata.

Nothing in this package is a hardened OS sandbox.  The Python tool uses static
AST restrictions + a subprocess, and the terminal tool is argv-only with no
shell.  See ``LIMITATIONS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class PermissionDenied(PermissionError):
    """Raised when a tool call is not permitted by the active policy."""


class ToolError(RuntimeError):
    """Raised for invalid tool invocations (validation failures, bad args)."""


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "metadata": self.metadata,
            "truncated": self.truncated,
        }


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str

    def run(self, *args: Any, **kwargs: Any) -> ToolResult: ...


@dataclass
class PermissionPolicy:
    """Explicit allowlist policy.  Everything is denied unless listed.

    Args:
        allowed_tools: tool names the agent may call (e.g. ``{"calculator"}``).
        allowed_terminal_commands: argv[0] executable names the terminal tool
            may launch.  Empty means terminal calls are denied.
        allow_web_search: permits the ``web_search`` tool (and network access
            through the configured search provider).
        terminal_workdir: optional working directory for terminal commands.
    """

    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    allowed_terminal_commands: frozenset[str] = field(default_factory=frozenset)
    allow_web_search: bool = False
    terminal_workdir: str | None = None

    def __post_init__(self) -> None:
        self.allowed_tools = frozenset(str(t) for t in self.allowed_tools)
        self.allowed_terminal_commands = frozenset(
            str(c) for c in self.allowed_terminal_commands
        )
        if "terminal" in self.allowed_tools and not self.allowed_terminal_commands:
            # Tool is listed but no executables: terminal invocations still fail.
            pass
        if "web_search" in self.allowed_tools and not self.allow_web_search:
            raise ValueError("tool 'web_search' allowed without allow_web_search=True")

    @classmethod
    def deny_all(cls) -> "PermissionPolicy":
        return cls()

    def is_allowed(self, tool_name: str) -> bool:
        return tool_name in self.allowed_tools

    def require(self, tool_name: str) -> None:
        if not self.is_allowed(tool_name):
            raise PermissionDenied(
                f"tool '{tool_name}' is not permitted; enabled tools: {sorted(self.allowed_tools)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_tools": sorted(self.allowed_tools),
            "allowed_terminal_commands": sorted(self.allowed_terminal_commands),
            "allow_web_search": self.allow_web_search,
            "terminal_workdir": self.terminal_workdir,
        }
