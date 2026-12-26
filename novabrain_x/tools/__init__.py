"""Permissioned tools: calculator, restricted Python, argv-only terminal, web search."""

from __future__ import annotations

from typing import Any

from .base import PermissionDenied, PermissionPolicy, Tool, ToolError, ToolResult  # noqa: F401
from .calculator import CalculatorTool, evaluate_expression  # noqa: F401
from .python_sandbox import PythonSandboxTool  # noqa: F401
from .terminal import TerminalTool  # noqa: F401
from .web_search import (  # noqa: F401
    DuckDuckGoInstantAnswerProvider,
    NullWebSearchProvider,
    SearchResult,
    StaticWebSearchProvider,
    WebSearchProvider,
    WebSearchTool,
)


class ToolRegistry:
    """Instantiates the available tools under one permission policy."""

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        *,
        web_provider: WebSearchProvider | None = None,
        python_timeout_s: float = 3.0,
        terminal_timeout_s: float = 5.0,
    ):
        self.policy = policy or PermissionPolicy.deny_all()
        self.calculator = CalculatorTool(self.policy)
        self.python = PythonSandboxTool(self.policy, timeout_s=python_timeout_s)
        self.terminal = TerminalTool(self.policy, timeout_s=terminal_timeout_s)
        self.web_search = WebSearchTool(self.policy, provider=web_provider)

    @property
    def tools(self) -> dict[str, Any]:
        return {
            "calculator": self.calculator,
            "python": self.python,
            "terminal": self.terminal,
            "web_search": self.web_search,
        }

    def call(self, name: str, **kwargs: Any) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(tool=str(name), ok=False, error=f"unknown tool: {name!r}")
        try:
            return tool.run(**kwargs)
        except TypeError as exc:
            return ToolResult(tool=name, ok=False, error=f"invalid arguments: {exc}")


__all__ = [
    "PermissionDenied",
    "PermissionPolicy",
    "Tool",
    "ToolError",
    "ToolResult",
    "ToolRegistry",
    "CalculatorTool",
    "evaluate_expression",
    "PythonSandboxTool",
    "TerminalTool",
    "WebSearchTool",
    "WebSearchProvider",
    "SearchResult",
    "NullWebSearchProvider",
    "StaticWebSearchProvider",
    "DuckDuckGoInstantAnswerProvider",
]
