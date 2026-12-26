"""Subprocess runner for the restricted Python tool.

Launched with ``python -I`` (isolated mode).  Reads {"code": "..."} from stdin
and writes a single JSON object to stdout.  This is a *language-level*
restriction (AST whitelist + stripped builtins); it is NOT an OS sandbox.
"""

from __future__ import annotations

import ast
import io
import json
import math
import statistics
import sys

MAX_CODE_CHARS = 8000
MAX_AST_NODES = 1500
MAX_OUTPUT_CHARS = 20000
MAX_SEQUENCE_LEN = 100000

_ALLOWED_MATH_ATTRS = {
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "log", "log2",
    "log10", "exp", "floor", "ceil", "fabs", "pow", "factorial", "gcd", "comb",
    "degrees", "radians", "pi", "e", "tau", "inf", "isnan", "isfinite",
}
_ALLOWED_STATS_ATTRS = {
    "mean", "median", "mode", "stdev", "pstdev", "variance", "pvariance",
    "fmean", "geometric_mean", "harmonic_mean", "multimode",
}

_BANNED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input", "globals", "locals",
    "vars", "dir", "getattr", "setattr", "delattr", "hasattr", "type", "object",
    "super", "classmethod", "staticmethod", "property", "breakpoint", "help",
    "exit", "quit", "memoryview", "bytearray", "bytes", "id", "hash", "repr",
    "license", "credits", "copyright", "Ellipsis", "NotImplemented",
}


class SandboxViolation(Exception):
    pass


def _check_sequence_length(node: ast.AST) -> None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for side in (node.left, node.right):
            if isinstance(side, ast.Constant) and isinstance(side.value, int) and abs(side.value) > MAX_SEQUENCE_LEN:
                raise SandboxViolation("sequence repetition constant too large")


def validate(code: str) -> ast.Module:
    if len(code) > MAX_CODE_CHARS:
        raise SandboxViolation(f"code too long (max {MAX_CODE_CHARS} chars)")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(f"syntax error: {exc.msg}") from exc
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > MAX_AST_NODES:
            raise SandboxViolation("code too complex (AST node limit)")
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.With, ast.AsyncWith, ast.ClassDef,
                             ast.Global, ast.Nonlocal, ast.Delete, ast.Raise, ast.Try,
                             ast.AsyncFunctionDef, ast.AsyncFor, ast.Await, ast.Yield,
                             ast.YieldFrom, ast.Match)):
            raise SandboxViolation(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxViolation("private/dunder attribute access is forbidden")
            if not isinstance(node.value, ast.Name) or node.value.id not in ("math", "statistics"):
                raise SandboxViolation("attribute access is only allowed on math/statistics modules")
            allowed = _ALLOWED_MATH_ATTRS if node.value.id == "math" else _ALLOWED_STATS_ATTRS
            if node.attr not in allowed:
                raise SandboxViolation(f"attribute not allowed: {node.value.id}.{node.attr}")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in _BANNED_NAMES):
            raise SandboxViolation(f"forbidden name: {node.id}")
        if isinstance(node, ast.FunctionDef) and (node.name.startswith("_") or node.name in _BANNED_NAMES):
            raise SandboxViolation(f"forbidden function name: {node.name}")
        if isinstance(node, ast.arg) and (node.arg.startswith("_") or node.arg in _BANNED_NAMES):
            raise SandboxViolation(f"forbidden argument name: {node.arg}")
        _check_sequence_length(node)
    return tree


class _CappedWriter(io.StringIO):
    def write(self, s: str) -> int:  # type: ignore[override]
        if self.tell() + len(s) > MAX_OUTPUT_CHARS:
            raise SandboxViolation(f"output limit exceeded ({MAX_OUTPUT_CHARS} chars)")
        return super().write(s)


def _safe_builtins() -> dict:
    import builtins as b

    allowed = [
        "abs", "all", "any", "ascii", "bin", "bool", "chr", "complex", "dict", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "hex", "int", "isinstance",
        "issubclass", "iter", "len", "list", "map", "max", "min", "next", "oct", "ord",
        "pow", "print", "range", "reversed", "round", "set", "slice", "sorted", "str",
        "sum", "tuple", "zip", "Exception", "ValueError", "TypeError", "ZeroDivisionError",
        "ArithmeticError", "IndexError", "KeyError", "RuntimeError", "StopIteration",
        "True", "False", "None",
    ]
    safe = {name: getattr(b, name) for name in allowed if hasattr(b, name)}
    return safe


def run_code(code: str) -> dict:
    try:
        tree = validate(code)
    except SandboxViolation as exc:
        return {"ok": False, "error": f"policy violation: {exc}"}
    if not tree.body:
        return {"ok": True, "stdout": "", "result": None}

    env = {
        "__builtins__": _safe_builtins(),
        "math": math,
        "statistics": statistics,
    }
    writer = _CappedWriter()
    old_stdout = sys.stdout
    sys.stdout = writer
    try:
        # Execute all statements except a final bare expression, which is
        # returned as the tool's value (interactive-calculator behaviour).
        body = list(tree.body)
        last = body[-1] if isinstance(body[-1], ast.Expr) else None
        prefix = ast.Module(body=body[:-1] if last is not None else body, type_ignores=[])
        ast.fix_missing_locations(prefix)
        exec(compile(prefix, "<python_sandbox>", "exec"), env, env)
        result_repr = None
        if last is not None:
            expr = ast.Expression(body=last.value)
            ast.fix_missing_locations(expr)
            value = eval(compile(expr, "<python_sandbox>", "eval"), env, env)
            result_repr = repr(value)[:MAX_OUTPUT_CHARS]
        stdout = writer.getvalue()
        return {"ok": True, "stdout": stdout, "result": result_repr}
    except SandboxViolation as exc:
        return {"ok": False, "error": f"policy violation: {exc}"}
    except BaseException as exc:  # report, never crash the parent unexpectedly
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return {"ok": False, "error": f"terminated: {type(exc).__name__}"}
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        sys.stdout = old_stdout


def main() -> None:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
        code = payload.get("code", "")
        if not isinstance(code, str):
            raise ValueError("code must be a string")
        out = run_code(code)
    except Exception as exc:  # noqa: BLE001
        out = {"ok": False, "error": f"runner error: {exc}"}
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
