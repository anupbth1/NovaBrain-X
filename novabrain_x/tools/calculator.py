"""Safe arithmetic calculator tool (AST interpreter, no ``eval``).

Supported grammar: numeric literals, unary +/- , binary ``+ - * / // % **``,
parentheses, comparisons (returning bool) and a small set of ``math``
functions/constants.  Security limitations: Python has no sandboxed arbitrary
precision guard beyond explicit limits below; results must be finite and
bounded, expressions are limited to 200 AST nodes and exponents to |e| <= 1000.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from .base import PermissionPolicy, ToolError, ToolResult

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "fabs": math.fabs,
    "pow": math.pow,
    "gcd": math.gcd,
    "factorial": math.factorial,
    "comb": math.comb,
    "degrees": math.degrees,
    "radians": math.radians,
}
_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


class _Evaluator:
    def __init__(self, max_nodes: int = 200, max_abs_result: float = 1e100, max_exponent: float = 1000.0):
        self.nodes = 0
        self.max_nodes = max_nodes
        self.max_abs_result = max_abs_result
        self.max_exponent = max_exponent

    def visit(self, node: ast.AST) -> Any:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise ToolError("expression is too complex (AST node limit)")
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise ToolError(f"unsupported syntax: {type(node).__name__}")
        return method(node)

    def _bounded(self, value: Any) -> Any:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ToolError("non-finite result")
            if abs(value) > self.max_abs_result:
                raise ToolError("result magnitude exceeds safety limit")
            return value
        if isinstance(value, complex):
            if abs(value) > self.max_abs_result:
                raise ToolError("result magnitude exceeds safety limit")
            return value
        return value

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, bool):
            return node.value
        if isinstance(node.value, (int, float)):
            return self._bounded(node.value)
        raise ToolError("only numeric constants are allowed")

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ToolError(f"unknown name: {node.id!r}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ToolError("unsupported unary operator")
        value = self.visit(node.operand)
        self._require_number(value)
        return self._bounded(op(value))

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ToolError("unsupported binary operator")
        left = self._require_number(self.visit(node.left))
        right = self._require_number(self.visit(node.right))
        if isinstance(node.op, ast.Pow):
            if abs(right) > self.max_exponent:
                raise ToolError("exponent exceeds safety limit")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolError("division by zero")
        try:
            result = op(left, right)
        except (OverflowError, ValueError, ZeroDivisionError) as exc:
            raise ToolError(str(exc)) from exc
        return self._bounded(result)

    def visit_Compare(self, node: ast.Compare) -> bool:
        left = self.visit(node.left)
        for op_node, comparator in zip(node.ops, node.comparators):
            op = _CMP_OPS.get(type(op_node))
            if op is None:
                raise ToolError("unsupported comparison")
            right = self.visit(comparator)
            if not op(left, right):
                return False
            left = right
        return True

    def visit_Call(self, node: ast.Call) -> Any:
        if node.keywords:
            raise ToolError("keyword arguments are not supported")
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ToolError("only whitelisted math functions may be called")
        func = _FUNCS[node.func.id]
        args = [self.visit(arg) for arg in node.args]
        for arg in args:
            self._require_number(arg)
        try:
            result = func(*args)
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ToolError(str(exc)) from exc
        return self._bounded(result)

    @staticmethod
    def _require_number(value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
            raise ToolError("expected a number")
        return value


def evaluate_expression(expression: str) -> Any:
    """Evaluate a restricted arithmetic expression and return the value."""
    if not isinstance(expression, str):
        raise ToolError("expression must be a string")
    expression = expression.strip()
    if not expression:
        raise ToolError("empty expression")
    if len(expression) > 512:
        raise ToolError("expression too long (max 512 characters)")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {exc.msg}") from exc
    value = _Evaluator().visit(tree)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        # Present exact-looking integers cleanly (e.g. 6.0 -> 6)
        return int(value)
    return value


class CalculatorTool:
    name = "calculator"
    description = "Evaluate a safe arithmetic expression (no variables, no eval)."

    def __init__(self, policy: PermissionPolicy):
        self.policy = policy

    def run(self, expression: str) -> ToolResult:
        try:
            self.policy.require(self.name)
            value = evaluate_expression(expression)
            return ToolResult(
                tool=self.name,
                ok=True,
                output=value,
                metadata={"expression": expression, "exact": "python-int" if isinstance(value, int) else "float"},
            )
        except PermissionError as exc:
            return ToolResult(tool=self.name, ok=False, error=f"permission denied: {exc}")
        except ToolError as exc:
            return ToolResult(tool=self.name, ok=False, error=f"invalid expression: {exc}")
