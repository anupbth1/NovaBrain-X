"""Deterministic "Understand" stage: route a question to a small task type.

This is rule-based on purpose.  It does not use the LM and has no learned
parameters, so routing decisions are reproducible and unit-testable.

Task types
----------
``conversation``  greetings / thanks / capability questions -> direct reply
``arithmetic``    numeric expression -> calculator tool (no retrieval)
``lookup``        factual/memory question -> retrieval + extractive answer
``python``        explicit "python: ..." / fenced code -> restricted Python tool
``web_search``    explicit "search the web for ..." -> web search tool
``complex``       compound question or reasoning request -> bounded plan
"""

from __future__ import annotations

import ast
import re

from novabrain_x.tools.calculator import ToolError, evaluate_expression

from .types import UnderstandResult

_CONVERSATION_PATTERNS = (
    r"^(hi|hello|hey|hiya|greetings|yo)( there| novabrain[- ]?x)?[!. ]*$",
    r"^(thanks|thank you|thx|cheers|bye|goodbye|see you)[!. ]*$",
    r"^good (morning|afternoon|evening|night)[!. ]*$",
    r"^how are you( doing)?[? !.]*$",
    r"^(who|what) are you[? !.]*$",
    r"^what can you do[? !.]*$",
    r"^(help|help me)[!. ]*$",
    r"^(ok|okay|yes|no|sure|cool|great|nice)[!. ]*$",
)

_QUESTION_START = re.compile(
    r"^(what|what's|whats|who|whom|whose|where|when|why|which|how|"
    r"is|are|was|were|do|does|did|can|could|would|should|tell me|"
    r"give me|name|list|explain|describe|compare|calculate|compute|evaluate|solve)\b",
    re.IGNORECASE,
)

_ARITH_PREFIX = re.compile(
    r"^(?:what\s+is|what's|whats|calculate|compute|evaluate|solve|how\s+much\s+is|find\s+the\s+value\s+of)\s+(.+)$",
    re.IGNORECASE,
)
_BARE_EXPR = re.compile(r"^[\s\d+\-*/%^().,]+[?]?\s*$")
_MATH_FN = re.compile(r"\b(sqrt|sin|cos|tan|log|log2|log10|exp|floor|ceil|abs|pow|factorial|gcd|comb|pi|e|tau)\b", re.IGNORECASE)


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", str(question).strip())


def _is_conversation(norm: str) -> bool:
    return any(re.fullmatch(p, norm, flags=re.IGNORECASE) for p in _CONVERSATION_PATTERNS)


def _strip_clause(clause: str) -> str:
    return clause.strip().strip(" \t\n;.")


def _split_compound(question: str) -> list[str]:
    """Split compound questions deterministically.

    Splits on newlines / semicolons / question marks followed by more text, or
    on "and" directly followed by a question word or imperative.  A trailing
    "?" on an earlier clause is preserved so each clause can be routed.
    """
    text = question.strip()
    parts: list[str] = []
    for block in re.split(r"[\n;]+", text):
        block = block.strip()
        if not block:
            continue
        # split at a question mark when more content follows
        subblocks = [b.strip() for b in re.split(r"(?<=\?)\s+(?=\S)", block) if b.strip()]
        for sb in subblocks:
            split = re.split(
                r"\s+and\s+(?=(?:what|what's|who|where|when|which|why|how|calculate|compute|"
                r"evaluate|solve|is|are|does|did|can|could|tell me|also\s+what|also\s+who|"
                r"also\s+where|also\s+when|also\s+how)\b)",
                sb,
                flags=re.IGNORECASE,
            )
            parts.extend(p.strip() for p in split if p.strip())
    return parts


def _clean_number_text(expr: str) -> str:
    expr = expr.strip()
    expr = expr.rstrip("?.! ")
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    # percentages: "20% of 80" -> "(20/100)*80"
    expr = re.sub(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)",
        r"(\1/100)*\2",
        expr,
        flags=re.IGNORECASE,
    )
    # thousands separators in plain integers (e.g. 1,000)
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
    word_ops = (
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\btimes\b", "*"),
        (r"\bmultiplied\s+by\b", "*"),
        (r"\bdivided\s+by\b", "/"),
        (r"\bover\b", "/"),
        (r"\bto\s+the\s+power\s+of\b", "**"),
        (r"\bmod\s+", "%"),
    )
    for pattern, repl in word_ops:
        expr = re.sub(pattern, f" {repl} ", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bsquared\b", "**2", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bcubed\b", "**3", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\babsolute\s+value\s+of\b", "abs", expr, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", expr).strip()


def _looks_like_math(expr: str) -> bool:
    """True if ``expr`` is a valid arithmetic expression (not a factual phrase)."""
    if not expr or len(expr) > 512:
        return False
    # No arbitrary words: only digits/operators/whitelisted math names.
    if re.search(r"[A-Za-z_]+", expr):
        tokens = set(re.findall(r"[A-Za-z_]+", expr.lower()))
        allowed = {"sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "log", "log2", "log10",
                   "exp", "floor", "ceil", "fabs", "abs", "pow", "factorial", "gcd", "comb",
                   "pi", "e", "tau", "degrees", "radians"}
        if not tokens <= allowed:
            return False
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(
            node,
            (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
             ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
             ast.UAdd, ast.USub),
        ):
            return False
        if isinstance(node, ast.Name) and node.id.lower() not in {
            "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "log", "log2",
            "log10", "exp", "floor", "ceil", "fabs", "abs", "pow", "factorial", "gcd",
            "comb", "pi", "e", "tau", "degrees", "radians",
        }:
            return False
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return False
    has_number = bool(re.search(r"\d", expr)) or bool(_MATH_FN.search(expr))
    has_operator = bool(re.search(r"[+\-*/%]|\*\*", expr))
    if not (has_number and has_operator):
        # bare "pi" / "sqrt(16)" is allowed; a bare number is not worth a tool call
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)", expr):
            has_operator = True
        elif expr.lower() in {"pi", "e", "tau"}:
            has_operator = True
    return has_number and has_operator


def _try_arithmetic(question: str) -> str | None:
    norm = question.strip()
    match = _ARITH_PREFIX.match(norm)
    candidate = match.group(1) if match else (norm if _BARE_EXPR.match(norm) else None)
    if candidate is None:
        return None
    expr = _clean_number_text(candidate)
    if not _looks_like_math(expr):
        return None
    try:
        evaluate_expression(expr)
    except ToolError:
        return None
    return expr


def _extract_fenced_code(text: str) -> str | None:
    fenced = re.search(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return None


def understand(question: str) -> UnderstandResult:
    """Route a question deterministically.  Never calls a model or a tool."""
    raw = str(question)
    norm = normalize_question(raw)
    if not norm:
        return UnderstandResult(question=raw, task_type="conversation", normalized="", notes=["empty question"])

    # 1. Explicit tool requests -----------------------------------------
    fenced = _extract_fenced_code(raw)
    if fenced is not None and (
        re.search(r"\b(run|execute)\b", norm, re.IGNORECASE) or norm.startswith("```")
    ):
        return UnderstandResult(
            question=raw, task_type="python", normalized=norm,
            requires_tool=True, tool_name="python", tool_arg=fenced, complexity=2,
            notes=["fenced code execution request"],
        )
    py_match = re.match(r"^(?:run\s+|execute\s+)?python\s*:\s*(.+)$", raw.strip(), flags=re.IGNORECASE | re.DOTALL)
    if py_match:
        return UnderstandResult(
            question=raw, task_type="python", normalized=norm,
            requires_tool=True, tool_name="python", tool_arg=py_match.group(1).strip(), complexity=2,
            notes=["python: prefix"],
        )
    web_match = re.match(
        r"^(?:search the web(?: for)?|web search(?: for)?|search online(?: for)?|look up online(?: for)?)\s*[:\-]?\s*(.+)$",
        norm,
        flags=re.IGNORECASE,
    )
    if web_match:
        return UnderstandResult(
            question=raw, task_type="web_search", normalized=norm,
            requires_tool=True, tool_name="web_search", tool_arg=web_match.group(1).strip().rstrip("?. "),
            requires_retrieval=False, complexity=2, notes=["explicit web search request"],
        )

    # 2. Easy conversation ----------------------------------------------
    if _is_conversation(norm):
        return UnderstandResult(question=raw, task_type="conversation", normalized=norm, complexity=0)

    # 3. Compound / complex requests ------------------------------------
    clauses = _split_compound(raw)
    if len(clauses) > 1:
        # Only treat as compound if at least one non-first clause is a real
        # question/computation (avoids splitting "pros and cons" style phrases).
        meaningful = [c for c in clauses if _try_arithmetic(c) or _QUESTION_START.match(c) or len(clauses) >= 2]
        if len(meaningful) > 1:
            return UnderstandResult(
                question=raw, task_type="complex", normalized=norm,
                requires_retrieval=True, requires_tool=True, tool_name="calculator",
                subquestions=clauses, complexity=len(clauses),
                notes=[f"compound question split into {len(clauses)} subquestions"],
            )

    if re.search(r"\b(compare|contrast|step by step|multi[- ]step|plan how|analy[sz]e|derive|prove)\b", norm, re.IGNORECASE):
        return UnderstandResult(
            question=raw, task_type="complex", normalized=norm,
            requires_retrieval=True, requires_tool=False, complexity=3,
            notes=["reasoning-style request routed to bounded complex pipeline"],
        )

    # 4. Arithmetic ------------------------------------------------------
    expr = _try_arithmetic(raw)
    if expr is not None:
        return UnderstandResult(
            question=raw, task_type="arithmetic", normalized=norm,
            requires_tool=True, tool_name="calculator", expression=expr, complexity=1,
            notes=["numeric expression detected; retrieval skipped"],
        )

    # 5. Everything else that looks like a factual/lookup question ------
    if norm.endswith("?") or _QUESTION_START.match(norm):
        return UnderstandResult(
            question=raw, task_type="lookup", normalized=norm,
            requires_retrieval=True, requires_tool=False, complexity=1,
            notes=["factual/memory lookup; requires grounded evidence"],
        )

    # 6. Statements / instructions without a question mark ---------------
    return UnderstandResult(
        question=raw, task_type="lookup", normalized=norm,
        requires_retrieval=True, requires_tool=False, complexity=1,
        notes=["unclassified input treated as a lookup needing evidence"],
    )
