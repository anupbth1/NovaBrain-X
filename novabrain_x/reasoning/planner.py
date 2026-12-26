"""Deterministic planner: turns an :class:`UnderstandResult` into a bounded plan.

Easy questions deliberately get short plans:

* ``conversation``: ``answer`` (no retrieve / no plan / no verify loop)
* ``arithmetic``: ``execute(calculator) -> verify -> answer``
* ``lookup``: ``retrieve -> answer_draft -> verify -> answer``
* ``python`` / ``web_search``: ``execute(tool) -> verify -> answer``
* ``complex``: ``retrieve -> plan -> simulate -> execute -> verify -> answer``

A planner is a pure function of the understanding result and limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import PlanStep, UnderstandResult


@dataclass(frozen=True)
class PlannerLimits:
    max_iterations: int = 3
    max_retries: int = 1
    max_plan_steps: int = 8


def build_plan(understanding: UnderstandResult, limits: PlannerLimits | None = None) -> list[PlanStep]:
    limits = limits or PlannerLimits()
    task = understanding.task_type
    steps: list[PlanStep] = []

    if task == "conversation":
        steps = [PlanStep("answer", "direct_reply", "Reply directly without retrieval or tools.")]
    elif task == "arithmetic":
        steps = [
            PlanStep("execute", "calculator", "Evaluate the arithmetic expression with the restricted calculator."),
            PlanStep("verify", "arithmetic_check", "Check the draft against the exact calculator result."),
            PlanStep("answer", "finalize", "Return the verified answer."),
        ]
    elif task == "lookup":
        steps = [
            PlanStep("retrieve", "memory_search", "Search external memory with conservative lexical gating."),
            PlanStep("execute", "draft_grounded", "Draft an answer grounded in retrieved records (or abstain)."),
            PlanStep("verify", "grounding_check", "Verify evidence coverage, grounding and contradictions."),
            PlanStep("answer", "finalize", "Return the verified answer or an explicit abstention."),
        ]
    elif task in ("python", "web_search"):
        steps = [
            PlanStep("execute", f"tool:{task}", f"Run the {task} tool under the active permission policy."),
            PlanStep("verify", "tool_check", "Check that the draft is consistent with the tool result."),
            PlanStep("answer", "finalize", "Return the verified answer or report the tool failure."),
        ]
    elif task == "complex":
        steps = [
            PlanStep("retrieve", "memory_search", "Retrieve evidence relevant to the complex request."),
            PlanStep("plan", "decompose", "Decompose into at most max_plan_steps bounded sub-tasks."),
            PlanStep("simulate", "dry_run", "Validate each sub-task is routable and within budget."),
            PlanStep("execute", "execute_subtasks", "Execute sub-tasks with shared iteration/token budget."),
            PlanStep("verify", "composite_check", "Require every sub-answer to be verified."),
            PlanStep("answer", "finalize", "Combine verified sub-answers or abstain."),
        ]
    else:
        steps = [PlanStep("verify", "unknown_task", "Unknown task type; abstain.")]

    return steps[: limits.max_plan_steps]
