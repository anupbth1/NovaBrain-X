"""Typed records for the deterministic reasoning controller and verifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlanStep:
    phase: str  # retrieve | plan | execute | simulate | verify | answer
    action: str
    description: str
    optional: bool = False


@dataclass
class UnderstandResult:
    question: str
    task_type: str  # conversation | arithmetic | lookup | complex | python | web_search
    normalized: str
    requires_retrieval: bool = False
    requires_tool: bool = False
    tool_name: str | None = None
    tool_arg: str | None = None
    expression: str | None = None
    subquestions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    complexity: int = 0


@dataclass
class TraceStep:
    step: int
    phase: str
    action: str
    detail: str = ""
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnswerDraft:
    text: str
    source: str  # template | calculator | memory | python | web_search | lm | abstain | composite
    confidence: float = 1.0
    evidence_texts: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    tool_ok: bool | None = None
    expected: str | None = None
    is_abstention: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    ok: bool
    action: str  # accept | retry | abstain
    reasons: list[str] = field(default_factory=list)
    score: float = 0.0
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ControllerResult:
    answer: str
    question: str
    task_type: str
    verified: bool
    abstained: bool
    attempts: int
    iterations: int
    tokens_used: int
    token_budget: int
    elapsed_ms: float
    plan: list[PlanStep] = field(default_factory=list)
    trace: list[TraceStep] = field(default_factory=list)
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    verification: VerificationResult | None = None
    rejected_drafts: list[dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = "answered"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "question": self.question,
            "task_type": self.task_type,
            "verified": self.verified,
            "abstained": self.abstained,
            "attempts": self.attempts,
            "iterations": self.iterations,
            "tokens_used": self.tokens_used,
            "token_budget": self.token_budget,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "plan": [asdict(step) for step in self.plan],
            "trace": [step.to_dict() for step in self.trace],
            "retrieved": self.retrieved,
            "verification": self.verification.to_dict() if self.verification else None,
            "rejected_drafts": self.rejected_drafts,
            "stopped_reason": self.stopped_reason,
        }
