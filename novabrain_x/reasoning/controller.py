"""Bounded deterministic reasoning controller.

Pipeline (every phase is traced)::

    Understand -> Retrieve -> Plan -> Execute/Simulate -> Verify -> Answer

Easy questions skip unnecessary phases:

* conversation -> direct reply (no retrieval, no tools, no loop)
* arithmetic   -> calculator -> verify -> answer
* lookup       -> retrieve -> grounded draft -> verify -> answer / abstain
* complex      -> retrieve -> plan/decompose -> simulate -> execute sub-tasks
                  -> composite verify -> answer / abstain

Bounds: ``max_iterations`` (one per reasoning attempt / sub-question),
``max_retries`` (draft retries), ``max_plan_steps``, ``token_budget`` and
``max_wall_time_s``.  When a bound is hit the controller stops and returns an
explicit safe abstention with ``stopped_reason``; it never continues silently.

The optional language-model generator is used only to *draft* prose.  It has
no authority: arithmetic, tool outputs and external-memory grounding are
checked by :class:`~novabrain_x.reasoning.verifier.AnswerVerifier`, which can
reject drafts.  If a draft fails and a retry is available, the controller
retries; for lookup tasks the retry is an extractive draft taken verbatim from
the best retrieved record.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from novabrain_x.memory.embedding import content_tokens, lexical_coverage
from novabrain_x.memory.store import SQLiteMemoryStore
from novabrain_x.tools import ToolRegistry

from .planner import PlannerLimits, build_plan
from .types import AnswerDraft, ControllerResult, PlanStep, TraceStep, UnderstandResult, VerificationResult
from .understand import normalize_question, understand
from .verifier import AnswerVerifier, VerifierConfig

Generator = Callable[[str, int], str]

ABSTENTION_TEXT = "I don't know. I don't have verified information about that."
_TOKEN_EST_RE = re.compile(r"\S+")


class BudgetExceeded(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class ControllerConfig:
    max_iterations: int = 6
    max_retries: int = 1
    max_plan_steps: int = 8
    token_budget: int = 2048
    max_wall_time_s: float = 15.0
    retrieval_top_k: int = 5
    min_grounding_coverage: float = 0.75
    max_new_tokens: int = 160
    max_answer_chars: int = 4000

    def __post_init__(self) -> None:
        if self.max_iterations < 1 or self.max_retries < 0:
            raise ValueError("max_iterations must be >= 1 and max_retries >= 0")
        if self.max_plan_steps < 1 or self.token_budget < 1:
            raise ValueError("plan steps and token budget must be positive")
        if not 0.0 <= self.min_grounding_coverage <= 1.0:
            raise ValueError("min_grounding_coverage must be in [0, 1]")


@dataclass
class _SubResult:
    answer: str
    verified: bool
    abstained: bool
    task_type: str
    verification: VerificationResult | None = None
    stopped_reason: str = "answered"


def _format_number(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, complex):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        text = f"{value:.12g}"
        return text
    return str(value)


def _estimate_tokens(text: str) -> int:
    words = len(_TOKEN_EST_RE.findall(text))
    return max(words, (len(text) + 3) // 4)


def _template_reply(norm: str) -> str:
    low = norm.lower()
    if re.match(r"^(hi|hello|hey|hiya|greetings|yo)\b", low):
        return "Hello! I am NovaBrain-X. Ask me a question, give me a calculation, or ask about something in memory."
    if re.match(r"^(thanks|thank you|thx|cheers)\b", low):
        return "You're welcome!"
    if re.match(r"^(bye|goodbye|see you)\b", low):
        return "Goodbye!"
    if re.match(r"^good (morning|afternoon|evening|night)", low):
        return "Hello! How can I help you today?"
    if re.match(r"^how are you", low):
        return "I'm running deterministically and ready to help. What would you like to know?"
    if re.match(r"^(who|what) are you", low):
        return "I am NovaBrain-X, an experimental recurrent language model paired with a deterministic, verifier-checked controller."
    if re.match(r"^what can you do", low):
        return "I can evaluate arithmetic, answer factual questions only when grounded in stored memory, and use tools that are explicitly permitted."
    if re.match(r"^(help|help me)", low):
        return "Ask an arithmetic question, a factual question about stored memory, or a multi-part question. Tools are denied unless enabled by the operator."
    if re.match(r"^(ok|okay|yes|no|sure|cool|great|nice)\b", low):
        return "Okay."
    return "Hello! How can I help?"


class ReasoningController:
    def __init__(
        self,
        memory: SQLiteMemoryStore | None = None,
        tools: ToolRegistry | None = None,
        generator: Generator | None = None,
        config: ControllerConfig | None = None,
        verifier: AnswerVerifier | None = None,
    ):
        self.memory = memory
        self.tools = tools or ToolRegistry()
        self.generator = generator
        self.config = config or ControllerConfig()
        self.verifier = verifier or AnswerVerifier(
            VerifierConfig(
                min_grounding_coverage=self.config.min_grounding_coverage,
                max_answer_chars=self.config.max_answer_chars,
            )
        )
        self._limits = PlannerLimits(
            max_iterations=self.config.max_iterations,
            max_retries=self.config.max_retries,
            max_plan_steps=self.config.max_plan_steps,
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def answer(self, question: str) -> ControllerResult:
        start = time.perf_counter()
        self._trace: list[TraceStep] = []
        self._retrieved_flat: list[dict[str, Any]] = []
        self._rejected: list[dict[str, Any]] = []
        self._iterations = 0
        self._tokens = 0
        self._attempts = 0
        self._deadline = start + self.config.max_wall_time_s
        question = str(question)
        task_type = "conversation"
        plan: list[PlanStep] = []
        stopped_reason = "answered"
        result: _SubResult | None = None
        try:
            und = understand(question)
            task_type = und.task_type
            plan = build_plan(und, self._limits)
            result = self._run(question, und, depth=0, plan=plan)
            stopped_reason = result.stopped_reason
        except BudgetExceeded as exc:
            stopped_reason = exc.reason
            abstention = self._abstention_for_budget(exc.reason)
            draft = AnswerDraft(text=abstention, source="abstain", is_abstention=True)
            verification = self.verifier.verify(draft, question, UnderstandResult(question, task_type, normalize_question(question)))
            self._trace_append("verify", "budget_stop", f"stopped: {exc.reason}", ok=True)
            self._trace_append("answer", "abstain", abstention, ok=True)
            result = _SubResult(abstention, verification.ok, True, task_type, verification, exc.reason)
        except Exception as exc:  # controller must fail safe, not crash mid-answer
            stopped_reason = f"controller_error:{type(exc).__name__}"
            abstention = "I don't know. The controller encountered an internal error before verification."
            draft = AnswerDraft(text=abstention, source="abstain", is_abstention=True)
            verification = self.verifier.verify(draft, question, UnderstandResult(question, task_type, normalize_question(question)))
            self._trace_append("answer", "abstain", f"{type(exc).__name__}: {exc}", ok=False)
            result = _SubResult(abstention, verification.ok, True, task_type, verification, stopped_reason)

        assert result is not None
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ControllerResult(
            answer=result.answer,
            question=question,
            task_type=task_type,
            verified=bool(result.verified),
            abstained=bool(result.abstained),
            attempts=self._attempts,
            iterations=self._iterations,
            tokens_used=self._tokens,
            token_budget=self.config.token_budget,
            elapsed_ms=elapsed_ms,
            plan=plan,
            trace=list(self._trace),
            retrieved=list(self._retrieved_flat),
            verification=result.verification,
            rejected_drafts=list(self._rejected),
            stopped_reason=stopped_reason,
        )

    # ------------------------------------------------------------------
    # Budget / trace helpers
    # ------------------------------------------------------------------
    def _trace_append(self, phase: str, action: str, detail: str = "", ok: bool = True, data: dict | None = None) -> None:
        self._trace.append(
            TraceStep(
                step=len(self._trace) + 1,
                phase=phase,
                action=action,
                detail=str(detail)[:500],
                ok=bool(ok),
                data=data or {},
            )
        )

    def _tick(self) -> None:
        if self._iterations >= self.config.max_iterations:
            raise BudgetExceeded("iteration_budget")
        if time.perf_counter() > self._deadline:
            raise BudgetExceeded("wall_time_budget")
        self._iterations += 1

    def _charge(self, text: str) -> None:
        cost = _estimate_tokens(text)
        if self._tokens + cost > self.config.token_budget:
            raise BudgetExceeded("token_budget")
        self._tokens += cost

    def _check_budget(self) -> None:
        if time.perf_counter() > self._deadline:
            raise BudgetExceeded("wall_time_budget")
        if self._tokens > self.config.token_budget:
            raise BudgetExceeded("token_budget")

    def _abstention_for_budget(self, reason: str) -> str:
        return f"I don't know. I stopped before reaching a verified answer (budget limit: {reason})."

    def _generate(self, prompt: str) -> str | None:
        if self.generator is None:
            return None
        self._charge(prompt)
        self._check_budget()
        try:
            out = self.generator(prompt, self.config.max_new_tokens)
        except Exception as exc:  # a broken LM is a failed draft, not a crash
            self._trace_append("execute", "lm_generate", f"generator failed: {type(exc).__name__}: {exc}", ok=False)
            return None
        if not isinstance(out, str):
            return None
        out = out.strip()
        self._charge(out)
        self._check_budget()
        return out

    def _finalize(
        self,
        draft: AnswerDraft,
        question: str,
        und: UnderstandResult,
        *,
        retrieved: list[Any] | None = None,
        tool_result: Any = None,
        trace_verify: bool = True,
    ) -> tuple[_SubResult, AnswerDraft, VerificationResult]:
        self._check_budget()
        verification = self.verifier.verify(
            draft, question, und, retrieved=retrieved, tool_result=tool_result
        )
        if trace_verify:
            ok_text = "accepted" if verification.ok else f"rejected ({', '.join(verification.reasons)})"
            self._trace_append(
                "verify", f"verify:{draft.source}", ok_text, ok=verification.ok,
                data={"reasons": verification.reasons, "action": verification.action, "score": verification.score},
            )
        return (
            _SubResult(
                answer=draft.text.strip(),
                verified=bool(verification.ok),
                abstained=bool(verification.ok and (draft.is_abstention or verification.checks.get("abstention", False))),
                task_type=und.task_type,
                verification=verification,
                stopped_reason="answered" if verification.ok else verification.action,
            ),
            draft,
            verification,
        )

    def _record_rejection(self, draft: AnswerDraft, verification: VerificationResult, attempt: int) -> None:
        self._rejected.append(
            {
                "attempt": attempt,
                "source": draft.source,
                "text": draft.text,
                "reasons": list(verification.reasons),
                "action": verification.action,
                "score": verification.score,
                "checks": dict(verification.checks),
            }
        )

    def _abstain(
        self,
        question: str,
        und: UnderstandResult,
        reason_text: str,
        stopped_reason: str,
        *,
        retrieved: list[Any] | None = None,
        detail: str = "",
    ) -> _SubResult:
        text = reason_text if reason_text.strip().lower().startswith(("i don't know", "i do not know")) else f"I don't know. {reason_text}"
        draft = AnswerDraft(text=text, source="abstain", is_abstention=True)
        self._trace_append("execute", "abstain", detail or stopped_reason, ok=False)
        result, _, _ = self._finalize(draft, question, und, retrieved=retrieved)
        result.stopped_reason = stopped_reason
        self._trace_append("answer", "abstain", text, ok=True, data={"stopped_reason": stopped_reason})
        return result

    # ------------------------------------------------------------------
    # Core dispatcher
    # ------------------------------------------------------------------
    def _run(self, question: str, und: UnderstandResult, *, depth: int, plan: list[PlanStep] | None = None) -> _SubResult:
        self._tick()
        self._charge(question)
        self._trace_append(
            "understand",
            f"route:{und.task_type}",
            "; ".join(und.notes) if und.notes else und.task_type,
            data={"depth": depth, "complexity": und.complexity},
        )
        if depth > 3:
            return self._abstain(question, und, "The request is nested too deeply to verify safely.", "depth_budget")

        if und.task_type == "conversation":
            return self._solve_conversation(question, und)
        if und.task_type == "arithmetic":
            return self._solve_arithmetic(question, und)
        if und.task_type == "lookup":
            return self._solve_lookup(question, und, depth=depth)
        if und.task_type == "python":
            return self._solve_python(question, und)
        if und.task_type == "web_search":
            return self._solve_web_search(question, und)
        if und.task_type == "complex":
            return self._solve_complex(question, und, depth=depth, plan=plan or [])
        return self._abstain(question, und, "I don't know how to route this request.", "unknown_task")

    # ------------------------------------------------------------------
    # Conversation
    # ------------------------------------------------------------------
    def _solve_conversation(self, question: str, und: UnderstandResult) -> _SubResult:
        # Easy task: deterministic direct reply.  The optional LM generator is
        # deliberately NOT consulted here — a conversational reply has no
        # evidence against which a draft could be verified, so letting an
        # unverified model produce it would bypass the grounding guarantee.
        self._attempts += 1
        reply = _template_reply(und.normalized)
        draft = AnswerDraft(text=reply, source="template", confidence=1.0)
        result, _, _ = self._finalize(draft, question, und)
        self._trace_append("answer", "finalize", reply, ok=True)
        return result

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------
    def _solve_arithmetic(self, question: str, und: UnderstandResult) -> _SubResult:
        expression = und.expression or ""
        self._trace_append("execute", "tool:calculator", expression)
        tool_result = self.tools.call("calculator", expression=expression)
        self._charge(str(tool_result.output) + str(tool_result.error or ""))
        if not tool_result.ok:
            return self._abstain(
                question, und, "I couldn't evaluate that expression safely.",
                "tool_error", detail=str(tool_result.error),
            )
        expected = _format_number(tool_result.output)
        self._attempts += 1
        draft = AnswerDraft(
            text=f"{expression} = {expected}",
            source="calculator",
            confidence=1.0,
            tool_ok=True,
            expected=expected,
            evidence_texts=[expression],
            metadata={"expression": expression},
        )
        result, _, _ = self._finalize(draft, question, und, tool_result=tool_result)
        if not result.verified:
            return self._abstain(question, und, "The arithmetic draft did not pass verification.", "verification_failed")
        self._trace_append("answer", "finalize", draft.text, ok=True)
        result.stopped_reason = "answered"
        return result

    # ------------------------------------------------------------------
    # Lookup (retrieval + grounded drafting)
    # ------------------------------------------------------------------
    def _retrieve(self, question: str) -> tuple[list[Any], list[Any]]:
        """Return ``(all_hits, eligible_hits)`` and trace the retrieval."""
        if self.memory is None:
            self._trace_append("retrieve", "memory_search", "no memory store configured", ok=False, data={"hits": 0})
            return [], []
        hits = self.memory.search(question, top_k=self.config.retrieval_top_k, prefer_verified=True)
        serialized = [hit.to_dict() for hit in hits]
        self._charge(" ".join(hit.text for hit in hits))
        for row in serialized:
            self._retrieved_flat.append(row)
        eligible = [
            hit for hit in hits
            if lexical_coverage(question, hit.text) >= self.config.min_grounding_coverage
        ]
        self._trace_append(
            "retrieve", "memory_search",
            f"{len(hits)} hits, {len(eligible)} eligible (coverage >= {self.config.min_grounding_coverage})",
            ok=bool(eligible),
            data={
                "hits": len(hits),
                "eligible": len(eligible),
                "top": [
                    {"id": hit.id, "score": round(hit.score, 4), "lexical_coverage": round(hit.lexical_overlap, 4)}
                    for hit in hits[:3]
                ],
            },
        )
        return hits, eligible

    def _evidence_prompt(self, question: str, eligible: list[Any], strict: bool = False) -> str:
        lines = []
        for i, hit in enumerate(eligible[:3], start=1):
            lines.append(f"[{i}] [memory:{hit.id}] {hit.text}")
        evidence = "\n".join(lines)
        instruction = (
            "Answer the question using ONLY the memory evidence below. "
            "Cite the memory id in square brackets. If the evidence does not answer the question, say exactly: I don't know."
        )
        if strict:
            instruction += " Do not add any fact, name or number that is not present in the evidence."
        return f"{instruction}\n\nMemory evidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"

    def _extractive_draft(self, eligible: list[Any]) -> AnswerDraft:
        # Prefer verified records, then lexical coverage, then score.
        best = max(
            eligible,
            key=lambda h: (
                int(bool(h.record.verified)),
                lexical_coverage(self._current_question, h.text),
                h.score,
                h.record.timestamp,
            ),
        )
        text = f"{best.text} [memory:{best.id}]"
        return AnswerDraft(
            text=text,
            source="memory",
            confidence=0.95,
            evidence_texts=[best.text],
            evidence_ids=[best.id],
            metadata={"record_source": best.record.source, "timestamp": best.record.timestamp},
        )

    def _solve_lookup(self, question: str, und: UnderstandResult, *, depth: int = 0) -> _SubResult:
        self._current_question = question
        hits, eligible = self._retrieve(question)
        if not hits:
            return self._abstain(
                question, und, "I don't have any stored memory relevant to that question.",
                "no_memory_hits", retrieved=eligible, detail="no records retrieved",
            )
        if not eligible:
            return self._abstain(
                question, und, "I don't have verified information about that; the retrieved memories do not cover the question.",
                "insufficient_memory_evidence", retrieved=eligible, detail="no hit passed lexical coverage gate",
            )
        if any(hit.contradiction_flag for hit in eligible):
            self._trace_append(
                "execute", "conflict_detected", "eligible memory records are flagged as contradictory", ok=False,
                data={"ids": [hit.id for hit in eligible if hit.contradiction_flag]},
            )
            return self._abstain(
                question, und,
                "My memory contains conflicting information about that, so I can't give a verified answer.",
                "contradictory_memory", retrieved=eligible, detail="contradiction flag on eligible evidence",
            )

        rejected_any = False
        max_attempts = self.config.max_retries + 1
        for attempt in range(max_attempts):
            if attempt > 0:
                self._tick()
            self._attempts += 1
            if self.generator is not None and attempt == 0:
                prompt = self._evidence_prompt(question, eligible, strict=False)
                text = self._generate(prompt)
                if text:
                    draft = AnswerDraft(
                        text=text, source="lm", confidence=0.7,
                        evidence_texts=[hit.text for hit in eligible[:3]],
                        evidence_ids=[hit.id for hit in eligible[:3]],
                    )
                else:
                    draft = AnswerDraft(text="", source="lm")
            else:
                # Extractive fallback (or default when no LM is configured).
                draft = self._extractive_draft(eligible)

            self._check_budget()
            verification = self.verifier.verify(draft, question, und, retrieved=eligible)
            if verification.ok:
                self._trace_append(
                    "verify", f"verify:{draft.source}", "accepted", ok=True,
                    data={"reasons": [], "attempt": attempt},
                )
                self._trace_append("answer", "finalize", draft.text, ok=True, data={"attempt": attempt})
                return _SubResult(draft.text, True, bool(verification.checks.get("abstention", False)), "lookup", verification, "answered")

            rejected_any = True
            self._record_rejection(draft, verification, attempt)
            self._trace_append(
                "verify", f"verify:{draft.source}",
                f"rejected ({', '.join(verification.reasons)})", ok=False,
                data={"reasons": verification.reasons, "attempt": attempt, "action": verification.action},
            )
            if verification.action != "retry":
                break
            if attempt + 1 >= max_attempts:
                break
        return self._abstain(
            question, und, "I couldn't produce an answer that passed verification.",
            "verification_failed" if rejected_any else "draft_failed", retrieved=eligible,
        )

    # ------------------------------------------------------------------
    # Tools: python and web search
    # ------------------------------------------------------------------
    def _solve_python(self, question: str, und: UnderstandResult) -> _SubResult:
        self._trace_append("execute", "tool:python", "running restricted Python tool")
        tool_result = self.tools.call("python", code=und.tool_arg or "")
        if not tool_result.ok:
            return self._abstain(
                question, und,
                f"I couldn't run that Python code: {tool_result.error}",
                "tool_error", detail=str(tool_result.error),
            )
        output = "" if tool_result.output is None else str(tool_result.output).strip()
        self._charge(output)
        shown = output if output else "(no output)"
        if len(shown) > 3000:
            shown = shown[:3000] + "... [truncated]"
        self._attempts += 1
        draft = AnswerDraft(
            text=f"Python tool result: {shown}",
            source="python",
            confidence=1.0,
            tool_ok=True,
            evidence_texts=[shown],
        )
        self._check_budget()
        verification = self.verifier.verify(draft, question, und, tool_result=tool_result)
        self._trace_append(
            "verify", "verify:python", "accepted" if verification.ok else f"rejected ({', '.join(verification.reasons)})",
            ok=verification.ok, data={"reasons": verification.reasons},
        )
        if not verification.ok:
            return self._abstain(question, und, "The Python output did not pass verification.", "verification_failed")
        self._trace_append("answer", "finalize", draft.text, ok=True)
        return _SubResult(draft.text, True, False, "python", verification, "answered")

    def _solve_web_search(self, question: str, und: UnderstandResult) -> _SubResult:
        self._trace_append("execute", "tool:web_search", f"query={und.tool_arg!r}")
        tool_result = self.tools.call("web_search", query=und.tool_arg or "", top_k=3)
        rows = tool_result.output if tool_result.ok and isinstance(tool_result.output, list) else []
        if not tool_result.ok or not rows:
            reason = tool_result.error or "search returned no results"
            return self._abstain(
                question, und, f"I couldn't verify a web answer: {reason}", "tool_error", detail=str(reason)
            )
        self._charge(" ".join(str(r.get("snippet", "")) for r in rows))
        for attempt in range(min(2, self.config.max_retries + 1)):
            if attempt > 0:
                self._tick()
            self._attempts += 1
            source_rows = rows[: max(1, len(rows) - attempt)]
            if len(source_rows) == 1:
                row = source_rows[0]
                text = f"{row.get('title', '')}: {row.get('snippet', '')} [{row.get('url', '')}]"
            else:
                parts = []
                for i, row in enumerate(source_rows, start=1):
                    parts.append(f"[{i}] {row.get('snippet', '')} [{row.get('url', '')}]")
                text = " ".join(parts)
            draft = AnswerDraft(
                text=text.strip(), source="web_search", confidence=0.7, tool_ok=True,
                evidence_texts=[str(r.get("snippet", "")) for r in source_rows],
                metadata={"results": source_rows, "untrusted_external_text": True},
            )
            self._check_budget()
            verification = self.verifier.verify(draft, question, und, tool_result=tool_result)
            if verification.ok:
                self._trace_append("verify", "verify:web_search", "accepted", ok=True, data={"attempt": attempt})
                self._trace_append("answer", "finalize", draft.text, ok=True)
                return _SubResult(draft.text, True, False, "web_search", verification, "answered")
            self._record_rejection(draft, verification, attempt)
            self._trace_append(
                "verify", "verify:web_search", f"rejected ({', '.join(verification.reasons)})", ok=False,
                data={"reasons": verification.reasons, "attempt": attempt},
            )
            if verification.action != "retry":
                break
        return self._abstain(question, und, "Web search results did not pass verification.", "verification_failed")

    # ------------------------------------------------------------------
    # Complex / compound
    # ------------------------------------------------------------------
    def _solve_complex(
        self, question: str, und: UnderstandResult, *, depth: int, plan: list[PlanStep]
    ) -> _SubResult:
        subquestions = list(und.subquestions)
        # Retrieve for the whole question as well (traceability for reasoning tasks).
        _, eligible = self._retrieve(question)

        if subquestions:
            if len(subquestions) > self.config.max_plan_steps:
                return self._abstain(
                    question, und, "The request has too many parts to check within the plan limit.",
                    "plan_limit", detail=f"{len(subquestions)} subquestions > {self.config.max_plan_steps}",
                )
            self._trace_append("plan", "decompose", f"{len(subquestions)} sub-questions", data={"subquestions": subquestions})
            # Simulate: verify each sub-question is routable before executing.
            routed = []
            for sub in subquestions:
                s_und = understand(sub)
                routed.append(s_und)
                self._trace_append(
                    "simulate", f"route:{s_und.task_type}", sub, ok=s_und.task_type != "complex",
                    data={"expression": s_und.expression, "requires_retrieval": s_und.requires_retrieval},
                )
            if any(s.task_type == "complex" for s in routed):
                return self._abstain(
                    question, und, "The request is nested too deeply to verify safely.", "depth_budget",
                    detail="nested compound sub-question",
                )
            sub_results: list[_SubResult] = []
            for sub in subquestions:
                sub_results.append(self._run(sub, understand(sub), depth=depth + 1))
            sub_verifications = [bool(r.verified) for r in sub_results]
            if not all(sub_verifications) or any(r.abstained for r in sub_results):
                failed = [i + 1 for i, r in enumerate(sub_results) if not r.verified]
                detail = f"failed parts: {failed}" if failed else "a part abstained"
                self._trace_append("execute", "execute_subtasks", detail, ok=False, data={"verified": sub_verifications})
                return self._abstain(
                    question, und,
                    "I couldn't verify every part of the request, so I won't guess at the missing parts.",
                    "subanswer_unverified", detail=detail,
                )
            self._trace_append("execute", "execute_subtasks", f"{len(sub_results)} parts verified", data={"verified": sub_verifications})
            combined = " ".join(f"({i + 1}) {r.answer}" for i, r in enumerate(sub_results))
            if len(combined) > self.config.max_answer_chars:
                return self._abstain(question, und, "The combined answer is too long to verify safely.", "answer_too_long")
            draft = AnswerDraft(
                text=combined, source="composite", confidence=1.0,
                evidence_texts=[r.answer for r in sub_results],
                metadata={"sub_verifications": sub_verifications, "sub_answers": [r.answer for r in sub_results]},
            )
            # Composite verification checks shape + all sub verifications.
            self._check_budget()
            verification = self.verifier.verify(draft, question, und)
            self._trace_append(
                "verify", "verify:composite",
                "accepted" if verification.ok else f"rejected ({', '.join(verification.reasons)})",
                ok=verification.ok, data={"reasons": verification.reasons},
            )
            if not verification.ok:
                return self._abstain(question, und, "The combined answer did not pass verification.", "verification_failed")
            self._trace_append("answer", "finalize", combined, ok=True)
            return _SubResult(combined, True, False, "complex", verification, "answered")

        # Non-decomposed reasoning-style request (why / compare / explain / plan).
        self._trace_append("plan", "single_task", "no safe decomposition; one bounded grounded draft", data={"plan": [s.action for s in plan]})
        self._trace_append("simulate", "dry_run", "requires retrieved evidence + LM draft + verifier", ok=bool(eligible))
        self._trace_append(
            "execute", "grounded_draft",
            "draft from retrieved evidence" if eligible else "no eligible evidence; abstain",
            ok=bool(eligible),
        )
        if not eligible:
            return self._abstain(
                question, und, "I don't have verified evidence for that reasoning request.",
                "insufficient_memory_evidence", detail="no eligible evidence for complex request",
            )
        if any(hit.contradiction_flag for hit in eligible):
            return self._abstain(
                question, und, "My memory contains conflicting information about that.", "contradictory_memory",
                detail="contradiction flag on eligible evidence",
            )
        if self.generator is None:
            return self._abstain(
                question, und, "No language model is attached to draft this reasoning answer, and no simple decomposition applies.",
                "no_generator", detail="complex request requires drafting",
            )
        self._current_question = question
        for attempt in range(self.config.max_retries + 1):
            if attempt > 0:
                self._tick()
            self._attempts += 1
            text = self._generate(self._evidence_prompt(question, eligible, strict=(attempt > 0)))
            if not text:
                break
            draft = AnswerDraft(text=text, source="lm", confidence=0.6, evidence_texts=[h.text for h in eligible[:3]])
            self._check_budget()
            verification = self.verifier.verify(draft, question, und, retrieved=eligible)
            if verification.ok:
                self._trace_append("verify", "verify:lm", "accepted", ok=True, data={"reasons": []})
                self._trace_append("answer", "finalize", draft.text, ok=True)
                return _SubResult(draft.text, True, False, "complex", verification, "answered")
            self._record_rejection(draft, verification, attempt)
            self._trace_append(
                "verify", "verify:lm", f"rejected ({', '.join(verification.reasons)})", ok=False,
                data={"reasons": verification.reasons, "attempt": attempt},
            )
            if verification.action != "retry":
                break
        return self._abstain(
            question, und, "I couldn't ground a reasoning answer in verified evidence.",
            "verification_failed", retrieved=eligible,
        )
