"""Deterministic answer verifier.

The verifier is intentionally conservative: it is *not* a learned reward model
and does not "approve everything".  It checks concrete, auditable properties:

1. answer shape (non-empty, bounded length, no placeholders / degenerate loops);
2. task-specific consistency:
   * arithmetic: the exact calculator result must appear;
   * memory lookup: memory must exist, lexical evidence coverage must clear a
     threshold, the draft must not introduce unsupported content words, and
     contradictory records force abstention;
   * python / web_search: a successful tool result must exist and be reflected
     in the draft (for web: URL citation + snippet support);
   * composite: every sub-answer must itself have passed verification;
   * conversation: shape checks only;
3. ungrounded factual LM answers are rejected;
4. explicit abstentions are accepted only when the task cannot instead be
   answered from a successful tool result.

Returned actions: ``accept``, ``retry`` (a bounded retry may fix the draft) or
``abstain`` (safe failure; do not retry).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from novabrain_x.memory.embedding import content_tokens, lexical_coverage

from .types import AnswerDraft, UnderstandResult, VerificationResult

_ABSTENTION_RE = re.compile(
    r"^(i\s+(don'?t|do not)\s+know|i\s+(can'?t|cannot)\s+(answer|verify|confirm)|"
    r"i\s+am\s+not\s+sure|not\s+enough\s+(verified\s+)?information|unknown|no\s+verified\s+information|"
    r"i\s+have\s+no\s+(verified\s+)?(information|memory)|unable\s+to\s+answer)\b",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[(?:memory|web|source)[^\]]*\]|https?://\S+")
_QUESTION_WORDS = frozenset(
    "what who whom whose where when why which how is are was were do does did can could would should "
    "please tell me about the a an of in on at to for from and or".split()
)


@dataclass(frozen=True)
class VerifierConfig:
    min_grounding_coverage: float = 0.75
    min_answer_support: float = 0.8
    max_answer_chars: int = 4000
    min_distinct_token_ratio: float = 0.35
    min_tokens_for_repetition_check: int = 12


def appears_as_number(text: str, value: str) -> bool:
    """True if ``value`` appears in ``text`` not embedded in a longer number."""
    escaped = re.escape(value)
    pattern = rf"(?<![\w.]){escaped}(?![\w.])"
    if re.search(pattern, text):
        return True
    # also accept value with/without trailing .0
    if re.fullmatch(r"-?\d+\.0", value):
        alt = value[:-2]
        return bool(re.search(rf"(?<![\w.]){re.escape(alt)}(?![\w.])", text))
    return False


def _strip_citations(text: str) -> str:
    return _CITATION_RE.sub(" ", text)


def _content_tokens_all(text: str) -> list[str]:
    """Content tokens + numeric tokens, excluding question words and 1-char words."""
    cleaned = _strip_citations(text.lower())
    out: list[str] = []
    for tok in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", cleaned):
        if tok in _QUESTION_WORDS:
            continue
        if len(tok) <= 1:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def _hit_get(hit: Any, key: str, default: Any = None) -> Any:
    if isinstance(hit, dict):
        if key == "text" and "text" not in hit and "record" in hit:
            return hit["record"].get("text", default)
        if key == "id" and "id" not in hit and "record" in hit:
            return hit["record"].get("id", default)
        if key in hit:
            return hit[key]
        if "record" in hit and isinstance(hit["record"], dict):
            return hit["record"].get(key, default)
        return default
    if key == "text":
        return getattr(hit, "text", default)
    if key == "id":
        return getattr(hit, "id", default)
    if key == "contradiction_flag":
        return getattr(hit, "contradiction_flag", getattr(getattr(hit, "record", None), "contradiction_flag", default))
    return getattr(hit, key, getattr(getattr(hit, "record", None), key, default))


def _memory_hits(question: str, retrieved: list[Any], min_coverage: float) -> list[Any]:
    eligible = []
    for hit in retrieved or []:
        text = str(_hit_get(hit, "text", "") or "")
        if lexical_coverage(question, text) >= min_coverage:
            eligible.append(hit)
    return eligible


class AnswerVerifier:
    def __init__(self, config: VerifierConfig | None = None):
        self.config = config or VerifierConfig()

    def verify(
        self,
        draft: AnswerDraft | None,
        question: str,
        understanding: UnderstandResult,
        *,
        retrieved: list[Any] | None = None,
        tool_result: Any = None,
    ) -> VerificationResult:
        cfg = self.config
        checks: dict[str, Any] = {}

        if draft is None or not isinstance(draft.text, str) or not draft.text.strip():
            return VerificationResult(False, "retry", ["empty_answer"], 0.0, checks)

        text = draft.text.strip()
        checks["length"] = len(text)
        if len(text) > cfg.max_answer_chars:
            return VerificationResult(False, "retry", ["answer_too_long"], 0.0, checks)
        if re.search(r"\{[a-z_]+\}", text):
            return VerificationResult(False, "retry", ["unfilled_placeholder"], 0.0, checks)

        # Repetition / degenerate loop check
        tokens = _content_tokens_all(text)
        checks["content_tokens"] = len(tokens)
        if len(tokens) >= cfg.min_tokens_for_repetition_check:
            ratio = len(set(tokens)) / len(tokens)
            checks["distinct_token_ratio"] = round(ratio, 4)
            if ratio < cfg.min_distinct_token_ratio:
                return VerificationResult(False, "retry", ["repetitive_output"], 0.0, checks)
            for n in (3, 4, 5, 6):
                if len(tokens) >= 2 * n:
                    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
                    if len(set(ngrams)) / len(ngrams) < 0.5:
                        return VerificationResult(False, "retry", ["repetitive_output"], 0.0, checks)

        is_abstention = draft.is_abstention or bool(_ABSTENTION_RE.match(text))
        checks["abstention"] = is_abstention

        task = understanding.task_type
        if is_abstention:
            # Accept abstention unless a successful tool already produced an answer.
            if task == "arithmetic" and draft.expected is not None and draft.tool_ok:
                return VerificationResult(False, "retry", ["unnecessary_abstention"], 0.0, checks)
            if task in ("python", "web_search") and draft.tool_ok and draft.source == draft.metadata.get("expected_source", task):
                return VerificationResult(False, "retry", ["unnecessary_abstention"], 0.0, checks)
            checks["accepted_abstention"] = True
            return VerificationResult(True, "accept", [], 1.0, checks)

        if not re.search(r"[A-Za-z0-9]", text):
            return VerificationResult(False, "retry", ["no_alphanumeric_content"], 0.0, checks)

        # ---------------- task-specific checks ----------------
        if task == "conversation":
            checks["conversation_shape"] = True
            return VerificationResult(True, "accept", [], 1.0, checks)

        if task == "arithmetic":
            if draft.source != "calculator" or draft.expected is None or not draft.tool_ok:
                return VerificationResult(False, "abstain", ["missing_calculator_result"], 0.0, checks)
            checks["expected"] = draft.expected
            if not appears_as_number(text, str(draft.expected)):
                return VerificationResult(False, "retry", ["answer_mismatch_calculator"], 0.0, checks)
            checks["matches_calculator"] = True
            return VerificationResult(True, "accept", [], 1.0, checks)

        if task in ("lookup", "complex") and draft.source in ("memory", "lm"):
            # ---- grounding in retrieved memory ----
            eligible = _memory_hits(question, list(retrieved or []), cfg.min_grounding_coverage)
            checks["retrieved_total"] = len(retrieved or [])
            checks["retrieved_eligible"] = len(eligible)
            if not eligible:
                return VerificationResult(False, "abstain", ["insufficient_memory_evidence"], 0.0, checks)
            if any(bool(_hit_get(hit, "contradiction_flag", False)) for hit in eligible):
                checks["contradiction"] = True
                return VerificationResult(False, "abstain", ["contradictory_memory"], 0.0, checks)

            evidence_texts = [str(_hit_get(hit, "text", "") or "") for hit in eligible]
            if draft.source == "memory":
                evidence_ids = set(str(x) for x in draft.evidence_ids)
                retrieved_ids = set(str(_hit_get(hit, "id", "")) for hit in eligible)
                if not evidence_ids or not evidence_ids <= retrieved_ids:
                    return VerificationResult(False, "retry", ["citation_not_in_evidence"], 0.0, checks)
            support_tokens = set(_content_tokens_all(" ".join(evidence_texts)))
            question_tokens = set(_content_tokens_all(question))
            answer_tokens = _content_tokens_all(text)
            if not answer_tokens:
                return VerificationResult(False, "retry", ["no_answer_content"], 0.0, checks)
            supported = sum(1 for tok in answer_tokens if tok in support_tokens or tok in question_tokens)
            support_ratio = supported / len(answer_tokens)
            checks["answer_support_ratio"] = round(support_ratio, 4)
            if support_ratio < cfg.min_answer_support:
                checks["unsupported_tokens"] = sorted(
                    {tok for tok in answer_tokens if tok not in support_tokens and tok not in question_tokens}
                )
                return VerificationResult(False, "retry", ["unsupported_claim_not_in_evidence"], support_ratio, checks)
            checks["grounded_in_memory"] = True
            return VerificationResult(True, "accept", [], 1.0, checks)

        if task == "lookup" and draft.source == "lm":
            # handled above (no retrieved evidence reached here only if source differs)
            return VerificationResult(False, "abstain", ["ungrounded_factual_answer"], 0.0, checks)

        if task == "python":
            if draft.source != "python":
                return VerificationResult(False, "retry", ["source_mismatch_python"], 0.0, checks)
            if tool_result is None:
                return VerificationResult(False, "abstain", ["missing_tool_result"], 0.0, checks)
            ok = bool(tool_result.get("ok") if isinstance(tool_result, dict) else getattr(tool_result, "ok", False))
            checks["tool_ok"] = ok
            if not ok:
                return VerificationResult(False, "abstain", ["tool_failed"], 0.0, checks)
            output = tool_result.get("output") if isinstance(tool_result, dict) else getattr(tool_result, "output", None)
            output = "" if output is None else str(output).strip()
            if output:
                first_line = output.splitlines()[0].strip()
                if first_line and first_line not in text:
                    return VerificationResult(False, "retry", ["answer_mismatch_tool_output"], 0.0, checks)
                checks["matches_tool_output"] = True
            else:
                if "no output" not in text.lower():
                    return VerificationResult(False, "retry", ["missing_no_output_statement"], 0.0, checks)
            return VerificationResult(True, "accept", [], 1.0, checks)

        if task == "web_search":
            if draft.source != "web_search":
                return VerificationResult(False, "retry", ["source_mismatch_web_search"], 0.0, checks)
            results = draft.metadata.get("results") or (tool_result.get("output") if isinstance(tool_result, dict) else None) or []
            if not results:
                return VerificationResult(False, "abstain", ["no_search_results"], 0.0, checks)
            urls = [str(r.get("url", "")) for r in results if isinstance(r, dict)]
            cited_urls = [u for u in urls if u and u in text]
            checks["cited_urls"] = len(cited_urls)
            if not cited_urls:
                return VerificationResult(False, "retry", ["missing_source_citation"], 0.0, checks)
            cited_results = [r for r in results if isinstance(r, dict) and str(r.get("url", "")) in cited_urls]
            evidence = " ".join(
                f"{r.get('title', '')} {r.get('snippet', '')}" for r in cited_results
            )
            support_tokens = set(_content_tokens_all(evidence))
            question_tokens = set(_content_tokens_all(question))
            answer_tokens = _content_tokens_all(text)
            supported = sum(1 for tok in answer_tokens if tok in support_tokens or tok in question_tokens)
            ratio = supported / max(1, len(answer_tokens))
            checks["answer_support_ratio"] = round(ratio, 4)
            if ratio < cfg.min_answer_support:
                return VerificationResult(False, "retry", ["unsupported_claim_not_in_search_results"], ratio, checks)
            # The cited results must also be *about* the query; a faithful quote
            # of an irrelevant page is not an answer to the question.
            query = understanding.tool_arg or question
            relevance = lexical_coverage(query, evidence)
            checks["result_relevance"] = round(relevance, 4)
            if relevance < cfg.min_grounding_coverage:
                return VerificationResult(False, "retry", ["search_results_not_relevant"], ratio, checks)
            return VerificationResult(True, "accept", [], 1.0, checks)

        if task == "complex" and draft.source == "composite":
            sub_verifications = draft.metadata.get("sub_verifications") or []
            checks["sub_verifications"] = len(sub_verifications)
            if not sub_verifications or not all(bool(v) for v in sub_verifications):
                return VerificationResult(False, "abstain", ["subanswer_failed"], 0.0, checks)
            return VerificationResult(True, "accept", [], 1.0, checks)

        # Unknown combination: default to abstain (never silently approve).
        return VerificationResult(False, "abstain", ["unsupported_draft_source"], 0.0, checks)
