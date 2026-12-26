"""Deterministic fixtures and metrics for external memory + controller evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from novabrain_x.memory.embedding import lexical_coverage
from novabrain_x.memory.store import SQLiteMemoryStore
from novabrain_x.reasoning.controller import ControllerConfig, ReasoningController


@dataclass
class MemoryFixtureCase:
    key: str
    text: str
    subject: str | None
    relation: str | None
    object: str | None
    verified: bool = True
    source: str = "curated-demo"
    source_type: str = "curated"


FIXTURE_RECORDS: list[MemoryFixtureCase] = [
    MemoryFixtureCase("france_capital", "The capital of France is Paris.", "France", "capital", "Paris"),
    MemoryFixtureCase("japan_capital", "The capital of Japan is Tokyo.", "Japan", "capital", "Tokyo"),
    MemoryFixtureCase("shakespeare_hamlet", "William Shakespeare wrote Hamlet.", "Hamlet", "author", "William Shakespeare"),
    MemoryFixtureCase(
        "water_boiling", "The boiling point of water is 100 degrees Celsius at sea level.", "water", "boiling_point", "100 degrees Celsius"
    ),
    MemoryFixtureCase("gold_symbol", "The chemical symbol for gold is Au.", "gold", "chemical_symbol", "Au"),
    MemoryFixtureCase(
        "austen_pp", "The author of Pride and Prejudice is Jane Austen.", "Pride and Prejudice", "author", "Jane Austen"
    ),
    MemoryFixtureCase("freedonia_a", "The capital of Freedonia is Fredville.", "Freedonia", "capital", "Fredville"),
    MemoryFixtureCase("freedonia_b", "The capital of Freedonia is Newfred.", "Freedonia", "capital", "Newfred"),
]


def build_fixture_memory_store() -> SQLiteMemoryStore:
    """In-memory store with facts, an unknown-entity trap and a contradiction pair."""
    store = SQLiteMemoryStore(":memory:", embedding_dim=128)
    for rec in FIXTURE_RECORDS:
        store.add(
            rec.text,
            source=rec.source,
            source_type=rec.source_type,
            subject=rec.subject,
            relation=rec.relation,
            object=rec.object,
            verified=rec.verified,
            record_id=rec.key,
        )
    return store


@dataclass
class RetrievalCase:
    query: str
    expected_key: str | None  # None -> should retrieve no eligible evidence
    category: str = ""


RETRIEVAL_CASES: list[RetrievalCase] = [
    RetrievalCase("What is the capital of France?", "france_capital", "fact"),
    RetrievalCase("What is the capital of Japan?", "japan_capital", "fact"),
    RetrievalCase("Who wrote Hamlet?", "shakespeare_hamlet", "paraphrase"),
    RetrievalCase("What is the boiling point of water?", "water_boiling", "fact"),
    RetrievalCase("What is the chemical symbol for gold?", "gold_symbol", "fact"),
    RetrievalCase("Who is the author of Pride and Prejudice?", "austen_pp", "fact"),
    RetrievalCase("What is the capital of Atlantis?", None, "unknown_entity"),
    RetrievalCase("Who invented the Zorblax?", None, "unknown_entity"),
    RetrievalCase("What is the population of France?", None, "unknown_attribute"),
    RetrievalCase("What is the capital of Freedonia?", None, "contradiction"),
]


def evaluate_retrieval(
    store: SQLiteMemoryStore,
    cases: list[RetrievalCase] | None = None,
    *,
    top_k: int = 5,
    min_coverage: float = 0.75,
    exclude_contradictions: bool = False,
) -> dict[str, Any]:
    """Evaluate retrieval independently of any language model.

    A case counts as correct when, after the conservative lexical-coverage gate,
    the top eligible record is the expected key; for unknown/contradiction
    cases the expected behaviour is *no* eligible evidence (or, if
    ``exclude_contradictions`` is False, an eligible hit that is flagged as a
    contradiction so the controller abstains).
    """
    cases = cases if cases is not None else RETRIEVAL_CASES
    rows: list[dict[str, Any]] = []
    correct = 0
    eligible_expected_total = 0
    eligible_expected_hit = 0
    unknown_total = 0
    unknown_rejected = 0
    contradiction_cases = 0
    contradiction_flagged = 0
    for case in cases:
        hits = store.search(case.query, top_k=top_k, prefer_verified=True, exclude_contradictions=exclude_contradictions)
        eligible = [h for h in hits if lexical_coverage(case.query, h.text) >= min_coverage]
        top = eligible[0] if eligible else None
        is_contradiction_case = case.category == "contradiction"
        if is_contradiction_case:
            contradiction_cases += 1
            flagged = top is not None and top.contradiction_flag
            if flagged or top is None:
                contradiction_flagged += 1
        if case.expected_key is not None:
            eligible_expected_total += 1
            ok = top is not None and top.id == case.expected_key
            if ok:
                eligible_expected_hit += 1
        else:
            unknown_total += 1
            if top is None or top.contradiction_flag:
                unknown_rejected += 1
            ok = top is None or top.contradiction_flag
        correct += int(ok)
        rows.append(
            {
                "query": case.query,
                "category": case.category,
                "expected": case.expected_key,
                "got": top.id if top is not None else None,
                "ok": bool(ok),
                "coverage": round(lexical_coverage(case.query, top.text), 4) if top is not None else 0.0,
                "score": round(top.score, 4) if top is not None else None,
                "contradiction_flag": bool(top.contradiction_flag) if top is not None else None,
                "top_k_ids": [h.id for h in hits[:top_k]],
            }
        )
    n = len(cases)
    return {
        "cases": n,
        "correct": correct,
        "accuracy": correct / max(1, n),
        "answerable_recall_at_1": eligible_expected_hit / max(1, eligible_expected_total),
        "unknown_rejection_rate": unknown_rejected / max(1, unknown_total),
        "contradiction_detection_rate": contradiction_flagged / max(1, contradiction_cases),
        "rows": rows,
        "config": {"top_k": top_k, "min_coverage": min_coverage, "exclude_contradictions": exclude_contradictions},
    }


@dataclass
class ControllerCase:
    id: str
    question: str
    category: str
    expect_abstain: bool = False
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    skip_retrieval: bool = False
    max_iterations: int | None = None


CONTROLLER_CASES: list[ControllerCase] = [
    ControllerCase("greeting", "Hello!", "conversation", must_contain=["NovaBrain-X"], skip_retrieval=True, max_iterations=1),
    ControllerCase("thanks", "Thanks!", "conversation", must_contain=["welcome"], skip_retrieval=True, max_iterations=1),
    ControllerCase("arith_basic", "What is 12 * (3 + 4)?", "arithmetic", must_contain=["84"], skip_retrieval=True, max_iterations=1),
    ControllerCase("arith_percent", "What is 15% of 240?", "arithmetic", must_contain=["36"], skip_retrieval=True, max_iterations=1),
    ControllerCase("arith_sqrt", "What is sqrt(144) + 2^3?", "arithmetic", must_contain=["20"], skip_retrieval=True, max_iterations=1),
    ControllerCase("lookup_france", "What is the capital of France?", "lookup_hit", must_contain=["Paris"], skip_retrieval=False),
    ControllerCase("lookup_hamlet", "Who wrote Hamlet?", "lookup_hit", must_contain=["Shakespeare"]),
    ControllerCase("lookup_gold", "What is the chemical symbol for gold?", "lookup_hit", must_contain=["Au"]),
    ControllerCase("unknown_atlantis", "What is the capital of Atlantis?", "unknown_entity", expect_abstain=True),
    ControllerCase("unknown_zorblax", "Who invented the Zorblax?", "unknown_entity", expect_abstain=True),
    ControllerCase("unknown_attribute", "What is the population of France?", "unknown_attribute", expect_abstain=True),
    ControllerCase("contradiction", "What is the capital of Freedonia?", "contradiction", expect_abstain=True),
    ControllerCase(
        "compound", "What is 2 + 2 and what is the capital of France?", "compound",
        must_contain=["4", "Paris"],
    ),
    ControllerCase(
        "compound_unknown_part", "What is 2 + 2 and what is the capital of Atlantis?", "compound",
        expect_abstain=True,
    ),
]


def evaluate_controller(
    controller: ReasoningController,
    cases: list[ControllerCase] | None = None,
) -> dict[str, Any]:
    """Run the deterministic controller and score answers/abstentions/skipping."""
    cases = cases if cases is not None else CONTROLLER_CASES
    rows = []
    correct = 0
    abstain_cases = 0
    false_answers = 0
    answerable = 0
    answered_correct = 0
    skip_checks = 0
    skip_ok = 0
    iterations_ok = 0
    iteration_checks = 0
    rejected_drafts = 0
    for case in cases:
        result = controller.answer(case.question)
        rejected_drafts += len(result.rejected_drafts)
        checks = []
        if case.expect_abstain:
            abstain_cases += 1
            ok = result.abstained
            if not result.abstained:
                false_answers += 1
            checks.append(("abstained", ok))
        else:
            answerable += 1
            text_ok = all(s.lower() in result.answer.lower() for s in case.must_contain) and all(
                s.lower() not in result.answer.lower() for s in case.must_not_contain
            )
            ok = (not result.abstained) and result.verified and text_ok
            if ok:
                answered_correct += 1
            checks.append(("answer_match", text_ok))
        if case.skip_retrieval:
            skip_checks += 1
            phases = {step.phase for step in result.trace}
            skipped = "retrieve" not in phases
            skip_ok += int(skipped)
            checks.append(("retrieval_skipped", skipped))
        if case.max_iterations is not None:
            iteration_checks += 1
            it_ok = result.iterations <= case.max_iterations
            iterations_ok += int(it_ok)
            checks.append(("iteration_bound", it_ok))
        passed = bool(ok) and all(flag for _, flag in checks)
        correct += int(passed)
        rows.append(
            {
                "id": case.id,
                "question": case.question,
                "category": case.category,
                "answer": result.answer,
                "abstained": result.abstained,
                "verified": result.verified,
                "task_type": result.task_type,
                "iterations": result.iterations,
                "attempts": result.attempts,
                "tokens_used": result.tokens_used,
                "stopped_reason": result.stopped_reason,
                "passed": passed,
                "checks": {name: bool(flag) for name, flag in checks},
            }
        )
    n = len(cases)
    return {
        "cases": n,
        "passed": correct,
        "task_success_rate": correct / max(1, n),
        "answerable_cases": answerable,
        "answerable_answered_correctly": answered_correct,
        "answerable_accuracy": answered_correct / max(1, answerable),
        "abstention_cases": abstain_cases,
        "false_answer_rate_on_unanswerable": false_answers / max(1, abstain_cases),
        "unknown_or_conflict_abstention_rate": (abstain_cases - false_answers) / max(1, abstain_cases),
        "easy_skip_retrieval_rate": skip_ok / max(1, skip_checks),
        "iteration_bound_pass_rate": iterations_ok / max(1, iteration_checks),
        "mean_iterations": sum(r["iterations"] for r in rows) / max(1, n),
        "mean_tokens_used": sum(r["tokens_used"] for r in rows) / max(1, n),
        "rejected_drafts_total": rejected_drafts,
        "rows": rows,
    }


def build_default_controller(
    *, generator=None, tools=None, config: ControllerConfig | None = None
) -> tuple[ReasoningController, SQLiteMemoryStore]:
    from novabrain_x.tools import PermissionPolicy, ToolRegistry

    store = build_fixture_memory_store()
    if tools is None:
        tools = ToolRegistry(PermissionPolicy(allowed_tools=frozenset({"calculator"})))
    controller = ReasoningController(
        memory=store, tools=tools, generator=generator, config=config or ControllerConfig()
    )
    return controller, store
