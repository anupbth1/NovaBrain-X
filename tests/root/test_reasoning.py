"""Tests for the deterministic controller, verifier, routing and budgets."""

from __future__ import annotations

import pytest

from novabrain_x.evaluation.memory_eval import (
    CONTROLLER_CASES,
    ControllerCase,
    build_default_controller,
    build_fixture_memory_store,
    evaluate_controller,
    evaluate_retrieval,
)
from novabrain_x.memory import SQLiteMemoryStore
from novabrain_x.reasoning import (
    AnswerDraft,
    AnswerVerifier,
    ControllerConfig,
    PlannerLimits,
    ReasoningController,
    build_plan,
    understand,
)
from novabrain_x.tools import PermissionPolicy, StaticWebSearchProvider, ToolRegistry


def _controller(generator=None, tools=None, config=None, memory=True):
    store = build_fixture_memory_store() if memory else None
    if tools is None:
        tools = ToolRegistry(PermissionPolicy(allowed_tools=frozenset({"calculator"})))
    return ReasoningController(memory=store, tools=tools, generator=generator, config=config or ControllerConfig())


# ----------------------------------------------------------------------
# Understand + plan
# ----------------------------------------------------------------------
def test_understand_routes_task_types_and_skips_retrieval_for_easy_questions():
    assert understand("Hello!").task_type == "conversation"
    assert understand("Hello!").requires_retrieval is False
    arith = understand("What is 12 * (3 + 4)?")
    assert arith.task_type == "arithmetic" and arith.expression == "12 * (3 + 4)"
    assert arith.requires_retrieval is False
    assert understand("What is 15% of 240?").task_type == "arithmetic"
    assert understand("Calculate 20% of 80").task_type == "arithmetic"
    assert understand("What is sqrt(144) + 2^3?").task_type == "arithmetic"
    assert understand("What is the capital of France?").task_type == "lookup"
    assert understand("What is the capital of France?").requires_retrieval is True
    assert understand("python: print(2 + 2)").task_type == "python"
    assert understand("Run this:\n```python\nprint(2+2)\n```").task_type == "python"
    assert understand("Search the web for the capital of France").task_type == "web_search"
    comp = understand("What is 2 + 2 and what is the capital of France?")
    assert comp.task_type == "complex" and len(comp.subquestions) == 2
    assert understand("").task_type == "conversation"


def test_plans_are_bounded_and_ordered():
    lookup_plan = build_plan(understand("What is the capital of France?"))
    assert [s.phase for s in lookup_plan] == ["retrieve", "execute", "verify", "answer"]
    assert lookup_plan[0].action == "memory_search" and lookup_plan[-1].action == "finalize"
    conv_plan = build_plan(understand("Hello!"))
    assert [s.action for s in conv_plan] == ["direct_reply"]
    arith_plan = build_plan(understand("What is 2+2?"))
    assert "retrieve" not in [s.phase for s in arith_plan]
    assert "calculator" in [s.action for s in arith_plan]
    complex_plan = build_plan(understand("What is 2+2 and what is 3+3?"))
    assert [s.phase for s in complex_plan] == ["retrieve", "plan", "simulate", "execute", "verify", "answer"]
    # Plans are always truncated to the configured step bound.
    assert len(build_plan(understand("What is the capital of France?"), PlannerLimits(max_plan_steps=2))) == 2
    assert len(complex_plan) <= PlannerLimits().max_plan_steps


# ----------------------------------------------------------------------
# End-to-end deterministic controller
# ----------------------------------------------------------------------
def test_controller_passes_all_fixture_cases_and_metrics():
    controller = _controller()
    result = evaluate_controller(controller)
    for row in result["rows"]:
        assert row["passed"], row
    assert result["task_success_rate"] == 1.0
    assert result["answerable_accuracy"] == 1.0
    assert result["unknown_or_conflict_abstention_rate"] == 1.0
    assert result["easy_skip_retrieval_rate"] == 1.0
    assert result["iteration_bound_pass_rate"] == 1.0


def test_controller_phase_order_and_easy_question_skips_heavy_phases():
    controller = _controller()
    greeting = controller.answer("Hello!")
    phases = [step.phase for step in greeting.trace]
    assert "retrieve" not in phases and "plan" not in phases and "simulate" not in phases
    assert greeting.task_type == "conversation" and greeting.verified and not greeting.abstained
    assert greeting.iterations == 1

    arith = controller.answer("What is 12 * (3 + 4)?")
    phases = [step.phase for step in arith.trace]
    assert "retrieve" not in phases
    assert phases.index("understand") < phases.index("execute") < phases.index("verify") < phases.index("answer")
    assert arith.answer == "12 * (3 + 4) = 84" and arith.verified and not arith.abstained
    assert arith.iterations == 1

    lookup = controller.answer("What is the capital of France?")
    phases = [step.phase for step in lookup.trace]
    assert phases.index("understand") < phases.index("retrieve") < phases.index("verify") < phases.index("answer")
    assert "Paris" in lookup.answer and "[memory:france_capital]" in lookup.answer
    assert lookup.verified and not lookup.abstained
    # Provenance is carried through retrieved hits.
    top = lookup.retrieved[0]["record"]
    assert top["source"] == "curated-demo" and top["timestamp"]
    assert "score" in lookup.retrieved[0] and "lexical_overlap" in lookup.retrieved[0]


def test_controller_abstains_on_unknown_attribute_and_contradiction():
    controller = _controller()
    unknown = controller.answer("What is the capital of Atlantis?")
    assert unknown.task_type == "lookup" and unknown.abstained and unknown.verified
    assert unknown.answer.startswith("I don't know")
    # Other records are returned by search, but none passes the coverage gate.
    assert unknown.stopped_reason == "insufficient_memory_evidence"
    assert unknown.verification.checks.get("accepted_abstention") is True
    assert unknown.trace and any(s.phase == "retrieve" and not s.ok for s in unknown.trace)
    attr = controller.answer("What is the population of France?")
    # "France" is known, "population" is not in memory: the lexical coverage gate rejects it.
    assert attr.abstained and attr.verified and attr.stopped_reason == "insufficient_memory_evidence"
    conflict = controller.answer("What is the capital of Freedonia?")
    assert conflict.abstained and conflict.verified
    assert conflict.stopped_reason == "contradictory_memory"
    # No memory configured at all -> clean abstention, not a crash.
    no_mem = ReasoningController(memory=None).answer("What is the capital of France?")
    assert no_mem.abstained and no_mem.verified and no_mem.stopped_reason == "no_memory_hits"


def test_controller_handles_compound_questions_and_missing_parts():
    controller = _controller()
    ok = controller.answer("What is 2 + 2 and what is the capital of France?")
    assert ok.task_type == "complex" and ok.verified and not ok.abstained
    assert "4" in ok.answer and "Paris" in ok.answer
    phases = [step.phase for step in ok.trace]
    assert "plan" in phases and "simulate" in phases and phases.index("plan") < phases.index("simulate")
    assert ok.iterations >= 3 and ok.attempts >= 2
    missing = controller.answer("What is 2 + 2 and what is the capital of Atlantis?")
    assert missing.task_type == "complex" and missing.abstained and missing.verified
    assert missing.stopped_reason == "subanswer_unverified"


def test_controller_complex_reasoning_request_requires_generator_and_evidence():
    # A store whose record covers the wording of the reasoning request, so the
    # non-decomposed complex path (retrieve -> plan -> simulate -> draft -> verify)
    # is reachable.  (The shared fixture store intentionally does not cover such wording.)
    store = SQLiteMemoryStore(":memory:", embedding_dim=128)
    store.add(
        "Compare step by step the capital of France: the capital of France is Paris.",
        source="unit-test", source_type="curated", verified=True, record_id="complex_fr",
    )
    question = "Compare step by step the capital of France."
    assert understand(question).task_type == "complex"
    tools = ToolRegistry(PermissionPolicy(allowed_tools=frozenset({"calculator"})))
    no_gen = ReasoningController(memory=store, tools=tools, generator=None)
    res = no_gen.answer(question)
    assert res.task_type == "complex" and res.abstained and res.stopped_reason == "no_generator"
    assert "plan" in [s.phase for s in res.trace] and "simulate" in [s.phase for s in res.trace]

    calls = []

    def good_generator(prompt: str, max_new_tokens: int) -> str:
        calls.append(prompt)
        return "The capital of France is Paris. [memory:complex_fr]"

    with_gen = ReasoningController(memory=store, tools=tools, generator=good_generator)
    res = with_gen.answer(question)
    assert res.task_type == "complex" and not res.abstained and res.verified
    assert "Paris" in res.answer and calls
    phases = [s.phase for s in res.trace]
    assert phases.index("plan") < phases.index("simulate") < phases.index("execute") < phases.index("verify")

    def bad_generator(prompt: str, max_new_tokens: int) -> str:
        return "The capital of France is Lyon."

    with_bad = ReasoningController(
        memory=store, tools=tools, generator=bad_generator, config=ControllerConfig(max_retries=1)
    )
    bad_res = with_bad.answer(question)
    assert bad_res.abstained and bad_res.verified and bad_res.stopped_reason == "verification_failed"
    assert len(bad_res.rejected_drafts) == 2
    store.close()


# ----------------------------------------------------------------------
# Verifier behaviour: reject bad drafts, never approve everything
# ----------------------------------------------------------------------
def test_verifier_rejects_ungrounded_unsupported_empty_and_repetitive_drafts():
    verifier = AnswerVerifier()
    store = build_fixture_memory_store()
    question = "What is the capital of France?"
    und = understand(question)
    hits = store.search(question, top_k=5, prefer_verified=True)

    good = AnswerDraft("The capital of France is Paris. [memory:france_capital]", source="memory",
                       evidence_texts=[hits[0].text], evidence_ids=[hits[0].id])
    assert verifier.verify(good, question, und, retrieved=hits).ok is True

    wrong_city = AnswerDraft("The capital of France is Lyon.", source="lm")
    v = verifier.verify(wrong_city, question, und, retrieved=hits)
    assert v.ok is False and "unsupported_claim_not_in_evidence" in v.reasons and v.action == "retry"

    fabricated = AnswerDraft("The capital of France is Paris and it was founded in 1200 BC by Romans.", source="lm")
    v = verifier.verify(fabricated, question, und, retrieved=hits)
    assert v.ok is False and v.action == "retry"

    no_evidence = AnswerDraft("The capital of France is Paris.", source="lm")
    v = verifier.verify(no_evidence, question, und, retrieved=[])
    assert v.ok is False and "insufficient_memory_evidence" in v.reasons and v.action == "abstain"

    for text in ["", "   ", "{answer}", "loop " * 40]:
        bad = AnswerDraft(text, source="lm")
        v = verifier.verify(bad, question, und, retrieved=hits)
        assert v.ok is False, text

    # Bad citation: cites a record that is not in the eligible evidence.
    bad_cite = AnswerDraft("The capital of France is Paris. [memory:japan_capital]", source="memory",
                           evidence_ids=["japan_capital"])
    v = verifier.verify(bad_cite, question, und, retrieved=hits)
    assert v.ok is False and "citation_not_in_evidence" in v.reasons

    # Arithmetic drafts must contain the exact calculator number.
    a_und = understand("What is 6 * 7?")
    wrong = AnswerDraft("6 * 7 = 41", source="calculator", tool_ok=True, expected="42")
    assert verifier.verify(wrong, "What is 6 * 7?", a_und).ok is False
    right = AnswerDraft("6 * 7 = 42", source="calculator", tool_ok=True, expected="42")
    assert verifier.verify(right, "What is 6 * 7?", a_und).ok is True
    # 42 must not match inside 142.
    assert verifier.verify(AnswerDraft("6 * 7 = 142", source="calculator", tool_ok=True, expected="42"),
                           "What is 6 * 7?", a_und).ok is False
    # Unverified arithmetic answer without the calculator is rejected.
    assert verifier.verify(AnswerDraft("6 * 7 = 42", source="lm"), "What is 6 * 7?", a_und).ok is False


def test_controller_rejects_bad_lm_draft_retries_extractively_and_records_rejection():
    drafts = iter(["The capital of France is Lyon.", "The capital of France is Paris."])
    prompts: list[str] = []

    def generator(prompt: str, max_new_tokens: int) -> str:
        prompts.append(prompt)
        return next(drafts)

    controller = _controller(generator=generator)
    res = controller.answer("What is the capital of France?")
    assert res.verified and not res.abstained and res.answer.startswith("The capital of France is Paris.")
    assert "[memory:france_capital]" in res.answer  # the extractive retry, not the LM draft
    assert res.attempts == 2 and res.iterations >= 2
    assert len(res.rejected_drafts) == 1
    rejected = res.rejected_drafts[0]
    assert rejected["source"] == "lm" and rejected["text"] == "The capital of France is Lyon."
    assert "unsupported_claim_not_in_evidence" in rejected["reasons"]
    sources = [step.action for step in res.trace if step.phase == "verify"]
    assert sources == ["verify:lm", "verify:memory"]
    # The prompt given to the LM contains the retrieved evidence and cites its id.
    assert "[memory:france_capital]" in prompts[0] and "The capital of France is Paris." in prompts[0]
    assert "ONLY the memory evidence" in prompts[0]


def test_controller_accepts_grounded_lm_draft_without_retry():
    def generator(prompt: str, max_new_tokens: int) -> str:
        return "The capital of France is Paris. [memory:france_capital]"

    controller = _controller(generator=generator)
    res = controller.answer("What is the capital of France?")
    assert res.verified and not res.abstained and res.attempts == 1
    assert res.rejected_drafts == [] and "[memory:france_capital]" in res.answer
    verify_actions = [s.action for s in res.trace if s.phase == "verify"]
    assert verify_actions == ["verify:lm"]


def test_controller_abstains_when_retries_exhausted_or_disabled():
    def bad_generator(prompt: str, max_new_tokens: int) -> str:
        return "The capital of France is Lyon."

    res0 = _controller(generator=bad_generator, config=ControllerConfig(max_retries=0)).answer(
        "What is the capital of France?"
    )
    assert res0.abstained and res0.verified and res0.stopped_reason == "verification_failed"
    assert len(res0.rejected_drafts) == 1 and res0.attempts == 1
    # With the default single retry, the extractive fallback succeeds.
    res1 = _controller(generator=bad_generator).answer("What is the capital of France?")
    assert not res1.abstained and "Paris" in res1.answer and "Lyon" not in res1.answer


# ----------------------------------------------------------------------
# Budgets and stopping
# ----------------------------------------------------------------------
def test_iteration_budget_stops_before_retry_and_returns_verified_abstention():
    def bad_generator(prompt: str, max_new_tokens: int) -> str:
        return "The capital of France is Lyon."

    # max_iterations=1: the first draft is rejected, and the retry hits the bound.
    controller = _controller(generator=bad_generator, config=ControllerConfig(max_iterations=1, max_retries=1))
    res = controller.answer("What is the capital of France?")
    assert res.abstained and res.verified
    assert res.stopped_reason == "iteration_budget"
    assert res.iterations == 1
    assert "I don't know" in res.answer


def test_token_budget_stops_cleanly():
    controller = _controller(config=ControllerConfig(token_budget=2))
    res = controller.answer("What is the capital of France and what is the capital of Japan?")
    assert res.abstained and res.verified and res.stopped_reason == "token_budget"
    assert res.tokens_used <= 2


def test_wall_time_budget_stops_cleanly():
    controller = _controller(config=ControllerConfig(max_wall_time_s=1e-9))
    res = controller.answer("What is 2 + 2?")
    assert res.abstained and res.verified and res.stopped_reason == "wall_time_budget"


def test_plan_step_budget_rejects_too_many_parts():
    questions = [f"what is {i} + {i}" for i in range(1, 10)]
    text = " and ".join(questions) + "?"
    controller = _controller(config=ControllerConfig(max_plan_steps=4, max_iterations=20))
    res = controller.answer(text)
    assert res.abstained and res.verified
    assert res.stopped_reason in ("plan_limit", "iteration_budget")
    assert res.iterations <= 20


def test_controller_fails_safe_when_generator_raises():
    calls: list[str] = []

    def broken(prompt: str, max_new_tokens: int) -> str:
        calls.append(prompt)
        raise RuntimeError("model exploded")

    # Conversation is deterministic and never consults the generator.
    res = _controller(generator=broken, config=ControllerConfig(max_retries=0)).answer("Hello!")
    assert res.verified and not res.abstained and "NovaBrain-X" in res.answer
    assert calls == []

    # A broken generator on a lookup is a failed draft: traced, not a crash.
    bad = _controller(generator=broken, config=ControllerConfig(max_retries=0)).answer(
        "What is the capital of France?"
    )
    assert bad.verified and bad.abstained and bad.stopped_reason == "verification_failed"
    assert any(not step.ok and "generator failed" in step.detail for step in bad.trace)
    assert any("empty_answer" in r["reasons"] for r in bad.rejected_drafts)
    assert len(calls) == 1

    # With the default single retry, the extractive fallback answers safely.
    calls.clear()
    ok = _controller(generator=broken).answer("What is the capital of France?")
    assert ok.verified and not ok.abstained and "Paris" in ok.answer
    assert any(not step.ok and "generator failed" in step.detail for step in ok.trace)
    assert len(calls) == 1


def test_conversation_replies_are_deterministic_even_with_a_generator():
    called = []

    def noisy(prompt: str, max_new_tokens: int) -> str:
        called.append(prompt)
        return "6 = 9. The result is 6."

    res = _controller(generator=noisy).answer("Thanks!")
    assert res.verified and not res.abstained and res.answer == "You're welcome!"
    assert res.iterations == 1 and res.attempts == 1 and called == []


# ----------------------------------------------------------------------
# Tools via controller: explicit permissions only
# ----------------------------------------------------------------------
def test_python_and_web_tools_disabled_by_default_and_work_when_allowed():
    plain = _controller()
    py = plain.answer("python: print(6 * 7)")
    assert py.abstained and py.verified and py.stopped_reason == "tool_error"
    assert "not permitted" in py.answer

    py_ok = ToolRegistry(PermissionPolicy(allowed_tools=frozenset({"python"})))
    res = _controller(tools=py_ok).answer("python: print(6 * 7)")
    assert res.verified and not res.abstained and res.task_type == "python"
    assert "42" in res.answer
    # Unsafe code is refused by the sandbox and reported as a safe abstention.
    res_bad = _controller(tools=py_ok).answer("python: import os\nprint(os.getcwd())")
    assert res_bad.abstained and res_bad.verified

    web = plain.answer("Search the web for the capital of France")
    assert web.abstained and web.stopped_reason == "tool_error"

    provider = StaticWebSearchProvider({
        "capital of france": [{
            "title": "France", "url": "https://example.test/france",
            "snippet": "The capital of France is Paris.",
        }]
    })
    web_ok = ToolRegistry(
        PermissionPolicy(allowed_tools=frozenset({"web_search"}), allow_web_search=True),
        web_provider=provider,
    )
    res_web = _controller(tools=web_ok).answer("Search the web for the capital of France")
    assert res_web.verified and not res_web.abstained
    assert "Paris" in res_web.answer and "https://example.test/france" in res_web.answer

    # Uncited / unsupported search result content cannot be turned into an answer.
    provider_fab = StaticWebSearchProvider({
        "capital of france": [{
            "title": "Unrelated", "url": "https://example.test/u",
            "snippet": "Bananas grow in tropical climates around the world.",
        }]
    })
    web_fab = ToolRegistry(
        PermissionPolicy(allowed_tools=frozenset({"web_search"}), allow_web_search=True),
        web_provider=provider_fab,
    )
    res_fab = _controller(tools=web_fab).answer("Search the web for the capital of France")
    assert res_fab.abstained and res_fab.verified and res_fab.stopped_reason == "verification_failed"


def test_retrieval_evaluation_is_independent_of_lm_and_contradiction_aware():
    store = build_fixture_memory_store()
    result = evaluate_retrieval(store)
    assert result["accuracy"] == 1.0 and result["cases"] == 10
    rows = {r["query"]: r for r in result["rows"]}
    conflict = rows["What is the capital of Freedonia?"]
    assert conflict["contradiction_flag"] is True
    assert conflict["ok"] is True
    unknown = rows["What is the capital of Atlantis?"]
    assert unknown["got"] is None and unknown["coverage"] == 0.0
    # Contradictory pair is excluded for the strict caller -> no eligible Freedonia evidence at all.
    result_excl = evaluate_retrieval(store, exclude_contradictions=True)
    assert result_excl["accuracy"] == 1.0
    strict_conflict = result_excl["rows"][9]
    assert strict_conflict["got"] is None and strict_conflict["contradiction_flag"] is None
