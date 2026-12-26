"""Tests for external memory, tool permissions/sandboxing and web fixtures."""

from __future__ import annotations

import sys

import pytest

from novabrain_x.memory import HashedNgramEmbedder, SQLiteMemoryStore, lexical_coverage
from novabrain_x.tools import (
    CalculatorTool,
    DuckDuckGoInstantAnswerProvider,
    NullWebSearchProvider,
    PermissionDenied,
    PermissionPolicy,
    PythonSandboxTool,
    StaticWebSearchProvider,
    TerminalTool,
    ToolRegistry,
    WebSearchTool,
    evaluate_expression,
)


# ----------------------------------------------------------------------
# Memory store
# ----------------------------------------------------------------------
def test_memory_add_get_update_delete_and_provenance(tmp_path):
    db = tmp_path / "mem.sqlite"
    store = SQLiteMemoryStore(db, embedding_dim=64)
    rec = store.add(
        "The capital of France is Paris.",
        source="unit-test", source_type="curated", subject="France", relation="capital",
        object="Paris", verified=True, confidence=0.9, metadata={"chapter": 1},
        timestamp="2026-01-02T03:04:05+00:00", record_id="r1",
    )
    assert rec.id == "r1" and rec.verified is True and rec.confidence == 0.9
    assert rec.source == "unit-test" and rec.source_type == "curated"
    assert rec.timestamp == "2026-01-02T03:04:05+00:00"
    assert rec.metadata == {"chapter": 1}
    assert rec.created_at and rec.updated_at
    assert rec.contradiction_flag is False and rec.contradiction_group is None
    assert store.count() == 1
    with pytest.raises(ValueError, match="already exists"):
        store.add("duplicate id", record_id="r1")
    with pytest.raises(ValueError):
        store.add("   ")
    with pytest.raises(ValueError):
        store.add("bad confidence", confidence=1.5)
    # Whitespace-only triples normalise to None (no contradiction detection).
    blank = store.add("x", subject="  ", object="  ", record_id="blank")
    assert blank.subject is None and blank.object is None and blank.relation is None
    assert store.delete("blank") is True

    updated = store.update("r1", text="The capital of France is Paris (updated).", confidence=0.8)
    assert "updated" in updated.text and updated.confidence == 0.8
    assert updated.created_at == rec.created_at
    assert updated.updated_at >= rec.updated_at
    with pytest.raises(KeyError):
        store.update("missing", confidence=0.5)
    with pytest.raises(ValueError):
        store.update("r1", unknown_field=1)
    with pytest.raises(ValueError):
        store.update("r1", confidence=-0.1)

    # Persistence across reopen.
    store.close()
    store = SQLiteMemoryStore(db, embedding_dim=64)
    assert store.get("r1").text.startswith("The capital of France is Paris")
    store.close()
    with SQLiteMemoryStore(db, embedding_dim=64) as reopened:
        assert reopened.delete("r1") is True
        assert reopened.delete("r1") is False
        assert reopened.get("r1") is None
        assert reopened.count() == 0
        assert reopened.list() == []


def test_memory_search_returns_scores_overlap_and_provenance():
    store = SQLiteMemoryStore(":memory:", embedding_dim=64)
    store.add("The capital of France is Paris.", subject="France", relation="capital", object="Paris", verified=True, record_id="fr")
    store.add("The capital of Japan is Tokyo.", subject="Japan", relation="capital", object="Tokyo", verified=True, record_id="jp")
    store.add("William Shakespeare wrote Hamlet.", subject="Hamlet", relation="author", object="William Shakespeare", record_id="ham")
    hits = store.search("What is the capital of France?", top_k=3, prefer_verified=True)
    assert hits and hits[0].id == "fr"
    assert hits[0].score > hits[1].score
    assert 0.0 <= hits[0].lexical_overlap <= 1.0
    payload = hits[0].to_dict()
    assert payload["record"]["source"] and payload["record"]["timestamp"]
    assert "source_type" in payload["record"] and "confidence" in payload["record"]
    assert payload["score"] == pytest.approx(hits[0].score)
    assert store.search("   ") == []
    with pytest.raises(ValueError):
        store.search("q", top_k=0)
    # verified_only filters.
    unverified = store.add("The capital of Freedonia is Fredville.", subject="Freedonia", relation="capital", object="Fredville", verified=False, record_id="fr_u")
    assert all(h.record.verified for h in store.search("capital of Freedonia", verified_only=True))
    # min_score filters.
    assert store.search("capital of France", min_score=0.999999) == []
    assert store.embedding_for("fr").shape == (64,)
    assert store.embedding_for("missing") is None
    mean = store.mean_embedding(["fr", "jp", "missing"])
    assert mean.shape == (64,)
    store.close()


def test_memory_embedding_is_deterministic_and_coverage_is_sane():
    e1 = HashedNgramEmbedder(128)
    e2 = HashedNgramEmbedder(128)
    a = e1.embed("The capital of France is Paris.")
    b = e2.embed("The capital of France is Paris.")
    assert a.shape == (128,)
    assert (a == b).all()
    assert abs(float((a * a).sum()) - 1.0) < 1e-5
    assert lexical_coverage("What is the capital of France?", "The capital of France is Paris.") == 1.0
    assert lexical_coverage("Who wrote Hamlet?", "The capital of France is Paris.") == 0.0
    assert lexical_coverage("Who wrote Hamlet?", "William Shakespeare wrote Hamlet.") == 1.0
    assert lexical_coverage("What is the capital of Atlantis?", "The capital of France is Paris.") == pytest.approx(0.5)
    assert lexical_coverage("", "anything") == 0.0


def test_memory_contradiction_detection_and_resolution():
    store = SQLiteMemoryStore(":memory:", embedding_dim=64)
    a = store.add("The capital of Freedonia is Fredville.", subject="Freedonia", relation="capital", object="Fredville", verified=True, record_id="a")
    assert not a.contradiction_flag
    b = store.add("The capital of Freedonia is Newfred.", subject="Freedonia", relation="capital", object="Newfred", verified=True, record_id="b")
    assert b.contradiction_flag and b.contradiction_group
    a2 = store.get("a")
    assert a2.contradiction_flag is True and a2.contradiction_group == b.contradiction_group
    group = store.find_contradictions("a")
    assert {r.id for r in group} == {"a", "b"}
    # A third record on the same (subject, relation) with a conflicting value
    # joins the same contradiction group.
    c = store.add("The capital of Freedonia is Fredville.", subject="Freedonia", relation="capital", object="Fredville", record_id="c")
    assert c.contradiction_flag is True and c.contradiction_group == b.contradiction_group
    # Repeating the same value on a topic with no conflict is NOT a contradiction.
    x1 = store.add("The river of Freedonia is the Wandle.", subject="Freedonia", relation="river", object="Wandle", record_id="x1")
    x2 = store.add("The river of Freedonia is the Wandle.", subject="Freedonia", relation="river", object="Wandle", record_id="x2")
    assert x1.contradiction_flag is False and x2.contradiction_flag is False
    # A different relation on the same subject is unrelated.
    d = store.add("The currency of Freedonia is the Fredmark.", subject="Freedonia", relation="currency", object="Fredmark", record_id="d")
    assert d.contradiction_flag is False
    # exclude_contradictions hides the flagged records.
    ids = {h.id for h in store.search("capital of Freedonia", top_k=10, exclude_contradictions=True)}
    assert ids.isdisjoint({"a", "b", "c"})
    flagged = {h.id: h.contradiction_flag for h in store.search("capital of Freedonia", top_k=5)}
    assert flagged["a"] is True and flagged["b"] is True and flagged["c"] is True
    # Resolution keeps one record clean; the others stay flagged + annotated.
    kept = store.resolve_contradiction(b.contradiction_group, "b")
    assert kept.id == "b" and kept.contradiction_flag is False and kept.contradiction_group is None
    for rid in ("a", "c"):
        loser = store.get(rid)
        assert loser.contradiction_flag is True
        assert loser.metadata.get("resolved_against") == "b"
    with pytest.raises(ValueError):
        store.resolve_contradiction(b.contradiction_group, "not-in-group")
    stats = store.stats()
    assert stats["records"] == 6 and stats["contradiction_flagged"] == 2 and stats["verified"] == 2
    store.close()


# ----------------------------------------------------------------------
# Calculator
# ----------------------------------------------------------------------
def test_calculator_evaluates_safely_and_rejects_unsafe_input():
    assert evaluate_expression("12 * (3 + 4)") == 84
    assert evaluate_expression("(15/100)*240") == pytest.approx(36.0)
    assert evaluate_expression("sqrt(144) + 2**3") == pytest.approx(20.0)
    assert evaluate_expression("7 // 2") == 3
    assert evaluate_expression("2 ** 10") == 1024
    assert evaluate_expression("2 < 3") is True
    for bad in [
        "__import__('os').system('echo hi')",
        "open('x.txt')",
        "().__class__.__bases__",
        "x + 1",
        "[1,2,3]",
        "lambda: 1",
        "eval('1+1')",
        "2 ** 5000",
        "1 / 0",
        "9" * 600,
        "(" * 300 + "1" + ")" * 300,
        "",
        "sqrt(-1)",
    ]:
        with pytest.raises(Exception):
            evaluate_expression(bad)
    policy = PermissionPolicy.deny_all()
    res = CalculatorTool(policy).run("1+1")
    assert res.ok is False and "permission denied" in res.error
    allowed = PermissionPolicy(allowed_tools=frozenset({"calculator"}))
    ok = CalculatorTool(allowed).run("6*7")
    assert ok.ok is True and ok.output == 42
    bad = CalculatorTool(allowed).run("__import__('os')")
    assert bad.ok is False and "invalid expression" in bad.error


# ----------------------------------------------------------------------
# Permission policy
# ----------------------------------------------------------------------
def test_permission_policy_is_deny_by_default_and_explicit():
    policy = PermissionPolicy.deny_all()
    assert policy.allowed_tools == frozenset() and policy.allowed_terminal_commands == frozenset()
    for name in ("calculator", "python", "terminal", "web_search", "unknown"):
        assert not policy.is_allowed(name)
        with pytest.raises(PermissionDenied):
            policy.require(name)
    with pytest.raises(ValueError, match="allow_web_search"):
        PermissionPolicy(allowed_tools=frozenset({"web_search"}), allow_web_search=False)
    p = PermissionPolicy(allowed_tools=frozenset({"calculator"}), allow_web_search=True)
    assert p.is_allowed("calculator") and not p.is_allowed("python")
    assert p.to_dict()["allowed_tools"] == ["calculator"]
    registry = ToolRegistry()
    for name, kwargs in [
        ("calculator", {"expression": "1+1"}),
        ("python", {"code": "1+1"}),
        ("terminal", {"command": "echo", "args": ["hi"]}),
        ("web_search", {"query": "anything"}),
        ("does_not_exist", {}),
    ]:
        result = registry.call(name, **kwargs)
        assert result.ok is False, name
        assert result.error, name
    # A Python-syntax error must not leak as an uncaught TypeError.
    assert registry.call("calculator", wrong_kwarg=1).ok is False


# ----------------------------------------------------------------------
# Restricted Python tool
# ----------------------------------------------------------------------
def test_python_tool_runs_allowed_code_and_blocks_escapes():
    policy = PermissionPolicy(allowed_tools=frozenset({"python"}))
    tool = PythonSandboxTool(policy, timeout_s=5.0)
    ok = tool.run("x = sum(range(10))\nprint('sum', x)\nx * 2")
    assert ok.ok, ok.error
    assert "sum 45" in ok.output and "result: 90" in ok.output
    ok_math = tool.run("import_ok = 1\nmath.sqrt(81)")
    # importing is forbidden, so reference to math still works (injected), imports do not.
    assert ok_math.ok and "result: 9.0" in ok_math.output
    blocked = [
        "import os\nos.getcwd()",
        "from os import system",
        "open('secret.txt').read()",
        "__import__('os').system('echo pwned')",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('1+1')",
        "exec('x=1')",
        "getattr(1, 'real')",
        "class A:\n    pass",
        "with open('x') as f:\n    pass",
        "try:\n    1/0\nexcept Exception:\n    pass",
        "def _private():\n    return 1",
        "print(1)\nraise ValueError('x')",
        "x = 'a' * 10000000",
        "print('x' * 100001)",
        "print('ab' * 30000)",  # 60k chars exceeds the 20k output cap
    ]
    for code in blocked:
        result = tool.run(code)
        assert result.ok is False, f"escape was not blocked: {code!r} -> {result.output!r}"
    # Timeout is enforced and reported.
    short = PythonSandboxTool(policy, timeout_s=0.4)
    timed = short.run("x = 0\nwhile True:\n    x += 1")
    assert timed.ok is False and "timeout" in timed.error


# ----------------------------------------------------------------------
# Terminal tool (argv-only)
# ----------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific executable allowlist fixture")
def test_terminal_tool_requires_permission_and_allowlist_and_rejects_metachars(tmp_path):
    assert TerminalTool(PermissionPolicy.deny_all()).run("cmd", ["/c", "echo", "hi"]).ok is False
    with_only_tool = PermissionPolicy(allowed_tools=frozenset({"terminal"}), terminal_workdir=str(tmp_path))
    res = TerminalTool(with_only_tool).run("cmd", ["/c", "echo", "hi"])
    assert res.ok is False and "allowed_terminal_commands" in res.error
    policy = PermissionPolicy(
        allowed_tools=frozenset({"terminal"}),
        allowed_terminal_commands=frozenset({"cmd"}),
        terminal_workdir=str(tmp_path),
    )
    tool = TerminalTool(policy, timeout_s=10.0)
    ok = tool.run("cmd", ["/c", "echo", "hello-nova"])
    assert ok.ok, ok.error
    assert "hello-nova" in ok.output
    assert ok.metadata["workdir"] == str(tmp_path)
    # Shell metacharacters are rejected in args and in the executable.
    for args in (["/c", "echo", "hi & whoami"], ["/c", "echo", "hi | more"], ["/c", "echo", "x > out.txt"]):
        bad = tool.run("cmd", args)
        assert bad.ok is False and "metacharacters" in bad.error
    assert tool.run("powershell", ["-Command", "dir"]).ok is False  # not allowlisted
    assert tool.run("cmd; whoami", []).ok is False
    assert tool.run("cmd", "/c echo hi").ok is False  # args must be a list, not a string
    assert tool.run("cmd", ["/c", "echo", {"nested": 1}]).ok is False
    # A non-zero exit code is reported as failure, not hidden.
    fail = tool.run("cmd", ["/c", "exit", "3"])
    assert fail.ok is False and fail.metadata["returncode"] == 3


# ----------------------------------------------------------------------
# Web search providers
# ----------------------------------------------------------------------
def test_web_search_requires_permission_and_fixture_provider_works():
    policy = PermissionPolicy.deny_all()
    tool = WebSearchTool(policy, provider=StaticWebSearchProvider({}))
    denied = tool.run("what is the capital of France?")
    assert denied.ok is False and "permission denied" in denied.error
    allowed = PermissionPolicy(allowed_tools=frozenset({"web_search"}), allow_web_search=True)
    empty = WebSearchTool(allowed, provider=NullWebSearchProvider()).run("anything")
    assert empty.ok is True and empty.output == []
    assert empty.metadata["note"]
    results = StaticWebSearchProvider({
        "capital of france": [{
            "title": "France - Capital", "url": "https://example.test/france",
            "snippet": "The capital of France is Paris, a fact from the fixture.",
        }]
    })
    tool = WebSearchTool(allowed, provider=results)
    hit = tool.run("What is the capital of France?")
    assert hit.ok is True and len(hit.output) == 1
    row = hit.output[0]
    assert row["url"] == "https://example.test/france"
    assert row["retrieved_at"] and hit.metadata["untrusted_external_text"] is True
    assert tool.run("x" * 301).ok is False
    assert isinstance(DuckDuckGoInstantAnswerProvider().name, str)

    class Boom:
        name = "boom"

        def search(self, query, top_k=3):
            raise OSError("network down")

    failed = WebSearchTool(allowed, provider=Boom()).run("hello")
    assert failed.ok is False and "network down" in failed.error
