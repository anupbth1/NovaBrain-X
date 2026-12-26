"""Phase 2 tests: configurable-vocab BPE workflow, licensed dataset ingestion,
provenance-preserving packed data, dataset statistics and vocab checks."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from novabrain_x import ModelConfig
from novabrain_x.config import TrainConfig
from novabrain_x.tokenizer import BPETokenizer, ByteTokenizer, load_tokenizer, tokenizer_file_sha256
from novabrain_x.training.data import (
    check_leakage,
    dataset_statistics,
    deduplicate_and_split,
    prepare_packed_dataset,
    read_jsonl_docs,
    validate_vocab_consistency,
)
from novabrain_x.training.ingest import (
    extract_text,
    ingest_dataset,
    iter_raw_records,
    load_text_documents,
    quality_reject_reason,
)
from novabrain_x.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _diverse_docs(n: int = 100, seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    syllables = [
        "ba", "ke", "lo", "mi", "ran", "sel", "dor", "fa", "ni", "quo", "vel", "mar",
        "shen", "ti", "zen", "pyr", "tor", "vin", "gal", "nor", "ul", "ex", "ob", "ith",
    ]
    places = ["harbor", "market", "library", "garden", "valley", "orchard", "station", "bridge"]

    def word() -> str:
        return "".join(rng.choice(syllables) for _ in range(rng.choice([2, 2, 3])))

    docs = []
    for i in range(n):
        sentences = []
        for _ in range(rng.randint(5, 8)):
            a, b = rng.randint(2, 999), rng.randint(2, 99)
            if rng.random() < 0.2:
                sentences.append(f"Question: What is {a} + {b}? Answer: {a} + {b} = {a + b}.")
            else:
                sentences.append(
                    f"The {word()} {word()} carried a {word()} to the {rng.choice(places)} near {word()}."
                )
        docs.append({"id": f"doc_{i:05d}", "text": " ".join(sentences)})
    return docs


# ----------------------------------------------------------------------
# Tokenizer workflow
# ----------------------------------------------------------------------
def test_bpe_vocab_size_is_configurable_and_deterministic(tmp_path):
    texts = [d["text"] for d in _diverse_docs(80, seed=5)]
    tok_a = BPETokenizer.train(texts, vocab_size=320, min_frequency=2)
    tok_b = BPETokenizer.train(texts, vocab_size=320, min_frequency=2)
    tok_big = BPETokenizer.train(texts, vocab_size=512, min_frequency=2)
    assert 260 <= tok_a.vocab_size <= 320
    assert 260 <= tok_big.vocab_size <= 512
    assert tok_big.vocab_size >= tok_a.vocab_size
    assert tok_a.to_dict() == tok_b.to_dict()  # deterministic given same input order
    text = texts[0][:120]
    ids = tok_a.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == 1 and ids[-1] == 2
    assert tok_a.decode(ids, skip_special_tokens=True) == text
    path = tmp_path / "bpe320.json"
    tok_a.save(path)
    loaded = load_tokenizer(path)
    assert loaded.vocab_size == tok_a.vocab_size
    assert loaded.encode(text) == tok_a.encode(text)
    assert tokenizer_file_sha256(path) == tokenizer_file_sha256(path)


def test_train_tokenizer_cli_split_report_and_determinism(tmp_path):
    _write_jsonl(tmp_path / "corpus.jsonl", _diverse_docs(100, seed=11))

    def run(out: Path, report: Path) -> dict:
        cmd = [
            sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
            "--type", "bpe", "--input", str(tmp_path / "corpus.jsonl"),
            "--output", str(out), "--vocab-size", "320", "--min-frequency", "2",
            "--val-fraction", "0.15", "--test-fraction", "0.05", "--seed", "7",
            "--report", str(report),
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
        assert res.returncode == 0, res.stderr
        return json.loads(report.read_text(encoding="utf-8"))

    r1 = run(tmp_path / "tok1.json", tmp_path / "rep1.json")
    r2 = run(tmp_path / "tok2.json", tmp_path / "rep2.json")
    assert r1["vocab_size"] == r2["vocab_size"] and r1["sha256"] == r2["sha256"]
    assert 260 <= r1["vocab_size"] <= 320
    assert r1["documents_read"] == 100
    assert r1["val_documents_held_out"] > 0 and r1["test_documents_held_out"] > 0
    assert (
        r1["documents_used"] + r1["val_documents_held_out"] + r1["test_documents_held_out"]
        + r1["duplicates_removed"] == 100
    )
    assert r1["leakage_ok"] is True
    assert r1["sha256"] == tokenizer_file_sha256(tmp_path / "tok1.json")
    assert r1["chars_per_token"] is not None and r1["chars_per_token"] > 1.0
    assert load_tokenizer(tmp_path / "tok1.json").vocab_size == r1["vocab_size"]


# ----------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------
def test_quality_filter_reasons_are_explicit():
    good = "The amber otter carried a lantern to the harbor near the old bridge. " * 2
    assert quality_reject_reason(good, min_chars=40) is None
    assert quality_reject_reason("short", min_chars=40) == "too_short"
    assert quality_reject_reason(good, min_chars=40, max_chars=50) == "too_long"
    assert quality_reject_reason("12345 67890 " * 10, min_chars=40) == "low_alpha_ratio"
    assert quality_reject_reason("Valid words here " * 5 + "\x00\x01\x02\x03", min_chars=40) == "nonprintable_ratio"
    assert quality_reject_reason("the same line again and again\n" * 10, min_chars=40) == "repetitive_lines"


def test_ingest_filters_dedups_and_preserves_provenance(tmp_path):
    base = "The amber otter carried a lantern to the harbor near the old bridge. " * 2
    rows = [
        {"id": "a", "text": base, "url": "https://example.org/a"},
        {"id": "a_dup", "text": "  " + base.upper().replace(". ", ".   ") + "  "},
        {"id": "b", "text": "A quiet clockmaker measured every silver kettle in the workshop before sunrise. " * 2},
        {"id": "c", "text": "NovaBrain-X notes that the river garden was bright and calm after the rain. " * 2},
        {"id": "d", "text": "The curious traveler sketched a wooden bridge and counted every lantern along the lane. " * 2},
        {"id": "e", "text": "A gentle heron watched the restless river while the patient fisher repaired a net. " * 2},
        {"id": "f", "text": "The hidden observatory kept a polished compass and a leather notebook near the window. " * 2},
        {"id": "short", "text": "too short"},
        {"id": "nonprint", "text": base + "\x00\x01\x02\x03\x04"},
        {"id": "numeric", "text": "12345 67890 12345 67890 12345 67890 12345 67890 12345 67890 " * 2},
        {"id": "repetitive", "text": "the same line appears again and again forever\n" * 10},
        {"id": "missing", "foo": "bar"},
    ]
    raw = tmp_path / "raw.jsonl"
    _write_jsonl(raw, rows)
    out = tmp_path / "clean.jsonl"
    stats = ingest_dataset(
        [raw], out, license="CC-BY-4.0", source_name="Unit Corpus", min_chars=40,
    )
    assert stats["input_records"] == len(rows)
    assert stats["kept"] == 6
    assert stats["duplicates_removed"] == 1
    assert stats["rejected"] == {
        "too_short": 1, "nonprintable_ratio": 1, "low_alpha_ratio": 1,
        "repetitive_lines": 1, "missing_text": 1,
    }
    assert stats["license"] == "CC-BY-4.0"
    assert stats["sha256"] and stats["total_chars"] > 0
    clean_lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(clean_lines) == 6
    assert clean_lines[0]["original_id"] == "a"
    assert clean_lines[0]["url"] == "https://example.org/a"
    assert all(r["license"] == "CC-BY-4.0" and r["source"] == "Unit Corpus" for r in clean_lines)
    assert all(r["source_file"] == "raw.jsonl" for r in clean_lines)
    assert len({r["id"] for r in clean_lines}) == 6

    docs = read_jsonl_docs(out)
    assert len(docs) == 6
    assert all(d["license"] == "CC-BY-4.0" and d["source"] == "Unit Corpus" for d in docs)
    tok = ByteTokenizer()
    tok_path = tmp_path / "byte.json"
    tok.save(tok_path)
    manifest = prepare_packed_dataset(
        docs[:4], docs[4:5], tok, tmp_path / "packed", test_docs=docs[5:],
        tokenizer_path=tok_path, source=str(out), seed=3,
    )
    assert manifest["leakage"]["ok"] is True
    assert manifest["provenance"]["licenses"] == {"CC-BY-4.0": 6}
    assert manifest["provenance"]["sources"] == {"Unit Corpus": 6}
    assert manifest["splits"]["train"]["chars"] == sum(len(d["text"]) for d in docs[:4])

    with pytest.raises(ValueError, match="license"):
        ingest_dataset([raw], tmp_path / "bad.jsonl", license="", min_chars=40)


def test_ingest_cli_and_text_inputs(tmp_path):
    txt_dir = tmp_path / "books"
    txt_dir.mkdir()
    (txt_dir / "one.txt").write_text(
        "The lantern glowed beside the quiet harbor while the fisher mended a silver net. " * 2,
        encoding="utf-8",
    )
    (txt_dir / "two.txt").write_text(
        "A curious traveler crossed the wooden bridge and counted every bright star above the valley. " * 2,
        encoding="utf-8",
    )
    out = tmp_path / "clean" / "books.jsonl"
    stats_out = tmp_path / "stats.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "ingest_dataset.py"),
        "--input", str(txt_dir), "--out", str(out), "--license", "Public-Domain-US",
        "--source-name", "Unit Books", "--min-chars", "40", "--stats-out", str(stats_out),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    stats = json.loads(stats_out.read_text(encoding="utf-8"))
    assert stats["kept"] == 2 and stats["rejected"] == {}
    docs = load_text_documents([txt_dir], txt_mode="file")
    assert [d["id"] for d in docs] == ["one", "two"]
    # JSON list input and explicit text field are supported too.
    json_path = tmp_path / "records.json"
    json_path.write_text(json.dumps([{"body": "x" * 50}, {"body": "y" * 50}]), encoding="utf-8")
    recs = list(iter_raw_records(json_path))
    assert len(recs) == 2
    assert extract_text(recs[0], "body")[0] == "x" * 50
    assert extract_text({"other": 1})[1] == "missing_text"


# ----------------------------------------------------------------------
# Dataset statistics + vocab checks
# ----------------------------------------------------------------------
def test_dataset_statistics_and_vocab_checks(tmp_path, tiny_packed_data):
    manifest = json.loads((tiny_packed_data / "manifest.json").read_text(encoding="utf-8"))
    stats = dataset_statistics(
        tiny_packed_data, seq_len=16, batch_size=2, grad_accum_steps=2, epochs=2,
        model_vocab_size=260,
    )
    assert stats["leakage_ok"] is True
    for split in ("train", "val", "test"):
        row = stats["splits"][split]
        info = manifest["splits"][split]
        assert row["tokens"] == info["tokens"]
        assert row["documents"] == info["documents"]
        assert row["chars_per_token"] is not None and row["chars_per_token"] > 0
        if row["tokens"] == 0:
            continue
        hist = row["token_histogram"]
        assert hist["out_of_range_tokens"] == 0
        assert 0 < hist["unique_token_ids"] <= 260
        assert hist["entropy_bits_per_token"] > 0
        assert hist["special_token_counts"]["bos"] == info["documents"]
        assert hist["special_token_counts"]["eos"] == info["documents"]
        assert hist["special_token_counts"]["pad"] == 0
        assert hist["special_token_counts"]["unk"] == 0
    assert stats["vocab_check"]["compatible"] is True
    plan = stats["training_plan"]
    assert plan["tokens_per_step"] == 64
    train_tokens = manifest["splits"]["train"]["tokens"]
    assert plan["steps_for_epochs"] == math.ceil(2 * train_tokens / 64)
    assert plan["tokens_for_epochs"] == plan["steps_for_epochs"] * 64

    bad = dataset_statistics(tiny_packed_data, model_vocab_size=300, include_histogram=False)
    assert bad["vocab_check"]["compatible"] is False
    assert any("model vocab 300" in issue for issue in bad["vocab_check"]["issues"])
    check = validate_vocab_consistency(dataset_vocab_size=260, tokenizer_vocab_size=260, model_vocab_size=260)
    assert check["compatible"] and check["issues"] == []
    check2 = validate_vocab_consistency(dataset_vocab_size=260, tokenizer_vocab_size=320)
    assert not check2["compatible"]

    tok = ByteTokenizer()
    tok_path = tmp_path / "byte.json"
    tok.save(tok_path)
    with_tok = dataset_statistics(tiny_packed_data, tokenizer_path=tok_path, include_histogram=False)
    assert with_tok["vocab_check"]["compatible"] is True

    ok_cmd = [
        sys.executable, str(ROOT / "scripts" / "dataset_stats.py"),
        "--data-dir", str(tiny_packed_data), "--model-config", str(ROOT / "configs" / "tiny_test.yaml"),
        "--no-histogram",
    ]
    res = subprocess.run(ok_cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    bad_cfg = tmp_path / "bad_vocab.yaml"
    bad_cfg.write_text("model:\n  vocab_size: 300\ntraining: {}\n", encoding="utf-8")
    bad_cmd = [
        sys.executable, str(ROOT / "scripts" / "dataset_stats.py"),
        "--data-dir", str(tiny_packed_data), "--model-config", str(bad_cfg), "--no-histogram",
    ]
    res2 = subprocess.run(bad_cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res2.returncode == 1
    assert "VOCAB MISMATCH" in res2.stderr


# ----------------------------------------------------------------------
# Configurable vocab end-to-end (tokenizer -> packed data -> training)
# ----------------------------------------------------------------------
def test_configurable_vocab_end_to_end_training(tmp_path):
    docs = _diverse_docs(140, seed=9)
    texts = [d["text"] for d in docs]
    tok = BPETokenizer.train(texts, vocab_size=320, min_frequency=2)
    assert 260 <= tok.vocab_size <= 320
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)
    _write_jsonl(tmp_path / "docs.jsonl", [{"id": d["id"], "text": d["text"], "license": "CC0-1.0", "source": "unit"} for d in docs])
    loaded_docs = read_jsonl_docs(tmp_path / "docs.jsonl")
    split = deduplicate_and_split(loaded_docs, val_fraction=0.2, test_fraction=0.05, seed=5)
    assert split.val and split.test
    data_dir = tmp_path / "packed"
    manifest = prepare_packed_dataset(
        split.train, split.val, tok, data_dir, test_docs=split.test,
        tokenizer_path=tok_path, source="unit", seed=5,
    )
    assert manifest["vocab_size"] == tok.vocab_size
    assert manifest["leakage"]["ok"] is True
    stats = dataset_statistics(data_dir, tokenizer_path=tok_path, model_vocab_size=tok.vocab_size)
    assert stats["vocab_check"]["compatible"] is True
    kept_docs = len(split.train) + len(split.val) + len(split.test)
    assert stats["provenance"]["licenses"] == {"CC0-1.0": kept_docs}

    model_cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=16, n_blocks=2, ffn_hidden=32, conv_kernel=3,
        dilations=(1, 2), state_decay_rank=4, refine_hidden=24, reasoning_steps=2,
        max_reasoning_steps=3, memory_dim=8, max_position_embeddings=64,
    )
    out_dir = tmp_path / "run"
    train_cfg = TrainConfig(
        data_dir=str(data_dir), seq_len=16, batch_size=2, grad_accum_steps=1, max_steps=2,
        lr=0.002, min_lr_ratio=0.1, weight_decay=0.01, warmup_steps=1, scheduler="cosine",
        mixed_precision="none", device="cpu", seed=42, eval_interval=1, eval_batches=1,
        log_interval=1, save_interval=2, out_dir=str(out_dir), resume="", num_threads=1,
    )
    summary = Trainer(model_cfg, train_cfg, verbose=False).train()
    assert summary["final_step"] == 2
    assert (out_dir / "final.pt").exists()
    assert all(math.isfinite(entry["train_loss"]) for entry in summary["new_entries"])


# ----------------------------------------------------------------------
# Scalable containment leakage check
# ----------------------------------------------------------------------
def test_indexed_containment_leakage_is_exact_and_reports_stats():
    train = [
        {"id": "t0", "text": "The ancient harbor contained a polished brass compass near the eastern gate. " * 2},
        {"id": "t1", "text": "A quiet clockmaker measured every silver kettle in the workshop before sunrise. " * 2},
        {"id": "t2", "text": "The amber otter carried a lantern across the wooden bridge after the rain stopped. " * 2},
    ]
    # Full containment of a held-out document inside a training document.
    contained = {"id": "v0", "text": "a polished brass compass near the eastern gate. The ancient harbor contained"}
    # Shares many words with training docs but is not a substring of any one.
    not_contained = {"id": "v1", "text": "The ancient harbor contained a quiet clockmaker and an amber otter near the bridge."}
    # Contains unique tokens owned by two different train docs -> impossible to be contained.
    conflicting = {"id": "v2", "text": "The ancient harbor contained a polished brass compass. A quiet clockmaker measured every silver kettle."}
    report = check_leakage(train, [contained, not_contained, conflicting], [])
    assert report["ok"] is True
    assert report["exact_overlap_total"] == 0
    assert report["containment_in_train"] == ["val:v0"]
    assert report["containment_in_train_count"] == 1
    stats = report["containment_stats"]
    assert stats["checked_documents"] == 3
    assert stats["flagged_documents"] == 1
    assert stats["truncated"] is False

    # Exact duplicate remains fatal.
    dup = {"id": "d0", "text": "  " + train[0]["text"].upper() + " "}
    dup_report = check_leakage(train, [dup], [])
    assert dup_report["ok"] is False and dup_report["exact_overlap"]["train__val"] == 1


# ----------------------------------------------------------------------
# Wikipedia dump extraction (clean plain text + provenance + rejection)
# ----------------------------------------------------------------------
def _xml_page(title: str, ns: int, page_id: int, wikitext: str | None = None,
              revision_id: int = 1000, redirect: str | None = None) -> str:
    from xml.sax.saxutils import escape

    redirect_tag = f'<redirect title="{escape(redirect)}" />' if redirect is not None else ""
    revision = ""
    if wikitext is not None:
        revision = (
            f"<revision><id>{revision_id}</id><timestamp>2026-01-02T03:04:05Z</timestamp>"
            f'<text bytes="{len(wikitext.encode("utf-8"))}">{escape(wikitext)}</text></revision>'
        )
    return (
        f"<page><title>{escape(title)}</title><ns>{ns}</ns><id>{page_id}</id>{redirect_tag}"
        f"{revision}</page>"
    )


def test_extract_wikipedia_cleans_text_preserves_provenance_and_filters(tmp_path):
    pytest.importorskip("mwparserfromhell")
    good_wikitext = (
        "{{Infobox person|name=Ada|born=1815}}\n"
        "'''Ada Lovelace''' was an [[English people|English]] [[mathematician]] and writer.<ref name=\"a\">Reference text only.</ref>\n"
        "She worked with [[Charles Babbage]] on the [[Analytical Engine]] and wrote the first algorithm.\n"
        "== Early life ==\n"
        "She was born in [[London]] and studied mathematics and science with private tutors.\n"
        "{| class=\"wikitable\"\n|-\n! Header !! Other\n|-\n| cell || cell2\n|}\n"
        "* item one\n* item two\n"
        "[[File:Example.jpg|thumb|Caption should not appear]]\n"
        "{{convert|5|km|mi}}\n"
        "|2009/10||33||18\n"
        "|- bgcolor=#cccccc\n"
        "[[Category:Mathematicians]]\n"
        "[[de:Ada Lovelace]]\n"
        "== Other websites ==\n"
        "* [https://example.org Example site]\n"
    )
    pages = [
        _xml_page("Ada Lovelace", 0, 100, good_wikitext, revision_id=1000),
        _xml_page("Talk page", 4, 101, "This is a talk page with plenty of words " * 10),
        _xml_page("Redirected", 0, 102, "#REDIRECT [[Ada Lovelace]]", redirect="Ada Lovelace"),
        _xml_page("Ada (disambiguation)", 0, 103, "{{disambiguation}}\nAda may refer to several things. " * 5),
        _xml_page("Stub", 0, 104, "Short article."),
        _xml_page("Malformed", 0, 105, "{{Infobox unclosed\n" + "Some prose that is long enough to keep. " * 6),
        _xml_page("Cyrillic", 0, 106, "Это довольно длинный текст на русском языке без латинских букв. " * 4),
        _xml_page("Broken link", 0, 107, "Some prose [[unclosed link and " + "More words appear in this paragraph. " * 5),
    ]
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" version="0.11" xml:lang="en">'
        "<siteinfo><dbname>simplewiki</dbname><base>https://simple.wikipedia.org/wiki/Main_Page</base>"
        "<generator>MediaWiki test</generator><case>first-letter</case></siteinfo>"
        + "".join(pages) + "</mediawiki>"
    )
    dump = tmp_path / "tiny_dump.xml"
    dump.write_text(xml, encoding="utf-8")
    out = tmp_path / "extracted.jsonl"
    stats_out = tmp_path / "extract_stats.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "extract_wikipedia.py"),
        "--dump", str(dump), "--out", str(out), "--stats-out", str(stats_out),
        "--min-chars", "100", "--source-url", "https://example.invalid/dump.xml",
        "--license", "CC-BY-SA-4.0 OR GFDL-1.3-or-later",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    stats = json.loads(stats_out.read_text(encoding="utf-8"))
    assert stats["pages_scanned"] == 8 and stats["ns0_pages"] == 7
    assert stats["kept"] == 1
    skipped = stats["skipped"]
    assert skipped["non_main_namespace"] == 1
    assert skipped["redirect"] == 1
    assert skipped["disambiguation"] == 1
    assert skipped["too_short"] == 1
    assert skipped["residual_markup"] == 2
    assert skipped["non_latin_script"] == 1
    assert stats["clean_to_wikitext_char_ratio"] > 0.2
    assert stats["siteinfo"]["dbname"] == "simplewiki"
    assert len(stats["output_sha256"]) == 64

    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 1
    rec = records[0]
    assert rec["id"] == "simplewiki_100" and rec["page_id"] == 100
    assert rec["revision_id"] == 1000 and rec["revision_timestamp"] == "2026-01-02T03:04:05Z"
    assert rec["title"] == "Ada Lovelace"
    assert rec["url"].startswith("https://simple.wikipedia.org/wiki/Ada")
    assert rec["source_url"] == "https://example.invalid/dump.xml"
    assert rec["license"] == "CC-BY-SA-4.0 OR GFDL-1.3-or-later"
    text = rec["text"]
    for expected in ("Ada Lovelace was an English mathematician and writer.", "Early life",
                     "She was born in London", "item one", "item two"):
        assert expected in text
    for forbidden in ("Infobox", "Reference text only", "Header", "cell2", "thumb", "Caption",
                      "convert", "Category:", "de:Ada", "Other websites", "Example site",
                      "2009/10", "33||18", "bgcolor", "{{", "}}", "[[", "]]", "<ref"):
        assert forbidden not in text
    assert "\nEarly life\n" in text


# ----------------------------------------------------------------------
# Token n-gram containment check on packed shards
# ----------------------------------------------------------------------
def test_packed_token_ngram_leakage_flags_copied_passage(tmp_path):
    shared = (
        "The quiet harbor held a polished brass compass beside the eastern gate while the morning tide "
        "rolled slowly over the dark stones and gulls circled above the wooden pier. "
    )
    train_doc = {"id": "train_a", "title": "A", "text": shared + "A separate unique closing sentence about lanterns. " * 3}
    other_train = {"id": "train_b", "title": "B", "text": "A clockmaker measured every silver kettle before sunrise in the workshop. " * 4}
    val_doc = {"id": "val_copy", "title": "Copied", "text": shared + "A different ending sentence about a winter garden."}
    clean_val = {"id": "val_clean", "title": "Clean", "text": "An amber otter crossed the wooden bridge after the summer rain stopped. " * 4}
    tok = ByteTokenizer()
    out_dir = tmp_path / "packed"
    manifest = prepare_packed_dataset(
        [train_doc, other_train], [val_doc, clean_val], tok, out_dir, seed=11,
    )
    assert manifest["leakage"]["ok"]
    report_path = tmp_path / "ngram.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "check_packed_leakage.py"),
        "--data-dir", str(out_dir), "--out", str(report_path), "--ngram", "8", "--threshold", "0.4",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    val_report = report["splits"]["val"]
    assert val_report["documents_checked"] == 2
    assert val_report["documents_flagged_at_threshold"] >= 1
    flagged_ids = [row["id"] for row in val_report["flagged_documents"]]
    assert "val_copy" in flagged_ids
    assert "val_clean" not in flagged_ids
    top = val_report["flagged_documents"][0]
    assert top["coverage"] >= 0.4
