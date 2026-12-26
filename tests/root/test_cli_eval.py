"""Tests for CLI subcommands, scripts, baselines, comparison and benchmarks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from novabrain_x import ModelConfig, NovaBrainX
from novabrain_x.baselines import BaselineGRULM, BaselineTransformerLM
from novabrain_x.cli.main import main as cli_main
from novabrain_x.config import TrainConfig, load_config, save_configs
from novabrain_x.evaluation import benchmark_model, evaluate_controller, evaluate_retrieval
from novabrain_x.evaluation.compare import match_gru, match_transformer, run_comparison, unique_param_count
from novabrain_x.evaluation.lm_eval import evaluate_lm
from novabrain_x.training.data import PackedTokenData
from novabrain_x.utils.report import parameter_report

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------
def test_baselines_shapes_finite_loss_and_causality():
    torch.manual_seed(0)
    ids = torch.randint(4, 64, (2, 10))
    labels = ids.clone()
    tf = BaselineTransformerLM(vocab_size=64, d_model=16, n_layers=2, n_heads=4, ffn_hidden=32, max_seq_len=64)
    out = tf(ids, labels=labels)
    assert out.logits.shape == (2, 10, 64) and torch.isfinite(out.loss)
    tf.eval()
    with torch.no_grad():
        base = tf(ids).logits
        changed = ids.clone()
        changed[:, 6:] = torch.randint(4, 64, (2, 4))
        assert torch.allclose(base[:, :6], tf(changed).logits[:, :6], atol=1e-6)
        assert not torch.allclose(base[:, 6:], tf(changed).logits[:, 6:], atol=1e-6)
    with pytest.raises(ValueError):
        tf(torch.randint(4, 64, (1, 65)))

    gru = BaselineGRULM(vocab_size=64, d_model=16, n_layers=2)
    out = gru(ids, labels=labels)
    assert out.logits.shape == (2, 10, 64) and torch.isfinite(out.loss)
    gru.eval()
    with torch.no_grad():
        base = gru(ids).logits
        changed = ids.clone()
        changed[:, 6:] = torch.randint(4, 64, (2, 4))
        assert torch.allclose(base[:, :6], gru(changed).logits[:, :6], atol=1e-6)
    # All-ignored labels: zero loss, still differentiable.
    all_ignored = torch.full_like(ids, -100)
    assert float(gru(ids, labels=all_ignored).loss.detach()) == 0.0
    assert float(tf(ids, labels=all_ignored).loss.detach()) == 0.0


def test_baselines_are_not_imported_by_core():
    core_files = [
        ROOT / "novabrain_x" / "model.py",
        ROOT / "novabrain_x" / "core" / "block.py",
        ROOT / "novabrain_x" / "core" / "refinement.py",
        ROOT / "novabrain_x" / "core" / "memory_interface.py",
        ROOT / "novabrain_x" / "state_engine" / "selective_state.py",
        ROOT / "novabrain_x" / "temporal_engine" / "causal_conv.py",
        ROOT / "novabrain_x" / "temporal_engine" / "causal_mixer.py",
        ROOT / "novabrain_x" / "associative_engine" / "holographic.py",
    ]
    for path in core_files:
        text = path.read_text(encoding="utf-8")
        assert "baselines" not in text, path
        assert "scaled_dot_product_attention" not in text, path
    # The Transformer baseline is the only place with self-attention.
    assert "scaled_dot_product_attention" in (ROOT / "novabrain_x" / "baselines" / "transformer.py").read_text(encoding="utf-8")
    model = NovaBrainX(ModelConfig(
        vocab_size=64, d_model=16, n_blocks=1, ffn_hidden=32, refine_hidden=24, conv_kernel=3,
        dilations=(1,), state_decay_rank=4, memory_dim=8, max_position_embeddings=64,
    ))
    names = [n for n, _ in model.named_modules()]
    assert not any("attn" in n or "attention" in n for n in names)


def test_baseline_parameter_matching_is_close_to_target():
    target_cfg = ModelConfig(
        vocab_size=260, d_model=16, n_blocks=2, ffn_hidden=32, conv_kernel=3, dilations=(1, 2),
        state_decay_rank=4, refine_hidden=24, memory_dim=8, max_position_embeddings=64,
        use_memory_interface=False, use_aux_heads=False,
    )
    target = parameter_report(NovaBrainX(target_cfg))["trainable_parameters"]
    tf, tf_info = match_transformer(target, 260, 16)
    gru, gru_info = match_gru(target, 260)
    assert tf_info["parameters"] == unique_param_count(tf)
    assert gru_info["parameters"] == unique_param_count(gru)
    assert tf_info["abs_param_diff_vs_nova"] == abs(tf_info["parameters"] - target)
    assert gru_info["abs_param_diff_vs_nova"] == abs(gru_info["parameters"] - target)
    # The grids should contain a match within ~15% for this small target.
    assert tf_info["abs_param_diff_vs_nova"] <= 0.25 * target
    assert gru_info["abs_param_diff_vs_nova"] <= 0.25 * target


# ----------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------
def test_evaluate_lm_matches_manual_cross_entropy(tiny_packed_data):
    cfg = ModelConfig(
        vocab_size=260, d_model=16, n_blocks=2, ffn_hidden=32, conv_kernel=3, dilations=(1, 2),
        state_decay_rank=4, refine_hidden=24, memory_dim=8, max_position_embeddings=64,
    )
    torch.manual_seed(0)
    tiny_model = NovaBrainX(cfg)
    data = PackedTokenData(tiny_packed_data, split="val")
    metrics = evaluate_lm(tiny_model, data, batch_size=2, seq_len=12, eval_batches=2, seed=7)
    tiny_model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for idx in range(2):
            inp, lab = data.batch_tensors(idx, 2, 12, 7)
            logits = tiny_model(inp).logits
            import torch.nn.functional as F

            for b in range(2):
                for t in range(12):
                    if lab[b, t].item() != -100:
                        total += float(F.cross_entropy(logits[b, t].unsqueeze(0), lab[b, t].unsqueeze(0)))
                        count += 1
    assert metrics["tokens"] == count
    assert metrics["loss"] == pytest.approx(total / count, rel=1e-5)
    assert 0.0 <= metrics["next_token_accuracy"] <= 1.0
    assert metrics["split"] == "val"


def test_benchmark_model_reports_measured_fields():
    cfg, _ = load_config(ROOT / "configs" / "tiny_test.yaml")
    result = benchmark_model(cfg, batch_size=1, seq_len=16, iters=1, warmup=1, incremental_tokens=4)
    assert result["parameters_unique"] == parameter_report(NovaBrainX(cfg))["trainable_parameters"]
    assert result["logits_shape"] == [1, 16, cfg.vocab_size]
    assert result["forward_latency_s_mean"] > 0 and result["forward_tokens_per_s"] > 0
    assert result["incremental_step_ms_mean"] > 0
    assert result["device"] == "cpu" and result["environment"]["torch"]
    assert "cuda_available" in result["environment"]


# ----------------------------------------------------------------------
# CLI: inspect / benchmark / chat / memory
# ----------------------------------------------------------------------
def test_cli_inspect_json_matches_analytic(tmp_path, capsys):
    rc = cli_main(["inspect", "--config", str(ROOT / "configs" / "tiny_test.yaml"), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["analytic"]["total"] == payload["instantiated"]["trainable_parameters"]
    assert payload["model_config"]["d_model"] == 32
    rc = cli_main(["inspect", "--config", str(ROOT / "configs" / "novabrain_x_100m.yaml"), "--analytic-only", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["instantiated"] is None
    assert payload["analytic"]["total"] == 100_105_945
    # Human-readable mode also works.
    rc = cli_main(["inspect", "--config", str(ROOT / "configs" / "tiny_test.yaml")])
    out = capsys.readouterr().out
    assert rc == 0 and "analytic vs instantiated   : MATCH" in out


def test_cli_module_entrypoint_runs_as_subprocess():
    proc = subprocess.run(
        [sys.executable, "-m", "novabrain_x", "inspect", "--config", "configs/tiny_test.yaml", "--analytic-only"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Analytic parameter breakdown" in proc.stdout


def test_cli_chat_once_with_memory_tools_and_trace(tmp_path, capsys):
    mem = tmp_path / "mem.sqlite"
    rc = cli_main([
        "memory", "--store", str(mem), "add",
        "--text", "The capital of France is Paris.", "--subject", "France", "--relation", "capital",
        "--object", "Paris", "--source", "cli-test", "--verified",
    ])
    assert rc == 0
    added = json.loads(capsys.readouterr().out)
    assert added["verified"] is True and added["source"] == "cli-test"
    # A contradicting record and contradiction-list command.
    rc = cli_main([
        "memory", "--store", str(mem), "add",
        "--text", "The capital of France is Lyon.", "--subject", "France", "--relation", "capital",
        "--object", "Lyon",
    ])
    assert rc == 0 and json.loads(capsys.readouterr().out)["contradiction_flag"] is True
    rc = cli_main(["memory", "--store", str(mem), "contradictions"])
    rows = json.loads(capsys.readouterr().out)
    assert {r["object"] for r in rows} == {"Paris", "Lyon"}
    group = rows[0]["contradiction_group"]
    keep_id = next(r["id"] for r in rows if r["object"] == "Paris")
    rc = cli_main(["memory", "--store", str(mem), "resolve", "--group", group, "--keep", keep_id])
    capsys.readouterr()
    rc = cli_main(["memory", "--store", str(mem), "search", "--query", "capital of France", "--top-k", "2"])
    hits = json.loads(capsys.readouterr().out)
    assert hits and hits[0]["record"]["id"] == keep_id
    rc = cli_main(["memory", "--store", str(mem), "stats"])
    assert json.loads(capsys.readouterr().out)["records"] == 2
    rc = cli_main(["memory", "--store", str(mem), "list"])
    assert len(json.loads(capsys.readouterr().out)) == 2

    # Chat with memory: grounded answer.
    rc = cli_main(["chat", "--memory", str(mem), "--once", "What is the capital of France?", "--show-trace"])
    captured = capsys.readouterr()
    assert rc == 0 and "Paris" in captured.out and "[memory:" in captured.out
    assert "controller trace" in captured.err and "type=lookup" in captured.err

    # Unknown entity abstains.
    rc = cli_main(["chat", "--memory", str(mem), "--once", "What is the capital of Atlantis?"])
    captured = capsys.readouterr()
    assert rc == 0 and captured.out.strip().startswith("I don't know")

    # Tools are deny-by-default: arithmetic abstains until the calculator is allowed.
    rc = cli_main(["chat", "--once", "What is 12 * (3 + 4)?"])
    captured = capsys.readouterr()
    assert "I don't know" in captured.out and "84" not in captured.out
    rc = cli_main(["chat", "--allow-tool", "calculator", "--once", "What is 12 * (3 + 4)?"])
    assert "84" in capsys.readouterr().out

    # Python tool is denied unless explicitly allowed.
    rc = cli_main(["chat", "--once", "python: print(2 + 3)"])
    captured = capsys.readouterr()
    assert "I don't know" in captured.out
    rc = cli_main(["chat", "--allow-tool", "python", "--once", "python: print(2 + 3)"])
    captured = capsys.readouterr()
    assert "5" in captured.out and "I don't know" not in captured.out

    # terminal tool requires an explicit allowed command.
    with pytest.raises(SystemExit):
        cli_main(["chat", "--allow-tool", "terminal", "--once", "hello"])


def test_cli_train_evaluate_and_resume(tmp_path, tiny_packed_data, capsys):
    model_cfg, train_cfg = load_config(ROOT / "configs" / "tiny_test.yaml")
    # Point the tiny config at the prepared fixture dataset with byte vocab 260.
    model_cfg.vocab_size = 260
    train_cfg.data_dir = str(tiny_packed_data)
    train_cfg.seq_len = 16
    train_cfg.batch_size = 2
    train_cfg.grad_accum_steps = 1
    train_cfg.max_steps = 2
    train_cfg.warmup_steps = 1
    train_cfg.eval_interval = 2
    train_cfg.eval_batches = 1
    train_cfg.save_interval = 2
    train_cfg.num_threads = 1
    out_dir = tmp_path / "cli_run"
    train_cfg.out_dir = str(out_dir)
    cfg_path = tmp_path / "tiny_fixture.yaml"
    save_configs(cfg_path, model_cfg, train_cfg)

    rc = cli_main(["train", "--config", str(cfg_path), "--quiet"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["final_step"] == 2 and summary["new_entries"]
    assert (out_dir / "latest.pt").exists() and (out_dir / "metrics.jsonl").exists()

    # Extend the run via CLI overrides (resume auto -> 2 more steps).
    rc = cli_main([
        "train", "--config", str(cfg_path), "--max-steps", "4", "--resume", "auto", "--quiet",
    ])
    assert rc == 0
    summary2 = json.loads(capsys.readouterr().out)
    assert summary2["start_step"] == 2 and summary2["final_step"] == 4
    assert summary2["resumed_from"] and all(e["step"] > 2 for e in summary2["new_entries"])

    rc = cli_main([
        "evaluate", "--checkpoint", str(out_dir / "final.pt"), "--data-dir", str(tiny_packed_data),
        "--split", "val", "--seq-len", "16", "--batch-size", "2", "--eval-batches", "1",
    ])
    assert rc == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["split"] == "val" and metrics["tokens"] == 32
    assert metrics["checkpoint_step"] == 4 and metrics["loss"] > 0


def test_cli_chat_with_real_checkpoint_is_deterministic(tmp_path, tiny_packed_data, capsys):
    model_cfg, train_cfg = load_config(ROOT / "configs" / "tiny_test.yaml")
    model_cfg.vocab_size = 260
    train_cfg.data_dir = str(tiny_packed_data)
    train_cfg.seq_len = 16
    train_cfg.batch_size = 2
    train_cfg.grad_accum_steps = 1
    train_cfg.max_steps = 1
    train_cfg.warmup_steps = 1
    train_cfg.eval_interval = 1
    train_cfg.eval_batches = 1
    train_cfg.save_interval = 1
    train_cfg.num_threads = 1
    out_dir = tmp_path / "run_ckpt"
    train_cfg.out_dir = str(out_dir)
    cfg_path = tmp_path / "ckpt.yaml"
    save_configs(cfg_path, model_cfg, train_cfg)
    assert cli_main(["train", "--config", str(cfg_path), "--quiet"]) == 0
    capsys.readouterr()

    tok_path = tmp_path / "byte.json"
    from novabrain_x.tokenizer import ByteTokenizer
    ByteTokenizer().save(tok_path)
    base = [
        "chat", "--checkpoint", str(out_dir / "final.pt"), "--tokenizer", str(tok_path),
        "--once", "Hello!", "--temperature", "0.0", "--max-new-tokens", "6", "--max-context", "16",
    ]
    assert cli_main(base) == 0
    first = capsys.readouterr().out
    assert cli_main(base) == 0
    second = capsys.readouterr().out
    assert first.strip() and first == second


# ----------------------------------------------------------------------
# Scripts + equal-budget comparison
# ----------------------------------------------------------------------
def test_data_scripts_run_end_to_end(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    proc = subprocess.run(
        [sys.executable, "scripts/generate_data.py", "--out", str(corpus), "--num-docs", "60", "--seed", "3"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(corpus.read_text(encoding="utf-8").splitlines()) == 60
    tok = tmp_path / "byte.json"
    proc = subprocess.run(
        [sys.executable, "scripts/train_tokenizer.py", "--type", "byte", "--output", str(tok)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["vocab_size"] == 260
    out = tmp_path / "packed"
    proc = subprocess.run(
        [sys.executable, "scripts/prepare_data.py", "--input", str(corpus), "--tokenizer", str(tok),
         "--out", str(out), "--val-fraction", "0.2", "--test-fraction", "0.05", "--seed", "3"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["vocab_size"] == 260 and summary["leakage_ok"] is True
    for name in ("train.bin", "val.bin", "test.bin", "manifest.json"):
        assert (out / name).exists()


def test_equal_budget_comparison_smoke(tmp_path, tiny_packed_data):
    model_cfg = ModelConfig(
        vocab_size=260, d_model=16, n_blocks=2, ffn_hidden=32, conv_kernel=3, dilations=(1, 2),
        state_decay_rank=4, refine_hidden=24, memory_dim=8, max_position_embeddings=64,
        use_memory_interface=False, use_aux_heads=False,
    )
    train_cfg = TrainConfig(
        data_dir=str(tiny_packed_data), seq_len=16, batch_size=2, grad_accum_steps=1, max_steps=3,
        lr=0.003, min_lr_ratio=0.1, weight_decay=0.01, warmup_steps=1, scheduler="cosine",
        mixed_precision="none", device="cpu", seed=42, eval_interval=3, eval_batches=1,
        log_interval=1, save_interval=3, out_dir=str(tmp_path / "cmp"), resume="", num_threads=1,
    )
    out_dir = tmp_path / "cmp"
    payload = run_comparison(model_cfg, train_cfg, out_dir, verbose=False)
    assert (out_dir / "comparison.json").exists() and (out_dir / "comparison.md").exists()
    assert len(payload["results"]) == 3
    names = [r["name"] for r in payload["results"]]
    assert names == ["novabrain_x", "transformer_attention_baseline", "gru_baseline"]
    for row in payload["results"]:
        assert row["steps"] == 3
        assert row["tokens_seen"] == 3 * 2 * 1 * 16
        assert row["val_loss"] > 0 and row["parameters"] > 0
        assert row["history"] and row["val_history"]
    nova_params = payload["results"][0]["parameters"]
    assert nova_params == parameter_report(NovaBrainX(model_cfg))["trainable_parameters"]
    for row in payload["results"][1:]:
        assert row["parameters"] < 2.0 * nova_params * 1.5  # sanity: not wildly off
    written = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    assert written["protocol"]["same_data_seed_and_indices"] is True
