"""Tests for data preparation, leakage checks, trainer, checkpoints, resume,
scheduler, gradient accumulation and generation determinism."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
import torch

from novabrain_x import ModelConfig, NovaBrainX
from novabrain_x.config import TrainConfig, load_config, save_configs
from novabrain_x.generation import GenerationConfig, generate
from novabrain_x.tokenizer import BPETokenizer, ByteTokenizer, load_tokenizer
from novabrain_x.training.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    load_model_from_checkpoint,
    load_training_state,
    save_checkpoint,
)
from novabrain_x.training.data import (
    PackedTokenData,
    check_leakage,
    deduplicate_and_split,
    pad_collate,
    prepare_packed_dataset,
    read_jsonl_docs,
    split_stats,
)
from novabrain_x.training.trainer import (
    Trainer,
    build_optimizer,
    build_scheduler,
    lr_multiplier,
    resolve_device,
    resolve_mixed_precision,
)


def _tiny_byte_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=260, d_model=16, n_blocks=2, ffn_hidden=32, conv_kernel=3, dilations=(1, 2),
        state_decay_rank=4, refine_hidden=24, reasoning_steps=2, max_reasoning_steps=3,
        memory_dim=8, max_position_embeddings=64,
    )


def _tiny_train_cfg(data_dir: Path, out_dir: Path, max_steps: int, **overrides) -> TrainConfig:
    base = dict(
        data_dir=str(data_dir), seq_len=16, batch_size=2, grad_accum_steps=2, max_steps=max_steps,
        lr=0.002, min_lr_ratio=0.1, weight_decay=0.01, warmup_steps=2, scheduler="cosine",
        mixed_precision="none", device="cpu", seed=42, eval_interval=2, eval_batches=2,
        log_interval=1, save_interval=2, out_dir=str(out_dir), resume="", num_threads=1,
    )
    base.update(overrides)
    return TrainConfig(**base)


# ----------------------------------------------------------------------
# Tokenizer + data
# ----------------------------------------------------------------------
def test_byte_tokenizer_roundtrip_and_save_reload(tmp_path):
    tok = ByteTokenizer()
    text = "Hello, 世界! café\n\t42 — done."
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids) == text
    path = tmp_path / "byte.json"
    tok.save(path)
    loaded = load_tokenizer(path)
    assert loaded.vocab_size == 260
    assert loaded.decode(loaded.encode(text)) == text


def test_bpe_tokenizer_train_save_reload_and_roundtrip(tmp_path):
    texts = ["the quick brown fox jumps over the lazy dog " * 30 + str(i) for i in range(40)]
    tok = BPETokenizer.train(texts, vocab_size=320, min_frequency=2)
    assert 260 <= tok.vocab_size <= 320
    text = "the quick brown fox"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == 1 and ids[-1] == 2
    assert tok.decode(ids, skip_special_tokens=True) == text
    path = tmp_path / "bpe.json"
    tok.save(path)
    loaded = load_tokenizer(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(text) == tok.encode(text)
    with pytest.raises(ValueError):
        BPETokenizer.train(texts, vocab_size=100)


def test_pad_collate_right_pads_and_shifts_labels():
    inputs, labels = pad_collate([[5, 6, 7], [8, 9]], pad_id=0, ignore_index=-100)
    # A sequence of length n contributes n-1 shifted (input, label) positions.
    assert inputs.tolist() == [[5, 6], [8, 0]]
    assert labels.tolist() == [[6, 7], [9, -100]]
    assert inputs.dtype == torch.long


def test_dedup_split_is_document_level_deterministic_and_leak_free(tmp_path):
    docs = []
    for i in range(80):
        docs.append({"id": f"d{i}", "text": f"Document number {i}: unique content token_{i} " + ("filler " * (i % 9 + 3))})
    docs.append({"id": "dup", "text": "  DOCUMENT NUMBER 3: unique content token_3   " + ("filler " * 6) + " "})
    split_a = deduplicate_and_split(docs, val_fraction=0.2, test_fraction=0.1, seed=5)
    split_b = deduplicate_and_split(docs, val_fraction=0.2, test_fraction=0.1, seed=5)
    assert split_a.duplicates_removed == 1
    assert [d["id"] for d in split_a.train] == [d["id"] for d in split_b.train]
    assert [d["id"] for d in split_a.val] == [d["id"] for d in split_b.val]
    assert split_a.leakage_report["ok"]
    ids_train = {d["id"] for d in split_a.train}
    ids_val = {d["id"] for d in split_a.val}
    ids_test = {d["id"] for d in split_a.test}
    assert not (ids_train & ids_val) and not (ids_train & ids_test) and not (ids_val & ids_test)
    assert ids_train | ids_val | ids_test == {d["id"] for d in docs} - {"dup"}


def test_leakage_checks_detect_exact_and_containment(tmp_path):
    train = [{"id": "t", "text": "The capital of France is Paris and this sentence is long enough to contain things."}]
    val_dup = [{"id": "v", "text": "  the capital of france is paris and this sentence is long enough to contain things. "}]
    report = check_leakage(train, val_dup, [])
    assert not report["ok"] and report["exact_overlap"]["train__val"] == 1
    val_contained = [{"id": "v2", "text": "The capital of France is Paris and this sentence is long enough"}]
    report2 = check_leakage(train, val_contained, [])
    assert report2["ok"]  # no exact normalized duplicate
    assert report2["containment_in_train"] == ["val:v2"]
    with pytest.raises(ValueError):
        prepare_packed_dataset(train, val_dup, ByteTokenizer(), tmp_path / "bad")


def test_packed_dataset_manifest_sampling_determinism_and_hash_guard(tiny_packed_data, tmp_path):
    data = PackedTokenData(tiny_packed_data, split="train")
    assert data.manifest["format"] == "novabrain_x.packed.v1"
    assert data.manifest["leakage"]["ok"]
    assert data.manifest["vocab_size"] == 260
    stats = split_stats(tiny_packed_data)
    assert stats["splits"]["train"]["documents"] > 0 and stats["splits"]["val"]["documents"] > 0
    inp1, lab1 = data.batch_tensors(3, 2, 12, seed=99)
    inp2, lab2 = data.batch_tensors(3, 2, 12, seed=99)
    inp3, _ = data.batch_tensors(4, 2, 12, seed=99)
    assert inp1.shape == (2, 12) and lab1.shape == (2, 12)
    assert torch.equal(inp1, inp2) and torch.equal(lab1, lab2)
    assert not torch.equal(inp1, inp3)
    # Windows are built from contiguous spans: for any row where the label is
    # not ignored, feeding the window through a fresh model must reproduce the
    # same next token; verified structurally via the manifest span boundaries.
    spans = data.manifest["splits"]["train"]["spans"]
    assert all(0 <= s["start"] and s["end"] <= len(data) for s in spans)
    # Tampering is detected.
    copy_dir = tmp_path / "tampered"
    shutil.copytree(tiny_packed_data, copy_dir)
    bin_path = copy_dir / "val.bin"
    with bin_path.open("ab") as fh:
        fh.write(b"\x01\x00\x00\x00")
    with pytest.raises(ValueError, match="hash mismatch"):
        PackedTokenData(copy_dir, split="val")


def test_read_jsonl_accepts_multiple_shapes(tmp_path):
    p = tmp_path / "docs.jsonl"
    p.write_text(
        json.dumps({"text": "one"}) + "\n\n" + json.dumps({"story": "two"}) + "\n"
        + json.dumps({"prompt": "q", "response": "a"}) + "\n",
        encoding="utf-8",
    )
    docs = read_jsonl_docs(p)
    assert [d["text"] for d in docs] == ["one", "two", "q\na"]


# ----------------------------------------------------------------------
# Checkpoint round trip
# ----------------------------------------------------------------------
def test_checkpoint_roundtrip_model_optimizer_scheduler_rng(tmp_path, tiny_packed_data):
    model_cfg = _tiny_byte_cfg()
    train_cfg = _tiny_train_cfg(tiny_packed_data, tmp_path / "run", max_steps=4)
    torch.manual_seed(0)
    model = NovaBrainX(model_cfg)
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    # make one real optimisation step so optimizer state is non-empty
    ids = torch.randint(4, 260, (2, 8))
    out = model(ids, labels=ids)
    out.loss.backward()
    optimizer.step()
    scheduler.step()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ckpt_path = tmp_path / "run" / "checkpoint.pt"
    save_checkpoint(
        ckpt_path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        step=1, model_config=model_cfg, train_config=train_cfg.to_dict(), metrics={"best_val_loss": 1.5},
    )
    assert ckpt_path.exists()
    assert not list(ckpt_path.parent.glob(".*tmp*"))
    payload = load_checkpoint(ckpt_path)
    assert payload["step"] == 1
    assert payload["format"] == "novabrain_x.ckpt.v1"
    assert payload["model_config"] == model_cfg.to_dict()
    assert payload["metrics"]["best_val_loss"] == 1.5
    assert "rng" in payload and payload["rng"]["torch"] is not None

    model.eval()
    with torch.no_grad():
        expected_logits = model(ids).logits
    loaded, loaded_payload = load_model_from_checkpoint(ckpt_path)
    with torch.no_grad():
        actual_logits = loaded(ids).logits
    assert torch.allclose(expected_logits, actual_logits, atol=1e-7)
    assert loaded_payload["step"] == 1

    model2 = NovaBrainX(model_cfg)
    optimizer2 = build_optimizer(model2, train_cfg)
    scheduler2 = build_scheduler(optimizer2, train_cfg)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    payload2 = load_training_state(
        ckpt_path, model=model2, optimizer=optimizer2, scheduler=scheduler2, scaler=scaler2, map_location="cpu"
    )
    assert payload2["step"] == 1
    model2.eval()
    with torch.no_grad():
        assert torch.allclose(model2(ids).logits, actual_logits, atol=1e-7)
    assert len(optimizer2.state) == len(optimizer.state) and len(optimizer2.state) > 0
    assert scheduler2.state_dict()["last_epoch"] == scheduler.state_dict()["last_epoch"]
    assert scheduler2.get_last_lr() == pytest.approx(scheduler.get_last_lr())

    # Mismatched architecture is refused.
    other_cfg = _tiny_byte_cfg()
    other_cfg.d_model = 24
    other_cfg.vocab_size = 260
    other_model = NovaBrainX(other_cfg)
    other_opt = build_optimizer(other_model, train_cfg)
    other_sched = build_scheduler(other_opt, train_cfg)
    with pytest.raises(ValueError, match="does not match"):
        load_training_state(
            ckpt_path, model=other_model, optimizer=other_opt, scheduler=other_sched, scaler=scaler2
        )


# ----------------------------------------------------------------------
# Scheduler / device / precision
# ----------------------------------------------------------------------
def test_lr_schedule_warmup_plateau_and_final_value():
    assert lr_multiplier(0, max_steps=10, warmup_steps=2, min_lr_ratio=0.1, scheduler="cosine") == pytest.approx(0.5)
    assert lr_multiplier(1, max_steps=10, warmup_steps=2, min_lr_ratio=0.1, scheduler="cosine") == pytest.approx(1.0)
    assert lr_multiplier(9, max_steps=10, warmup_steps=2, min_lr_ratio=0.1, scheduler="cosine") == pytest.approx(0.1)
    assert lr_multiplier(9, max_steps=10, warmup_steps=2, min_lr_ratio=0.1, scheduler="linear") == pytest.approx(0.1)
    assert lr_multiplier(9, max_steps=10, warmup_steps=2, min_lr_ratio=0.1, scheduler="constant") == pytest.approx(1.0)
    # after warmup, cosine decreases monotonically
    values = [lr_multiplier(s, 20, 3, 0.0, "cosine") for s in range(3, 20)]
    assert all(a >= b - 1e-12 for a, b in zip(values, values[1:]))


def test_mixed_precision_is_cuda_only_and_device_resolution():
    cpu = torch.device("cpu")
    assert resolve_mixed_precision(cpu, "none") == ("none", None)
    for requested in ("auto", "bf16", "fp16"):
        with pytest.raises(ValueError, match="requires CUDA"):
            resolve_mixed_precision(cpu, requested)
    assert resolve_device("cpu").type == "cpu"
    if torch.cuda.is_available():
        assert resolve_device("auto").type == "cuda"
        precision, dtype = resolve_mixed_precision(torch.device("cuda"), "auto")
        assert precision in ("bf16", "fp16") and dtype in (torch.bfloat16, torch.float16)
    else:
        assert resolve_device("auto").type == "cpu"
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


def test_train_config_validation_and_yaml_roundtrip(tmp_path):
    model_cfg, train_cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "tiny_test.yaml")
    out = tmp_path / "cfg.yaml"
    save_configs(out, model_cfg, train_cfg)
    model_cfg2, train_cfg2 = load_config(out)
    assert model_cfg2.to_dict() == model_cfg.to_dict()
    assert train_cfg2.to_dict() == train_cfg.to_dict()
    assert all(w == 0.0 for w in model_cfg2.aux_weights.values())
    with pytest.raises(ValueError):
        TrainConfig(seq_len=1)
    with pytest.raises(ValueError):
        TrainConfig(mixed_precision="fp32")
    with pytest.raises(ValueError):
        TrainConfig(aux_weights={"unknown": 1.0})
    with pytest.raises(TypeError):
        ModelConfig(unknown_hyperparameter=1)
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  d_model: 16\ntraining: {}\nextra: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)


# ----------------------------------------------------------------------
# Gradient accumulation equivalence + tiny trainer + resume
# ----------------------------------------------------------------------
def test_gradient_accumulation_matches_full_batch():
    torch.manual_seed(21)
    cfg = _tiny_byte_cfg()
    base = NovaBrainX(cfg)
    other = NovaBrainX(cfg)
    other.load_state_dict(base.state_dict())
    ids = torch.randint(4, 260, (2, 9))
    labels = ids.clone()
    base.train()
    other.train()
    out_full = base(ids, labels=labels)
    out_full.loss.backward()
    out_a = other(ids[:1], labels=labels[:1])
    out_b = other(ids[1:], labels=labels[1:])
    ((out_a.loss + out_b.loss) / 2.0).backward()
    for (name, p1), (_, p2) in zip(base.named_parameters(), other.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, name
            continue
        assert p2.grad is not None, name
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), name


def test_trainer_trains_finite_saves_checkpoints_and_evaluates(tmp_path, tiny_packed_data):
    model_cfg = _tiny_byte_cfg()
    out_dir = tmp_path / "run"
    cfg = _tiny_train_cfg(tiny_packed_data, out_dir, max_steps=4, eval_interval=2, log_interval=1)
    trainer = Trainer(model_cfg, cfg, verbose=False)
    summary = trainer.train()
    assert summary["start_step"] == 0 and summary["final_step"] == 4
    assert len(summary["new_entries"]) >= 1
    for entry in summary["new_entries"]:
        assert entry["train_loss"] is not None and torch.isfinite(torch.tensor(entry["train_loss"]))
        assert entry["grad_norm"] is not None and torch.isfinite(torch.tensor(entry["grad_norm"]))
        assert entry["tokens_seen"] > 0
    for name in ("latest.pt", "best.pt", "final.pt"):
        assert (out_dir / name).exists(), name
    metrics_lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert any("val_loss" in row for row in metrics_lines)
    assert all(row["train_loss"] is not None for row in metrics_lines)
    ckpt = load_checkpoint(out_dir / "final.pt")
    assert ckpt["step"] == 4
    # Evaluation after training works and returns finite metrics.
    val = trainer.evaluate()
    assert math.isfinite(val["loss"]) and val["tokens"] > 0


def test_trainer_resume_is_equivalent_to_uninterrupted_run(tmp_path, tiny_packed_data):
    model_cfg = _tiny_byte_cfg()
    common = dict(eval_interval=2, eval_batches=2, log_interval=1, save_interval=2, warmup_steps=2)
    uninterrupted_dir = tmp_path / "uninterrupted"
    resumed_dir = tmp_path / "resumed"
    cfg_full = _tiny_train_cfg(tiny_packed_data, uninterrupted_dir, max_steps=4, **common)
    Trainer(model_cfg, cfg_full, verbose=False).train()

    cfg_part = _tiny_train_cfg(tiny_packed_data, resumed_dir, max_steps=2, **common)
    first = Trainer(model_cfg, cfg_part, verbose=False).train()
    assert first["final_step"] == 2
    assert (resumed_dir / "latest.pt").exists()

    cfg_cont = _tiny_train_cfg(tiny_packed_data, resumed_dir, max_steps=4, resume="auto", **common)
    second = Trainer(model_cfg, cfg_cont, verbose=False).train()
    assert second["start_step"] == 2 and second["final_step"] == 4
    assert second["resumed_from"] is not None
    assert len(second["new_entries"]) >= 2  # only steps 3 and 4 are new
    assert all(entry["step"] > 2 for entry in second["new_entries"])

    ckpt_full = load_checkpoint(uninterrupted_dir / "final.pt")
    ckpt_resumed = load_checkpoint(resumed_dir / "final.pt")
    assert ckpt_resumed["step"] == ckpt_full["step"] == 4
    model_full, _ = load_model_from_checkpoint(uninterrupted_dir / "final.pt")
    model_resumed, _ = load_model_from_checkpoint(resumed_dir / "final.pt")
    for (name, p1), (_, p2) in zip(model_full.named_parameters(), model_resumed.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-5), f"resume diverged for {name}"
    # Optimizer moments and scheduler step also match.
    for key in ckpt_full["optimizer"]["state"]:
        for field in ("exp_avg", "exp_avg_sq"):
            assert torch.allclose(
                ckpt_full["optimizer"]["state"][key][field],
                ckpt_resumed["optimizer"]["state"][key][field], atol=1e-6, rtol=1e-5,
            )
    assert ckpt_full["scheduler"]["last_epoch"] == ckpt_resumed["scheduler"]["last_epoch"]
    assert ckpt_full["metrics"]["best_val_loss"] == pytest.approx(ckpt_resumed["metrics"]["best_val_loss"], rel=1e-6)


def test_trainer_rejects_vocab_mismatch_and_cpu_amp(tmp_path, tiny_packed_data):
    bad_cfg = _tiny_byte_cfg()
    bad_cfg.vocab_size = 300
    train_cfg = _tiny_train_cfg(tiny_packed_data, tmp_path / "run", max_steps=2)
    with pytest.raises(ValueError, match="vocab_size"):
        Trainer(bad_cfg, train_cfg)
    amp_cfg = _tiny_train_cfg(tiny_packed_data, tmp_path / "run2", max_steps=2, mixed_precision="bf16")
    with pytest.raises(ValueError, match="requires CUDA"):
        Trainer(_tiny_byte_cfg(), amp_cfg)


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------
def test_generation_is_deterministic_and_handles_greedy_and_stop(tiny_model, tiny_cfg):
    tiny_model.eval()
    prompt = torch.tensor([[1, 5, 6, 7]])
    greedy = GenerationConfig(max_new_tokens=8, temperature=0.0, do_sample=False, seed=5)
    out1 = generate(tiny_model, prompt, greedy)
    out2 = generate(tiny_model, prompt, greedy)
    assert torch.equal(out1, out2)
    assert out1.shape == (1, 4 + 8) and (out1[:, :4] == prompt).all()

    sampled = GenerationConfig(max_new_tokens=8, temperature=1.0, top_k=10, top_p=0.95, seed=123)
    s1 = generate(tiny_model, prompt, sampled)
    s2 = generate(tiny_model, prompt, sampled)
    assert torch.equal(s1, s2)
    assert s1.shape[1] <= 12

    # Stop immediately: zeroing the (tied) LM head makes every logit equal, so
    # greedy argmax picks token 0 (the pad/stop id); later positions are padded.
    stop_cfg = GenerationConfig(max_new_tokens=5, temperature=0.0, do_sample=False, stop_token_ids=(0,))
    with torch.no_grad():
        tiny_model.lm_head.weight.zero_()
        out_stop, meta = generate(tiny_model, prompt, stop_cfg, return_metadata=True)
    assert meta["finished"] == [True]
    assert meta["generated_tokens"] == 1
    assert out_stop.shape == (1, 5)
    assert out_stop[0, 4].item() == tiny_cfg.pad_token_id
    assert tiny_model.training is False  # generate restores the previous (eval) mode
    tiny_model.train()
    generate(tiny_model, prompt, stop_cfg)
    assert tiny_model.training is True  # ... and a previous train mode too


def test_generate_with_memory_zero_mask_matches_no_memory(tiny_model, tiny_cfg):
    tiny_model.eval()
    prompt = torch.tensor([[1, 5, 6]])
    cfg = GenerationConfig(max_new_tokens=4, temperature=0.0, do_sample=False, seed=1)
    with torch.no_grad():
        tiny_model.memory_gate.film.weight.normal_(0, 0.1)
    with torch.no_grad():
        base = generate(tiny_model, prompt, cfg)
        with_mem = generate(
            tiny_model, prompt, cfg,
            memory_vectors=torch.randn(1, tiny_cfg.memory_dim), memory_mask=torch.zeros(1),
        )
    assert torch.equal(base, with_mem)
