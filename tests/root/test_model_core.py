"""Tests for the NovaBrain-X neural core: shapes, causality, state, gradients,
parameter accounting, refiner halting, auxiliary objectives and constraints."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from novabrain_x import ModelConfig, NovaBrainX
from novabrain_x.associative_engine import HolographicBindingEngine
from novabrain_x.config import AUX_NAMES, load_config
from novabrain_x.core.memory_interface import MemoryFusionGate
from novabrain_x.core.refinement import LatentRefiner
from novabrain_x.core.scan import linear_recurrence_scan
from novabrain_x.state_engine import StateUpdateEngine
from novabrain_x.temporal_engine import CausalConv1d, MultiDilationCausalMixer
from novabrain_x.utils.report import analytic_parameter_counts, parameter_report

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------
# Shapes, finiteness, causality
# ----------------------------------------------------------------------
def test_shapes_and_finite_loss(tiny_model, tiny_cfg):
    torch.manual_seed(1)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 11))
    labels = ids.clone()
    labels[:, -1] = -100
    out = tiny_model(ids, labels=labels)
    assert out.logits.shape == (2, 11, tiny_cfg.vocab_size)
    assert torch.isfinite(out.logits).all()
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.lm_loss is not None and torch.isfinite(out.lm_loss)
    assert out.ponder_cost is not None
    assert 0.5 <= float(out.ponder_cost.detach()) <= 1.0  # train_steps=2 => expected steps / 2 in [0.5, 1]


def test_all_ignored_labels_give_zero_lm_loss(tiny_model, tiny_cfg):
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 5))
    labels = torch.full_like(ids, -100)
    out = tiny_model(ids, labels=labels)
    assert float(out.lm_loss.detach()) == 0.0
    assert float(out.loss.detach()) == pytest.approx(float(tiny_model.cfg.ponder_cost_weight * out.ponder_cost.detach()), abs=1e-7)


def test_causality_perturbing_future_does_not_change_past(tiny_model, tiny_cfg):
    torch.manual_seed(2)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 16))
    tiny_model.eval()
    with torch.no_grad():
        base = tiny_model(ids).logits
        for cut in (1, 5, 9, 15):
            changed = ids.clone()
            changed[:, cut:] = torch.randint(4, tiny_cfg.vocab_size, changed[:, cut:].shape)
            other = tiny_model(changed).logits
            diff = (base[:, :cut] - other[:, :cut]).abs().max().item()
            assert diff == 0.0, f"future token at {cut} leaked into prefix: {diff}"


def test_no_absolute_position_limit_in_forward(tiny_model, tiny_cfg):
    ids = torch.randint(4, tiny_cfg.vocab_size, (1, tiny_cfg.max_position_embeddings + 12))
    out = tiny_model(ids)
    assert out.logits.shape[1] == tiny_cfg.max_position_embeddings + 12
    assert torch.isfinite(out.logits).all()


# ----------------------------------------------------------------------
# Recurrence scan & engine-level equivalence
# ----------------------------------------------------------------------
@pytest.mark.parametrize("complex_write", [False, True])
def test_linear_recurrence_scan_matches_naive_loop(complex_write):
    torch.manual_seed(3)
    b, t, d = 2, 9, 5
    a = torch.rand(b, t, 1, dtype=torch.float64) * 0.9 + 0.05
    b_t = torch.randn(b, t, d, dtype=torch.float64)
    if complex_write:
        b_t = torch.complex(b_t, torch.randn(b, t, d, dtype=torch.float64))
    h0 = torch.randn(b, d, dtype=torch.float64)
    if complex_write:
        h0 = torch.complex(h0, torch.randn(b, d, dtype=torch.float64))
    expected = []
    h = h0
    for i in range(t):
        h = a[:, i] * h + b_t[:, i]
        expected.append(h)
    expected = torch.stack(expected, dim=1)
    got = linear_recurrence_scan(a, b_t, h0=h0)
    assert torch.allclose(got, expected, atol=1e-10, rtol=1e-10)


def test_scan_handles_no_h0_and_shapes():
    a = torch.full((2, 5, 1), 0.5)
    b = torch.ones(2, 5, 3)
    out = linear_recurrence_scan(a, b)
    assert out.shape == (2, 5, 3)
    assert torch.allclose(out[:, 0], torch.ones(2, 3))
    assert torch.allclose(out[:, 1], torch.full((2, 3), 1.5))
    assert torch.allclose(out[:, 4], torch.full((2, 3), 1.9375))


def test_causal_conv_step_equals_full_including_dilation():
    torch.manual_seed(4)
    conv = CausalConv1d(6, kernel_size=5, dilation=3)
    x = torch.randn(2, 12, 6)
    full = conv(x)
    state = conv.init_state(2, "cpu", torch.float32)
    outs = []
    for t in range(x.shape[1]):
        y, state = conv.step(x[:, t], state)
        outs.append(y)
    inc = torch.stack(outs, dim=1)
    assert torch.allclose(full, inc, atol=1e-6)


def test_state_update_engine_scan_equals_incremental():
    torch.manual_seed(5)
    eng = StateUpdateEngine(8, decay_rank=3)
    x = torch.randn(2, 10, 8)
    eng.eval()
    with torch.no_grad():
        full = eng(x)
        state = eng.init_state(2, "cpu", torch.float32)
        outs = []
        for t in range(x.shape[1]):
            y, state = eng.step(x[:, t], state)
            outs.append(y)
        inc = torch.stack(outs, dim=1)
    assert torch.allclose(full, inc, atol=1e-6)
    lam, _, _ = eng._rates_and_writes(x)
    assert (lam > 0).all() and (lam < 1).all()


def test_temporal_mixer_step_equals_full():
    torch.manual_seed(6)
    mixer = MultiDilationCausalMixer(8, kernel_size=4, dilations=(1, 2, 3))
    x = torch.randn(2, 11, 8)
    mixer.eval()
    with torch.no_grad():
        full = mixer(x)
        state = mixer.init_state(2, "cpu", torch.float32)
        outs = []
        for t in range(x.shape[1]):
            y, state = mixer.step(x[:, t], state)
            outs.append(y)
    assert torch.allclose(full, torch.stack(outs, dim=1), atol=1e-6)


def test_holographic_binding_step_equals_full():
    torch.manual_seed(7)
    eng = HolographicBindingEngine(10)
    x = torch.randn(2, 9, 10)
    eng.eval()
    with torch.no_grad():
        full = eng(x)
        state = eng.init_state(2, "cpu", torch.float32)
        outs = []
        for t in range(x.shape[1]):
            y, state = eng.step(x[:, t], state)
            outs.append(y)
    assert torch.allclose(full, torch.stack(outs, dim=1), atol=1e-5)


def test_holographic_binding_is_causal_and_finite():
    torch.manual_seed(8)
    eng = HolographicBindingEngine(12)
    eng.eval()
    x = torch.randn(2, 10, 12)
    with torch.no_grad():
        base = eng(x)
        changed = x.clone()
        changed[:, 6:] += 5.0
        other = eng(changed)
    assert torch.isfinite(base).all()
    assert torch.allclose(base[:, :6], other[:, :6], atol=1e-7)


# ----------------------------------------------------------------------
# Model-level incremental consistency, state resets, determinism
# ----------------------------------------------------------------------
def test_full_vs_incremental_logits_match(tiny_model, tiny_cfg):
    torch.manual_seed(9)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 14))
    tiny_model.eval()
    with torch.no_grad():
        full = tiny_model(ids).logits
        inc = tiny_model.forward_incremental(ids)
    assert torch.allclose(full, inc, atol=1e-5)


def test_chunked_incremental_state_continuation(tiny_model, tiny_cfg):
    torch.manual_seed(10)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 12))
    tiny_model.eval()
    with torch.no_grad():
        full = tiny_model(ids).logits
        prefix_logits, state = tiny_model.forward_incremental(ids[:, :7], return_state=True)
        assert torch.allclose(prefix_logits, full[:, :7], atol=1e-5)
        for t in range(7, 12):
            logits_t, state = tiny_model.step(ids[:, t], state)
            assert torch.allclose(logits_t, full[:, t], atol=1e-5)


def test_state_reset_clears_all_recurrent_buffers(tiny_model, tiny_cfg):
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 6))
    tiny_model.eval()
    fresh = tiny_model.reset_state(2)
    for block in fresh.blocks:
        assert torch.count_nonzero(block.state.h) == 0
        assert torch.count_nonzero(block.temporal.buffers[0].buffer) == 0
        assert torch.count_nonzero(block.binding.m0.abs()) == 0
        assert torch.count_nonzero(block.binding.m.abs()) == 0
    assert torch.count_nonzero(fresh.stem.buffer) == 0

    # Using and discarding a state must not affect a fresh reset.
    with torch.no_grad():
        _, used = tiny_model.forward_incremental(ids, return_state=True)
        assert used.blocks[0].state.h.abs().sum() > 0
        fresh_logits, fresh_state = tiny_model.forward_incremental(ids, state=tiny_model.reset_state(2), return_state=True)
        again_logits, _ = tiny_model.forward_incremental(ids, state=tiny_model.reset_state(2), return_state=True)
    assert torch.equal(fresh_logits, again_logits)
    assert not torch.equal(fresh_state.blocks[0].state.h, tiny_model.reset_state(2).blocks[0].state.h)
    # A batch of 1 reset is independent of any previous batch of 2.
    single, _ = tiny_model.forward_incremental(ids[:1], state=tiny_model.reset_state(1), return_state=True)
    assert torch.allclose(single, fresh_logits[:1], atol=1e-6)


# ----------------------------------------------------------------------
# Gradients
# ----------------------------------------------------------------------
def test_backward_reaches_all_used_components_and_grads_are_finite(tiny_model, tiny_cfg):
    torch.manual_seed(11)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 8))
    labels = ids.clone()
    out = tiny_model(ids, labels=labels)
    out.loss.backward()
    must_have_grad = [
        "embedding.weight", "stem_conv.weight", "final_norm.weight", "refiner.w_down.weight",
        "blocks.0.state.u_proj.weight", "blocks.0.state.decay_raw", "blocks.0.state.out_proj.weight",
        "blocks.0.temporal.convs.0.weight", "blocks.0.temporal.out_proj.weight",
        "blocks.0.binding.role_proj.weight", "blocks.0.binding.surprise_scale", "blocks.0.binding.out_proj.weight",
        "blocks.0.gate_proj.weight", "blocks.0.ffn.w_down.weight",
    ]
    named = dict(tiny_model.named_parameters())
    for name in must_have_grad:
        grad = named[name].grad
        assert grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(grad).all(), f"non-finite gradient for {name}"
    # Unused memory gate has no gradient when no memory is supplied.
    assert tiny_model.memory_gate.film.weight.grad is None


def test_memory_gate_is_identity_at_init_and_with_zero_mask(tiny_cfg):
    torch.manual_seed(12)
    model = NovaBrainX(tiny_cfg)
    model.eval()
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 7))
    mem = torch.randn(2, tiny_cfg.memory_dim)
    with torch.no_grad():
        base = model(ids).logits
        zero_init_mem = model(ids, memory_vectors=mem, memory_mask=torch.ones(2)).logits
        assert torch.allclose(base, zero_init_mem, atol=1e-7)  # film is zero-initialised
        # Break symmetry, then check the mask controls the contribution.
        model.memory_gate.film.weight.normal_(0, 0.1)
        zero_mask = model(ids, memory_vectors=mem, memory_mask=torch.zeros(2)).logits
        ones_mask = model(ids, memory_vectors=mem, memory_mask=torch.ones(2)).logits
        assert torch.allclose(base, zero_mask, atol=1e-7)
        assert (ones_mask - base).abs().max() > 1e-5

    gate = MemoryFusionGate(8, 4)
    hidden = torch.randn(2, 5, 8)
    assert torch.equal(gate(hidden, None, None), hidden)
    assert torch.equal(gate(hidden, torch.randn(2, 4), torch.zeros(2)), hidden)
    with torch.no_grad():
        gate.film.weight.normal_(0, 0.1)
    out = gate(hidden, torch.randn(2, 4, requires_grad=True), torch.ones(2))
    out.sum().backward()
    assert gate.film.weight.grad is not None and torch.isfinite(gate.film.weight.grad).all()


def test_memory_vectors_make_memory_gate_trainable(tiny_cfg):
    torch.manual_seed(13)
    model = NovaBrainX(tiny_cfg)
    model.memory_gate.film.weight.data.normal_(0, 0.05)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 7))
    labels = ids.clone()
    mem = torch.randn(2, tiny_cfg.memory_dim)
    out = model(ids, labels=labels, memory_vectors=mem, memory_mask=torch.ones(2))
    out.loss.backward()
    assert model.memory_gate.film.weight.grad is not None
    assert model.memory_gate.film.weight.grad.abs().sum() > 0


# ----------------------------------------------------------------------
# Latent refiner / adaptive halting
# ----------------------------------------------------------------------
def test_refiner_zero_init_identity_via_learned_halt():
    torch.manual_seed(14)
    refiner = LatentRefiner(8, 16, train_steps=2, max_steps=4, halt_threshold=0.9)
    h = torch.randn(2, 5, 8)
    refiner.eval()
    with torch.no_grad():
        # Halt head bias starts at -1 -> sigmoid(-1)=0.27 < 0.9: uses all max_steps.
        out = refiner.forward_hard(h)
        expected = h.clone()
        for _ in range(4):
            expected = refiner.refine_once(expected)
        assert torch.allclose(out, expected, atol=1e-6)

        # Force immediate halting at every position.
        with torch.no_grad():
            refiner.halt[0].weight.zero_()
            refiner.halt[0].bias.zero_()
            refiner.halt[2].weight.zero_()
            refiner.halt[2].bias.fill_(20.0)
        out_once = refiner.forward_hard(h)
        assert torch.allclose(out_once, refiner.refine_once(h), atol=1e-6)


def test_refiner_hard_halting_is_position_independent_and_vectorized():
    torch.manual_seed(15)
    refiner = LatentRefiner(8, 16, train_steps=2, max_steps=4, halt_threshold=0.45)
    with torch.no_grad():
        refiner.halt[2].bias.fill_(0.0)  # moderate halting probability
        refiner.halt[0].weight.normal_(0, 0.5)
        refiner.halt[2].weight.normal_(0, 0.5)
    h = torch.randn(2, 7, 8)
    refiner.eval()
    with torch.no_grad():
        batch_out = refiner.forward_hard(h)
        solo = torch.stack([refiner.forward_hard(h[:, t : t + 1]).squeeze(1) for t in range(7)], dim=1)
    assert torch.allclose(batch_out, solo, atol=1e-6)


def test_refiner_soft_ponder_cost_bounds_and_gradients():
    torch.manual_seed(16)
    refiner = LatentRefiner(8, 16, train_steps=3, max_steps=4)
    refiner.train()
    h = torch.randn(2, 5, 8, requires_grad=True)
    out, ponder = refiner(h)
    assert out.shape == h.shape
    assert 1.0 / 3.0 - 1e-5 <= float(ponder.detach()) <= 1.0 + 1e-5
    (out.pow(2).mean() + ponder).backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert refiner.halt[2].weight.grad is not None


# ----------------------------------------------------------------------
# Parameter accounting
# ----------------------------------------------------------------------
def test_parameter_accounting_matches_analytic_tiny_and_pilot(tiny_cfg):
    model = NovaBrainX(tiny_cfg)
    report = parameter_report(model)
    analytic = analytic_parameter_counts(tiny_cfg)
    assert report["trainable_parameters"] == analytic["total"]
    assert report["non_trainable_parameters"] == 0
    assert report["total_parameters_unique"] == report["trainable_parameters"]
    assert report["saved_by_weight_tying"] == tiny_cfg.vocab_size * tiny_cfg.d_model
    assert len(report["tied_weight_groups"]) == 1
    assert report["buffer_numel"] == 0

    pilot_cfg, _ = load_config(ROOT / "configs" / "pilot_20m.yaml")
    pilot = NovaBrainX(pilot_cfg)
    pilot_report = parameter_report(pilot)
    assert pilot_report["trainable_parameters"] == analytic_parameter_counts(pilot_cfg)["total"]
    assert 19.0e6 <= pilot_report["trainable_parameters"] <= 21.0e6


def test_100m_config_exact_instantiated_parameter_count():
    cfg, _ = load_config(ROOT / "configs" / "novabrain_x_100m.yaml")
    assert cfg.d_model == 512 and cfg.n_blocks == 12 and cfg.vocab_size == 32000
    model = NovaBrainX(cfg)
    report = parameter_report(model)
    analytic = analytic_parameter_counts(cfg)
    assert report["trainable_parameters"] == analytic["total"]
    assert 99.0e6 <= report["trainable_parameters"] <= 102.0e6
    assert report["groups"]["embedding (tied with lm_head)"]["params"] == cfg.vocab_size * cfg.d_model
    # lm_head is tied, so it contributes no additional unique parameter group.
    assert "lm_head (tied with embedding)" not in report["groups"]


def test_analytic_breakdown_is_internally_consistent(tiny_cfg):
    a = analytic_parameter_counts(tiny_cfg)
    per_block = (
        a["per_block_state_update_engine"] + a["per_block_causal_temporal_mixer"]
        + a["per_block_holographic_binding_engine"] + a["per_block_engine_gates"]
        + a["per_block_ffn_swiglu"]
    )
    assert per_block == a["per_block_total"]
    total = (
        a["embedding_tied"] + a["stem"] + a["core_blocks_total"] + a["latent_refiner"]
        + a["rms_norms"] + a["memory_fusion_gate"] + a["auxiliary_heads"]
    )
    assert total == a["total"]


# ----------------------------------------------------------------------
# Constraints: no self-attention, no MoE / expert routing in the core
# ----------------------------------------------------------------------
def test_core_has_no_self_attention_or_moe_apis_in_source():
    import ast

    forbidden_exact = {
        "scaled_dot_product_attention", "multiheadattention", "transformer", "transformerencoder",
        "transformerdecoder", "moe", "expert", "experts", "router", "routing", "topk", "top_k",
    }
    forbidden_substrings = ("attention", "expert", "router", "routing", "moe")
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
        tree = ast.parse(path.read_text(encoding="utf-8"))
        identifiers: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                identifiers.add(node.id.lower())
            elif isinstance(node, ast.Attribute):
                identifiers.add(node.attr.lower())
            elif isinstance(node, ast.alias):
                identifiers.add(node.name.split(".")[-1].lower())
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                identifiers.add(node.name.lower())
            elif isinstance(node, ast.arg):
                identifiers.add(node.arg.lower())
        for ident in identifiers:
            assert ident not in forbidden_exact, f"forbidden core identifier {ident!r} in {path.name}"
            for sub in forbidden_substrings:
                assert sub not in ident, f"forbidden core identifier {ident!r} in {path.name}"


def test_instantiated_core_module_types_and_no_positional_table(tiny_model):
    from novabrain_x.core.block import CoreBlock

    assert len(tiny_model.blocks) == tiny_model.cfg.n_blocks
    assert all(isinstance(b, CoreBlock) for b in tiny_model.blocks)
    module_names = [name for name, _ in tiny_model.named_modules()]
    assert not any("attention" in n or "transformer" in n or "moe" in n or "expert" in n or "router" in n for n in module_names)
    embedding_modules = [n for n, m in tiny_model.named_modules() if isinstance(m, torch.nn.Embedding)]
    assert embedding_modules == ["embedding"]  # single token embedding, no positional embedding
    assert not any("pos_emb" in n or "position_embed" in n for n in module_names)
    # The auxiliary heads are small linear probes, not a bank of routed experts.
    assert tiny_model.cfg.use_aux_heads is True
    aux_children = [n for n in module_names if n.startswith("aux_heads.") and n.count(".") == 1]
    assert len(aux_children) == 6
    aux_mods = dict(tiny_model.aux_heads.named_modules())
    assert all(
        isinstance(aux_mods[name], torch.nn.Linear)
        for name in ("state_proj", "assoc_proj", "retrieval_head", "planner_head", "verifier_head", "tool_head")
    )


# ----------------------------------------------------------------------
# Auxiliary objective heads
# ----------------------------------------------------------------------
def test_auxiliary_weights_default_zero_and_optional(tiny_model, tiny_cfg):
    assert all(v == 0.0 for v in tiny_cfg.aux_weights.values())
    assert set(tiny_cfg.aux_weights) == set(AUX_NAMES)
    torch.manual_seed(17)
    ids = torch.randint(4, tiny_cfg.vocab_size, (2, 6))
    labels = ids.clone()
    aux = {
        "assoc_labels": torch.tensor([[5, -100, 6, -100, -100, 7], [8, 9, -100, -100, 10, -100]]),
        "retrieval_labels": torch.tensor([1.0, 0.0]),
        "verification_labels": torch.tensor([0.0, 1.0]),
    }
    out = tiny_model(ids, labels=labels, aux=aux)
    assert float(out.aux_loss) == 0.0
    assert torch.allclose(out.loss, out.lm_loss + tiny_cfg.ponder_cost_weight * out.ponder_cost, atol=1e-7)


def test_each_auxiliary_head_can_contribute_when_enabled():
    torch.manual_seed(18)
    cfg = ModelConfig(
        vocab_size=64, d_model=16, n_blocks=1, ffn_hidden=32, refine_hidden=24,
        dilations=(1,), conv_kernel=3, state_decay_rank=4, memory_dim=8, max_position_embeddings=64,
        aux_weights={name: 0.5 for name in AUX_NAMES},
    )
    model = NovaBrainX(cfg)
    ids = torch.randint(4, cfg.vocab_size, (2, 7))
    labels = ids.clone()
    aux = {
        "state_pred": True,
        "assoc_labels": torch.tensor([[5, -100, 6, -100, -100, 7, -100], [-100, 8, 9, -100, 10, -100, -100]]),
        "retrieval_labels": torch.tensor([1.0, 0.0]),
        "planner_labels": torch.tensor([[0, -100, 1, -100, -100, 2, -100], [-100, 3, -100, 4, -100, -100, 5]]),
        "verification_labels": torch.tensor([0.0, 1.0]),
        "tool_labels": torch.tensor([[0, -100, 1, -100, -100, 2, -100], [-100, 3, -100, 4, -100, -100, 5]]),
    }
    out = model(ids, labels=labels, aux=aux)
    assert set(out.aux_losses) == set(AUX_NAMES)
    for name, value in out.aux_losses.items():
        assert torch.isfinite(value), name
        assert float(value) > 0.0, name
    assert out.aux_loss is not None and float(out.aux_loss) > 0.0
    assert torch.isfinite(out.loss)
    out.loss.backward()
    for head_name in ("state_proj", "assoc_proj", "retrieval_head", "planner_head", "verifier_head", "tool_head"):
        param = getattr(model.aux_heads, head_name).weight
        assert param.grad is not None, head_name
        assert torch.isfinite(param.grad).all(), head_name
        assert param.grad.abs().sum() > 0, head_name
