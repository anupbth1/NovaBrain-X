"""Command-line interface for NovaBrain-X.

Subcommands: ``inspect``, ``train``, ``evaluate``, ``chat``, ``memory``,
``benchmark``.  Run ``python -m novabrain_x <command> --help``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

DEFAULT_MODEL_CONFIG = "configs/novabrain_x_100m.yaml"


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


# ----------------------------------------------------------------------
# inspect / benchmark
# ----------------------------------------------------------------------
def _load_model_cfg_from_path(path: str):
    from novabrain_x.config import load_config

    model_cfg, _ = load_config(path)
    return model_cfg


def cmd_inspect(args: argparse.Namespace) -> int:
    from novabrain_x.config import ModelConfig
    from novabrain_x.utils.report import (
        analytic_parameter_counts,
        format_parameter_report,
        parameter_report,
    )

    if args.config:
        model_cfg = _load_model_cfg_from_path(args.config)
    else:
        model_cfg = ModelConfig()
    model = None
    if not args.analytic_only:
        from novabrain_x import NovaBrainX

        model = NovaBrainX(model_cfg)
        report = parameter_report(model)
    else:
        report = None
    analytic = analytic_parameter_counts(model_cfg)
    if args.json:
        payload = {
            "model_config": model_cfg.to_dict(),
            "analytic": analytic,
            "instantiated": report,
        }
        _print_json(payload)
        return 0
    print("NovaBrain-X model configuration:")
    for key, value in model_cfg.to_dict().items():
        print(f"  {key}: {value}")
    print("")
    if report is not None:
        print("Instantiated parameter report (exact, tied weights counted once):")
        print(format_parameter_report(report))
        print("")
        print(f"analytic closed-form total : {analytic['total']:,}")
        match = "MATCH" if analytic["total"] == report["trainable_parameters"] else "MISMATCH"
        print(f"analytic vs instantiated   : {match}")
    else:
        print("Analytic parameter breakdown:")
        for key, value in analytic.items():
            print(f"  {key}: {value:,}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from novabrain_x.evaluation.benchmark import benchmark_model

    model_cfg = _load_model_cfg_from_path(args.config)
    result = benchmark_model(
        model_cfg, batch_size=args.batch_size, seq_len=args.seq_len, iters=args.iters,
        warmup=args.warmup, incremental_tokens=args.incremental_tokens,
    )
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    _print_json(result)
    return 0


# ----------------------------------------------------------------------
# train / evaluate
# ----------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    from novabrain_x.config import load_config
    from novabrain_x.training.trainer import Trainer

    model_cfg, train_cfg = load_config(args.config)
    for attr in (
        "max_steps", "out_dir", "resume", "device", "mixed_precision", "batch_size", "seq_len",
        "num_threads", "eval_interval", "save_interval", "log_interval", "eval_batches", "warmup_steps",
    ):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(train_cfg, attr, value)
    # Re-validate after overrides.
    from novabrain_x.config import TrainConfig

    train_cfg = TrainConfig(**train_cfg.to_dict())
    trainer = Trainer(model_cfg, train_cfg, verbose=not args.quiet)
    summary = trainer.train()
    if args.quiet:
        _print_json(summary)
    else:
        print("training complete:")
        print(f"  out_dir          : {summary['out_dir']}")
        print(f"  start -> final   : {summary['start_step']} -> {summary['final_step']}")
        print(f"  best_val_loss    : {summary['best_val_loss']:.4f}")
        print(f"  latest/checkpoint: {summary['latest_checkpoint']}")
        print(f"  elapsed (s)      : {summary['elapsed_s']:.2f}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from novabrain_x.evaluation.lm_eval import evaluate_lm
    from novabrain_x.training.checkpoint import load_model_from_checkpoint
    from novabrain_x.training.data import PackedTokenData

    device = torch.device(args.device)
    model, payload = load_model_from_checkpoint(args.checkpoint, map_location=device)
    model.to(device)
    data_dir = args.data_dir or (payload.get("train_config") or {}).get("data_dir")
    if not data_dir:
        raise SystemExit("evaluate: --data-dir is required (checkpoint has no data_dir)")
    saved_seq = int((payload.get("train_config") or {}).get("seq_len", 128))
    seq_len = int(args.seq_len or saved_seq)
    data = PackedTokenData(data_dir, split=args.split)
    metrics = evaluate_lm(
        model, data, batch_size=args.batch_size, seq_len=seq_len,
        eval_batches=args.eval_batches, seed=args.seed, device=device,
    )
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["checkpoint_step"] = payload.get("step")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_json(metrics)
    return 0


# ----------------------------------------------------------------------
# chat
# ----------------------------------------------------------------------
def _make_lm_generator(model, tokenizer, args):
    from novabrain_x.generation import GenerationConfig, generate

    eos_id = int(getattr(tokenizer, "eos_id", model.cfg.eos_token_id))
    max_context = int(args.max_context)

    def generate_text(prompt: str, max_new_tokens: int) -> str:
        ids = tokenizer.encode(prompt, add_bos=True)
        if len(ids) > max_context:
            ids = ids[-max_context:]
        device = next(model.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        cfg = GenerationConfig(
            max_new_tokens=min(int(max_new_tokens), int(args.max_new_tokens)),
            temperature=float(args.temperature),
            top_k=int(args.top_k),
            top_p=float(args.top_p),
            repetition_penalty=float(args.repetition_penalty),
            do_sample=float(args.temperature) > 0.0,
            seed=int(args.seed),
            stop_token_ids=(eos_id,),
        )
        out = generate(model, input_ids, cfg)[0, len(ids):].tolist()
        return tokenizer.decode(out, skip_special_tokens=True).strip()

    return generate_text


def cmd_chat(args: argparse.Namespace) -> int:
    from novabrain_x.memory.store import SQLiteMemoryStore
    from novabrain_x.reasoning import ControllerConfig, ReasoningController
    from novabrain_x.tools import PermissionPolicy, ToolRegistry

    allowed = set(args.allow_tool or [])
    allow_web = bool(args.allow_web_search or "web_search" in allowed)
    if allow_web:
        allowed.add("web_search")
    allowed_commands = frozenset(args.allow_command or [])
    if "terminal" in allowed and not allowed_commands:
        raise SystemExit("chat: --allow-tool terminal requires at least one --allow-command")
    try:
        policy = PermissionPolicy(
            allowed_tools=frozenset(allowed),
            allowed_terminal_commands=allowed_commands,
            allow_web_search=allow_web,
            terminal_workdir=args.terminal_workdir,
        )
    except ValueError as exc:
        raise SystemExit(f"chat: {exc}")
    web_provider = None
    if allow_web:
        from novabrain_x.tools import DuckDuckGoInstantAnswerProvider

        web_provider = DuckDuckGoInstantAnswerProvider(timeout_s=args.web_timeout)
    registry = ToolRegistry(policy, web_provider=web_provider)
    memory = SQLiteMemoryStore(args.memory, embedding_dim=128) if args.memory else None

    generator = None
    if args.checkpoint:
        if not args.tokenizer:
            raise SystemExit("chat: --tokenizer is required when --checkpoint is supplied")
        from novabrain_x.tokenizer import load_tokenizer
        from novabrain_x.training.checkpoint import load_model_from_checkpoint

        device = torch.device(args.device)
        model, _ = load_model_from_checkpoint(args.checkpoint, map_location=device)
        model.to(device)
        model.eval()
        tokenizer = load_tokenizer(args.tokenizer)
        generator = _make_lm_generator(model, tokenizer, args)

    config = ControllerConfig(
        max_iterations=args.max_iterations,
        max_retries=args.max_retries,
        token_budget=args.token_budget,
        max_wall_time_s=args.max_wall_time_s,
        max_new_tokens=args.max_new_tokens,
    )
    controller = ReasoningController(memory=memory, tools=registry, generator=generator, config=config)

    def handle(question: str, show_trace: bool) -> None:
        result = controller.answer(question)
        print(result.answer)
        if show_trace:
            print("--- controller trace ---", file=sys.stderr)
            print(
                f"type={result.task_type} verified={result.verified} abstained={result.abstained} "
                f"iterations={result.iterations}/{config.max_iterations} attempts={result.attempts} "
                f"tokens={result.tokens_used}/{config.token_budget} stopped={result.stopped_reason}",
                file=sys.stderr,
            )
            for step in result.trace:
                mark = "ok" if step.ok else "FAIL"
                print(f"  [{step.step:02d}] {step.phase:9s} {step.action:24s} {mark}  {step.detail}", file=sys.stderr)
            for rej in result.rejected_drafts:
                print(f"  rejected draft #{rej['attempt']} ({rej['source']}): {rej['reasons']}", file=sys.stderr)

    if args.once is not None:
        handle(args.once, args.show_trace)
        return 0

    show_trace = bool(args.show_trace)
    print("NovaBrain-X chat. Type /quit to exit, /trace to toggle the controller trace.")
    while True:
        try:
            question = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print("")
            break
        question = question.strip()
        if not question:
            continue
        if question in ("/quit", "/exit"):
            break
        if question == "/trace":
            show_trace = not show_trace
            print(f"trace {'on' if show_trace else 'off'}")
            continue
        handle(question, show_trace)
    if memory is not None:
        memory.close()
    return 0


# ----------------------------------------------------------------------
# memory
# ----------------------------------------------------------------------
def _open_store(args: argparse.Namespace):
    from novabrain_x.memory.store import SQLiteMemoryStore

    return SQLiteMemoryStore(args.store, embedding_dim=128)


def cmd_memory(args: argparse.Namespace) -> int:
    store = _open_store(args)
    try:
        action = args.memory_action
        if action == "add":
            rec = store.add(
                args.text, source=args.source, source_type=args.source_type,
                subject=args.subject, relation=args.relation, object=args.object,
                confidence=args.confidence, verified=args.verified, metadata={"note": args.note} if args.note else None,
            )
            _print_json(rec.to_dict())
        elif action == "list":
            _print_json([r.to_dict() for r in store.list(limit=args.limit)])
        elif action == "search":
            hits = store.search(
                args.query, top_k=args.top_k, verified_only=args.verified_only,
                exclude_contradictions=args.exclude_contradictions, prefer_verified=True,
            )
            _print_json([hit.to_dict() for hit in hits])
        elif action == "get":
            rec = store.get(args.id)
            if rec is None:
                raise SystemExit(f"memory record not found: {args.id}")
            _print_json(rec.to_dict())
        elif action == "delete":
            deleted = store.delete(args.id)
            _print_json({"deleted": deleted, "id": args.id})
            return 0 if deleted else 1
        elif action == "stats":
            _print_json(store.stats())
        elif action == "contradictions":
            rows = [r.to_dict() for r in store.list() if r.contradiction_flag]
            _print_json(rows)
        elif action == "resolve":
            kept = store.resolve_contradiction(args.group, args.keep)
            _print_json({"kept": kept.to_dict(), "group": args.group})
        else:  # pragma: no cover - argparse enforces choices
            raise SystemExit(f"unknown memory action: {action}")
    finally:
        store.close()
    return 0


# ----------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="novabrain-x",
        description="NovaBrain-X: recurrent/associative LM + deterministic verified controller (no attention, no MoE).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="show config and exact parameter counts")
    p.add_argument("--config", default=DEFAULT_MODEL_CONFIG)
    p.add_argument("--analytic-only", action="store_true", help="skip instantiating the model")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("benchmark", help="CPU latency/throughput benchmark for a config")
    p.add_argument("--config", default=DEFAULT_MODEL_CONFIG)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--incremental-tokens", type=int, default=8)
    p.add_argument("--json-out", default="")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("train", help="train or resume from a YAML config")
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--resume", default=None, help="'', 'auto', or path to checkpoint")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    p.add_argument("--mixed-precision", choices=["none", "auto", "bf16", "fp16"], default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--save-interval", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint on a packed token split")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--json-out", default="")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("chat", help="chat with the deterministic controller (optionally with LM + memory)")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--tokenizer", default="")
    p.add_argument("--memory", default="", help="path to SQLite memory store")
    p.add_argument("--once", default=None, help="ask a single question and exit")
    p.add_argument("--show-trace", action="store_true")
    p.add_argument("--allow-tool", action="append", choices=["calculator", "python", "terminal", "web_search"], default=[])
    p.add_argument("--allow-command", action="append", default=[], help="executable allowed for the terminal tool")
    p.add_argument("--allow-web-search", action="store_true")
    p.add_argument("--web-timeout", type=float, default=5.0)
    p.add_argument("--terminal-workdir", default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--max-context", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-iterations", type=int, default=6)
    p.add_argument("--max-retries", type=int, default=1)
    p.add_argument("--token-budget", type=int, default=2048)
    p.add_argument("--max-wall-time-s", type=float, default=15.0)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("memory", help="manage the external SQLite memory store")
    p.add_argument("--store", default="memory.sqlite")
    mem = p.add_subparsers(dest="memory_action", required=True)
    m = mem.add_parser("add")
    m.add_argument("--text", required=True)
    m.add_argument("--subject", default=None)
    m.add_argument("--relation", default=None)
    m.add_argument("--object", default=None)
    m.add_argument("--source", default="user")
    m.add_argument("--source-type", default="user")
    m.add_argument("--confidence", type=float, default=1.0)
    m.add_argument("--verified", action="store_true")
    m.add_argument("--note", default="")
    m = mem.add_parser("list")
    m.add_argument("--limit", type=int, default=None)
    m = mem.add_parser("search")
    m.add_argument("--query", required=True)
    m.add_argument("--top-k", type=int, default=5)
    m.add_argument("--verified-only", action="store_true")
    m.add_argument("--exclude-contradictions", action="store_true")
    m = mem.add_parser("get")
    m.add_argument("--id", required=True)
    m = mem.add_parser("delete")
    m.add_argument("--id", required=True)
    mem.add_parser("stats")
    mem.add_parser("contradictions")
    m = mem.add_parser("resolve")
    m.add_argument("--group", required=True)
    m.add_argument("--keep", required=True)
    p.set_defaults(func=cmd_memory)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
