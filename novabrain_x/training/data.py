"""Dataset preparation, leakage prevention and deterministic window sampling.

Design goals:

* **Document-level split**: a document (and any exact duplicate of it) lives in
  exactly one of train/val/test.  No token-level random split.
* **Leakage checks**: duplicate detection, normalized-text containment checks
  across splits when documents are small enough, and hash manifests.
* **Deterministic sampling keyed by global step**: resuming from a checkpoint at
  step ``s`` produces exactly the same batches as an uninterrupted run.
* **Pre-shifted labels**: for a window of ``seq_len + 1`` tokens, inputs are
  ``w[:-1]`` and labels are ``w[1:]``.  Padding (if any) uses ``-100`` so it is
  ignored by cross-entropy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch

from novabrain_x.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, load_tokenizer, tokenizer_file_sha256

IGNORE_INDEX = -100


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def doc_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def read_jsonl_docs(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL documents.

    Accepted record shapes: ``{"text": ...}``, ``{"story": ...}`` or
    ``{"prompt": ..., "response": ...}`` (joined with a newline).  Empty lines
    are skipped; missing text raises so bad data is never silently dropped.
    """
    docs: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            if "text" in rec:
                text = str(rec["text"])
            elif "story" in rec:
                text = str(rec["story"])
            elif "prompt" in rec and "response" in rec:
                text = f"{rec['prompt']}\n{rec['response']}"
            else:
                raise ValueError(f"{path}:{line_no}: record has no text/story/prompt+response")
            if not text.strip():
                continue
            item = {"text": text}
            if "id" in rec:
                item["id"] = str(rec["id"])
            # Preserve optional provenance fields written by
            # ``scripts/ingest_dataset.py`` (never required for legacy files).
            for key in ("license", "source", "source_file", "url", "source_url",
                        "original_id", "title", "page_id", "revision_id",
                        "revision_timestamp", "attribution"):
                if key in rec and rec[key] is not None:
                    item[key] = str(rec[key])
            if isinstance(rec.get("metadata"), dict):
                item["metadata"] = dict(rec["metadata"])
            docs.append(item)
    return docs


@dataclass
class SplitResult:
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    duplicates_removed: int
    leakage_report: dict[str, Any]


def _split_bucket(fingerprint: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{fingerprint}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def check_leakage(
    train: list[dict],
    val: list[dict],
    test: list[dict],
    *,
    min_containment_chars: int = 40,
    max_flags: int = 200,
    max_df: int = 1500,
) -> dict[str, Any]:
    """Report exact-duplicate overlap and cross-split containment leakage.

    * **Exact collisions** after whitespace/case normalisation are always fatal
      (``ok=False``), for every pair of splits.
    * **Containment** is checked for every held-out (val/test) document with at
      least ``min_containment_chars`` normalised characters: if the whole
      normalised document is a substring of a train document (or equals it), it
      is flagged.  Candidate train documents are found with an exact
      rarest-token posting index (any train document containing the held-out
      text must contain every token of it), then verified with ``in``.  This
      keeps the check exact while avoiding the O(val_docs x train_docs) scan.
      At most ``max_flags`` flag strings are stored; the total count is always
      reported in ``containment_stats``.
    """
    splits = {"train": train, "val": val, "test": test}
    fp: dict[str, set[str]] = {k: {doc_fingerprint(d["text"]) for d in v} for k, v in splits.items()}
    exact_overlaps: dict[str, int] = {}
    names = ["train", "val", "test"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = fp[names[i]] & fp[names[j]]
            exact_overlaps[f"{names[i]}__{names[j]}"] = len(overlap)

    train_norm = [normalize_for_dedup(d["text"]) for d in train]
    train_lens = [len(t) for t in train_norm]
    n_train = len(train_norm)

    # Two passes over the train text: document frequency, then postings for
    # non-ubiquitous tokens (ubiquitous words like "the" are poor anchors).
    # A token occurring in exactly one train document is stored as an owner
    # index instead of a list; if a held-out document contains such a token,
    # the only possible containing train document is that owner.
    df: Counter[str] = Counter()
    for norm in train_norm:
        df.update(set(_TOKEN_RE.findall(norm)))
    unique_owner: dict[str, int] = {}
    postings: dict[str, list[int]] = {}
    for idx, norm in enumerate(train_norm):
        for token in set(_TOKEN_RE.findall(norm)):
            count = df[token]
            if count == 1:
                unique_owner[token] = idx
            elif count <= max_df:
                postings.setdefault(token, []).append(idx)

    containment: list[str] = []
    flagged_total = 0
    checked = 0
    candidate_pairs = 0
    for split_name in ("val", "test"):
        for doc in splits[split_name]:
            norm = normalize_for_dedup(doc["text"])
            if len(norm) < min_containment_chars:
                continue
            checked += 1
            tokens = set(_TOKEN_RE.findall(norm))
            owner: int | None = None
            conflicting_owner = False
            for token in tokens:
                found = unique_owner.get(token)
                if found is None:
                    continue
                if owner is None:
                    owner = found
                elif owner != found:
                    conflicting_owner = True
                    break
            if conflicting_owner:
                candidates: Iterable[int] = ()
            elif owner is not None:
                candidates = (owner,)
            else:
                lists = sorted((postings[t] for t in tokens if t in postings), key=len)[:2]
                if not lists:
                    candidates = range(n_train)
                elif len(lists) == 1:
                    candidates = lists[0]
                else:
                    first, second = lists
                    second_set = set(second)
                    candidates = [i for i in first if i in second_set]
            min_len = len(norm)
            for idx in candidates:
                if train_lens[idx] < min_len:
                    continue
                candidate_pairs += 1
                if norm in train_norm[idx]:
                    flagged_total += 1
                    if len(containment) < max_flags:
                        containment.append(f"{split_name}:{doc.get('id', '?')}")
                    break  # one flag per held-out document

    containment_stats = {
        "method": "rarest-token posting candidates + exact substring verification",
        "min_chars": min_containment_chars,
        "max_df": max_df,
        "checked_documents": checked,
        "candidate_pairs_verified": candidate_pairs,
        "flagged_documents": flagged_total,
        "stored_flags": len(containment),
        "max_flags": max_flags,
        "truncated": flagged_total > len(containment),
    }
    return {
        "exact_overlap": exact_overlaps,
        "exact_overlap_total": int(sum(exact_overlaps.values())),
        "containment_in_train": containment,
        "containment_in_train_count": flagged_total,
        "containment_stats": containment_stats,
        "ok": sum(exact_overlaps.values()) == 0,
    }


def deduplicate_and_split(
    docs: list[dict[str, Any]],
    *,
    val_fraction: float = 0.1,
    test_fraction: float = 0.0,
    seed: int = 42,
    min_chars: int = 1,
    extra_val: list[dict[str, Any]] | None = None,
) -> SplitResult:
    """Exact-dedup then hash-split documents into train/val/test."""
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("split fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1")

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    duplicates = 0
    for idx, doc in enumerate(docs):
        text = str(doc["text"])
        if len(text.strip()) < min_chars:
            continue
        fp = doc_fingerprint(text)
        if fp in seen:
            duplicates += 1
            continue
        seen.add(fp)
        item = {"id": str(doc.get("id", f"doc_{idx:07d}")), "text": text, "fingerprint": fp}
        for key in ("license", "source", "source_file", "url", "source_url",
                    "original_id", "title", "page_id", "revision_id",
                    "revision_timestamp", "attribution"):
            if doc.get(key) is not None:
                item[key] = str(doc[key])
        if isinstance(doc.get("metadata"), dict):
            item["metadata"] = dict(doc["metadata"])
        unique.append(item)

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for doc in unique:
        u = _split_bucket(doc["fingerprint"], seed)
        if u < test_fraction:
            test.append(doc)
        elif u < test_fraction + val_fraction:
            val.append(doc)
        else:
            train.append(doc)

    if not train:
        raise ValueError("no training documents after deduplication/split")
    if not val and extra_val:
        # Only use caller-supplied held-out documents if none were sampled.
        for doc in extra_val:
            fp = doc_fingerprint(doc["text"])
            if fp in seen:
                continue
            seen.add(fp)
            val.append({"id": str(doc.get("id", f"val_{len(val)}")), "text": doc["text"], "fingerprint": fp})

    report = check_leakage(train, val, test)
    if not report["ok"]:
        raise ValueError(f"leakage detected between splits: {report['exact_overlap']}")
    return SplitResult(train=train, val=val, test=test, duplicates_removed=duplicates, leakage_report=report)


def _encode_docs(tokenizer, docs: list[dict[str, Any]], add_bos: bool = True) -> tuple[np.ndarray, list[dict]]:
    chunks: list[np.ndarray] = []
    spans: list[dict] = []
    offset = 0
    for doc in docs:
        ids = tokenizer.encode(doc["text"], add_bos=add_bos, add_eos=True)
        arr = np.asarray(ids, dtype=np.uint32)
        chunks.append(arr)
        span: dict[str, Any] = {"id": doc.get("id"), "start": offset, "end": offset + len(ids), "tokens": len(ids)}
        if doc.get("title") is not None:
            span["title"] = str(doc["title"])
        spans.append(span)
        offset += len(ids)
    if not chunks:
        return np.zeros((0,), dtype=np.uint32), []
    return np.concatenate(chunks), spans


def prepare_packed_dataset(
    train_docs: list[dict[str, Any]],
    val_docs: list[dict[str, Any]],
    tokenizer,
    out_dir: str | Path,
    *,
    test_docs: list[dict[str, Any]] | None = None,
    tokenizer_path: str | Path | None = None,
    source: str = "",
    seed: int = 42,
    min_doc_tokens: int = 1,
) -> dict[str, Any]:
    """Tokenize documents and pack each split into a flat ``uint32`` token shard.

    The shard concatenates ``<bos> doc <eos>`` sequences.  Because every
    document ends with ``<eos>``, a sampled training window never needs to cross
    a document boundary without a separator.  Document spans are stored in the
    manifest for auditability.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    leakage = check_leakage(train_docs, val_docs, test_docs or [])
    if not leakage["ok"]:
        raise ValueError(f"refusing to prepare leaky dataset: {leakage['exact_overlap']}")

    manifest_splits: dict[str, Any] = {}
    provenance: dict[str, dict[str, int]] = {"licenses": {}, "sources": {}}
    for name, docs in (("train", train_docs), ("val", val_docs), ("test", test_docs or [])):
        kept = []
        kept_ids = set()
        for doc in docs:
            ids = tokenizer.encode(doc["text"], add_bos=True, add_eos=True)
            if len(ids) < min_doc_tokens + 2:
                continue
            kept.append(doc)
            kept_ids.add(id(doc))
            for key, bucket in (("license", "licenses"), ("source", "sources")):
                if doc.get(key) is not None:
                    value = str(doc[key])
                    provenance[bucket][value] = provenance[bucket].get(value, 0) + 1
        tokens, spans = _encode_docs(tokenizer, kept, add_bos=True)
        bin_path = out_dir / f"{name}.bin"
        tokens.tofile(bin_path)
        manifest_splits[name] = {
            "bin": bin_path.name,
            "sha256": sha256_file(bin_path),
            "dtype": "uint32",
            "tokens": int(tokens.shape[0]),
            "documents": len(kept),
            "chars": int(sum(len(d["text"]) for d in kept)),
            "spans": spans,
        }

    tok_hash = ""
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        tok_hash = tokenizer_file_sha256(tokenizer_path)
    manifest = {
        "format": "novabrain_x.packed.v1",
        "seed": seed,
        "source": source,
        "tokenizer": tokenizer_path.name if tokenizer_path else "",
        "tokenizer_sha256": tok_hash,
        "vocab_size": int(tokenizer.vocab_size),
        "special_ids": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID},
        "provenance": provenance,
        "splits": manifest_splits,
        "leakage": leakage,
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False)
    return manifest


class PackedTokenData:
    """Memory-mapped packed token shards + deterministic window sampling."""

    def __init__(self, data_dir: str | Path, split: str = "train"):
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing dataset manifest: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        if split not in self.manifest["splits"]:
            raise KeyError(f"split {split!r} not in manifest")
        info = self.manifest["splits"][split]
        self.split = split
        bin_path = self.data_dir / info["bin"]
        if not bin_path.exists():
            raise FileNotFoundError(bin_path)
        actual_hash = sha256_file(bin_path)
        if actual_hash != info["sha256"]:
            raise ValueError(f"data shard hash mismatch for {bin_path}; dataset was modified")
        self.tokens = np.memmap(bin_path, dtype=np.uint32, mode="r")
        self._hash = actual_hash
        # Keep only the most recently requested batch to bound memory.
        self._cached_key: tuple[int, int, int, int] | None = None
        self._cached_value: tuple[np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def windows_for_batch(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(input_ids, labels)`` int64 arrays ``[B, seq_len]``.

        The RNG depends only on ``(seed, split, step)``; resuming at any step is
        therefore bit-identical to an uninterrupted run.
        """
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        span = seq_len + 1
        total = len(self.tokens)
        if total < span:
            raise ValueError(
                f"split {self.split!r} has {total} tokens, fewer than seq_len+1={span}"
            )
        split_salt = {"train": 0, "val": 1_000_003, "test": 2_000_003}.get(self.split, 3_000_003)
        cache_key = (int(seed), int(step), int(batch_size), int(seq_len))
        if self._cached_key == cache_key and self._cached_value is not None:
            return self._cached_value
        rng = np.random.default_rng([int(seed), split_salt, int(step)])
        starts = rng.integers(0, total - span + 1, size=int(batch_size))
        windows = np.stack([self.tokens[s : s + span] for s in starts], axis=0).astype(np.int64)
        inputs = np.ascontiguousarray(windows[:, :-1])
        labels = np.ascontiguousarray(windows[:, 1:].copy())
        # Labels are already the next-token targets (pre-shifted).
        self._cached_key = cache_key
        self._cached_value = (inputs, labels)
        return inputs, labels

    def batch_tensors(
        self, step: int, batch_size: int, seq_len: int, seed: int, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp, lab = self.windows_for_batch(step, batch_size, seq_len, seed)
        return torch.from_numpy(inp).to(device), torch.from_numpy(lab).to(device)


def pad_collate(
    sequences: list[list[int]],
    pad_id: int = PAD_ID,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad variable length token sequences and build shifted labels.

    A sequence ``[t0, t1, ..., tn]`` yields ``input_ids = [t0..t_{n-1}]`` and
    ``labels = [t1..tn]`` (already shifted).  Padding positions get label
    ``ignore_index``.
    """
    if not sequences:
        raise ValueError("empty batch")
    max_len = max(len(s) for s in sequences)
    if max_len < 2:
        raise ValueError("each sequence needs at least 2 tokens")
    inputs = torch.full((len(sequences), max_len - 1), pad_id, dtype=torch.long)
    labels = torch.full((len(sequences), max_len - 1), ignore_index, dtype=torch.long)
    for row, seq in enumerate(sequences):
        if len(seq) < 2:
            continue
        arr = torch.tensor(seq, dtype=torch.long)
        inputs[row, : len(seq) - 1] = arr[:-1]
        labels[row, : len(seq) - 1] = arr[1:]
    return inputs, labels


def estimate_tokens_per_doc(docs: Iterable[dict[str, Any]]) -> float:
    lens = [len(d["text"]) for d in docs]
    return float(sum(lens)) / max(1, len(lens))


def split_stats(path: str | Path) -> dict[str, Any]:
    """Human-readable statistics for a prepared dataset directory."""
    path = Path(path)
    with (path / "manifest.json").open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    summary = {}
    for split, info in manifest["splits"].items():
        spans = info.get("spans", [])
        lengths = [s["tokens"] for s in spans]
        row = {
            "tokens": info["tokens"],
            "documents": info["documents"],
            "mean_doc_tokens": round(float(np.mean(lengths)), 2) if lengths else 0.0,
            "min_doc_tokens": int(min(lengths)) if lengths else 0,
            "max_doc_tokens": int(max(lengths)) if lengths else 0,
            "sha256": info["sha256"][:16] + "...",
        }
        if "chars" in info:
            row["chars"] = int(info["chars"])
            row["chars_per_token"] = round(info["chars"] / info["tokens"], 3) if info["tokens"] else None
        summary[split] = row
    return {"source": manifest.get("source", ""), "splits": summary, "leakage": manifest.get("leakage", {})}


def validate_vocab_consistency(
    *,
    dataset_vocab_size: int,
    tokenizer_vocab_size: int | None = None,
    model_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Check that tokenizer / dataset / model vocabulary sizes agree.

    The tokenizer's achieved vocabulary size must equal the dataset manifest's
    ``vocab_size`` and the model config's ``vocab_size``.  A mismatch is a hard
    error for training (the ``Trainer`` raises) and this helper makes the same
    check available to dataset tooling.
    """
    dataset_vocab_size = int(dataset_vocab_size)
    issues: list[str] = []
    if tokenizer_vocab_size is not None and int(tokenizer_vocab_size) != dataset_vocab_size:
        issues.append(
            f"tokenizer vocab {int(tokenizer_vocab_size)} != dataset vocab {dataset_vocab_size}"
        )
    if model_vocab_size is not None and int(model_vocab_size) != dataset_vocab_size:
        issues.append(
            f"model vocab {int(model_vocab_size)} != dataset vocab {dataset_vocab_size}"
        )
    return {
        "compatible": not issues,
        "dataset_vocab_size": dataset_vocab_size,
        "tokenizer_vocab_size": None if tokenizer_vocab_size is None else int(tokenizer_vocab_size),
        "model_vocab_size": None if model_vocab_size is None else int(model_vocab_size),
        "issues": issues,
    }


def dataset_statistics(
    data_dir: str | Path,
    *,
    tokenizer_path: str | Path | None = None,
    model_vocab_size: int | None = None,
    seq_len: int | None = None,
    batch_size: int | None = None,
    grad_accum_steps: int = 1,
    epochs: float | None = None,
    include_histogram: bool = True,
    histogram_chunk: int = 8_000_000,
) -> dict[str, Any]:
    """Token-count, document-length, special-token and entropy statistics.

    Reads the packed ``uint32`` shards through ``np.memmap`` in chunks so peak
    memory stays bounded even for large shards.  All numbers are deterministic
    functions of the prepared dataset.
    """
    path = Path(data_dir)
    with (path / "manifest.json").open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    vocab = int(manifest["vocab_size"])
    special = manifest.get("special_ids", {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID})
    out: dict[str, Any] = {
        "data_dir": str(path),
        "format": manifest.get("format"),
        "source": manifest.get("source", ""),
        "vocab_size": vocab,
        "tokenizer": manifest.get("tokenizer", ""),
        "tokenizer_sha256": manifest.get("tokenizer_sha256", ""),
        "leakage_ok": bool(manifest.get("leakage", {}).get("ok", False)),
        "provenance": manifest.get("provenance", {}),
        "splits": {},
    }
    total_tokens = 0
    total_docs = 0
    total_chars = 0
    for name, info in manifest["splits"].items():
        bin_path = path / info["bin"]
        if not bin_path.exists():
            raise FileNotFoundError(bin_path)
        tokens = np.memmap(bin_path, dtype=np.uint32, mode="r")
        n = int(tokens.shape[0])
        if n != int(info["tokens"]):
            raise ValueError(f"{bin_path}: shard has {n} tokens, manifest says {info['tokens']}")
        spans = info.get("spans", [])
        lengths = np.asarray([int(s["tokens"]) for s in spans], dtype=np.int64)
        row: dict[str, Any] = {
            "tokens": n,
            "documents": int(info.get("documents", len(spans))),
            "sha256": info["sha256"],
            "mean_doc_tokens": round(float(lengths.mean()), 2) if lengths.size else 0.0,
            "median_doc_tokens": float(np.median(lengths)) if lengths.size else 0.0,
            "p90_doc_tokens": float(np.percentile(lengths, 90)) if lengths.size else 0.0,
            "min_doc_tokens": int(lengths.min()) if lengths.size else 0,
            "max_doc_tokens": int(lengths.max()) if lengths.size else 0,
        }
        if "chars" in info:
            row["chars"] = int(info["chars"])
            row["chars_per_token"] = round(info["chars"] / n, 4) if n else None
        if include_histogram and n > 0:
            counts = np.zeros(vocab, dtype=np.int64)
            out_of_range = 0
            for start in range(0, n, histogram_chunk):
                chunk = np.asarray(tokens[start:start + histogram_chunk], dtype=np.int64)
                out_of_range += int(np.count_nonzero(chunk >= vocab))
                in_range = chunk[chunk < vocab]
                counts += np.bincount(in_range, minlength=vocab)
            observed = int(np.count_nonzero(counts))
            total = int(counts.sum())
            probs = counts[counts > 0].astype(np.float64) / max(1, total)
            entropy_bits = float(-(probs * np.log2(probs)).sum()) if probs.size else 0.0
            top = np.argsort(-counts, kind="stable")[:10]
            row["token_histogram"] = {
                "unique_token_ids": observed,
                "vocabulary_utilization": round(observed / vocab, 4),
                "entropy_bits_per_token": round(entropy_bits, 4),
                "out_of_range_tokens": out_of_range,
                "special_token_counts": {
                    k: int(counts[int(v)]) for k, v in special.items() if 0 <= int(v) < vocab
                },
                "top_10": [
                    {"id": int(i), "count": int(counts[int(i)]), "fraction": round(float(counts[int(i)]) / max(1, total), 5)}
                    for i in top if counts[int(i)] > 0
                ],
            }
        out["splits"][name] = row
        total_tokens += n
        total_docs += row["documents"]
        total_chars += int(info.get("chars", 0))
    out["totals"] = {
        "tokens": total_tokens,
        "documents": total_docs,
        "chars": total_chars,
        "chars_per_token": round(total_chars / total_tokens, 4) if total_tokens and total_chars else None,
    }

    if tokenizer_path is not None:
        tok_path = Path(tokenizer_path)
        tok = load_tokenizer(tok_path)
        tok_sha = tokenizer_file_sha256(tok_path)
        check = validate_vocab_consistency(
            dataset_vocab_size=vocab,
            tokenizer_vocab_size=tok.vocab_size,
            model_vocab_size=model_vocab_size,
        )
        check["tokenizer_sha256"] = tok_sha
        check["tokenizer_sha256_matches_manifest"] = (
            not out["tokenizer_sha256"] or tok_sha == out["tokenizer_sha256"]
        )
        out["vocab_check"] = check
    elif model_vocab_size is not None:
        out["vocab_check"] = validate_vocab_consistency(
            dataset_vocab_size=vocab, model_vocab_size=model_vocab_size
        )

    if seq_len is not None or batch_size is not None:
        if seq_len is None or batch_size is None:
            raise ValueError("seq_len and batch_size must be given together for a training plan")
        tokens_per_step = int(batch_size) * int(grad_accum_steps) * int(seq_len)
        train_tokens = int(out["splits"].get("train", {}).get("tokens", 0))
        plan: dict[str, Any] = {
            "seq_len": int(seq_len),
            "batch_size": int(batch_size),
            "grad_accum_steps": int(grad_accum_steps),
            "tokens_per_step": tokens_per_step,
            "train_tokens": train_tokens,
            "tokens_per_epoch": train_tokens,
            "steps_per_epoch": int(math.ceil(train_tokens / tokens_per_step)) if tokens_per_step else 0,
        }
        if epochs is not None:
            plan["epochs"] = float(epochs)
            plan["steps_for_epochs"] = int(math.ceil(float(epochs) * train_tokens / tokens_per_step)) if tokens_per_step else 0
            plan["tokens_for_epochs"] = int(plan["steps_for_epochs"]) * tokens_per_step
        out["training_plan"] = plan
    return out
