"""Local dataset ingestion: provenance, quality filters and exact dedup.

This module never downloads anything and never touches the network.  It reads
locally supplied JSONL / JSON / plain-text files (or directories of them),
applies deterministic quality filters, removes exact-normalised duplicates,
and writes a canonical JSONL corpus with explicit ``license`` / ``source``
provenance fields that downstream tokenizer training and dataset preparation
preserve.

Supported input shapes:

* ``.jsonl`` / ``.ndjson`` -- one JSON object per line.  Text is taken from an
  explicit ``text_field`` or auto-detected from ``text``, ``story``,
  ``content``, ``document``, ``article``, ``body``, ``code`` or
  ``prompt`` + ``response``.
* ``.json`` -- a list of objects, ``{"documents": [...]}``, ``{"data": [...]}``,
  or a single object.
* ``.txt`` / ``.md`` -- one document per file by default, or one document per
  non-empty line with ``txt_mode="lines"``.

The ingestion output is *not* a training shard: run ``scripts/prepare_data.py``
on it afterwards for document-level train/val/test splitting, leakage checks
and packed token shards.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from .data import doc_fingerprint

TEXT_FIELDS: tuple[str, ...] = (
    "text", "story", "content", "document", "article", "body", "code",
)
SUPPORTED_SUFFIXES = {".jsonl", ".ndjson", ".json", ".txt", ".md"}


def normalize_text(text: str) -> str:
    """Normalise line endings and surrounding whitespace (keeps content intact)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    return text.strip()


def iter_input_files(inputs: Iterable[str | Path]) -> list[Path]:
    """Expand files/directories into a deterministic, de-duplicated file list."""
    files: list[Path] = []
    seen: set[str] = set()
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"input path does not exist: {path}")
        if path.is_dir():
            candidates = sorted(
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
        else:
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"unsupported input suffix: {path} (supported: {sorted(SUPPORTED_SUFFIXES)})")
            candidates = [path]
        for candidate in candidates:
            key = str(candidate.resolve())
            if key not in seen:
                seen.add(key)
                files.append(candidate)
    if not files:
        raise ValueError("no input files found")
    return files


def iter_raw_records(path: Path, *, txt_mode: str = "file") -> Iterator[dict[str, Any]]:
    """Yield raw record dicts from one input file."""
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8-sig") as fh:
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
                yield rec
        return
    if suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as fh:
            payload = json.load(fh)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = None
            for key in ("documents", "data", "records", "items"):
                if isinstance(payload.get(key), list):
                    records = payload[key]
                    break
            if records is None:
                records = [payload]
        else:
            raise ValueError(f"{path}: expected a JSON object or list")
        for rec in records:
            if not isinstance(rec, dict):
                raise ValueError(f"{path}: every record must be a JSON object")
            yield rec
        return
    if suffix in (".txt", ".md"):
        with path.open("r", encoding="utf-8-sig") as fh:
            content = fh.read()
        if txt_mode == "lines":
            for line_no, line in enumerate(content.splitlines(), start=1):
                if line.strip():
                    yield {"text": line, "id": f"{path.stem}_line_{line_no:07d}"}
        elif txt_mode == "file":
            yield {"text": content, "id": path.stem}
        else:
            raise ValueError(f"unknown txt_mode: {txt_mode!r}")
        return
    raise ValueError(f"unsupported input suffix: {path}")


def extract_text(rec: dict[str, Any], text_field: str | None = None) -> tuple[str | None, str | None]:
    """Return ``(text, error)`` for a raw record."""
    if text_field:
        if text_field not in rec:
            return None, "missing_text_field"
        value = rec[text_field]
        if not isinstance(value, str):
            return None, "non_string_text"
        return value, None
    for field in TEXT_FIELDS:
        value = rec.get(field)
        if isinstance(value, str) and value.strip():
            return value, None
    if isinstance(rec.get("prompt"), str) and isinstance(rec.get("response"), str):
        return f"{rec['prompt']}\n{rec['response']}", None
    return None, "missing_text"


def quality_reject_reason(
    text: str,
    *,
    min_chars: int = 50,
    max_chars: int = 2_000_000,
    min_alpha_ratio: float = 0.3,
    max_nonprintable_ratio: float = 0.02,
    min_distinct_line_ratio: float = 0.5,
) -> str | None:
    """Deterministic, conservative quality filter.

    Returns a short rejection reason, or ``None`` if the document is kept.
    Thresholds are intentionally simple and explicit so they are auditable.
    """
    if len(text) < min_chars:
        return "too_short"
    if len(text) > max_chars:
        return "too_long"
    nonprintable = sum(1 for ch in text if not (ch.isprintable() or ch in "\n\t"))
    if nonprintable / len(text) > max_nonprintable_ratio:
        return "nonprintable_ratio"
    alpha = sum(1 for ch in text if ch.isalpha())
    if alpha / len(text) < min_alpha_ratio:
        return "low_alpha_ratio"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 6 and len(set(lines)) / len(lines) < min_distinct_line_ratio:
        return "repetitive_lines"
    return None


def load_text_documents(
    inputs: Iterable[str | Path],
    *,
    text_field: str | None = None,
    txt_mode: str = "file",
    max_docs: int = 0,
) -> list[dict[str, Any]]:
    """Load documents (text + id + optional provenance) from local files."""
    docs: list[dict[str, Any]] = []
    for file in iter_input_files(inputs):
        for idx, rec in enumerate(iter_raw_records(file, txt_mode=txt_mode)):
            text, err = extract_text(rec, text_field)
            if err is not None:
                raise ValueError(f"{file}: record {idx}: {err}")
            text = normalize_text(text or "")
            if not text:
                continue
            doc: dict[str, Any] = {
                "text": text,
                "id": str(rec.get("id", f"{file.stem}_{idx:07d}")),
            }
            for key in ("license", "source", "source_file", "url", "source_url",
                        "title", "page_id", "revision_id", "revision_timestamp", "attribution"):
                if key in rec and rec[key] is not None:
                    doc[key] = rec[key] if key in ("page_id", "revision_id") else str(rec[key])
            if isinstance(rec.get("metadata"), dict):
                doc["metadata"] = dict(rec["metadata"])
            docs.append(doc)
            if max_docs and len(docs) >= max_docs:
                return docs
    return docs


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return slug or "source"


def ingest_dataset(
    inputs: Iterable[str | Path],
    out_path: str | Path,
    *,
    license: str,
    source_name: str = "",
    source_url: str = "",
    min_chars: int = 50,
    max_chars: int = 2_000_000,
    text_field: str | None = None,
    txt_mode: str = "file",
    min_alpha_ratio: float = 0.3,
    max_nonprintable_ratio: float = 0.02,
    min_distinct_line_ratio: float = 0.5,
    dedup: bool = True,
    max_docs: int = 0,
    stats_out: str | Path | None = None,
) -> dict[str, Any]:
    """Ingest local files into a canonical, provenance-tagged JSONL corpus."""
    if not str(license).strip():
        raise ValueError("an explicit non-empty license identifier is required")
    files = iter_input_files(inputs)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {
        "input_records": 0, "kept": 0, "duplicates_removed": 0,
        "rejected": {},
    }
    seen: set[str] = set()
    total_chars = 0
    h = hashlib.sha256()
    source_label = source_name.strip() or files[0].stem
    slug = _slug(source_label)

    with out_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        for file in files:
            for idx, rec in enumerate(iter_raw_records(file, txt_mode=txt_mode)):
                counts["input_records"] += 1
                text, err = extract_text(rec, text_field)
                if err is not None:
                    counts["rejected"][err] = counts["rejected"].get(err, 0) + 1
                    continue
                text = normalize_text(text or "")
                reason = quality_reject_reason(
                    text,
                    min_chars=min_chars, max_chars=max_chars,
                    min_alpha_ratio=min_alpha_ratio,
                    max_nonprintable_ratio=max_nonprintable_ratio,
                    min_distinct_line_ratio=min_distinct_line_ratio,
                )
                if reason is not None:
                    counts["rejected"][reason] = counts["rejected"].get(reason, 0) + 1
                    continue
                fp = doc_fingerprint(text)
                if dedup and fp in seen:
                    counts["duplicates_removed"] += 1
                    continue
                seen.add(fp)
                if max_docs and counts["kept"] >= max_docs:
                    break
                doc_id = f"{slug}_{counts['kept']:07d}"
                record: dict[str, Any] = {
                    "id": doc_id,
                    "text": text,
                    "source": source_label,
                    "license": str(license).strip(),
                    "source_file": file.name,
                }
                if source_url:
                    record["source_url"] = source_url
                if rec.get("source_url") is not None:
                    record["source_url"] = str(rec["source_url"])
                if isinstance(rec.get("url"), str):
                    record["url"] = rec["url"]
                elif source_url:
                    record["url"] = source_url
                if "id" in rec:
                    record["original_id"] = str(rec["id"])
                # Preserve optional article provenance (title, page/revision ids,
                # dataset-level source URL, custom attribution) when supplied.
                for key in ("title", "page_id", "revision_id", "revision_timestamp", "attribution"):
                    if rec.get(key) is not None:
                        record[key] = rec[key]
                line = json.dumps(record, ensure_ascii=False) + "\n"
                out_fh.write(line)
                h.update(line.encode("utf-8"))
                counts["kept"] += 1
                total_chars += len(text)
            if max_docs and counts["kept"] >= max_docs:
                break

    if counts["kept"] == 0:
        raise ValueError(f"ingestion produced no documents (rejected={counts['rejected']})")

    stats: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": str(out_path),
        "sha256": h.hexdigest(),
        "license": str(license).strip(),
        "source_name": source_label,
        "source_url": source_url,
        "input_files": [str(f) for f in files],
        "input_records": counts["input_records"],
        "kept": counts["kept"],
        "duplicates_removed": counts["duplicates_removed"],
        "rejected": counts["rejected"],
        "total_chars": total_chars,
        "mean_chars": round(total_chars / max(1, counts["kept"]), 1),
        "filters": {
            "min_chars": min_chars, "max_chars": max_chars,
            "min_alpha_ratio": min_alpha_ratio,
            "max_nonprintable_ratio": max_nonprintable_ratio,
            "min_distinct_line_ratio": min_distinct_line_ratio,
            "dedup": dedup, "text_field": text_field, "txt_mode": txt_mode,
        },
    }
    if stats_out:
        Path(stats_out).parent.mkdir(parents=True, exist_ok=True)
        Path(stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
