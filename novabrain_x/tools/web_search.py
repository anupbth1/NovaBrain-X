"""Web search tool with pluggable providers and explicit network permission.

Providers:

* :class:`NullWebSearchProvider` -- always unavailable (safe default / offline);
* :class:`StaticWebSearchProvider` -- deterministic in-process fixture provider
  for tests and offline demos;
* :class:`DuckDuckGoInstantAnswerProvider` -- optional urllib-based HTTP call to
  the public DuckDuckGo Instant Answer API.  This requires network access and
  explicit permission.  It is best-effort and returns no results for many
  queries; the tool never fabricates results.

Search output is untrusted external text: it is returned with provenance
(URL, provider, retrieval timestamp) and is never executed.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from .base import PermissionPolicy, ToolResult


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet, "source": self.source}


@runtime_checkable
class WebSearchProvider(Protocol):
    name: str

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]: ...


class NullWebSearchProvider:
    name = "null"

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        return []


class StaticWebSearchProvider:
    """Offline fixture provider: maps query -> fixed results (for tests/demos)."""

    name = "static"

    def __init__(self, entries: dict[str, list[dict[str, Any]]] | None = None):
        self.entries = entries or {}

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        key = " ".join(query.lower().split())
        rows = self.entries.get(key)
        if rows is None:
            # substring match fallback keeps fixtures small
            for candidate, value in self.entries.items():
                if key in candidate or candidate in key:
                    rows = value
                    break
        results = []
        for row in (rows or [])[:top_k]:
            results.append(
                SearchResult(
                    title=str(row.get("title", "")),
                    url=str(row.get("url", "")),
                    snippet=str(row.get("snippet", "")),
                    source=str(row.get("source", "static")),
                )
            )
        return results


class DuckDuckGoInstantAnswerProvider:
    """Best-effort DuckDuckGo Instant Answer API (no API key).  Needs network."""

    name = "duckduckgo_instant_answer"
    endpoint = "https://api.duckduckgo.com/"

    def __init__(self, timeout_s: float = 5.0):
        self.timeout_s = float(timeout_s)

    def _flatten_related(self, topics: list[dict[str, Any]], out: list[SearchResult], limit: int) -> None:
        for topic in topics:
            if len(out) >= limit:
                return
            if "Topics" in topic and isinstance(topic["Topics"], list):
                self._flatten_related(topic["Topics"], out, limit)
                continue
            text = str(topic.get("Text", "")).strip()
            url = str(topic.get("FirstURL", "")).strip()
            if text:
                title = text.split(" - ", 1)[0][:120]
                out.append(SearchResult(title=title, url=url, snippet=text[:500], source=self.name))

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        params = urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        )
        request = urllib.request.Request(
            f"{self.endpoint}?{params}",
            headers={"User-Agent": "NovaBrain-X/0.1 (experimental local research tool)"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8", errors="replace"))
        results: list[SearchResult] = []
        abstract = str(payload.get("AbstractText", "")).strip()
        if abstract:
            results.append(
                SearchResult(
                    title=str(payload.get("Heading", query))[:120],
                    url=str(payload.get("AbstractURL", "")),
                    snippet=abstract[:500],
                    source=self.name,
                )
            )
        answer = str(payload.get("Answer", "")).strip()
        if answer and len(results) < top_k:
            results.append(
                SearchResult(
                    title=f"Instant answer: {payload.get('Heading', query)}"[:120],
                    url=str(payload.get("AbstractURL", "")),
                    snippet=answer[:500],
                    source=self.name,
                )
            )
        self._flatten_related(payload.get("RelatedTopics", []) or [], results, top_k)
        return results[:top_k]


class WebSearchTool:
    name = "web_search"
    description = "Search the web through the configured provider (explicit network permission required)."

    def __init__(self, policy: PermissionPolicy, provider: WebSearchProvider | None = None, timeout_s: float = 8.0):
        self.policy = policy
        self.provider = provider or NullWebSearchProvider()
        self.timeout_s = float(timeout_s)

    def run(self, query: str, top_k: int = 3) -> ToolResult:
        try:
            self.policy.require(self.name)
        except PermissionError as exc:
            return ToolResult(tool=self.name, ok=False, error=f"permission denied: {exc}")
        if not self.policy.allow_web_search:
            return ToolResult(tool=self.name, ok=False, error="network permission (allow_web_search) not granted")
        query = " ".join(str(query).split())
        if not query or len(query) > 300:
            return ToolResult(tool=self.name, ok=False, error="query must be 1..300 characters")
        top_k = max(1, min(int(top_k), 10))
        try:
            results = self.provider.search(query, top_k=top_k)
        except Exception as exc:  # network/parse failures are reported, never hidden
            return ToolResult(
                tool=self.name,
                ok=False,
                error=f"search provider '{getattr(self.provider, 'name', '?')}' failed: {type(exc).__name__}: {exc}",
                metadata={"provider": getattr(self.provider, "name", "?")},
            )
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [r.to_dict() for r in results]
        for row in rows:
            row["retrieved_at"] = retrieved_at
        metadata = {
            "provider": getattr(self.provider, "name", "?"),
            "query": query,
            "retrieved_at": retrieved_at,
            "result_count": len(rows),
            "untrusted_external_text": True,
        }
        if not rows:
            return ToolResult(
                tool=self.name,
                ok=True,
                output=[],
                metadata={**metadata, "note": "provider returned no results; no answer was invented"},
            )
        return ToolResult(tool=self.name, ok=True, output=rows, metadata=metadata)
