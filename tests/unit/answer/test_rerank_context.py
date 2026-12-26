"""ADR-069: the cross-encoder scores a passage with its document's recorded running lines.

The passage text itself stays as ADR-068 reads it; only the rerank input gains the lines.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from doc_assistant.answer import pipeline
from doc_assistant.ingest import cache


def _bare() -> pipeline.RAGPipeline:
    return object.__new__(pipeline.RAGPipeline)


def test_a_passage_is_scored_after_its_documents_running_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def lines(doc_hash: str) -> str:
        calls.append(doc_hash)
        return "NEURONS: STRUCTURE AND CONNEXIONS · 1906 S. RAMON Y CAJAL"

    monkeypatch.setattr(pipeline, "_running_context_for", lines)
    p = _bare()
    doc = Document(
        page_content="The nerve cell is an independent unit.", metadata={"doc_hash": "h"}
    )
    assert p._rerank_text(doc) == (
        "NEURONS: STRUCTURE AND CONNEXIONS · 1906 S. RAMON Y CAJAL\n\n"
        "The nerve cell is an independent unit."
    )
    p._rerank_text(doc)
    assert calls == ["h"]  # read once per document
    assert doc.page_content == "The nerve cell is an independent unit."  # the passage is untouched


def test_a_document_with_no_running_lines_is_scored_on_its_passage_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "_running_context_for", lambda _h: "")
    p = _bare()
    assert p._rerank_text(Document(page_content="text", metadata={"doc_hash": "h"})) == "text"
    assert p._rerank_text(Document(page_content="text", metadata={})) == "text"


def test_the_lines_come_from_the_reading_sidecar_beside_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("doc_assistant.config.CACHE_PATH", tmp_path)
    cached = tmp_path / "a.md"
    cached.write_text("the text", encoding="utf-8")
    cache.reading_record_path(cached).write_text(
        json.dumps(
            {
                "version": cache_reading_version(),
                "running_lines": [
                    {"line": "Head", "pages": [2, 3]},
                    {"line": "Foot", "pages": [2]},
                ],
            }
        ),
        encoding="utf-8",
    )

    class _Query:
        def filter(self, *_a: object) -> _Query:
            return self

        def limit(self, _n: int) -> _Query:
            return self

        def first(self) -> tuple[str, str]:
            return str(cached), ""

    class _Session:
        def query(self, *_a: object) -> _Query:
            return _Query()

    from contextlib import contextmanager

    @contextmanager
    def scope():  # type: ignore[no-untyped-def]
        yield _Session()

    import doc_assistant.db.session as session_module

    monkeypatch.setattr(session_module, "session_scope", scope)
    assert pipeline._running_context_for("h") == "Head · Foot"


def test_an_unreadable_library_scores_the_passage_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    import doc_assistant.db.session as session_module

    def broken():  # type: ignore[no-untyped-def]
        raise RuntimeError("no library")

    monkeypatch.setattr(session_module, "session_scope", broken)
    assert pipeline._running_context_for("h") == ""


def cache_reading_version() -> int:
    from doc_assistant.ingest.reading import READING_VERSION

    return READING_VERSION
