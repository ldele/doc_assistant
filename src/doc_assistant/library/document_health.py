"""Why a document is *healthy*, *marginal* or *broken*: the check, worked out again when asked.

Indexing keeps the verdict (`Document.extraction_health`) and drops the reasons. This module gets
them back by running the same check (`ingest.health.classify_document_health`) over the passages
the index holds, so it answers for every document already in the library and stores nothing. The
baseline passages are the ones the check was made on. One bounded read per document (one
``doc_hash``), so a caller asks for one document or a short list, never for the whole library.

Read-only: a missing store or collection is *cannot be read*, never created.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import case, func, select

from doc_assistant.db.models import Document, DocumentMeta, document_folders
from doc_assistant.db.session import session_scope
from doc_assistant.library.documents import effective_metadata

log = structlog.get_logger(__name__)

#: How many flagged documents a list names with their reasons. A screenful; the rest are opened in
#: the Library, where each page says its own.
FLAGGED_SHOWN = 20


@dataclass(frozen=True)
class DocumentHealth:
    """The check of one document. ``status`` is the verdict kept at indexing, what every other
    screen shows. ``now`` is what the same passages give today: it differs only when the check's
    rules changed since, and ``None`` means the passages could not be read."""

    document_id: str
    name: str
    status: str | None
    now: str | None
    reasons: tuple[str, ...]
    measured: tuple[str, ...]


@dataclass(frozen=True)
class FlaggedHealth:
    """The flagged documents of a collection, the broken first: how many, and the first few."""

    total: int
    shown: tuple[DocumentHealth, ...]


@dataclass(frozen=True)
class _Row:
    id: str
    name: str
    doc_hash: str
    format: str
    page_count: int | None
    chunk_count: int
    status: str | None


def _row(doc: Document, meta: DocumentMeta | None) -> _Row:
    return _Row(
        id=str(doc.id),
        name=effective_metadata(doc, meta)[0] or doc.filename,
        doc_hash=doc.doc_hash,
        format=doc.format,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count or 0,
        status=doc.extraction_health,
    )


def _baseline_store() -> Any | None:
    """The baseline passages' store, opened to read, or ``None`` when there is none."""
    from langchain_chroma import Chroma

    from doc_assistant import config
    from doc_assistant.providers.embeddings import get_active_model_name, get_collection_name

    if not Path(config.CHROMA_PATH).exists():
        return None
    try:
        return Chroma(
            persist_directory=str(config.CHROMA_PATH),
            embedding_function=None,
            collection_name=get_collection_name(get_active_model_name()),
            create_collection_if_not_exists=False,
        )
    except Exception as e:
        log.warning("health_store_unreadable", error=str(e))
        return None


def _passages(store: Any, doc_hash: str) -> list[Any]:
    """The document's own text passages: a figure's description is not extracted text."""
    from langchain_core.documents import Document as Passage

    got = store.get(where={"doc_hash": doc_hash}, include=["documents", "metadatas"])
    return [
        Passage(page_content=text or "", metadata=meta or {})
        for text, meta in zip(got["documents"], got["metadatas"], strict=True)
        if (meta or {}).get("chunk_type") != "figure"
    ]


def _check(row: _Row, store: Any | None) -> DocumentHealth:
    from doc_assistant.ingest.chunking import compute_health_signals
    from doc_assistant.ingest.health import classify_document_health, measured_lines

    unread = DocumentHealth(row.id, row.name, row.status, None, (), ())
    passages: list[Any] = []
    if row.chunk_count > 0:
        if store is None:
            return unread
        try:
            passages = _passages(store, row.doc_hash)
        except Exception as e:
            log.warning("health_passages_unreadable", document_id=row.id, error=str(e))
            return unread
        if not passages:  # the row counts some, so an empty answer is not "no text"
            return unread
    signals = compute_health_signals(passages, "")
    report = classify_document_health(
        chunk_count=int(signals["chunk_count"]),
        avg_chunk_length=float(signals["avg_chunk_length"]),
        page_count=row.page_count,
        section_detection_rate=float(signals["section_detection_rate"]),
        format=row.format,
        reference_flagged_ratio=float(signals["reference_flagged_ratio"]),
    )
    return DocumentHealth(
        document_id=row.id,
        name=row.name,
        status=row.status,
        now=report.status,
        reasons=tuple(report.reasons),
        measured=tuple(measured_lines(report.signals)),
    )


def document_health(document_id: str) -> DocumentHealth | None:
    """The check of one document with its reasons, or ``None`` for an unknown document."""
    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return None
        row = _row(doc, session.get(DocumentMeta, document_id))
    return _check(row, _baseline_store() if row.chunk_count > 0 else None)


def flagged_health(folder_id: str | None = None, limit: int = FLAGGED_SHOWN) -> FlaggedHealth:
    """The marginal and broken documents of the library, or of one folder, that gave some text:
    the same documents as the summary's *flagged* count. The broken come first."""
    flagged = select(Document).where(
        Document.is_archived.is_(False),
        Document.extraction_health.in_(("marginal", "broken")),
        Document.chunk_count > 0,
    )
    if folder_id is not None:
        flagged = flagged.where(
            Document.id.in_(
                select(document_folders.c.document_id).where(
                    document_folders.c.folder_id == folder_id
                )
            )
        )
    with session_scope() as session:
        total = int(session.scalar(select(func.count()).select_from(flagged.subquery())) or 0)
        worst_first = case((Document.extraction_health == "broken", 0), else_=1)
        docs = session.scalars(flagged.order_by(worst_first, Document.filename).limit(limit)).all()
        rows = [_row(d, session.get(DocumentMeta, d.id)) for d in docs]
    store = _baseline_store() if rows else None
    return FlaggedHealth(total=total, shown=tuple(_check(r, store) for r in rows))
