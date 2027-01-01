"""The average of each document's passage vectors, kept for comparing documents (ADR-080).

Made from the vectors indexing already stored: no model runs and nothing is read again. Indexing
writes a document's row as one of its last steps (`ingest._average_documents`). A library from
before this table gets its rows once, in the background, the first time a list of similar papers is
asked for (:func:`catching_up`); so does a document whose row was left behind.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any

import numpy as np
import structlog
from sqlalchemy import and_, or_, select
from sqlalchemy.dialects.sqlite import insert

from doc_assistant.db.models import Document, DocumentAverage
from doc_assistant.db.session import session_scope
from doc_assistant.library.document_health import baseline_store
from doc_assistant.providers.embeddings import get_active_model_name

log = structlog.get_logger(__name__)

_lock = threading.Lock()
_worker: threading.Thread | None = None
#: Documents (id, hash) the store could not answer for. Not tried again until the app restarts, so
#: one bad document does not leave every list "working" for good.
_given_up: set[tuple[str, str]] = set()


def _average(store: Any, doc_hash: str) -> tuple[int, bytes]:
    """How many passages carry this text, and their mean vector (empty for none)."""
    found = store.get(where={"doc_hash": doc_hash}, include=["embeddings"])["embeddings"]
    if found is None or len(found) == 0:
        return 0, b""
    return len(found), np.asarray(found, dtype=np.float32).mean(axis=0).tobytes()


def average_documents(document_ids: Iterable[str]) -> int:
    """Write the average of each of these documents, again if it has one. Returns how many.

    One document that cannot be read is logged and left for :func:`catching_up`."""
    wanted = list(document_ids)
    store = baseline_store() if wanted else None
    written = 0
    model = get_active_model_name()
    for doc_id in wanted:
        with session_scope() as session:
            doc_hash = session.scalar(select(Document.doc_hash).where(Document.id == doc_id))
        if doc_hash is None:
            continue
        try:
            if store is None:
                raise RuntimeError("the passages' store could not be opened")
            count, vector = _average(store, doc_hash)
            row = {"doc_hash": doc_hash, "n_passages": count, "vector": vector}
            with session_scope() as session:  # indexing and the catch-up may write the same one
                session.execute(
                    insert(DocumentAverage)
                    .values(document_id=doc_id, embedding_model=model, **row)
                    .on_conflict_do_update(
                        index_elements=["document_id", "embedding_model"], set_=row
                    )
                )
            written += 1
        except Exception as e:
            log.warning("document_average_failed", document_id=doc_id, error=str(e))
            _given_up.add((doc_id, doc_hash))
    return written


def missing() -> list[str]:
    """The documents without an average of their present text, but for those given up on."""
    with session_scope() as session:
        rows = session.execute(
            select(Document.id, Document.doc_hash)
            .outerjoin(
                DocumentAverage,
                and_(
                    DocumentAverage.document_id == Document.id,
                    DocumentAverage.embedding_model == get_active_model_name(),
                ),
            )
            .where(Document.is_archived.is_(False))
            .where(
                or_(
                    DocumentAverage.document_id.is_(None),
                    DocumentAverage.doc_hash != Document.doc_hash,
                )
            )
        ).all()
    return [str(i) for i, h in rows if (str(i), str(h)) not in _given_up]


def catching_up() -> bool:
    """Whether some averages are still to be made; starts making them if nobody is."""
    global _worker
    with _lock:
        if _worker is not None and _worker.is_alive():
            return True
        left = missing()
        if not left:
            return False
        log.info("document_averages_catching_up", documents=len(left))
        _worker = threading.Thread(
            target=average_documents, args=(left,), name="document-averages", daemon=True
        )
        _worker.start()
        return True
