"""The papers similar to one paper (ADR-080), and the documents that cite it (ADR-027 D1).

The stored pairs of ``doc_similarities`` are another measure, for the topic notes: see
``ingest.doc_vectors``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sqlalchemy import select

from doc_assistant.db.models import Document, DocumentAverage
from doc_assistant.db.session import session_scope
from doc_assistant.db.shown import shown
from doc_assistant.library import averages
from doc_assistant.library.citations import cited_by, credible_citation_pairs
from doc_assistant.providers.embeddings import get_active_model_name

# ============================================================
# Similar papers (ADR-080)
# ============================================================

#: A paper is similar when it is closer than this once what the whole library has in common is
#: taken away. Measured on 52 public papers from several fields: 81 % of the pairs over it share a
#: subject, 94 % a field. At 0.4 it is 59 % of the pairs, and at 0.6 half of the papers have none.
LINE = 0.5
#: How many of the nearest papers below the line are named.
NEAREST = 3
#: The longest list sent. Structural: a person reads a few; the count says how many there are.
MOST = 50

SimilarState = Literal["ready", "working", "no_text", "alone"]


@dataclass(frozen=True)
class SimilarPaper:
    """One paper of the list, and whether it cites the open paper or the open paper cites it."""

    document_id: str
    filename: str
    title: str | None
    cites_it: bool
    cited_by_it: bool


@dataclass(frozen=True)
class SimilarPapers:
    """The papers that stand out as close to one paper, and the nearest of the others.

    ``state``: ``working`` while averages are still being made, ``no_text`` for a paper with no
    passage to compare, ``alone`` for the only document of a library. ``n_close`` counts them all;
    ``close`` holds the first :data:`MOST`. Closest first, and never a number: what stands out
    depends on the rest of the library."""

    state: SimilarState
    close: list[SimilarPaper]
    n_close: int
    nearest: list[SimilarPaper]


def closeness(vectors: np.ndarray, at: int) -> np.ndarray:
    """How close each row is to row ``at`` once the average of all rows is taken away, -1 to 1.

    Passages of one field all look alike to the search model, so without this every pair scores
    over 0.7. A row that is exactly the average has no direction left, and is close to nothing."""
    apart = vectors - vectors.mean(axis=0)
    lengths = np.linalg.norm(apart, axis=1)
    lengths[lengths == 0] = np.inf
    apart /= lengths[:, None]
    return np.asarray(apart @ apart[at])


def similar_papers(doc_id: str) -> SimilarPapers | None:
    """The papers similar to this one, or ``None`` when it is not in the library.

    Worked out on the spot from the stored averages, so it never describes an older library:
    about 90 ms at 10,000 documents."""
    with session_scope() as session:
        if session.get(Document, doc_id) is None:
            return None
    if averages.catching_up():
        return SimilarPapers("working", [], 0, [])
    with session_scope() as session:
        rows = session.execute(
            select(DocumentAverage.document_id, DocumentAverage.vector)
            .join(Document, Document.id == DocumentAverage.document_id)
            .where(DocumentAverage.embedding_model == get_active_model_name())
            .where(DocumentAverage.n_passages > 0)
            .where(Document.is_archived.is_(False))
            .order_by(DocumentAverage.document_id)
        ).all()
    ids = [str(i) for i, _ in rows]
    if doc_id not in ids:
        return SimilarPapers("no_text", [], 0, [])
    if len(ids) == 1:
        return SimilarPapers("alone", [], 0, [])
    at = ids.index(doc_id)
    vectors = np.frombuffer(b"".join(v for _, v in rows), dtype=np.float32).reshape(len(ids), -1)
    score = closeness(vectors, at)
    order = [int(i) for i in np.argsort(-score, kind="stable") if i != at]
    close = [ids[i] for i in order if score[i] > LINE]
    papers = _named(doc_id, close[:MOST] + [ids[i] for i in order[len(close) :][:NEAREST]])
    kept = min(len(close), MOST)
    return SimilarPapers("ready", papers[:kept], len(close), papers[kept:])


def _named(doc_id: str, others: list[str]) -> list[SimilarPaper]:
    """These papers in the order given, with their names and who cites whom."""
    with session_scope() as session:
        names = {
            str(i): (str(filename), title)
            for i, filename, title in session.execute(
                select(Document.id, Document.filename, shown("title")).where(
                    Document.id.in_(others)
                )
            ).all()
        }
    pairs = set(credible_citation_pairs([doc_id]))
    return [
        SimilarPaper(i, *names[i], cites_it=(i, doc_id) in pairs, cited_by_it=(doc_id, i) in pairs)
        for i in others
        if i in names
    ]


# ============================================================
# The documents that cite one document (ADR-027 D1)
# ============================================================


@dataclass
class CitedByDoc:
    """One in-corpus document that cites the subject doc (deduped; ``n_citations`` = how many
    of its extracted citations resolve to the subject)."""

    document_id: str
    filename: str
    title: str | None
    n_citations: int


@dataclass
class DocConnections:
    """What the library holds around one document, on its page: the documents that cite it.

    What it cites itself is ``citations.document_references``, one bibliography in one place
    (2026-08-10), and the papers similar to it are :func:`similar_papers` (ADR-080)."""

    cited_by: list[CitedByDoc]


def document_connections(doc_id: str) -> DocConnections | None:
    """The documents citing this one. A pure read: no model, no network. ``None`` for an unknown
    document (the API's 404), an empty list when nothing cites it."""
    with session_scope() as session:
        if session.get(Document, doc_id) is None:
            return None
    citing = cited_by(doc_id)
    with session_scope() as session:
        titles = {
            str(i): title
            for i, title in session.execute(
                select(Document.id, shown("title")).where(
                    Document.id.in_({source_id for source_id, _filename, _raw in citing})
                )
            ).all()
        }

    # One row per citing document, however many of its references resolve here, in cited_by()'s
    # order.
    by_source: dict[str, CitedByDoc] = {}
    for source_id, filename, _raw in citing:
        if source_id in by_source:
            by_source[source_id].n_citations += 1
        else:
            by_source[source_id] = CitedByDoc(
                document_id=source_id,
                filename=filename,
                title=titles.get(source_id),
                n_citations=1,
            )
    return DocConnections(cited_by=list(by_source.values()))
