"""The stored references: written in one place, and kept right as the library changes.

Three things make a stored row old, and the index run mends all three (`ingest.record`):

* **another paper arrived.** A reference to a paper the library did not hold is linked once the
  paper is added (KI-45). Only references without a link, and links to the documents just
  indexed, are looked at.
* **the reader got better.** A row keeps its entry's text, so a row read by an older
  `reference_entry.READER_VERSION` is read again from it, once, without opening its document.
* **the document was read again**, which replaces its rows (:func:`store_references`).
"""

from __future__ import annotations

import time
from collections.abc import Collection, Sequence
from typing import Any

import structlog
from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from doc_assistant.db.models import Citation
from doc_assistant.db.session import session_scope
from doc_assistant.ingest.citations import (
    READ_FROM_TEXT,
    LibraryIndex,
    ParsedCitation,
    load_library_candidates,
    match_to_library,
    score_confidence,
)
from doc_assistant.ingest.reference_entry import READER_VERSION, read_entry

log = structlog.get_logger(__name__)

#: Rows read again per transaction, so an interrupted run keeps what it did.
REREAD_BATCH = 2000
#: Rows read again in one index run, under half a minute's work. A library of ten thousand papers
#: holds sixteen times as many, and finishes over its next runs; the document page never waits for
#: it, since it reads each entry's text itself.
REREAD_PER_RUN = 25_000


def link_for(parsed: ParsedCitation, source_document_id: str, index: LibraryIndex) -> str | None:
    """The library document a reference names, or None. Never the document that prints it: some
    papers list themselves, and a link to the page the reader is on tells them nothing."""
    found = match_to_library(parsed, candidates=index)
    return None if found == source_document_id else found


def store_references(
    session: Session, document_id: str, parsed: Sequence[ParsedCitation], index: LibraryIndex
) -> int:
    """Add one document's references, in the paper's order. Returns how many name a document of
    the library. The caller has removed the rows they replace."""
    matched = 0
    for position, p in enumerate(parsed):
        target = link_for(p, document_id, index)
        matched += target is not None
        session.add(
            Citation(
                source_document_id=document_id,
                target_document_id=target,
                raw_citation_text=p.raw_text,
                target_doi=p.doi,
                target_title=p.title,
                target_authors=p.authors,
                target_year=p.year,
                extraction_method=p.extraction_method,
                confidence=p.confidence,
                position=position,
                entry_number=p.number,
                reader_version=READER_VERSION,
            )
        )
    return matched


def refresh_references(document_ids: Collection[str] = ()) -> dict[str, int]:
    """Read old rows again, and link the references that name ``document_ids``.

    ``document_ids`` are the documents just indexed, or whose title or DOI just changed. Returns
    ``reread`` (rows read again) and ``linked`` / ``unlinked`` (links gained and lost by either
    step). Safe to repeat: a second run changes nothing."""
    started = time.perf_counter()
    candidates = load_library_candidates()
    index = LibraryIndex(candidates)
    stats = {"reread": 0, "linked": 0, "unlinked": 0}
    _reread_old_rows(index, stats)
    changed = set(document_ids)
    arrived = LibraryIndex([c for c in candidates if c.id in changed])
    if changed:
        _link_to(changed, arrived, index, stats)
    log.info(
        "references_refreshed",
        **stats,
        documents=len(changed),
        seconds=round(time.perf_counter() - started, 2),
    )
    return stats


def _reread_old_rows(index: LibraryIndex, stats: dict[str, int]) -> None:
    """Read each row an older reader wrote again from its own text, and match it again."""
    while stats["reread"] < REREAD_PER_RUN:
        with session_scope() as session:
            rows = session.execute(
                select(
                    Citation.id,
                    Citation.source_document_id,
                    Citation.target_document_id,
                    Citation.raw_citation_text,
                    Citation.entry_number,
                )
                .where(
                    Citation.extraction_method.in_(READ_FROM_TEXT),
                    Citation.raw_citation_text.is_not(None),
                    or_(
                        Citation.reader_version.is_(None),
                        Citation.reader_version < READER_VERSION,
                    ),
                )
                .limit(REREAD_BATCH)
            ).all()
            if not rows:
                return
            changes: list[dict[str, Any]] = []
            for row_id, source, target, text, number in rows:
                entry = read_entry(text)
                p = ParsedCitation(
                    raw_text=text,
                    number=number or entry.number,
                    doi=entry.doi,
                    title=entry.title,
                    authors=entry.authors,
                    year=entry.year,
                )
                found = link_for(p, str(source), index)
                _count(stats, target, found)
                changes.append(
                    {
                        "id": row_id,
                        "target_document_id": found,
                        "target_doi": p.doi,
                        "target_title": p.title,
                        "target_authors": p.authors,
                        "target_year": p.year,
                        "confidence": score_confidence(p),
                        "entry_number": p.number,
                        "reader_version": READER_VERSION,
                    }
                )
            session.execute(update(Citation), changes)
            stats["reread"] += len(changes)


def _link_to(
    changed: set[str], arrived: LibraryIndex, index: LibraryIndex, stats: dict[str, int]
) -> None:
    """Match the references of the other documents against the documents that arrived.

    A reference the arrived documents alone cannot answer cannot be theirs in the whole library
    either, so the whole library is asked only when one of them fits. The rules are
    `match_to_library`'s, unchanged."""
    with session_scope() as session:
        rows = session.execute(
            select(
                Citation.id,
                Citation.source_document_id,
                Citation.target_document_id,
                Citation.target_doi,
                Citation.target_title,
                Citation.target_authors,
                Citation.target_year,
            )
        ).all()
        changes: list[dict[str, Any]] = []
        for row_id, source, target, doi, title, authors, year in rows:
            # A document that arrived was matched against the whole library as it was read.
            if source in changed or (target is not None and target not in changed):
                continue
            if target is None and not arrived.can_name(title, doi):
                continue
            p = ParsedCitation(raw_text="", doi=doi, title=title, authors=authors, year=year)
            if target is None and match_to_library(p, candidates=arrived) is None:
                continue
            found = link_for(p, str(source), index)
            if found != target:
                _count(stats, target, found)
                changes.append({"id": row_id, "target_document_id": found})
        if changes:
            session.execute(update(Citation), changes)


def _count(stats: dict[str, int], before: str | None, after: str | None) -> None:
    if after != before:
        stats["linked"] += after is not None
        stats["unlinked"] += before is not None
