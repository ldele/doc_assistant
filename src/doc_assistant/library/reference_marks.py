"""The place of a paper's reference list, as a person showed it (ADR-077).

When the app reads a list wrongly, a person presses its first and its last entry on the PDF's
page. The place is kept (`db.models.PlaceMark`), never what was read there, and every later read
of the references goes to that place first: indexing and *Re-run… > References* both call
:func:`read_for`.

* **Shown before it is kept.** :func:`try_place` reads and compares; only :func:`keep` writes.
* **Never applied to a place it does not recognise.** When the two entries' opening words are not
  where they were, the app's own list is used and the mark is called lost, which *Needs a look*
  says.
* **A file that is not there changes nothing.** The list read from the mark stays as it is.

Only the *References* list and its matches change: not the source file, the stored text or the
passages (ADR-043). `ingest.marked_list` does the reading.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import structlog
from sqlalchemy import literal_column, select
from sqlalchemy.orm import Session

from doc_assistant.db.models import Citation, Document, PlaceMark
from doc_assistant.db.session import session_scope
from doc_assistant.ingest.marked_list import (
    _YEAR,
    MAX_COLUMNS,
    OPENING_LETTERS,
    Box,
    MarkedList,
    MarkError,
    Press,
    Spot,
    guess_columns,
    open_pages,
    read_marked,
    same_opening,
    spots,
)
from doc_assistant.ingest.record import letters

if TYPE_CHECKING:
    from doc_assistant.library.reingest import _DocRow

log = structlog.get_logger(__name__)

KIND = "reference_list"

#: Letters compared to tell that two readings hold the same entry.
SAME_ENTRY_LETTERS = 30


class MarkUnavailable(RuntimeError):
    """This document cannot be marked, in a sentence meant for a person."""


@dataclass(frozen=True)
class SavedPlace:
    """A kept mark. ``lost``: its entries are no longer at their place, so it is not used."""

    first: Press
    last: Press
    columns: int
    first_words: str
    last_words: str
    marked_at: datetime
    lost: bool


@dataclass(frozen=True)
class PageSpots:
    """What can be pressed on one page, read in ``columns`` columns. ``has_words`` is False for
    a page that is only a picture."""

    page: int
    page_count: int
    columns: int
    has_words: bool
    spots: list[Spot] = field(default_factory=list)


@dataclass(frozen=True)
class TriedEntry:
    """One entry of a list tried. ``change`` is against the list the app has now."""

    number: str | None
    text: str
    change: Literal["new", "renumbered"] | None


@dataclass(frozen=True)
class TriedList:
    """What a place gives, before anything is kept. ``now`` is how many entries the app has,
    ``gone`` how many of those are not in this reading, ``skipped`` the numbers it lacks."""

    first: Press
    last: Press
    first_words: str
    last_words: str
    columns: int
    numbered: bool
    entries: list[TriedEntry]
    skipped: list[int]
    now: int
    gone: int
    areas: list[tuple[int, Box]]


@dataclass(frozen=True)
class MarkReading:
    """What the kept mark gave. ``none``: there is none. ``read``: ``found`` holds the list.
    ``lost``: it no longer fits. ``unreachable``: the file is not there to read."""

    state: Literal["none", "read", "lost", "unreachable"]
    found: MarkedList | None = None


# --- the file --------------------------------------------------------------------------------- #


def why_not(fmt: str | None, path: Path | None) -> str | None:
    """Why a list cannot be marked in a document, or None when it can."""
    if (fmt or "").lower() != "pdf":
        return "Only a PDF has pages to mark."
    if path is None:
        return "The PDF is not where the library expects it."
    try:
        with open_pages(path) as pages:
            if not pages.any_words():
                return "This PDF is a picture of its pages: it has no words to press."
    except (RuntimeError, ValueError, OSError) as e:
        log.info("reference_mark_pdf_unreadable", file=path.name, error=str(e))
        return "The PDF cannot be opened."
    return None


def _pdf(document_id: str) -> Path | None:
    """The document's PDF. None for an unknown document; raises when it cannot be marked."""
    from doc_assistant.library.documents import resolve_source_path

    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return None
        fmt, source, name = doc.format, doc.source_original, doc.filename
    path = resolve_source_path(source, name)
    reason = why_not(fmt, path)
    if reason is not None:
        raise MarkUnavailable(reason)
    return path


def refusal(document_id: str) -> str | None:
    """Why this document's list cannot be marked, or None when it can."""
    try:
        _pdf(document_id)
    except MarkUnavailable as e:
        return str(e)
    return None


def _opening_page(document_id: str, count: int) -> int:
    """The page a list seems to start on: the mark's while it holds, else the one the usual
    reader found it on, else the first of the second half that holds as many years as a list
    does."""
    from doc_assistant.ingest.citations import extract_from_markdown
    from doc_assistant.ingest.reading import page_segments
    from doc_assistant.library import reingest
    from doc_assistant.library.source_view import page_for_offset

    place = saved_place(document_id)
    if place is not None and not place.lost:
        return min(place.first.page, count)
    docs = reingest._load_docs([document_id])
    text = reingest._cached_text(docs[0]) if docs else None
    if text is None:
        return count
    found = extract_from_markdown(document_id, text)
    if found.citations:
        # The first entry's own words: the section's place is counted in a cleaned text.
        at = text.find(found.citations[0].raw_text[:OPENING_LETTERS])
        page = page_for_offset(text, at if at >= 0 else found.section_char_offset or 0)
        if page is not None:
            return min(page, count)
    years = {p: len(_YEAR.findall(t)) for p, t in page_segments(text) if p > count // 2}
    most = max(years.values(), default=0)
    return next((p for p, n in years.items() if n and 2 * n >= most), count)


# --- trying a place --------------------------------------------------------------------------- #


def _columns(columns: int) -> int:
    if not 1 <= columns <= MAX_COLUMNS:
        raise MarkError(f"A page is read in 1 to {MAX_COLUMNS} columns.")
    return columns


def page_spots(
    document_id: str, page: int | None = None, columns: int | None = None
) -> PageSpots | None:
    """The entries of one page, to press. ``page`` None: the one the list seems to start on.
    ``columns`` None: the app says how many it sees. None for an unknown document."""
    path = _pdf(document_id)
    if path is None:
        return None
    with open_pages(path) as pages:
        if page is None:
            page = _opening_page(document_id, pages.count)
        if not 1 <= page <= pages.count:
            raise MarkError(f"Page {page} is outside this document (1 to {pages.count}).")
        n = guess_columns(pages, page) if columns is None else _columns(columns)
        found = spots(pages, page, n)
        return PageSpots(page, pages.count, n, bool(pages.pieces(page)), found)


def _key(text: str | None) -> str:
    """An entry's opening letters, without its number, to compare two readings of it."""
    plain = re.sub(r"^\W*\d{1,3}[\].)]?\s+", "", text or "")
    return letters(plain)[:SAME_ENTRY_LETTERS]


def _stored(session: Session, document_id: str) -> list[tuple[str | None, str | None]]:
    rows = session.execute(
        select(Citation.entry_number, Citation.raw_citation_text)
        .where(Citation.source_document_id == document_id)
        .order_by(Citation.position, literal_column("citations.rowid"))
    ).all()
    return [(n, t) for n, t in rows]


def _compared(
    found: MarkedList, now: Sequence[tuple[str | None, str | None]]
) -> tuple[list[TriedEntry], int]:
    """The entries read, each with how it differs from the list the app has, and how many of that
    list this reading does not hold."""
    before: dict[str, list[str | None]] = {}
    for number, text in now:
        before.setdefault(_key(text), []).append(number)
    entries = []
    for c in found.citations:
        change: Literal["new", "renumbered"] | None = None
        held = before.get(_key(c.raw_text))
        if not held:
            change = "new"
        else:
            old = held.pop(held.index(c.number) if c.number in held else 0)
            if old != c.number and old is not None and c.number is not None:
                change = "renumbered"
        entries.append(TriedEntry(c.number, c.raw_text, change))
    return entries, sum(len(left) for left in before.values())


def _skipped(entries: Sequence[TriedEntry]) -> list[int]:
    held = {int(e.number) for e in entries if e.number and e.number.isdigit()}
    return sorted(set(range(min(held), max(held) + 1)) - held) if held else []


def try_place(
    document_id: str, first: Press, last: Press, columns: int | None = None
) -> TriedList | None:
    """Read the list between two entries and compare it with the one the app has. Writes nothing.

    Raises `MarkError` for a place that cannot be read and `MarkUnavailable` for a document that
    cannot be marked; None for an unknown document."""
    path = _pdf(document_id)
    if path is None:
        return None
    with open_pages(path) as pages:
        n = _columns(columns) if columns is not None else guess_columns(pages, first.page)
        found = read_marked(pages, first, last, n)
    with session_scope() as session:
        now = _stored(session, document_id)
    entries, gone = _compared(found, now)
    return TriedList(
        first=found.first,
        last=found.last,
        first_words=found.first_words,
        last_words=found.last_words,
        columns=n,
        numbered=found.numbered,
        entries=entries,
        skipped=_skipped(entries) if found.numbered else [],
        now=len(now),
        gone=gone,
        areas=found.areas,
    )


# --- keeping it ------------------------------------------------------------------------------- #


def _place(found: MarkedList) -> str:
    def end(p: Press, words: str) -> dict[str, Any]:
        return {"page": p.page, "x": p.x, "y": p.y, "words": words}

    return json.dumps(
        {
            "first": end(found.first, found.first_words),
            "last": end(found.last, found.last_words),
            "columns": found.columns,
        }
    )


def _saved(row: PlaceMark) -> SavedPlace:
    place = json.loads(row.place_json)
    a, z = place["first"], place["last"]
    return SavedPlace(
        first=Press(a["page"], a["x"], a["y"]),
        last=Press(z["page"], z["x"], z["y"]),
        columns=int(place["columns"]),
        first_words=str(a["words"]),
        last_words=str(z["words"]),
        marked_at=row.marked_at,
        lost=row.lost_at is not None,
    )


def saved_place(document_id: str) -> SavedPlace | None:
    """The mark kept for a document's reference list, or None."""
    with session_scope() as session:
        row = session.get(PlaceMark, (document_id, KIND))
        return _saved(row) if row is not None else None


def lost_places(session: Session) -> dict[str, str]:
    """``document id -> when`` for the marks that no longer fit, for *Needs a look*."""
    rows = session.execute(
        select(PlaceMark.document_id, PlaceMark.lost_at).where(
            PlaceMark.kind == KIND, PlaceMark.lost_at.is_not(None)
        )
    ).all()
    return {str(i): at.isoformat() for i, at in rows}


def keep(document_id: str, first: Press, last: Press, columns: int) -> bool:
    """Keep a place and read the references from it now. False for an unknown document.

    Raises like :func:`try_place`, and when nothing is read there: an empty list is not kept."""
    path = _pdf(document_id)
    if path is None:
        return False
    with open_pages(path) as pages:
        found = read_marked(pages, first, last, _columns(columns))
    if not found.citations:
        raise MarkError("No entry was read there.")
    with session_scope() as session:
        row = session.get(PlaceMark, (document_id, KIND))
        if row is None:
            row = PlaceMark(document_id=document_id, kind=KIND)
            session.add(row)
        row.place_json = _place(found)
        row.marked_at = datetime.now(UTC).replace(tzinfo=None)
        row.lost_at = None
    _read_references(document_id)
    log.info("reference_list_marked", document_id=document_id, entries=len(found.citations))
    return True


def drop(document_id: str) -> bool:
    """*Use the app's own list*: forget the mark and read the references as usual. False when
    there was none."""
    with session_scope() as session:
        row = session.get(PlaceMark, (document_id, KIND))
        if row is None:
            return False
        session.delete(row)
    _read_references(document_id)
    log.info("reference_mark_dropped", document_id=document_id)
    return True


def _read_references(document_id: str) -> None:
    """*Re-run… > References* for one document, with its extraction record but no re-run report:
    the person asked for a list, not for a re-run."""
    from doc_assistant.library import reingest

    for doc in reingest._load_docs([document_id]):
        facts: dict[str, Any] = {}
        status, detail = reingest._rerun_references(doc, facts)
        if status != "ok":
            facts["reason"] = detail
        reingest._record(document_id, {"references": (status, facts)})


# --- every later read ------------------------------------------------------------------------- #


def read_for(doc: _DocRow) -> MarkReading:
    """The list at the document's mark, for the pass that stores its references.

    The mark is used only while both entries open with the words kept with it. Whether it fits is
    written down, so a file put back in its first version is read from its mark again."""
    from doc_assistant.library.reingest import _source_path

    place = saved_place(doc.id)
    if place is None:
        return MarkReading("none")
    path = _source_path(doc)
    if path is None:
        return MarkReading("unreachable")
    found: MarkedList | None = None
    try:
        with open_pages(path) as pages:
            found = read_marked(pages, place.first, place.last, place.columns)
    except MarkError as e:
        log.info("reference_mark_unreadable", document_id=doc.id, reason=str(e))
    fits = (
        found is not None
        and bool(found.citations)
        and same_opening(found.first_words, place.first_words)
        and same_opening(found.last_words, place.last_words)
    )
    if fits == place.lost:
        with session_scope() as session:
            row = session.get(PlaceMark, (doc.id, KIND))
            if row is not None:
                row.lost_at = None if fits else datetime.now(UTC).replace(tzinfo=None)
    if not fits:
        log.info("reference_mark_lost", document_id=doc.id)
        return MarkReading("lost")
    return MarkReading("read", found)
