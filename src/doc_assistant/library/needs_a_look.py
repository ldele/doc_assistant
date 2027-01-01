"""What only a person can settle about their papers, and the papers an older version indexed.

Lists that the document page used to mix in one line (ROADMAP 127,
`docs/wireframes/needs-a-look.md`):

* **Needs a look**: something may be wrong or missing in a paper, and the app cannot settle it.
  Each finding says what is wrong and what it changes in an answer, and names the one action that
  settles it. A person can also call it fine (:func:`settle`): it then stays off the list until
  the finding itself changes.
* **Read by an older version** (:func:`older_documents`): a paper indexed before indexing read
  figures, references and tables, or checked for text addressed to an AI. Nothing is wrong with
  it and the chat uses it as it is, so it is offered once for the whole library and never listed
  as a fault.

* **Metadata to check** (:func:`metadata_checks`): a title, authors or a year that is missing, or
  that does not read right. More papers than the first list, and each costs an answer little, so it
  has a list of its own; the *Metadata* block of a paper's page shows the same marks.

What is only *noted* (a table left out, a short reference list) is in neither: a person cannot
settle it here. It stays in *What indexing found* and in the Summary.

The facts are the Summary's (`summary._facts`), so its tile, the sidebar's count and this list are
one number. One pass over the library, no file opened.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import Literal

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from doc_assistant.db.models import Document, RerunReport, SettledLook
from doc_assistant.db.session import session_scope
from doc_assistant.ingest.metadata_extractor import is_boilerplate_title
from doc_assistant.library.metadata_doubts import authors_doubt
from doc_assistant.library.summary import ISSUES, _checked, _Facts, _facts, _no_text

log = structlog.get_logger(__name__)

Kind = Literal[
    "no_text",
    "rerun_failed",
    "addressed_to_ai",
    "pages",
    "hard_to_read",
    "mark_lost",
    "details",
]
#: What settles a finding: ``pages`` shows the document itself, ``metadata`` opens its title,
#: authors and year, ``report`` what the last re-run did, ``check`` and ``health`` the part of the
#: document's page that explains it, ``mark`` the marking of its reference list.
Action = Literal["pages", "metadata", "report", "check", "health", "mark"]


@dataclass(frozen=True)
class Finding:
    """One thing to look at. ``finding`` names what was found, so *It's fine* is about this one:
    another title, or other pages, is a new finding."""

    kind: Kind
    text: str
    effect: str
    action: Action
    finding: str
    page: int | None = None


@dataclass(frozen=True)
class _LastRerun:
    started: str
    ended: bool
    failed: tuple[str, ...]
    parts: tuple[str, ...]


def _name(*what: object) -> str:
    return hashlib.sha256(json.dumps(what, default=str).encode("utf-8")).hexdigest()[:16]


def _said(d: _Facts) -> dict[str, str]:
    """What the record warns of, unless the text has changed since it was written."""
    return {} if d.record is None or d.record.stale else d.record.said


# --- the findings, the ones that cost an answer most first --- #


def _no_text_at_all(d: _Facts, _r: _LastRerun | None) -> Finding | None:
    if not _no_text(d):
        return None
    return Finding(
        "no_text",
        "No text was found in it.",
        "Chat cannot find anything in this paper.",
        "pages",
        _name(d.page_count),
    )


def _rerun_failed(_d: _Facts, r: _LastRerun | None) -> Finding | None:
    if r is None or (r.ended and not r.failed):
        return None
    if not r.ended:
        text, effect = "The last re-run was stopped before its end.", "Some of it was not redone."
    elif len(r.failed) == len(r.parts):
        text, effect = "The last re-run failed.", "The paper is as it was before it."
    else:
        text, effect = "Part of the last re-run failed.", "That part is as it was before it."
    return Finding("rerun_failed", text, effect, "report", _name(r.started))


def _addressed_to_ai(d: _Facts, _r: _LastRerun | None) -> Finding | None:
    if not ISSUES["addressed_to_ai"](d) or d.check is None:
        return None
    return Finding(
        "addressed_to_ai",
        "It has text written to an AI, not to a reader.",
        "An answer that cites it says so. Nothing was removed.",
        "check",
        _name(d.check[1]),
    )


def _pages(d: _Facts, _r: _LastRerun | None) -> Finding | None:
    if _no_text(d) or "text_empty_pages" not in _said(d):
        return None
    empty = d.record.empty_pages if d.record is not None else ()
    one = len(empty) == 1
    return Finding(
        "pages",
        "1 page has no text." if one else f"{len(empty):,} pages have no text.",
        f"Chat cannot find what is on {'it' if one else 'them'}.",
        "pages",
        _name(empty),
        empty[0] if empty else None,
    )


def _hard_to_read(d: _Facts, r: _LastRerun | None) -> Finding | None:
    if not ISSUES["flagged"](d) or _pages(d, r) is not None:  # the pages say why already
        return None
    broken = d.health == "broken"
    return Finding(
        "hard_to_read",
        "Little of its text could be read." if broken else "Its text may not be complete.",
        "Answers can miss what it says.",
        "health",
        _name(d.health, d.chunk_count),
    )


#: The Summary's counts about a paper's own details, in the order they are said.
_DETAILS = (
    "title_is_boilerplate",
    "title_not_on_first_page",
    "authors_disagree",
    "year_disagrees",
    "year_before_references",
)


def _details(d: _Facts, _r: _LastRerun | None) -> Finding | None:
    said = [_said(d)[i] for i in _DETAILS if i in _said(d)]
    if ISSUES["missing_title"](d):
        if not said:
            return Finding(
                "details",
                "No title was found.",
                "Answers name it by its file name.",
                "metadata",
                _name("no title"),
            )
        said.insert(0, "No title was found")
    if not said:
        return None
    return Finding(
        "details",
        " ".join(f"{s}." for s in said),
        "Answers and references show these details.",
        "metadata",
        _name(said),
    )


def _mark_lost(d: _Facts, _r: _LastRerun | None) -> Finding | None:
    """A reference list the person marked whose entries are not where they were (ADR-077)."""
    if d.mark_lost is None:
        return None
    return Finding(
        "mark_lost",
        "The reference list you marked is not at its place any more.",
        "The PDF has changed, so the app uses its own list.",
        "mark",
        _name(d.mark_lost),
    )


KINDS: dict[Kind, Callable[[_Facts, _LastRerun | None], Finding | None]] = {
    "no_text": _no_text_at_all,
    "rerun_failed": _rerun_failed,
    "addressed_to_ai": _addressed_to_ai,
    "pages": _pages,
    "hard_to_read": _hard_to_read,
    "mark_lost": _mark_lost,
    "details": _details,
}


# --- the metadata to check, field by field --- #


Field = Literal["title", "authors", "year"]
#: The fields a person can write, in the editor's order, with the record's warnings on each and how
#: the mark beside the value says it.
_FIELDS: dict[Field, dict[str, str]] = {
    "title": {
        "title_is_boilerplate": "page text, not a title?",
        "title_not_on_first_page": "not on the first page",
    },
    "authors": {"authors_disagree": "differs from its citation"},
    "year": {
        "year_disagrees": "differs from what it prints",
        "year_before_references": "older than its references",
    },
}


@dataclass(frozen=True)
class FieldCheck:
    """One field to check. ``label`` is the mark beside its value; ``kind`` and ``finding`` name it
    for *It's fine* (:func:`settle`), as a :class:`Finding`'s do."""

    field: Field
    missing: bool
    label: str
    kind: str
    finding: str


def _field_kind(field: str) -> str:
    return f"field_{field}"


def _label(d: _Facts, field: Field, value: object, said: dict[str, str]) -> str | None:
    """What is odd about a value the app found, or None. The record's own checks come second: they
    need a paper this version read, the first ones do not."""
    if field == "authors" and (doubt := authors_doubt(str(value), d.title)) is not None:
        return doubt
    if field == "title" and is_boilerplate_title(str(value)):
        return _FIELDS["title"]["title_is_boilerplate"]
    return next((label for warning, label in _FIELDS[field].items() if warning in said), None)


def metadata_checks(d: _Facts, *, details_fine: bool = False) -> list[FieldCheck]:
    """The fields of one paper to check. What the user wrote is never questioned, and what the
    record warns of is not said again when that finding was called fine (``details_fine``)."""
    said = {} if details_fine else _said(d)
    out: list[FieldCheck] = []
    for field in _FIELDS:
        if field in d.edited:
            continue
        value: str | int | None = getattr(d, field)
        missing = value is None or value == ""
        label = "missing" if missing else _label(d, field, value, said)
        if label is not None:
            out.append(FieldCheck(field, missing, label, _field_kind(field), _name(value, label)))
    return out


# --- reading them --- #


def _reruns(session: Session) -> dict[str, _LastRerun]:
    out: dict[str, _LastRerun] = {}
    for row in session.execute(select(RerunReport)).scalars():
        failed = tuple(p for p, status, _ in json.loads(row.outcomes_json) if status == "error")
        out[row.document_id] = _LastRerun(
            row.started_at.isoformat(),
            row.finished_at is not None,
            failed,
            tuple(json.loads(row.parts_json)),
        )
    return out


def _settled(session: Session) -> dict[tuple[str, str], str]:
    return {
        (row.document_id, row.kind): row.finding
        for row in session.execute(select(SettledLook)).scalars()
    }


def _to_check(session: Session, facts: Iterable[_Facts]) -> dict[str, list[FieldCheck]]:
    """``document id -> fields`` for the papers with a field nobody called fine."""
    settled = _settled(session)
    out: dict[str, list[FieldCheck]] = {}
    for d in facts:
        details = settled.get((d.id, "details"))
        found = _details(d, None) if details is not None else None
        checks = metadata_checks(d, details_fine=found is not None and found.finding == details)
        left = [c for c in checks if settled.get((d.id, c.kind)) != c.finding]
        if left:
            out[d.id] = left
    return out


def findings_of(
    session: Session, facts: Iterable[_Facts], busy: Collection[str] = ()
) -> dict[str, list[Finding]]:
    """``document id -> findings`` for the documents that have one nobody called fine.

    ``busy`` are the documents whose re-run is waiting or working: what it will change is not
    asked about."""
    reruns = _reruns(session)
    settled = _settled(session)
    out: dict[str, list[Finding]] = {}
    for d in facts:
        if d.id in busy:
            continue
        found = [f for look in KINDS.values() if (f := look(d, reruns.get(d.id))) is not None]
        left = [f for f in found if settled.get((d.id, f.kind)) != f.finding]
        if left:
            out[d.id] = left
    order = list(KINDS)
    return dict(sorted(out.items(), key=lambda kv: order.index(kv[1][0].kind)))


def _older(facts: Iterable[_Facts], reruns: dict[str, _LastRerun]) -> list[str]:
    """A document whose text was already read again is not offered again: whatever is still
    missing, reading it once more would not add it."""
    return [
        d.id
        for d in facts
        if not _no_text(d)
        and (d.record is None or d.record.stale or not _checked(d))
        and "text" not in (reruns[d.id].parts if d.id in reruns else ())
    ]


@dataclass(frozen=True)
class Looks:
    """``documents`` need a person, the costliest first; an older version read ``older``;
    ``metadata`` are the fields to check."""

    documents: dict[str, list[Finding]]
    older: list[str]
    metadata: dict[str, list[FieldCheck]]


def needs_a_look(busy: Collection[str] = ()) -> Looks:
    """Every list for the whole library. Read-only, and right at 0 documents."""
    with session_scope() as session:
        facts = [d for d in _facts(session, None, spacing=False) if d.id not in busy]
        return Looks(
            findings_of(session, facts),
            _older(facts, _reruns(session)),
            _to_check(session, facts),
        )


def read_again_parts(document_ids: Collection[str]) -> list[tuple[list[str], list[str]]]:
    """What to re-run to bring older documents up to date: ``(document ids, parts)`` groups.

    Reading the text again redoes all that indexing does, tables included, and needs the file.
    Where it is gone, the parts that read the stored text are run."""
    from doc_assistant.library.missing_files import missing_files

    gone, _ = missing_files()
    groups = [
        ([d for d in document_ids if d not in gone], ["text"]),
        ([d for d in document_ids if d in gone], ["checks", "references"]),
    ]
    return [(ids, parts) for ids, parts in groups if ids]


def settle(document_id: str, kind: str, finding: str, *, fine: bool) -> bool:
    """*It's fine* on one finding, or its undo. False when the document is not in the library.

    Raises ``ValueError`` for a kind that does not exist."""
    if kind not in KINDS and kind not in {_field_kind(f) for f in _FIELDS}:
        raise ValueError(f"unknown kind {kind!r}")
    with session_scope() as session:
        if session.get(Document, document_id) is None:
            return False
        row = session.get(SettledLook, (document_id, kind))
        if fine:
            row = row or SettledLook(document_id=document_id, kind=kind)
            row.finding = finding
            session.add(row)
        elif row is not None:
            session.delete(row)
    log.info("look_settled", document_id=document_id, kind=kind, fine=fine)
    return True
