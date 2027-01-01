"""The extraction record: what one run found in one document (0.9.0, `ingestion-record.md`).

Indexing used to read text and metadata only, so a document with no reference rows might have none
or might never have been looked at. Indexing now runs the figure and reference passes (the
functions *Re-run…* calls, never a copy) and the table splice (in `cache.load_or_extract`), and
this module writes, for each document, one `ExtractionRecord` row saying what each pass found, with
the parser's own reasons.

**A warning is one predicate over the current record** (:data:`WARNINGS`), defined here once and
read by the document page, the queue row and the Library summary, so their counts cannot disagree.

**Each row is complete.** A run that did not run a pass (a *Re-run… > References* alone) carries
that pass's section and state forward from the newest row that did, marked ``carried_from``, so
the newest row always says everything and the summary counts its columns directly. Old rows are
kept, at most :data:`RECORDS_KEPT` per document, for a fix's before and after.

**It never fails an ingest.** Every pass is caught and recorded as ``error`` with its reason.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from unicodedata import combining, normalize

import structlog
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from doc_assistant import config
from doc_assistant.db.models import Document, DocumentMeta, ExtractionRecord
from doc_assistant.db.session import session_scope
from doc_assistant.ingest.self_statements import self_statements

log = structlog.get_logger(__name__)

#: 2 since ADR-068: ``text.reading`` says what the reading changed in the passages. 3 since
#: ADR-071: ``tables`` gains ``uncertain_pages`` and ``captions_without_table``. 4: ``references``
#: gains ``numbered`` and ``cited_up_to``, for the cross-check of the body against the list. 5:
#: ``references`` gains ``newest_years``, for the cross-check of the year against the list. 6:
#: ``metadata`` gains ``opening``, the head of the first page, for the cross-check of the title.
#: 7: ``references`` gains ``replaced``, the rows the run replaced, so a shorter list is named.
#: 8: ``metadata`` gains ``stated``, the years, first author and DOI the document states about
#: itself outside its title block, for the cross-checks of those three fields. 9: ``references``
#: gains ``mark``, ``read`` when the list came from the place a person marked and ``lost`` when
#: that place no longer fits (ADR-077).
RECORD_VERSION = 9

#: The newest rows kept per document. Enough for a fix's before and after with room for a few
#: re-runs between; a structural bound so the table grows with the library, not with its history.
RECORDS_KEPT = 5

#: Below this many entries a found reference list is *partial*. Structural, not tuned: a real
#: paper's list is longer, and a parse that stops this early has usually stopped at a layout
#: break (the session-2 review's fault 10: one, two and three entries on three papers).
REFERENCES_FEW = 5

#: A share of the document's own pages, so a 400-page book and a 4-page note are judged alike.
EMPTY_PAGES_SHARE = 0.2

#: This many entries dated after a document's year contradict it. One could be a single misread
#: (a title holding a year, as in a *2030 Agenda*, or an access date); two independent entries
#: cannot both be. A count of independent readings, not a share of the list. The record keeps the
#: newest this many years and no more.
LATER_REFERENCES = 2
#: A paper posted late in a year cites work whose record is dated the next year, so an entry one
#: year after the document's is no contradiction.
YEAR_SLACK = 1

#: The head of the first page the record keeps, in letters and digits (case folded, nothing else).
#: A title is printed at the head of its page: on the 52 public papers the furthest one ends 467
#: characters in (2026-12-02). Bounded so a record stays small at 10,000 documents.
OPENING_CHARS = 1000
#: Under half the title's characters on the opening, and it is not this document's title. A
#: majority, as for the cited share: a scan's misreadings cost a few characters, not most of them.
TITLE_ON_OPENING = 0.5
#: Agreement shorter than this is chance (a common syllable), not the title.
_TITLE_RUN = 4

#: ``found`` ran and found some · ``partial`` found some, with a named gap · ``none_found`` ran and
#: found nothing · ``skipped`` not applicable (a reason says why) · ``error`` raised · ``not_run``
#: never run on this document by any recorded run.
STATES: tuple[str, ...] = ("found", "partial", "none_found", "skipped", "error", "not_run")

_PASSES = ("references", "figures", "tables")
# The per-table marker; ``pdfplumber`` in caches written before ADR-071, ``rules`` since.
_TABLE_MARKER = re.compile(
    r"<!-- table-extracted-by: (?:pdfplumber|rules) page=(\d+) table=\d+ -->"
)
# The per-table marker in the text of a format that carries its tables in its text
# (``extractors.TEXT_TABLE_MARKER``): DOCX and ODT since their readers framed grids, HTML and EPUB
# since 2026-12-07. Such a document has no pages to name a table on.
TEXT_TABLE_FORMATS = frozenset({"docx", "odt", "html", "htm", "epub"})
_TEXT_TABLE_MARKER = re.compile(r"<!-- table-extracted-by: (?:docx|odt|html|epub) table=\d+ -->")

# --- facts read from the text ----------------------------------------------------------------- #


def letters(text: str) -> str:
    """``text`` as letters and digits only, case folded: spacing, line breaks, hyphenation and
    punctuation are where a page and a title disagree without being different words."""
    import unicodedata

    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def opening(markdown: str) -> str:
    """The head of the first page (of the whole text when it has no pages), as :func:`letters`."""
    from doc_assistant.ingest.reading import page_segments
    from doc_assistant.ingest.tables import strip_spliced_tables

    segments = page_segments(strip_spliced_tables(markdown))
    return letters(segments[0][1])[:OPENING_CHARS] if segments else ""


def title_share(title: str, head: str) -> float | None:
    """How much of ``title`` the opening carries, in order, around the place it agrees most:
    the share of its characters in runs of at least :data:`_TITLE_RUN`. None for a title with no
    letters or digits."""
    from difflib import SequenceMatcher

    t = letters(title)
    if not t:
        return None
    matcher = SequenceMatcher(None, t, head, autojunk=False)
    best = matcher.find_longest_match(0, len(t), 0, len(head))
    start = max(0, best.b - best.a - len(t) // 2)
    window = head[start : best.b + len(t) - best.a + len(t) // 2]
    blocks = SequenceMatcher(None, t, window, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= _TITLE_RUN) / len(t)


def text_facts(markdown: str) -> dict[str, Any]:
    """Pages, characters and empty pages of the extracted text (the spliced tables left out)."""
    from doc_assistant.ingest.reading import page_segments
    from doc_assistant.ingest.tables import strip_spliced_tables

    segments = page_segments(strip_spliced_tables(markdown))
    marked = [(p, t) for p, t in segments if p > 0]
    return {
        "pages": len(marked),
        "chars": len(markdown),
        "empty_pages": [p for p, t in marked if not t.strip()],
    }


def table_facts(markdown: str, splice: dict[str, Any] | None, *, source: str) -> dict[str, Any]:
    """What the table splice did, the pages that name a table none was extracted from, the pages
    whose table was found but left out as uncertain, and the captions that own no table.

    ``source`` is the document's format. The tables of a DOCX, ODT, HTML or EPUB come with its
    text (``extractors``): only their count is known, since it has no pages to name a table on."""
    from doc_assistant.ingest.extraction_report import table_mentions
    from doc_assistant.ingest.reading import page_segments
    from doc_assistant.ingest.tables import strip_spliced_tables

    if source in TEXT_TABLE_FORMATS:
        return {
            "extracted": len(_TEXT_TABLE_MARKER.findall(markdown)),
            "pages_naming_a_table": [],
            "pages_without_one": [],
            "uncertain_pages": [],
            "captions_without_table": [],
            "seconds": None,
            "reason": None,
        }
    is_pdf = source == "pdf"
    naming = sorted(table_mentions(page_segments(strip_spliced_tables(markdown))))
    with_table = {int(m) for m in _TABLE_MARKER.findall(markdown)}
    uncertain = sorted({int(u["page"]) for u in (splice or {}).get("uncertain") or []})
    facts: dict[str, Any] = {
        "extracted": len(_TABLE_MARKER.findall(markdown)),
        "pages_naming_a_table": naming,
        "pages_without_one": [p for p in naming if p not in with_table and p not in uncertain],
        "uncertain_pages": uncertain,
        "captions_without_table": list((splice or {}).get("captions_without_table") or []),
        "seconds": None,
        "reason": None,
    }
    if not is_pdf:
        facts["reason"] = "tables are read from PDF, DOCX, ODT, HTML and EPUB files only"
    elif splice is None:
        facts["reason"] = "the text was read before indexing read tables"
    else:
        facts["seconds"] = splice.get("seconds")
        facts["reason"] = splice.get("error")
    return facts


# --- states ----------------------------------------------------------------------------------- #


def references_state(status: str, facts: dict[str, Any]) -> str:
    if status in ("error", "skipped"):
        return status
    entries = int(facts.get("entries") or 0)
    if entries == 0:
        return "none_found"
    return "partial" if entries < REFERENCES_FEW else "found"


def figures_state(status: str, facts: dict[str, Any]) -> str:
    if status in ("error", "skipped"):
        return status
    return "found" if int(facts.get("found") or 0) > 0 else "none_found"


def tables_state(facts: dict[str, Any], *, source: str, ran: bool) -> str:
    """``ran``: the PDF splice wrote its sidecar. The tables of a DOCX, ODT, HTML or EPUB are read
    with its text, so they always ran when there is text."""
    if source in TEXT_TABLE_FORMATS:
        return "found" if facts["extracted"] else "none_found"
    if source != "pdf":
        return "skipped"
    if not ran:
        return "not_run"
    if facts.get("reason"):
        return "error"
    if not facts["extracted"]:
        return "none_found"
    return "partial" if facts["pages_without_one"] or facts.get("uncertain_pages") else "found"


# --- warnings --------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RecordWarning:
    id: str
    text: str


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _pages(pages: Sequence[int]) -> str:
    shown = ", ".join(str(p) for p in pages[:5])
    more = f" and {len(pages) - 5} more" if len(pages) > 5 else ""
    return f"{'Page' if len(pages) == 1 else 'Pages'} {shown}{more}"


def _w_figures_descriptions_dropped(r: dict[str, Any]) -> str | None:
    dropped = int(r["figures"].get("descriptions_dropped") or 0)
    if dropped <= 0:
        return None
    noun = _plural(dropped, "figure description", "figure descriptions")
    return f"{noun} dropped because the figure areas changed"


def _w_references_fewer_than_before(r: dict[str, Any]) -> str | None:
    """A references run that stored fewer rows than it replaced (KI-102). A re-run replaces the
    list wholesale, so what it lost is gone: said once, on the record, where the user looks. Kept
    while the pass is carried, since it still describes that run; the next references run clears
    or restates it. A record written before version 7 has no ``replaced`` and never warns."""
    refs = r["references"]
    replaced = int(refs.get("replaced") or 0)
    entries = int(refs.get("entries") or 0)
    if replaced <= entries:
        return None
    found = _plural(entries, "reference", "references") if entries else "No references"
    return f"{found} found, where {replaced} were stored before"


def _cited_beyond(r: dict[str, Any]) -> int | None:
    """The highest number the body cites, when the reference list holds fewer entries: a list
    cut short, or one never found (KI-101). Two readings of the same text checked against each
    other, so it needs no count tuned to a library.

    Compared only when the list is numbered or no entry was read: beside a list in author-year
    order, bracketed numbers are footnotes. A lower bound: entries the body never cites in
    brackets, or cites as superscripts, cannot be missed by it."""
    refs = r["references"]
    if r["states"]["references"] not in ("found", "partial", "none_found"):
        return None
    cited = int(refs.get("cited_up_to") or 0)
    entries = int(refs.get("entries") or 0)
    if cited < REFERENCES_FEW or not (refs.get("numbered") or entries == 0):
        return None
    return cited if entries < cited else None


def _w_references_short_of_cited(r: dict[str, Any]) -> str | None:
    cited = _cited_beyond(r)
    if cited is None:
        return None
    entries = int(r["references"].get("entries") or 0)
    found = "none were" if not entries else f"only {entries} {'was' if entries == 1 else 'were'}"
    return f"The text cites references up to [{cited}], but {found} found"


def _w_references_none(r: dict[str, Any]) -> str | None:
    refs = r["references"]
    if r["states"]["references"] != "none_found" or refs.get("heading") or _cited_beyond(r):
        return None
    note = (refs.get("notes") or [None])[0]
    return "No reference list found" + (f" ({note})" if note else "")


def _w_references_heading_only(r: dict[str, Any]) -> str | None:
    refs = r["references"]
    if r["states"]["references"] == "none_found" and refs.get("heading") and not _cited_beyond(r):
        return "A references heading, but no entries"
    return None


def _w_references_few(r: dict[str, Any]) -> str | None:
    if r["states"]["references"] != "partial" or _cited_beyond(r):
        return None
    return f"Only {_plural(int(r['references']['entries']), 'reference', 'references')} found"


def _w_figures_uncaptioned(r: dict[str, Any]) -> str | None:
    fig = r["figures"]
    if r["states"]["figures"] != "found":
        return None
    missing = int(fig.get("found") or 0) - int(fig.get("with_caption") or 0)
    return f"{_plural(missing, 'figure', 'figures')} without a caption" if missing > 0 else None


def _w_tables_missed(r: dict[str, Any]) -> str | None:
    if r["states"]["tables"] not in ("none_found", "partial"):
        return None
    missed = r["tables"].get("pages_without_one") or []
    if not missed:
        return None
    verb = "names" if len(missed) == 1 else "name"
    return f"{_pages(missed)} {verb} a table that wasn't extracted"


def _w_tables_uncertain(r: dict[str, Any]) -> str | None:
    pages = r["tables"].get("uncertain_pages") or []
    if not pages:
        return None
    verb = "has" if len(pages) == 1 else "have"
    return f"{_pages(pages)} {verb} a table whose columns are uncertain, left out of the passages"


def _w_metadata_missing(r: dict[str, Any]) -> str | None:
    missing = [k for k in ("title", "authors", "year") if not r["metadata"].get(k)]
    return "No " + ", no ".join(missing) if missing else None


def _w_year_before_references(r: dict[str, Any]) -> str | None:
    """The document's year, as it reads now (a correction in the metadata editor clears this at
    once), against the newest years of its own reference list. Earlier than two of them by more
    than :data:`YEAR_SLACK` and the year is wrong, or the list is not this document's."""
    year = r.get("document_year")
    newest = r["references"].get("newest_years") or []
    if not year or r["states"]["references"] not in ("found", "partial"):
        return None
    if len(newest) < LATER_REFERENCES or int(newest[LATER_REFERENCES - 1]) <= year + YEAR_SLACK:
        return None
    edge = int(newest[LATER_REFERENCES - 1])
    return f"Year {year}, but two of its references are from {edge} or later"


_YEAR_SAYS = {
    "record": "its version of record is dated",
    "citation": "its own citation says",
    "issue": "its journal line says",
}


def _w_year_disagrees(r: dict[str, Any]) -> str | None:
    """The machine's year against the years the document states about itself. A version-of-record
    date settles it alone. Otherwise the year is off only when it matches none of them, and one of
    them is the document's own citation or its journal's line: a copyright line by itself can be a
    template's, or the venue's on a preprint."""
    year, years = r.get("document_year"), (r["metadata"].get("stated") or {}).get("years") or {}
    if not year or r.get("year_typed"):
        return None
    if "record" in years:
        years = {"record": years["record"]}
    if year in years.values():
        return None
    said = next((k for k in _YEAR_SAYS if k in years), None)
    return f"Year {year}, but {_YEAR_SAYS[said]} {years[said]}" if said else None


def _plain(name: str) -> str:
    """Letters only, folded, without accents: a PDF that prints the accent as its own mark
    beside the letter still gives the name."""
    return letters("".join(c for c in normalize("NFKD", name) if not combining(c)))


def _w_authors_disagree(r: dict[str, Any]) -> str | None:
    """The machine's authors hold nobody by the first author's family name, as the document's
    own citation or its running line prints it: a title, a date line or an editor was read."""
    authors = r.get("document_authors")
    first = (r["metadata"].get("stated") or {}).get("first_author")
    if not authors or not first or _plain(first) in _plain(authors):
        return None
    return f"The authors don't include {first}, the first author in the document's own citation"


def _w_doi_disagrees(r: dict[str, Any]) -> str | None:
    """The DOI on record against the one the journal prints as page furniture."""
    doi, printed = r.get("document_doi"), (r["metadata"].get("stated") or {}).get("doi")
    if not doi or not printed or doi.strip().lower() == printed.lower():
        return None
    return f"The DOI is {doi.strip()}, but the document's pages print {printed}"


def _w_title_is_boilerplate(r: dict[str, Any]) -> str | None:
    """The machine's title is page text the extractor never takes as a title (a banner, a heading
    such as *Disclaimer*, a lead-in ending in a colon): left by an older extractor or a catalogue,
    since indexing fills a blank title and never replaces one. A typed title is not checked."""
    from doc_assistant.ingest.metadata_extractor import is_boilerplate_title

    title = r.get("document_title")
    if not title or not is_boilerplate_title(title):
        return None
    return f"The title “{title.strip()}” is page text, not a title"


def _w_title_not_on_first_page(r: dict[str, Any]) -> str | None:
    """The title as the machine has it now (extracted, or a catalogue's), against the head of
    the first page. A title the user typed is theirs and not checked: correcting a scan's misread
    title is what the editor is for, and the page would disagree with the correction."""
    title, head = r.get("document_title"), r["metadata"].get("opening")
    if not title or not head or _w_title_is_boilerplate(r):
        return None
    share = title_share(title, head)
    if share is None or share >= TITLE_ON_OPENING:
        return None
    where = "first page" if int(r["text"].get("pages") or 0) else "start of the text"
    return f"The title is not on the {where}"


def _w_text_empty_pages(r: dict[str, Any]) -> str | None:
    text = r["text"]
    pages, empty = int(text.get("pages") or 0), len(text.get("empty_pages") or [])
    if pages and empty / pages >= EMPTY_PAGES_SHARE:
        return f"{_plural(empty, 'page has', 'pages have')} no text"
    return None


#: Every warning, in the order a reader should meet them. Ids are API values and summary issues.
WARNINGS: tuple[tuple[str, Callable[[dict[str, Any]], str | None]], ...] = (
    ("figures_descriptions_dropped", _w_figures_descriptions_dropped),
    ("references_fewer_than_before", _w_references_fewer_than_before),
    ("references_short_of_cited", _w_references_short_of_cited),
    ("references_none", _w_references_none),
    ("references_heading_only", _w_references_heading_only),
    ("references_few", _w_references_few),
    ("figures_uncaptioned", _w_figures_uncaptioned),
    ("tables_missed", _w_tables_missed),
    ("tables_uncertain", _w_tables_uncertain),
    ("metadata_missing", _w_metadata_missing),
    ("year_before_references", _w_year_before_references),
    ("year_disagrees", _w_year_disagrees),
    ("authors_disagree", _w_authors_disagree),
    ("doi_disagrees", _w_doi_disagrees),
    ("title_is_boilerplate", _w_title_is_boilerplate),
    ("title_not_on_first_page", _w_title_not_on_first_page),
    ("text_empty_pages", _w_text_empty_pages),
)
WARNING_IDS: frozenset[str] = frozenset(w for w, _ in WARNINGS)


def warnings_for(record: dict[str, Any]) -> list[RecordWarning]:
    out = [RecordWarning(wid, text) for wid, fn in WARNINGS if (text := fn(record)) is not None]
    if record.get("stale"):
        out.append(RecordWarning("stale", "Recorded for an earlier reading of this file"))
    return out


def summary_line(record: dict[str, Any]) -> str:
    """One line for the queue's finished row: what was found, with nothing invented."""
    parts: list[str] = []
    refs = record["references"]
    if record["states"]["references"] in ("found", "partial"):
        parts.append(_plural(int(refs["entries"]), "reference", "references"))
    elif record["states"]["references"] == "none_found":
        parts.append("no references")
    if record["states"]["figures"] in ("found", "none_found"):
        parts.append(_plural(int(record["figures"].get("found") or 0), "figure", "figures"))
    if record["states"]["tables"] in ("found", "partial", "none_found"):
        parts.append(_plural(int(record["tables"]["extracted"]), "table", "tables"))
    return " · ".join(parts)


# --- writing ---------------------------------------------------------------------------------- #


def _cached_text(doc: Document) -> tuple[str | None, Path | None]:
    from doc_assistant.ingest.cache import cache_candidates

    for path in cache_candidates(doc.source_cache, doc.source_original):
        try:
            return path.read_text(encoding="utf-8"), path
        except OSError as e:
            log.warning("record_cache_unreadable", file=str(path), error=str(e))
    return None, None


def _latest(session: Session, document_id: str) -> ExtractionRecord | None:
    return session.execute(
        select(ExtractionRecord)
        .where(ExtractionRecord.document_id == document_id)
        .order_by(ExtractionRecord.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()


def write_record(
    document_id: str,
    run_kind: str,
    passes: dict[str, tuple[str, dict[str, Any]]],
) -> ExtractionRecord | None:
    """Write one record for ``document_id``. ``passes`` maps ``references``/``figures`` to the
    ``(status, facts)`` this run produced; a pass absent from it is carried from the newest row.
    Tables are read from the cache as it stands: the splice runs with extraction, so they
    describe the text the document has now, whichever run wrote it."""
    from doc_assistant.ingest import reading
    from doc_assistant.ingest.cache import read_reading_record, read_tables_record
    from doc_assistant.library.documents import effective_metadata

    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return None
        meta = session.get(DocumentMeta, document_id)
        title, authors, year = effective_metadata(doc, meta)
        is_pdf = (doc.format or "").lower() == "pdf"
        text, cache_path = _cached_text(doc)
        previous = _latest(session, document_id)
        prev_detail: dict[str, Any] = json.loads(previous.detail_json) if previous else {}

        detail: dict[str, Any] = {
            "text": text_facts(text)
            if text is not None
            else {"pages": 0, "chars": 0, "empty_pages": []},
            "metadata": {
                "title": bool(title and title.strip()),
                "authors": bool(authors and authors.strip()),
                "year": year is not None,
                "doi": bool(doc.doi),
                "opening": opening(text) if text is not None else "",
                "stated": asdict(self_statements(text)) if text is not None else {},
            },
        }
        # What the reading changed (ADR-068), from the sidecar written with this text.
        detail["text"]["reading"] = reading.summary(
            read_reading_record(cache_path) if cache_path is not None and is_pdf else None
        )
        states: dict[str, str] = {}
        for name in ("references", "figures"):
            if name in passes:
                status, facts = passes[name]
                detail[name] = {**facts, "reason": facts.get("reason")}
                states[name] = (references_state if name == "references" else figures_state)(
                    status, facts
                )
            elif previous is not None:
                detail[name] = {
                    **prev_detail.get(name, {}),
                    "carried_from": previous.created_at.isoformat(),
                }
                states[name] = str(getattr(previous, f"{name}_state"))
            else:
                detail[name] = {"reason": "not looked for yet"}
                states[name] = "not_run"

        splice = read_tables_record(cache_path) if cache_path is not None else None
        source = (doc.format or "").lower()
        tables = table_facts(text or "", splice, source=source)
        detail["tables"] = tables
        states["tables"] = tables_state(tables, source=source, ran=splice is not None)

        row = ExtractionRecord(
            document_id=document_id,
            doc_hash=doc.doc_hash,
            run_kind=run_kind,
            record_version=RECORD_VERSION,
            references_state=states["references"],
            figures_state=states["figures"],
            tables_state=states["tables"],
            detail_json=json.dumps(detail),
        )
        session.add(row)
        session.flush()
        _prune(session, document_id)
        session.expunge(row)
        return row


def _prune(session: Session, document_id: str) -> None:
    keep = [
        r[0]
        for r in session.execute(
            select(ExtractionRecord.id)
            .where(ExtractionRecord.document_id == document_id)
            .order_by(ExtractionRecord.created_at.desc())
            .limit(RECORDS_KEPT)
        ).all()
    ]
    session.execute(
        delete(ExtractionRecord).where(
            ExtractionRecord.document_id == document_id, ExtractionRecord.id.not_in(keep)
        )
    )


def run_index_passes(
    document_ids: Iterable[str],
    on_found: Callable[[str, str, str | None], None] | None = None,
) -> int:
    """Run the figure and reference passes on documents this index run produced, and record them.

    The passes are *Re-run…*'s own functions (`reingest`). Each is caught on its own, so one
    unreadable figure page still leaves the references and the record. Last, the references of the
    other documents that name these ones are linked to them (KI-45). ``on_found`` is told each
    document's source path, its one-line summary and its first warning, for the indexing screen's
    row. Returns the records written.

    A program that ends in here leaves the rest to the next run (`ingest.unfinished`): each
    document's mark goes with its record, and the links still to make are written down first.
    """
    from doc_assistant.ingest import unfinished
    from doc_assistant.library import reingest

    written = 0
    indexed = list(document_ids)
    _write_down(indexed)
    for doc in reingest._load_docs(indexed):
        unfinished.trying(doc.id)
        passes: dict[str, tuple[str, dict[str, Any]]] = {}
        for name, fn in (
            ("figures", reingest._rerun_figures),
            ("references", reingest._rerun_references),
        ):
            facts: dict[str, Any] = {}
            try:
                status, detail = fn(doc, facts)
            except Exception as e:  # a pass must not lose a completed ingest
                log.warning("index_pass_failed", document_id=doc.id, part=name, error=str(e))
                status, detail = "error", f"{type(e).__name__}: {e}"
            if status != "ok":
                facts["reason"] = detail
            passes[name] = (status, facts)
        try:
            row = write_record(doc.id, "index", passes)
            unfinished.done(doc.id)
            if row is not None:
                written += 1
                rec = current_record(doc.id) if on_found is not None else None
                if on_found is not None and rec is not None:
                    first = rec["warnings"][0]["text"] if rec["warnings"] else None
                    on_found(doc.source_original, rec["summary"], first)
        except Exception as e:
            log.warning("extraction_record_failed", document_id=doc.id, error=str(e))
    link_references_to(indexed)
    return written


#: The documents whose references wait for the end of :func:`references_linked_once`, if in one.
_waiting: ContextVar[set[str] | None] = ContextVar("references_waiting", default=None)


@contextmanager
def references_linked_once() -> Iterator[None]:
    """Link the references of everything indexed or read again inside, once, at the end.

    Each linking reads every stored reference (4.7 s at 500,000 of them), so a list of a hundred
    re-runs did it a hundred times. What waits is written down too, so an app closed in the middle
    of the list links it at the next linking."""
    waiting: set[str] = set()
    token = _waiting.set(waiting)
    try:
        yield
    finally:
        _waiting.reset(token)
        if waiting:
            link_references_to(waiting)


def _waiting_file() -> Path:
    return Path(config.CACHE_PATH) / ".references-to-link"


def _write_down(document_ids: Collection[str]) -> None:
    try:
        with _waiting_file().open("a", encoding="utf-8") as f:
            f.writelines(f"{i}\n" for i in document_ids)
    except OSError as e:  # only an app closed in the middle would have needed it
        log.warning("references_to_link_not_written", error=str(e))


def _written_down() -> set[str]:
    try:
        return set(_waiting_file().read_text(encoding="utf-8").split())
    except OSError:
        return set()


def link_references_to(document_ids: Collection[str]) -> None:
    """Link the stored references that name these documents, and read again the ones an older
    reader stored (`library.reference_links`). Never fails the run that called it."""
    waiting = _waiting.get()
    if waiting is not None:
        waiting.update(document_ids)
        _write_down(document_ids)
        return
    left = _written_down()
    from doc_assistant.library.reference_links import refresh_references

    try:
        refresh_references({*document_ids, *left})
        if left:
            _waiting_file().unlink(missing_ok=True)
    except Exception as e:
        log.warning("references_refresh_failed", error=str(e))


# --- reading ---------------------------------------------------------------------------------- #


def as_dict(
    row: ExtractionRecord,
    current_hash: str | None,
    document_year: int | None = None,
    document_title: str | None = None,
    document_authors: str | None = None,
    document_doi: str | None = None,
    year_typed: bool = False,
) -> dict[str, Any]:
    """The record as the screens read it. ``document_year`` is the document's year now (its
    override, else what extraction found); ``document_title`` and ``document_authors`` are the
    machine's now (None when the user typed one), and ``year_typed`` says the year is the user's.
    All are read beside the record rather than stored in it, so a warning that
    reads them follows an edit or an import without a re-run."""
    detail = json.loads(row.detail_json)
    record: dict[str, Any] = {
        "created_at": row.created_at.isoformat(),
        "run_kind": row.run_kind,
        "states": {
            "references": row.references_state,
            "figures": row.figures_state,
            "tables": row.tables_state,
        },
        "stale": current_hash is not None and row.doc_hash != current_hash,
        "document_year": document_year,
        "document_title": document_title,
        "document_authors": document_authors,
        "document_doi": document_doi,
        "year_typed": year_typed,
        **{k: detail.get(k, {}) for k in ("text", "metadata", *_PASSES)},
    }
    record["warnings"] = [{"id": w.id, "text": w.text} for w in warnings_for(record)]
    record["summary"] = summary_line(record)
    return record


def _read_beside(doc: Document, meta: DocumentMeta | None) -> dict[str, Any]:
    """The fields the record's warnings read: the year as the reader sees it, and the machine's
    title and authors unless the user typed them (:func:`_w_title_not_on_first_page`)."""
    from doc_assistant.library.documents import effective_metadata

    return {
        "document_year": effective_metadata(doc, meta)[2],
        "document_title": None if meta is not None and meta.title_override else doc.title,
        "document_authors": None if meta is not None and meta.authors_override else doc.authors,
        "document_doi": doc.doi,
        "year_typed": meta is not None and bool(meta.year_override),
    }


def current_record(document_id: str) -> dict[str, Any] | None:
    """The newest record for a document, read for the screens, or None when never recorded."""
    with session_scope() as session:
        row = _latest(session, document_id)
        if row is None:
            return None
        doc = session.get(Document, document_id)
        if doc is None:
            return as_dict(row, None)
        meta = session.get(DocumentMeta, document_id)
        return as_dict(row, doc.doc_hash, **_read_beside(doc, meta))


def latest_records(session: Session, document_ids: set[str] | None) -> dict[str, dict[str, Any]]:
    """The newest record per document, read in one grouped query (never one per document)."""
    newest = (
        select(
            ExtractionRecord.document_id.label("doc_id"),
            func.max(ExtractionRecord.created_at).label("at"),
        )
        .group_by(ExtractionRecord.document_id)
        .subquery()
    )
    query = (
        select(ExtractionRecord, Document, DocumentMeta)
        .join(
            newest,
            (ExtractionRecord.document_id == newest.c.doc_id)
            & (ExtractionRecord.created_at == newest.c.at),
        )
        .join(Document, Document.id == ExtractionRecord.document_id)
        .outerjoin(DocumentMeta, DocumentMeta.document_id == ExtractionRecord.document_id)
    )
    out: dict[str, dict[str, Any]] = {}
    for row, doc, meta in session.execute(query).all():
        if document_ids is not None and row.document_id not in document_ids:
            continue
        out[row.document_id] = as_dict(row, doc.doc_hash, **_read_beside(doc, meta))
    return out
