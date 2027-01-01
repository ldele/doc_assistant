"""Citation queries (Phase 4) — resolved in-corpus citation edges, both directions."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal
from urllib.parse import quote, quote_plus

import structlog
from sqlalchemy import literal_column, or_, select
from sqlalchemy.orm import aliased

from doc_assistant.db.models import Citation, Document
from doc_assistant.db.session import session_scope
from doc_assistant.db.shown import shown
from doc_assistant.ingest.citations import (
    MIN_CONTAINED_TITLE_CHARS,
    READ_FROM_TEXT,
    resolution_is_credible,
)
from doc_assistant.ingest.reference_entry import Entry, read_entry

log = structlog.get_logger(__name__)

# Both this module's own public names **and** the two re-exports. Listing only the re-exports
# declared this module's API to be two symbols it does not own and hid every one it does — which
# is what `import *` and any tooling that honours `__all__` would then have believed.
__all__ = [
    "MIN_CONTAINED_TITLE_CHARS",
    "REFERENCES_CAP",
    "CitationEdge",
    "CitationGraph",
    "DocumentReference",
    "DocumentReferences",
    "GraphEdge",
    "GraphNode",
    "cited_by",
    "cites_out",
    "credible_citation_pairs",
    "document_references",
    "graph_subgraph",
    "plausible_year",
    "reresolve_stored_citations",
    "resolution_is_credible",
    "web_link",
]

# ============================================================
# Citation queries (Phase 4)
# ============================================================


@dataclass
class GraphNode:
    """One node in a citation subgraph."""

    id: str
    filename: str
    title: str | None
    is_center: bool


@dataclass
class GraphEdge:
    """One directed edge in a citation subgraph."""

    source: str
    target: str


@dataclass
class CitationGraph:
    """Result of `graph_subgraph` — typed alternative to dict[str, Any]."""

    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)


@dataclass
class CitationEdge:
    """A single citation edge — source -> target, internal or external."""

    raw_text: str | None
    target_title: str | None
    target_authors: str | None
    target_year: int | None
    target_doi: str | None
    target_document_id: str | None  # None = external (not in library)
    target_filename: str | None  # convenience for UI
    extraction_method: str | None
    confidence: float | None


def _names_it(row: Any) -> bool:
    """Whether a stored link still agrees with the document it points to (KI-45). ``row`` holds
    the reference's own title and DOI and, as ``library_*``, the linked document's.

    Asked wherever a stored link is read: a row can predate today's matcher, and a document's
    title can have been corrected since."""
    return row.target_document_id is not None and resolution_is_credible(
        parsed_title=row.target_title,
        parsed_doi=row.target_doi,
        library_title=row.library_title,
        library_doi=row.library_doi,
    )


def _row_to_edge(row: Any) -> CitationEdge:
    linked = _names_it(row)
    return CitationEdge(
        raw_text=row.raw_citation_text,
        target_title=row.target_title,
        target_authors=row.target_authors,
        target_year=row.target_year,
        target_doi=row.target_doi,
        target_document_id=row.target_document_id if linked else None,
        target_filename=row.target_filename if linked else None,
        extraction_method=row.extraction_method,
        confidence=row.confidence,
    )


def cites_out(doc_id: str) -> list[CitationEdge]:
    """Return all citations this doc makes (papers it cites), newest first."""
    from doc_assistant.db.models import Citation

    with session_scope() as session:
        stmt = (
            select(
                Citation.raw_citation_text,
                Citation.target_title,
                Citation.target_authors,
                Citation.target_year,
                Citation.target_doi,
                Citation.target_document_id,
                Document.filename.label("target_filename"),
                shown("title").label("library_title"),
                Document.doi.label("library_doi"),
                Citation.extraction_method,
                Citation.confidence,
            )
            .outerjoin(Document, Document.id == Citation.target_document_id)
            .where(Citation.source_document_id == doc_id)
            .order_by(Citation.target_year.desc().nulls_last(), Citation.target_authors)
        )
        return [_row_to_edge(r) for r in session.execute(stmt).all()]


# ============================================================
# The reference list (the Library document view's References block)
# ============================================================
# The bibliography as the *paper* carries it, not as the graph sees it: one list, every
# extracted reference in it, and the ones that are already in the library carrying the id
# that makes them a link. `document_connections` deliberately splits the same rows into
# resolved/unresolved for the exploration panel — a reader looking at a reference list
# wants neither split nor a semantic neighbour.


# A publication year outside this window is extraction noise, not a year: the regex sometimes
# lifts an identifier or a page number out of a reference line (5 of this corpus's 4,282 parsed
# years land in 2034-2089). Structural bounds — nothing below is corpus-tuned — but they matter
# for ordering as much as for display: sorting newest-first would otherwise put every corrupt
# value at the top of the list, where it is the first thing the reader sees.
MIN_PLAUSIBLE_YEAR = 1800


def plausible_year(year: int | None, *, today: date | None = None) -> int | None:
    """The year if it can be a publication year, else ``None`` (unknown, shown as nothing)."""
    if year is None:
        return None
    latest = (today or date.today()).year + 1  # a paper can carry next year's date in press
    return year if MIN_PLAUSIBLE_YEAR <= year <= latest else None


@dataclass
class DocumentReference:
    """One entry in a document's reference list.

    ``target_document_id`` set ⇒ this reference is a document the user already owns, and the UI
    renders it as a link. The parts (``number`` to ``arxiv_id``) are *extraction output* parsed
    from ``raw_text`` — shown as such, never as metadata the library vouches for.
    ``library_title`` is the owned document's own title, which is the trustworthy label when the
    two disagree.

    ``split`` False: the text did not come apart into enough parts to stand for the entry, so the
    screen shows ``raw_text``. ``web_url`` is where the work can be looked for (:func:`web_link`).
    """

    raw_text: str | None
    number: str | None
    title: str | None
    authors: str | None
    year: int | None
    venue: str | None
    doi: str | None
    arxiv_id: str | None
    split: bool
    web_kind: WebKind | None
    web_url: str | None
    target_document_id: str | None
    target_filename: str | None
    library_title: str | None


@dataclass
class DocumentReferences:
    """A document's reference list + the counts that keep a capped list honest.

    ``total`` is every extracted reference, ``in_library`` how many resolve to an owned
    document, ``shown`` the length of ``references`` — so the UI can say "showing N of M"
    rather than truncating in silence.
    """

    references: list[DocumentReference]
    total: int
    in_library: int
    shown: int


# Payload bound for the reference list. A wire-size cap, not a corpus-tuned threshold: the
# full count travels as `total`, and `document_references` spends the budget on the resolved
# rows first, so raising or lowering it can never drop a reference the user owns. A thousand
# entries are about 0.7 MB; a longer list is a book's.
REFERENCES_CAP = 1000

WebKind = Literal["doi", "arxiv", "search"]

#: A title that runs on past this is an entry the reader could not take apart.
MAX_TITLE_CHARS = 300

#: How much of a title a search is given: enough to be exact, short enough for an address.
SEARCH_TITLE_CHARS = 200


def web_link(
    *, doi: str | None, arxiv_id: str | None, title: str | None
) -> tuple[WebKind, str] | tuple[None, None]:
    """Where a reference can be looked for on the web: ``(kind, address)``.

    ``doi`` and ``arxiv`` are the work's own page; ``search`` looks its title up. Nothing is
    fetched here and nothing is checked: the address is for the person's browser, when they press
    *Find on the web*. The window opens these three sites and no other
    (`open_reference_page`, `apps/desktop/src-tauri/src/lib.rs`; docs/security.md)."""
    if doi:
        return "doi", "https://doi.org/" + quote(doi, safe="/:;()._-")
    if arxiv_id:
        return "arxiv", "https://arxiv.org/abs/" + quote(arxiv_id, safe="/._-")
    if title:
        return "search", "https://scholar.google.com/scholar?q=" + quote_plus(
            title[:SEARCH_TITLE_CHARS]
        )
    return None, None


def _is_split(e: Entry) -> bool:
    """Whether the parts can stand for the entry: a title and one part more, or, in a list that
    prints no titles (`Smith J., 2011, MNRAS, 441, 3359`), the authors and where it was
    published. A title with nothing beside it is the whole text under another name."""
    if e.title is not None:
        rest = (e.authors, e.year, e.venue, e.doi, e.arxiv_id)
        return len(e.title) <= MAX_TITLE_CHARS and any(p is not None for p in rest)
    return e.authors is not None and e.venue is not None


def _entry(row: Any) -> Entry:
    """A stored row's parts, read from its own text, so a row an older reader wrote shows what
    today's reads. A row with no text, or not read from one, shows what was stored."""
    if row.raw_citation_text and row.extraction_method in READ_FROM_TEXT:
        return read_entry(row.raw_citation_text)
    return Entry(
        number=None,
        authors=row.target_authors,
        year=row.target_year,
        title=row.target_title,
        doi=row.target_doi,
    )


def document_references(doc_id: str, *, cap: int = REFERENCES_CAP) -> DocumentReferences | None:
    """One document's reference list, or ``None`` if the document is unknown (⇒ 404).

    A pure read over the ``citations`` sidecar — no model, no network, no writes. A document
    with no extracted references returns an empty list, not ``None`` (the 0-doc contract):
    "this paper's bibliography was never extracted" is an ordinary state, not an error.

    **Every stored resolution is re-checked here** (``resolution_is_credible``). One that no
    longer agrees with the document it names keeps its place in the list and loses only its
    link — see that function for why the write side cannot be trusted on its own.

    **Order is the paper's own.** A row from before positions were recorded falls back to its
    place in the table, which is the order it was written in.

    **The cap never drops a reference the user owns:** linked rows are taken first, the
    remainder fills with the rest, and the merged list keeps the paper's order.
    """
    with session_scope() as session:
        if session.get(Document, doc_id) is None:
            return None
        rows = session.execute(
            select(
                Citation.raw_citation_text,
                Citation.entry_number,
                Citation.target_title,
                Citation.target_authors,
                Citation.target_year,
                Citation.target_doi,
                Citation.target_document_id,
                Citation.extraction_method,
                Document.filename.label("target_filename"),
                shown("title").label("library_title"),
                Document.doi.label("library_doi"),
            )
            .outerjoin(Document, Document.id == Citation.target_document_id)
            .where(Citation.source_document_id == doc_id)
            .order_by(Citation.position, literal_column("citations.rowid"))
        ).all()

    refs: list[DocumentReference] = []
    for row in rows:
        e = _entry(row)
        linked = _names_it(row)
        split = _is_split(e)
        # An entry that ran into its neighbour can carry the neighbour's address: no link then.
        kind, url = (
            web_link(doi=e.doi, arxiv_id=e.arxiv_id, title=e.title) if split else (None, None)
        )
        refs.append(
            DocumentReference(
                raw_text=row.raw_citation_text,
                number=row.entry_number or e.number,
                title=e.title,
                authors=e.authors,
                year=plausible_year(e.year),
                venue=e.venue,
                doi=e.doi,
                arxiv_id=e.arxiv_id,
                split=split,
                web_kind=kind,
                web_url=url,
                target_document_id=row.target_document_id if linked else None,
                target_filename=row.target_filename if linked else None,
                library_title=row.library_title if linked else None,
            )
        )

    in_library = sum(1 for r in refs if r.target_document_id is not None)
    if len(refs) > cap:
        owned = [(i, r) for i, r in enumerate(refs) if r.target_document_id is not None]
        rest = [(i, r) for i, r in enumerate(refs) if r.target_document_id is None]
        kept = owned[:cap] + rest[: max(0, cap - len(owned))]
        # Restore the single reading order the caller was promised.
        refs = [r for _, r in sorted(kept, key=lambda pair: pair[0])]

    return DocumentReferences(
        references=refs,
        total=len(rows),
        in_library=in_library,
        shown=len(refs),
    )


def credible_citation_pairs(doc_ids: Collection[str] | None = None) -> list[tuple[str, str]]:
    """Every ``(citing document, cited document)`` link between library documents that holds,
    one per reference. ``doc_ids``: only links into or out of these."""
    cited = aliased(Document)
    stmt = (
        select(
            Citation.source_document_id,
            Citation.target_document_id,
            Citation.target_title,
            Citation.target_doi,
            shown("title", cited).label("library_title"),
            cited.doi.label("library_doi"),
        )
        .join(cited, cited.id == Citation.target_document_id)
        .order_by(literal_column("citations.rowid"))
    )
    if doc_ids is not None:
        stmt = stmt.where(
            or_(
                Citation.source_document_id.in_(doc_ids),
                Citation.target_document_id.in_(doc_ids),
            )
        )
    with session_scope() as session:
        rows = session.execute(stmt).all()
    return [(str(r.source_document_id), str(r.target_document_id)) for r in rows if _names_it(r)]


def cited_by(doc_id: str) -> list[tuple[str, str, str | None]]:
    """Return (source_doc_id, source_filename, raw_citation_text) for incoming citations."""
    cited = aliased(Document)
    with session_scope() as session:
        stmt = (
            select(
                Document.id,
                Document.filename,
                Citation.raw_citation_text,
                Citation.target_document_id,
                Citation.target_title,
                Citation.target_doi,
                shown("title", cited).label("library_title"),
                cited.doi.label("library_doi"),
            )
            .join(Citation, Citation.source_document_id == Document.id)
            .join(cited, cited.id == Citation.target_document_id)
            .where(Citation.target_document_id == doc_id)
            .order_by(Document.filename)
        )
        return [
            (str(r.id), str(r.filename), r.raw_citation_text)
            for r in session.execute(stmt).all()
            if _names_it(r)
        ]


def graph_subgraph(doc_id: str, depth: int = 1) -> CitationGraph:
    """Return a CitationGraph centered on doc_id (internal edges only)."""
    known = {doc_id}
    frontier = {doc_id}
    edges: dict[tuple[str, str], None] = {}  # a set that keeps its order
    for _ in range(depth):
        found: set[str] = set()
        for pair in credible_citation_pairs(frontier):
            edges[pair] = None
            found.update(pair)
        frontier = found - known
        known |= found
        if not frontier:
            break

    with session_scope() as session:
        named = {
            str(i): GraphNode(id=str(i), filename=f, title=t, is_center=i == doc_id)
            for i, f, t in session.execute(
                select(Document.id, Document.filename, Document.title).where(
                    Document.id.in_(known)
                )
            ).all()
        }
    if doc_id not in named:
        return CitationGraph()
    nodes = [named.pop(doc_id), *named.values()]
    return CitationGraph(nodes=nodes, edges=[GraphEdge(source=s, target=t) for s, t in edges])


def reresolve_stored_citations(*, apply: bool = False) -> dict[str, int]:
    """Recompute ``target_document_id`` for every stored citation. Returns a before/after count.

    **Resolution was frozen at extraction time** (KI-45 defect 2): `target_document_id` is
    computed once, when the citing document is parsed, so each row records what the library looked
    like that day. The corpus has since grown and gained titles and DOIs, and — more importantly —
    the matcher itself has been corrected. Neither improvement reaches a stored row on its own,
    because `extract_citations` returns early for a document that already has rows.

    This pass closes that gap without re-extraction: it re-runs the *current* matcher over the
    *stored* parsed fields. No PDF is opened, no text is re-parsed, nothing is deleted. A row
    whose reference no longer resolves has its link cleared, which is the honest outcome — the
    paper still cites it, we simply no longer claim to hold it.

    Dry by default. ``apply=False`` reports what would change and writes nothing.
    """
    from doc_assistant.ingest.citations import (
        LibraryIndex,
        ParsedCitation,
        load_library_candidates,
        match_to_library,
    )

    # Read the library **once**, before the session below opens. Left to itself `match_to_library`
    # opens its own session per call and scans the document table twice inside it — a nested
    # session per citation row, and O(citations x documents) overall.
    index = LibraryIndex(load_library_candidates())

    stats = {"rows": 0, "before": 0, "after": 0, "gained": 0, "lost": 0, "changed": 0}
    with session_scope() as session:
        rows = session.execute(select(Citation)).scalars().all()
        for row in rows:
            stats["rows"] += 1
            old = row.target_document_id
            if old:
                stats["before"] += 1
            parsed = ParsedCitation(
                raw_text=row.raw_citation_text or "",
                doi=row.target_doi,
                title=row.target_title,
                authors=row.target_authors,
                year=row.target_year,
                extraction_method=row.extraction_method or "",
                confidence=row.confidence or 0.0,
            )
            new = match_to_library(parsed, candidates=index)
            # A self-citation is not a link worth storing: a document's own reference list
            # resolving to itself tells the reader nothing and pollutes the citation graph.
            if new == row.source_document_id:
                new = None
            if new:
                stats["after"] += 1
            if new != old:
                if old and not new:
                    stats["lost"] += 1
                elif new and not old:
                    stats["gained"] += 1
                else:
                    stats["changed"] += 1
                if apply:
                    row.target_document_id = new
        if not apply:
            session.rollback()
    log.info("citations_reresolved", **stats, applied=apply)
    return stats
