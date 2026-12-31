"""Library-browser wire models (feature-library-browser.md — L1).

One document as the grid sees it (effective title/authors/year per ADR-013), the metadata
override PATCH body, the delete outcome (ADR-014), and the drill-in chunk view grouped into
parent blocks.

Sibling modules carry the rest of the Library surface: ``connections`` (the E4 exploration
bundle), ``folders`` (ADR-025 F1) and ``keywords`` (tag families). They are split apart because
the ``library`` router is split the same way — one file per sub-domain on both sides.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from apps.api.models._common import _as_utc

if TYPE_CHECKING:
    from doc_assistant.library import (
        ChunkContext,
        DocumentChunkView,
        DocumentFigureView,
        DocumentSummary,
        FigureView,
        ParentBlock,
        PassagePlace,
        SourceDocumentView,
    )
    from doc_assistant.library.by_meaning import CloseDocument


class MeaningSearchRequest(BaseModel):
    """The words to rank documents by. A body and not a query string, so what is searched for stays
    out of the engine's log of addresses."""

    text: str


class CloseDocumentPayload(BaseModel):
    """One document and the opening of its closest passage (``library.by_meaning``)."""

    document_id: str
    passage: str

    @classmethod
    def from_document(cls, d: CloseDocument) -> CloseDocumentPayload:
        return cls(document_id=d.document_id, passage=d.passage)


class LibraryDocumentPayload(BaseModel):
    """One document in the Library list (mirrors ``library.DocumentSummary``).

    ``title``/``authors``/``year`` are effective values (user override ?? auto); ``customized``
    is True when a user override is in force (ADR-013)."""

    id: str
    filename: str
    title: str | None
    authors: str | None
    year: int | None
    doi: str | None
    customized: bool
    #: paper, book, thesis, report or other (ADR-079). None = nobody said.
    kind: str | None
    #: Which of ``title``, ``authors``, ``year``, ``kind`` the user wrote.
    edited_fields: list[str]
    format: str
    health: str | None
    chunk_count: int | None
    page_count: int | None
    folders: list[str]
    folder_ids: list[str]
    #: The words the user put on it (ADR-078), which open ``keywords`` too.
    own_keywords: list[str]
    keywords: list[str]
    added_at: datetime | None
    # No file path: it was a fifth of the list at 10,000 documents and only the delete dialog read
    # it. The dialog asks `/source`, whose `path` is the file a delete would bin (ADR-046 §2).

    @classmethod
    def from_summary(cls, s: DocumentSummary) -> LibraryDocumentPayload:
        return cls(
            id=s.id,
            filename=s.filename,
            title=s.title,
            authors=s.authors,
            year=s.year,
            doi=s.doi,
            kind=s.kind,
            customized=s.customized,
            edited_fields=list(s.edited_fields),
            format=s.format,
            health=s.health,
            chunk_count=s.chunk_count,
            page_count=s.page_count,
            folders=list(s.folders),
            folder_ids=list(s.folder_ids),
            own_keywords=list(s.own_keywords),
            keywords=list(s.keywords),
            added_at=_as_utc(s.added_at) if s.added_at is not None else None,
        )


class LibraryDocumentMetaUpdate(BaseModel):
    """PATCH body for a document's user metadata overrides (ADR-013).

    The editor sends the whole small form; each field is the desired *effective* value. A blank
    string (or a value equal to the auto-extracted default) clears that field's override. ``kind``
    is the one the user chose; null is *Not set* (ADR-079)."""

    title: str | None = None
    authors: str | None = None
    year: int | None = None
    kind: Literal["paper", "book", "thesis", "report", "other"] | None = None


class DeleteResultPayload(BaseModel):
    """Outcome of a document delete (ADR-014)."""

    filename: str
    trashed_file: bool
    chunks_removed: int


class LibraryChildPayload(BaseModel):
    child_index: int
    text: str
    retrievable: bool


class LibraryParentPayload(BaseModel):
    parent_index: int
    parent_text: str
    children: list[LibraryChildPayload]

    @classmethod
    def from_block(cls, b: ParentBlock) -> LibraryParentPayload:
        return cls(
            parent_index=b.parent_index,
            parent_text=b.parent_text,
            children=[
                LibraryChildPayload(
                    child_index=c.child_index, text=c.text, retrievable=c.retrievable
                )
                for c in b.children
            ],
        )


class LibraryDocumentChunksPayload(BaseModel):
    """A document's header + its chunks grouped into parent blocks (browser detail)."""

    id: str
    filename: str
    format: str
    title: str | None
    authors: str | None
    year: int | None
    chunk_count: int | None
    health: str | None
    parents: list[LibraryParentPayload]
    child_count: int

    @classmethod
    def from_view(cls, v: DocumentChunkView) -> LibraryDocumentChunksPayload:
        return cls(
            id=v.id,
            filename=v.filename,
            format=v.format,
            title=v.title,
            authors=v.authors,
            year=v.year,
            chunk_count=v.chunk_count,
            health=v.health,
            parents=[LibraryParentPayload.from_block(b) for b in v.parents],
            child_count=v.child_count,
        )


class LibraryFigurePayload(BaseModel):
    """One figure in the per-document figure panel (L1b).

    Carries ``retrievable`` + ``not_retrievable_reason`` rather than only the raw columns: the
    panel's job is to show which figures the assistant can actually see, and a list that looked
    identical either way would hide that.
    """

    id: str
    page: int
    kind: str | None
    caption: str | None
    description: str | None
    extraction_method: str | None
    has_image: bool
    retrievable: bool
    not_retrievable_reason: str | None

    @classmethod
    def from_view(cls, v: FigureView) -> LibraryFigurePayload:
        return cls(
            id=v.id,
            page=v.page,
            kind=v.kind,
            caption=v.caption,
            description=v.description,
            extraction_method=v.extraction_method,
            has_image=v.has_image,
            retrievable=v.retrievable,
            not_retrievable_reason=v.not_retrievable_reason,
        )


class LibraryDocumentFiguresPayload(BaseModel):
    """A document's figures, addressed separately from its text chunks.

    Figures are a different kind of object from prose and get their own panel; the counts let
    the header state the corpus truth ("10 figures, 2 searchable") without the client
    recomputing it from the list.
    """

    id: str
    filename: str
    title: str | None
    figures: list[LibraryFigurePayload]
    total: int
    retrievable_count: int
    captioned_count: int
    missing_image_count: int

    @classmethod
    def from_view(cls, v: DocumentFigureView) -> LibraryDocumentFiguresPayload:
        return cls(
            id=v.id,
            filename=v.filename,
            title=v.title,
            figures=[LibraryFigurePayload.from_view(f) for f in v.figures],
            total=v.total,
            retrievable_count=v.retrievable_count,
            captioned_count=v.captioned_count,
            missing_image_count=v.missing_image_count,
        )


# ============================================================
# Per-part re-ingest (ADR-048, ROADMAP 20/21)
# ============================================================


class ReingestPartPayload(BaseModel):
    """One re-runnable part, as the registry declares it.

    Served rather than hardcoded in the client on purpose: `cost` is the thing that makes the
    control honest, and a copy of it in the UI would drift from `docs/performance.md` silently.
    Mirrors ``doc_assistant.library.reingest.ReingestPart``.
    """

    id: str
    label: str
    blurb: str
    cost: str
    moves_identity: bool


class ReingestOptionsPayload(BaseModel):
    """What the re-run control offers, and what it deliberately does not.

    ``corpus_wide`` names the passes that have no per-document form (ADR-048) so the UI can say
    why there is no button, rather than leaving a user to conclude the feature is missing.
    """

    parts: list[ReingestPartPayload]
    corpus_wide: list[str]


class ReingestRequest(BaseModel):
    """POST body: which documents, which parts. One document is row 20; many is row 21."""

    document_ids: list[str] = Field(min_length=1)
    parts: list[str] = Field(min_length=1)


class ReingestOutcomePayload(BaseModel):
    """What one part did to one document. ``status`` is ok | skipped | error, and a skip always
    carries its reason in ``detail`` — 'nothing happened' is the failure this feature cannot
    afford. ``label`` is the part's name as the *Re-run…* dialog gives it."""

    part: str
    label: str
    status: str
    detail: str


class RerunLivePayload(BaseModel):
    """This document's re-run in the engine's list, while the list still matters to it."""

    #: ``waiting`` behind ``ahead`` items; ``running``; ``not_started`` (the list was stopped
    #: first); ``failed`` (the re-run itself stopped, with its reason in ``detail``).
    state: Literal["waiting", "running", "not_started", "failed"]
    ahead: int
    detail: str | None


class RerunReportPayload(BaseModel):
    """The last re-run, kept with the document. ``finished_at`` is null for one still working, or
    one the engine never finished."""

    started_at: datetime
    finished_at: datetime | None
    parts: list[str]
    outcomes: list[ReingestOutcomePayload]


class DocumentRerunPayload(BaseModel):
    """GET …/documents/{id}/rerun: where this document's re-run stands, and what the last did."""

    document_id: str
    live: RerunLivePayload | None
    report: RerunReportPayload | None


class ChunkContextPayload(BaseModel):
    """Where a cited chunk sits in its source (ROADMAP 19).

    Mirrors ``doc_assistant.library.ChunkContext``. **`page` is now populated for text parents
    too** (ADR-050 D2): the parent-child path — which is what a chat citation comes from — still
    does not *record* a page, but the cache's `<!-- page:N -->` markers plus the recorded offset
    give one at read time. It stays nullable, because a cache without markers has no page to give,
    and the character position remains the thing that is always available.
    """

    document_id: str
    filename: str
    text: str
    before: str
    after: str
    char_start: int
    char_end: int
    doc_chars: int
    page: int | None
    at_document_start: bool
    at_document_end: bool

    @classmethod
    def from_context(cls, c: ChunkContext) -> ChunkContextPayload:
        return cls(
            document_id=c.document_id,
            filename=c.filename,
            text=c.text,
            before=c.before,
            after=c.after,
            char_start=c.char_start,
            char_end=c.char_end,
            doc_chars=c.doc_chars,
            page=c.page,
            at_document_start=c.at_document_start,
            at_document_end=c.at_document_end,
        )


# ============================================================
# Source viewer (ADR-050, ROADMAP 18)
# ============================================================


class MissingFilesPayload(BaseModel):
    """GET /api/library/missing-files — the documents whose file cannot be opened now, by id.

    ``file``: its folder is there and it is not. ``drive``: the folder it was added from cannot be
    reached. ``outside``: it lies outside this library's folders."""

    missing: dict[str, Literal["file", "drive", "outside"]]
    #: How many documents were looked at.
    checked: int


class SourceDocumentPayload(BaseModel):
    """What the source pane needs before it renders anything — including why it cannot.

    Deliberately not a 404 when the *file* is missing: the app knows this document, it just
    cannot reach its bytes right now, and `available=False` + `reason` is the difference between
    a broken pane and a sentence a user can act on (ADR-050 D4). `pageable` is False for a format
    that has no pages at all, which is a property of the format and not a failure (D3).
    """

    document_id: str
    filename: str
    format: str
    page_count: int | None
    available: bool
    pageable: bool
    path: str | None = None
    reason: str | None = None

    @classmethod
    def from_view(cls, v: SourceDocumentView) -> SourceDocumentPayload:
        return cls(
            document_id=v.document_id,
            filename=v.filename,
            format=v.format,
            page_count=v.page_count,
            available=v.available,
            pageable=v.pageable,
            path=v.path,
            reason=v.reason,
        )


class ChunkLocationPayload(BaseModel):
    """Where a cited chunk is (ADR-050 D2). Mirrors ``doc_assistant.library.ChunkLocation``.

    ``page`` is nullable and ``document_id`` is not, which is the honest shape: a chunk always
    belongs to a document, and cannot always be placed on a page.
    """

    document_id: str
    page: int | None


class PageMarkPayload(BaseModel):
    """A passage's place on one page (ROADMAP 24). Mirrors ``doc_assistant.library.PageMark``.

    ``areas`` are ``[x0, y0, x1, y1]`` as shares of the page (0 to 1), so they fit its picture at
    any size. ``state``: ``marked`` whole, ``part`` of it, or ``not_found`` (no areas).
    """

    page: int
    state: Literal["marked", "part", "not_found"]
    areas: list[tuple[float, float, float, float]]
    column: Literal["left", "right"] | None
    top: float | None


class ContentsLinePayload(BaseModel):
    """One line of the PDF's own contents. Mirrors ``source_view.ContentsLine``."""

    title: str
    level: int
    page: int


class PassagePlacePayload(BaseModel):
    """Every page a cited passage is printed on, in order; none when it cannot be said."""

    document_id: str
    pages: list[PageMarkPayload]

    @classmethod
    def from_place(cls, place: PassagePlace) -> PassagePlacePayload:
        return cls(
            document_id=place.document_id,
            pages=[
                PageMarkPayload(
                    page=m.page, state=m.state, areas=m.areas, column=m.column, top=m.top
                )
                for m in place.pages
            ],
        )
