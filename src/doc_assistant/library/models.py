"""Plain dataclasses returned across the library boundary.

No SQLAlchemy models cross this line: callers get inert data, free of
session-lifecycle concerns."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# ============================================================
# Data classes (returned to UI)
# ============================================================


@dataclass
class DocumentSummary:
    """One row in the library list.

    ``title``/``authors``/``year`` are the **effective** values (user override ?? auto-extracted);
    ``customized`` is True when a ``DocumentMeta`` override is in force for any of them, or for the
    kind (ADR-013).
    """

    id: str
    filename: str
    title: str | None
    format: str
    health: str | None
    chunk_count: int | None
    page_count: int | None
    authors: str | None = None
    year: int | None = None
    #: Read from the document only: the user has no override of it.
    doi: str | None = None
    customized: bool = False
    #: ``library.kinds.KINDS``: the user's, else the imported catalogue's. None = nobody said.
    kind: str | None = None
    #: Which of ``title``, ``authors``, ``year`` and ``kind`` the user wrote; the rest
    #: came from the document or a catalogue.
    edited_fields: list[str] = field(default_factory=list)
    folders: list[str] = field(default_factory=list)
    folder_ids: list[str] = field(default_factory=list)
    #: The words a person put on it (ADR-078); they come first in ``keywords`` too.
    own_keywords: list[str] = field(default_factory=list)
    #: Every keyword it shows: the person's, then the ones the app found.
    keywords: list[str] = field(default_factory=list)
    added_at: datetime | None = None
    #: Where the file actually is, verbatim from ``Document.source_original``.
    #:
    #: Carried on the list row because the delete dialog has to *name* it before offering to bin
    #: it (ADR-046 §2): "…from C:\\Users\\…\\Zotero\\storage\\ABC123" rather than an
    #: abstract "the file". Shown for every document, not only referenced ones — a copied
    #: document's path is inside the Provenote folder, which is equally worth seeing before a
    #: destructive click, and it means the UI needs no join to ``SourceFile.origin``.
    source_path: str | None = None


@dataclass(frozen=True)
class ListedDocument:
    """A document as a short list names it: ``title`` falls back to the file name, never empty."""

    id: str
    title: str
    authors: str | None = None
    year: int | None = None


@dataclass(frozen=True)
class LibraryListing:
    """What ``/library`` shows: ``documents`` are the ``matching`` ones added last, a few of them;
    ``total`` counts the whole library. ``format`` and ``health`` are the filter asked for."""

    total: int
    matching: int
    documents: list[ListedDocument] = field(default_factory=list)
    format: str | None = None
    health: str | None = None


@dataclass
class DocumentDetails:
    """Full details for one document."""

    id: str
    filename: str
    title: str | None
    authors: str | None
    year: int | None
    doi: str | None
    notes: str | None
    format: str
    doc_hash: str
    source_original: str
    source_cache: str | None
    extractor_used: str | None
    extraction_health: str | None
    chunk_count: int | None
    page_count: int | None
    extracted_at: datetime | None
    added_at: datetime | None
    updated_at: datetime | None
    folders: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    ingestion_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LibrarySummary:
    """High-level counts for the whole library."""

    total_documents: int
    total_chunks: int
    by_health: dict[str, int]
    by_format: dict[str, int]
