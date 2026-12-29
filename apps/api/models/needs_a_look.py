"""Wire models for *Needs a look*, the older documents and *find in this paper* (ROADMAP 127).

Mirrors `doc_assistant.library.needs_a_look` and `doc_assistant.library.find_in_document`; the
TypeScript side is `core/types/needsALook.ts` and `core/types/findInDocument.ts`.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from doc_assistant.library.find_in_document import DocumentFind
    from doc_assistant.library.needs_a_look import Looks


class LookFindingPayload(BaseModel):
    """What is wrong, what it changes in an answer, and which action settles it."""

    kind: str
    text: str
    effect: str
    action: Literal["pages", "metadata", "report", "check", "health", "mark"]
    finding: str
    page: int | None


class LookedDocumentPayload(BaseModel):
    document_id: str
    findings: list[LookFindingPayload]


class FieldCheckPayload(BaseModel):
    """A title, authors or a year to check: ``label`` is the mark beside its value."""

    field: Literal["title", "authors", "year"]
    missing: bool
    label: str
    kind: str
    finding: str


class MetadataToCheckPayload(BaseModel):
    document_id: str
    fields: list[FieldCheckPayload]


class NeedsALookPayload(BaseModel):
    """``older`` counts the documents an older version read. ``offer`` names the offer to read them
    again, by this version and this library, so *Not now* lasts until the next version."""

    documents: list[LookedDocumentPayload]
    metadata: list[MetadataToCheckPayload]
    older: int
    offer: str

    @classmethod
    def from_looks(cls, looks: Looks, offer: str) -> NeedsALookPayload:
        return cls(
            documents=[
                LookedDocumentPayload(
                    document_id=doc_id,
                    findings=[LookFindingPayload(**asdict(f)) for f in findings],
                )
                for doc_id, findings in looks.documents.items()
            ],
            metadata=[
                MetadataToCheckPayload(
                    document_id=doc_id,
                    fields=[FieldCheckPayload(**asdict(c)) for c in checks],
                )
                for doc_id, checks in looks.metadata.items()
            ],
            older=len(looks.older),
            offer=offer,
        )


class SettleLookRequest(BaseModel):
    """*It's fine* (``fine``), or its undo, on the finding the screen showed."""

    document_id: str
    kind: str
    finding: str = Field(max_length=64)
    fine: bool


class ReadAgainPayload(BaseModel):
    total: int


class FoundLinePayload(BaseModel):
    page: int | None
    count: int
    before: str
    match: str
    after: str
    wide_before: str | None
    wide_after: str | None


class DocumentFindPayload(BaseModel):
    """Where some words are in a document: one line a page when ``pages``, else one a place."""

    document_id: str
    state: Literal["found", "none", "too_short", "no_text"]
    pages: bool
    total: int
    lines: list[FoundLinePayload]
    pages_without_text: int

    @classmethod
    def from_find(cls, found: DocumentFind) -> DocumentFindPayload:
        return cls(**asdict(found))
