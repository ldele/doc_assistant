"""Wire models for the search window's *In your library?*.

Mirrors ``services.library_check``; ``core/types/inLibrary.ts`` mirrors these names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from doc_assistant.services.library_check import LibraryAnswer

Outcome = Literal["found", "little", "not_found", "empty"]


class InLibraryRequest(BaseModel):
    """What was typed. In the body, so it is in no address and no log of addresses."""

    question: str = Field(min_length=1, max_length=2000)


class NearPassagePayload(BaseModel):
    #: What opens the passage in its document; null when it cannot be placed.
    chunk_key: str | None
    page: int | None
    excerpt: str


class NearestDocumentPayload(BaseModel):
    document_id: str | None
    title: str
    passages: list[NearPassagePayload]


class InLibraryPayload(BaseModel):
    #: ``found``, ``little`` (no telling), ``not_found``, or ``empty``: no documents yet.
    outcome: Outcome
    #: The words typed that no document holds, when they counted.
    missing_words: list[str]
    documents: list[NearestDocumentPayload]

    @classmethod
    def from_view(cls, v: LibraryAnswer) -> InLibraryPayload:
        return cls(
            outcome=cast(Outcome, v.outcome),
            missing_words=v.missing_words,
            documents=[
                NearestDocumentPayload(
                    document_id=d.document_id,
                    title=d.title,
                    passages=[
                        NearPassagePayload(chunk_key=p.chunk_key, page=p.page, excerpt=p.excerpt)
                        for p in d.passages
                    ],
                )
                for d in v.documents
            ],
        )
