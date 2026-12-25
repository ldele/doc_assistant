"""Wire models for the check behind *healthy*, *marginal* and *broken*.

Mirrors ``library.document_health``; the words (what the check is, what each verdict means) are
``ingest.health``'s, served so no screen writes its own. ``core/types/documentHealth.ts`` mirrors
these names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from doc_assistant.library.document_health import DocumentHealth, FlaggedHealth


class DocumentHealthPayload(BaseModel):
    document_id: str
    #: The document's title, else its file name.
    name: str
    #: The verdict kept when the document was indexed; null when it was never checked.
    status: str | None
    #: What the same passages give today; null when they could not be read.
    now: str | None
    reasons: list[str]
    measured: list[str]

    @classmethod
    def from_view(cls, v: DocumentHealth) -> DocumentHealthPayload:
        return cls(
            document_id=v.document_id,
            name=v.name,
            status=v.status,
            now=v.now,
            reasons=list(v.reasons),
            measured=list(v.measured),
        )


class HealthWordsPayload(BaseModel):
    """What the check is, and what each verdict means."""

    about: str
    meanings: dict[str, str]


class DocumentHealthReplyPayload(BaseModel):
    words: HealthWordsPayload
    health: DocumentHealthPayload


class FlaggedHealthPayload(BaseModel):
    """The flagged documents of the library or a folder: how many, and the first with reasons."""

    words: HealthWordsPayload
    total: int
    shown: list[DocumentHealthPayload]

    @classmethod
    def from_view(cls, v: FlaggedHealth, words: HealthWordsPayload) -> FlaggedHealthPayload:
        return cls(
            words=words,
            total=v.total,
            shown=[DocumentHealthPayload.from_view(d) for d in v.shown],
        )
