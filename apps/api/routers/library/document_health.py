"""Why a document is *healthy*, *marginal* or *broken*, for one document and for the flagged ones.

Read-only and thin over `doc_assistant.library.document_health`, which works the reasons out from
the stored passages when asked.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from apps.api.models.document_health import (
    DocumentHealthPayload,
    DocumentHealthReplyPayload,
    FlaggedHealthPayload,
    HealthWordsPayload,
)

router = APIRouter()


def _words() -> HealthWordsPayload:
    from doc_assistant.ingest.health import ABOUT, MEANINGS

    return HealthWordsPayload(about=ABOUT, meanings=dict(MEANINGS))


@router.get("/api/library/documents/{doc_id}/health")
def document_health(doc_id: str) -> DocumentHealthReplyPayload:
    """One document's check: its verdict, the reasons, and what was measured."""
    from doc_assistant.library.document_health import document_health as read

    found = read(doc_id)
    if found is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocumentHealthReplyPayload(
        words=_words(), health=DocumentHealthPayload.from_view(found)
    )


@router.get("/api/library/flagged")
def flagged_documents(folder_id: str | None = None) -> FlaggedHealthPayload:
    """The marginal and broken documents with their reasons, the broken first, a screenful at
    most; an unknown folder holds none."""
    from doc_assistant.library.document_health import flagged_health

    return FlaggedHealthPayload.from_view(flagged_health(folder_id), _words())
