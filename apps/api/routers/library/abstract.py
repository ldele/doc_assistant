"""Library abstract: what a document says it is about, for the top of its page (review item 13).

Read-only and thin over `doc_assistant.library.abstract`, which reads the extracted text and
stores nothing.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from apps.api.models.abstract import DocumentAbstractPayload

router = APIRouter()


@router.get("/api/library/documents/{doc_id}/abstract")
def document_abstract(doc_id: str) -> DocumentAbstractPayload:
    """The abstract printed under an *Abstract* label, or the reason there is none to show."""
    from doc_assistant.library.abstract import document_abstract as read_abstract

    view = read_abstract(doc_id)
    if view is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocumentAbstractPayload.from_view(doc_id, view)
