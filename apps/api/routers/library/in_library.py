"""*In your library?*: whether the library covers what was typed in the search window.

Thin over `services.library_check`. A POST that writes nothing: the question stays out of the
address.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from apps.api.models.in_library import InLibraryPayload, InLibraryRequest

router = APIRouter()


@router.post("/api/library/in-library")
def in_library(body: InLibraryRequest, request: Request) -> InLibraryPayload:
    """The outcome, and the nearest documents with their passages. One search, no model call."""
    from doc_assistant.services.library_check import in_your_library

    rag = request.app.state.controller.rag
    return InLibraryPayload.from_view(
        in_your_library(rag.retrieve_with_scores, rag.library_holds, body.question)
    )
