"""Suggested concepts (ADR-080) and one concept's mentions (ADR-059).

The list is derived, so making it is a background run like the graph's rebuild (202 + poll,
ADR-017 B1). An answer is the user's and writes the vocabulary: these are routes of *Manage
keywords*, the one place that does (ADR-017 A1), and the Graph tab only opens that view."""

from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from apps.api.models.concept_suggestions import (
    ConceptMentionsPayload,
    SuggestionAnswerRequest,
    SuggestionAnswerResponse,
    SuggestionListPayload,
)
from apps.api.services import _BackgroundStatus, log

router = APIRouter()


@router.get("/api/concepts/suggestions")
def get_suggestions() -> SuggestionListPayload:
    """What is left to answer and what was answered. Empty lists and a null `built_at` before the
    first run, never an error."""
    from doc_assistant.knowledge.concept_suggestions import load_suggestions

    return SuggestionListPayload.from_list(load_suggestions())


def _status(request: Request) -> dict[str, Any]:
    status: _BackgroundStatus = request.app.state.suggestions_status
    return {"state": status.state, "message": status.message}


@router.post("/api/concepts/suggestions/build", status_code=202)
def build_suggestions(request: Request) -> dict[str, Any]:
    """Look for concepts in the library: no model, nothing sent. 409 while a run is going."""
    app_ = request.app
    status: _BackgroundStatus = app_.state.suggestions_status
    with app_.state.suggestions_lock:
        if status.state == "running":
            raise HTTPException(status_code=409, detail="already looking for concepts")
        status.state, status.message = "running", None

    def _worker() -> None:
        try:
            app_.state.build_suggestions_fn()
        except Exception as e:  # a failed run must not kill the thread silently
            log.exception("concept_suggestions_failed")
            status.message, status.state = str(e), "error"
            return
        status.state = "done"

    threading.Thread(target=_worker, name="concept-suggestions", daemon=True).start()
    return _status(request)


@router.get("/api/concepts/suggestions/build/status")
def build_suggestions_status(request: Request) -> dict[str, Any]:
    return _status(request)


@router.post("/api/concepts/suggestions/answer")
def answer(body: SuggestionAnswerRequest) -> SuggestionAnswerResponse:
    """Take a suggestion on, say it is not a concept, or take the answer back. 404 if unknown."""
    from doc_assistant.knowledge.concept_suggestions import (
        UnknownSuggestionError,
        answer_suggestion,
        undo_answer,
    )

    if body.answer is None:
        if not undo_answer(body.key):
            raise HTTPException(status_code=404, detail="nothing to take back")
        return SuggestionAnswerResponse()
    try:
        concept_id = answer_suggestion(body.key, body.answer, label=body.label)
    except UnknownSuggestionError as e:
        raise HTTPException(status_code=404, detail="suggestion not found") from e
    return SuggestionAnswerResponse(concept_id=concept_id)


@router.get("/api/concepts/{concept_id}/mentions")
def get_mentions(concept_id: str, offset: int = Query(0, ge=0)) -> ConceptMentionsPayload:
    """Every mention of one concept in one page of the documents that use it, read now."""
    from doc_assistant.knowledge.mention_lookup import DOCUMENTS_A_PAGE, concept_mentions

    found = concept_mentions(concept_id, offset=offset)
    if found is None:
        raise HTTPException(status_code=404, detail="concept not found")
    return ConceptMentionsPayload.from_mentions(found, DOCUMENTS_A_PAGE)
