"""The keywords a person puts on papers or takes off them (ADR-078).

A paper's words are under ``/documents/{id}/keywords``; adding one to several papers at once is
``POST /api/library/keywords``. The rules are `doc_assistant.library.keyword_edits`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException

from apps.api.models.keyword_edits import (
    AddKeywordRequest,
    KeywordAddedPayload,
    KeywordRequest,
    PaperKeywordsPayload,
)

if TYPE_CHECKING:
    from doc_assistant.library.keyword_edits import PaperKeywords

router = APIRouter()

_WORDS = "/api/library/documents/{doc_id}/keywords"


def _words(found: PaperKeywords | None) -> PaperKeywordsPayload:
    if found is None:
        raise HTTPException(status_code=404, detail="document not found")
    return PaperKeywordsPayload.from_words(found)


@router.get(_WORDS)
def get_paper_keywords(doc_id: str) -> PaperKeywordsPayload:
    """This paper's words, with the ones taken off it."""
    from doc_assistant.library.keyword_edits import paper_keywords

    return _words(paper_keywords(doc_id))


@router.post("/api/library/keywords")
def add_keyword_route(body: AddKeywordRequest) -> KeywordAddedPayload:
    """Put one word on one paper or several. 422 says what is wrong with the word."""
    from doc_assistant.library.keyword_edits import add_keyword

    try:
        return KeywordAddedPayload.from_added(add_keyword(body.word, body.document_ids))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except LookupError as e:
        raise HTTPException(status_code=404, detail="document not found") from e


@router.post(_WORDS + "/remove")
def remove_keyword_route(doc_id: str, body: KeywordRequest) -> PaperKeywordsPayload:
    """Take a word off this paper only."""
    from doc_assistant.library.keyword_edits import remove_keyword

    return _words(remove_keyword(doc_id, body.word))


@router.post(_WORDS + "/put-back")
def put_back_keyword_route(doc_id: str, body: KeywordRequest) -> PaperKeywordsPayload:
    """Return a word of the app's to this paper."""
    from doc_assistant.library.keyword_edits import put_back_keyword

    return _words(put_back_keyword(doc_id, body.word))
