"""Marking a paper's reference list on its pages (ADR-077).

Thin over `doc_assistant.library.reference_marks`. A page's entries and a try only read; *Use this
list* and *Use the app's own list* write, and are refused while the document is being re-read.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException, Request

from apps.api.models.reference_list import (
    KeepMarkRequest,
    MarkRequest,
    PageSpotsPayload,
    PressPayload,
    TriedListPayload,
)
from apps.api.routers.library.needs_a_look import _busy
from doc_assistant.ingest.marked_list import MarkError, Press

router = APIRouter()

_LIST = "/api/library/documents/{doc_id}/reference-list"


@contextmanager
def _said() -> Iterator[None]:
    """A refusal as a sentence for the screen: 409 for the document, 422 for the place."""
    from doc_assistant.library.reference_marks import MarkUnavailable

    try:
        yield
    except MarkUnavailable as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except MarkError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


def _press(p: PressPayload) -> Press:
    return Press(p.page, p.x, p.y)


def _not_busy(request: Request, doc_id: str) -> None:
    if doc_id in _busy(request):
        raise HTTPException(
            status_code=409, detail="This paper is being re-run. Try again when that is done."
        )


@router.get(_LIST + "/entries")
def page_entries(
    doc_id: str, page: int | None = None, columns: int | None = None
) -> PageSpotsPayload:
    """What can be pressed on one page. Without ``page``, the page the list seems to start on."""
    from doc_assistant.library.reference_marks import page_spots

    with _said():
        found = page_spots(doc_id, page, columns)
    if found is None:
        raise HTTPException(status_code=404, detail="document not found")
    return PageSpotsPayload.from_spots(found)


@router.post(_LIST + "/try")
def try_list(doc_id: str, body: MarkRequest) -> TriedListPayload:
    """The list between two entries, beside the one the app has. Keeps nothing."""
    from doc_assistant.library.reference_marks import try_place

    with _said():
        tried = try_place(doc_id, _press(body.first), _press(body.last), body.columns)
    if tried is None:
        raise HTTPException(status_code=404, detail="document not found")
    return TriedListPayload.from_tried(tried)


@router.put(_LIST, status_code=204)
def keep_list(doc_id: str, body: KeepMarkRequest, request: Request) -> None:
    """*Use this list*: keep the place and read the references from it."""
    from doc_assistant.library.reference_marks import keep

    _not_busy(request, doc_id)
    with _said():
        kept = keep(doc_id, _press(body.first), _press(body.last), body.columns)
    if not kept:
        raise HTTPException(status_code=404, detail="document not found")


@router.delete(_LIST, status_code=204)
def use_own_list(doc_id: str, request: Request) -> None:
    """*Use the app's own list*: forget the place and read the references as usual."""
    from doc_assistant.library.reference_marks import drop

    _not_busy(request, doc_id)
    if not drop(doc_id):
        raise HTTPException(status_code=404, detail="no list is marked in this document")
