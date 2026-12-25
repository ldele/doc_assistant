"""*Needs a look*, reading older documents again, and *find in this paper* (ROADMAP 127).

Thin over `doc_assistant.library.needs_a_look` and `doc_assistant.library.find_in_document`. What
is added here is what only the engine holds: which documents' re-runs are waiting or working.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, Request

from apps.api.models.library import PageMarkPayload
from apps.api.models.needs_a_look import (
    DocumentFindPayload,
    NeedsALookPayload,
    ReadAgainPayload,
    SettleLookRequest,
)

if TYPE_CHECKING:
    from doc_assistant.ingest.queue import IngestQueue

router = APIRouter()

#: Longer than any phrase worth finding; a paste of a page is cut off by the client.
_QUERY = Query(max_length=200)


def _busy(request: Request) -> set[str]:
    """The documents whose re-run is waiting or working. No list is made to answer."""
    queue: IngestQueue | None = getattr(request.app.state, "ingest_queue", None)
    run = queue.run if queue is not None else None
    return run.reruns_under_way() if run is not None else set()


@router.get("/api/library/needs-a-look")
def looks(request: Request) -> NeedsALookPayload:
    """The documents a person should look at, and how many an older version read."""
    from doc_assistant import __version__, config
    from doc_assistant.library.needs_a_look import needs_a_look

    library = hashlib.sha256(str(config.DATA_PATH).encode("utf-8")).hexdigest()[:8]
    return NeedsALookPayload.from_looks(needs_a_look(_busy(request)), f"{__version__} {library}")


@router.post("/api/library/needs-a-look/settle", status_code=204)
def settle_look(body: SettleLookRequest) -> None:
    """*It's fine* on one finding, or its undo."""
    from doc_assistant.library.needs_a_look import settle

    try:
        found = settle(body.document_id, body.kind, body.finding, fine=body.fine)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not found:
        raise HTTPException(status_code=404, detail="document not found")


@router.post("/api/library/older/read-again", status_code=202)
def read_older_again(request: Request) -> ReadAgainPayload:
    """Add every document an older version read to the end of the engine's one list."""
    from sqlalchemy import select

    from apps.api.services import ingest_queue
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.library.needs_a_look import needs_a_look, read_again_parts

    older = needs_a_look(_busy(request)).older
    if not older:
        return ReadAgainPayload(total=0)
    with session_scope() as session:
        names = {str(i): n for i, n in session.execute(select(Document.id, Document.filename))}
    queue = ingest_queue(request.app)
    for ids, parts in read_again_parts(older):
        queue.add_rerun([(d, names.get(d, d)) for d in ids], parts)
    return ReadAgainPayload(total=len(older))


@router.get("/api/library/documents/{doc_id}/find")
def find_in_paper(doc_id: str, q: str = _QUERY) -> DocumentFindPayload:
    """Every place of the words in one document, from the text the chat reads."""
    from doc_assistant.library.find_in_document import find_in_document

    found = find_in_document(doc_id, q)
    if found is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocumentFindPayload.from_find(found)


@router.get("/api/library/documents/{doc_id}/find/pages/{page}")
def find_on_page(doc_id: str, page: int, q: str = _QUERY) -> PageMarkPayload:
    """The same words on one page's picture; ``not_found`` when they cannot be placed on it."""
    from doc_assistant.library.find_in_document import words_on_page

    mark = words_on_page(doc_id, page, q)
    if mark is None:
        raise HTTPException(status_code=404, detail="no such page to show")
    return PageMarkPayload(
        page=mark.page, state=mark.state, areas=mark.areas, column=mark.column, top=mark.top
    )
