"""Library documents — the browser's read + write paths (feature-library-browser.md, L1).

List, drill in to chunks, the E4 connections bundle (ADR-027 D1), the reference list, the
ADR-013 metadata override + reset, reveal-in-file-manager, and the ADR-014 safe delete.

Reads use lazy ``doc_assistant.library`` imports; chunk/delete reads go through the live Chroma
handle on ``ChatController.rag.db``.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response

from apps.api.models._common import _as_utc
from apps.api.models.connections import DocConnectionsPayload
from apps.api.models.library import (
    ChunkContextPayload,
    ChunkLocationPayload,
    CloseDocumentPayload,
    ContentsLinePayload,
    DeleteResultPayload,
    DocumentRerunPayload,
    LibraryDocumentChunksPayload,
    LibraryDocumentFiguresPayload,
    LibraryDocumentMetaUpdate,
    LibraryDocumentPayload,
    MeaningSearchRequest,
    MissingFilesPayload,
    PassagePlacePayload,
    ReingestOptionsPayload,
    ReingestPartPayload,
    ReingestRequest,
    RerunLivePayload,
    RerunReportPayload,
    SourceDocumentPayload,
)
from apps.api.models.references import DocReferencesPayload
from apps.api.models.similar import SimilarPapersPayload
from apps.api.services import rerun_outcomes
from doc_assistant.chat_controller import ChatController
from doc_assistant.library.source_view import PAGE_RENDER_DPI
from doc_assistant.providers.embeddings import get_active_model_name

if TYPE_CHECKING:  # the ingest package pulls the torch chain
    from doc_assistant.ingest.queue import IngestQueue

log = structlog.get_logger(__name__)
router = APIRouter()


@router.get("/api/library/documents")
def list_library_documents(
    issue: str | None = None, folder_id: str | None = None
) -> list[LibraryDocumentPayload]:
    """Every ingested (non-archived) document for the Library browser (read-only, no model).

    A read over the SQLite ``Document`` store — feature-library-browser.md (L1). ``issue`` (and
    ``folder_id``) keep the documents one of the library summary's counts names, which is what its
    *Show the N* opens (ROADMAP 112); an unknown issue is a 400 that lists the known ones."""
    from doc_assistant.library import UnknownIssueError, list_documents

    try:
        summaries = list_documents(issue=issue, folder_id=folder_id)
    except UnknownIssueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return [LibraryDocumentPayload.from_summary(s) for s in summaries]


@router.post("/api/library/documents/by-meaning")
def documents_by_meaning(
    request: Request, body: MeaningSearchRequest
) -> list[CloseDocumentPayload]:
    """The documents closest in meaning to a few words, the closest first (ROADMAP 58).

    The vectors already stored and the search model already loaded; no language model."""
    from doc_assistant.library.by_meaning import closest_documents

    controller: ChatController = request.app.state.controller
    return [
        CloseDocumentPayload.from_document(d)
        for d in closest_documents(controller.rag.db, body.text)
    ]


@router.get("/api/library/missing-files")
def list_missing_files() -> MissingFilesPayload:
    """The documents whose file is not where the library expects it, and why (ROADMAP 35).

    Asked once when the Library is shown, beside the list rather than inside it: it reads the
    disk, one listing per folder, and the list must not wait for a drive."""
    from doc_assistant.library.missing_files import missing_files

    missing, checked = missing_files()
    return MissingFilesPayload(missing=missing, checked=checked)


@router.get("/api/library/documents/{doc_id}")
def get_library_document(request: Request, doc_id: str) -> LibraryDocumentChunksPayload:
    """One document's chunks grouped into parent blocks, or 404 if the document is unknown.

    Reads the live Chroma handle (``ChatController.rag.db``) via a metadata filter — no
    embeddings, no generation. A known doc with no stored chunks returns empty parents (not
    a 404)."""
    from doc_assistant.library import get_document_chunks

    controller: ChatController = request.app.state.controller
    view = get_document_chunks(doc_id, controller.rag.db)
    if view is None:
        raise HTTPException(status_code=404, detail="document not found")
    return LibraryDocumentChunksPayload.from_view(view)


@router.get("/api/library/documents/{doc_id}/figures")
def get_document_figures(doc_id: str) -> LibraryDocumentFiguresPayload:
    """One document's figures, addressed **separately from its text chunks** (L1b).

    A figure is a different kind of object from prose — an image with a caption — so it gets
    its own panel rather than being interleaved into the chunk browser.

    A pure sidecar read: the 4b `Figure` rows plus the 4c VLM descriptions. No Chroma, no
    model, no LLM. 404 for an unknown document; a known document with no detectable figures
    returns an empty list (the 0-figure contract, not an error).

    Each figure reports whether it is **retrievable** — a figure enters retrieval only once it
    has a description — and, when it is not, why. Listing figures without that would show
    images the assistant cannot actually see, with nothing to distinguish them."""
    from doc_assistant.library import list_document_figures

    view = list_document_figures(doc_id)
    if view is None:
        raise HTTPException(status_code=404, detail="document not found")
    return LibraryDocumentFiguresPayload.from_view(view)


@router.get("/api/library/documents/{doc_id}/connections")
def get_document_connections(doc_id: str) -> DocConnectionsPayload:
    """One document's exploration bundle (ADR-027 D1, ROADMAP E4): related papers
    (``doc_similarities``, scoped to the active embedder), resolved in-corpus citation
    edges both directions, and the extracted-but-unresolved external references.

    A pure sidecar read — no model, no Chroma, no LLM. 404 for an unknown document; a
    known document with empty sidecars returns empty lists (honest degrade, 0-doc
    contract). List-shaped by design: a later graph/navigation iteration reads the same
    bundle (recorded open gate, E4 DEVLOG).

    The document's *own* reference list is ``/references``, not this bundle."""
    from doc_assistant.library import document_connections

    bundle = document_connections(doc_id, embedding_model=get_active_model_name())
    if bundle is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocConnectionsPayload.from_bundle(bundle)


@router.get("/api/library/documents/{doc_id}/similar")
def get_similar_papers(doc_id: str) -> SimilarPapersPayload:
    """The papers that stand out as similar to one paper, closest first, and the nearest others
    (ADR-080). ``working`` while an older library's averages are being made: ask again. No model,
    no network. 404 for an unknown document."""
    from doc_assistant.library import similar_papers

    found = similar_papers(doc_id)
    if found is None:
        raise HTTPException(status_code=404, detail="document not found")
    return SimilarPapersPayload.from_found(found)


@router.get("/api/library/documents/{doc_id}/references")
def get_document_references(doc_id: str) -> DocReferencesPayload:
    """One document's reference list — the paper's bibliography, in one list.

    Every extracted reference, including the ones that resolved to nothing: a bibliography
    with the unmatched entries removed would misrepresent what the paper cites. The entries
    that *did* resolve carry a ``document_id``, which is what lets the UI open them.

    A pure sidecar read over the ``citations`` table — no model, no Chroma, no LLM, no
    network. 404 for an unknown document; a document whose references were never extracted
    returns an empty list (the 0-doc contract), not an error."""
    from doc_assistant.library import document_references
    from doc_assistant.library.reference_marks import refusal, saved_place

    view = document_references(doc_id)
    if view is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocReferencesPayload.from_view(view, saved_place(doc_id), refusal(doc_id))


@router.patch("/api/library/documents/{doc_id}")
def patch_library_document(
    doc_id: str, body: LibraryDocumentMetaUpdate, after: BackgroundTasks
) -> dict[str, bool]:
    """Set a document's user metadata overrides (title/authors/year/kind). ADR-013 — first
    browse-time write path. 404 if the document is unknown; effective values are
    override ?? auto-extracted default. The references that name it are linked again after the
    answer: it takes seconds in a large library."""
    from doc_assistant.ingest.record import link_references_to
    from doc_assistant.library import get_document_details, set_document_meta

    if get_document_details(doc_id) is None:
        raise HTTPException(status_code=404, detail="document not found")
    set_document_meta(
        doc_id, title=body.title, authors=body.authors, year=body.year, kind=body.kind
    )
    after.add_task(link_references_to, [doc_id])
    return {"ok": True}


@router.post("/api/library/documents/{doc_id}/reset-metadata")
def reset_library_document_metadata(doc_id: str, after: BackgroundTasks) -> dict[str, bool]:
    """Reset a document to its auto-extracted metadata (delete the override row). ADR-013."""
    from doc_assistant.ingest.record import link_references_to
    from doc_assistant.library import clear_document_meta, get_document_details

    if get_document_details(doc_id) is None:
        raise HTTPException(status_code=404, detail="document not found")
    clear_document_meta(doc_id)
    after.add_task(link_references_to, [doc_id])
    return {"ok": True}


@router.post("/api/library/documents/{doc_id}/reveal")
def reveal_library_document(doc_id: str) -> dict[str, bool]:
    """Reveal the source file in the OS file manager (local desktop action, ADR-013).
    404 if the document is unknown or its source file can't be located (moved/deleted)."""
    from doc_assistant.library import reveal_document_source

    if not reveal_document_source(doc_id):
        raise HTTPException(status_code=404, detail="source file not found")
    return {"ok": True}


@router.delete("/api/library/documents/{doc_id}")
def delete_library_document(
    doc_id: str, request: Request, delete_file: bool = False
) -> DeleteResultPayload:
    """Remove a document from the library; bin its source file only if asked (ADR-046 §2).

    ``delete_file`` defaults to **False** — the safe half of the amendment to ADR-014, which used
    to bin the source unconditionally. When true, ADR-014's bin-first-then-remove ordering is
    preserved. 404 if unknown; 409 if the source file could not be moved to the Recycle Bin.

    A client asking for ``delete_file=true`` on a *referenced* document is asserting it showed the
    user the real path first (ADR-046 §2). That is a UI contract; ``/source`` gives the path,
    resolved by the same ``resolve_source_path`` this delete bins, so the client can honour it.
    """
    from doc_assistant.library import delete_document

    controller: ChatController = request.app.state.controller
    try:
        result = delete_document(
            doc_id, controller.rag.db, delete_file=delete_file, forget=controller.forget_document
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    if result is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DeleteResultPayload(
        filename=result.filename,
        trashed_file=result.trashed_file,
        chunks_removed=result.chunks_removed,
    )


@router.get("/api/library/chunk-context")
def chunk_context(request: Request, key: str, window: int = 700) -> ChunkContextPayload:
    """Where a cited chunk sits in its source — the passage plus what surrounds it (ROADMAP 19).

    `key` is the epistemics-format `chunk_key` a citation already carries, so the client needs no
    new identifier. **404 when the chunk cannot be placed** — an unresolved span, a cache that is
    gone, an unknown key — because the alternative is a window centred on the wrong paragraph,
    which is the failure this whole feature refuses.

    `window` is a character radius, clamped: a caller asking for the whole document should read
    the document, not this.
    """
    from doc_assistant.library import get_chunk_context

    controller: ChatController = request.app.state.controller
    ctx = get_chunk_context(key, controller.rag.db, window=max(100, min(window, 4000)))
    if ctx is None:
        raise HTTPException(status_code=404, detail="this chunk cannot be placed in its source")
    return ChunkContextPayload.from_context(ctx)


# --- source viewer (ADR-050, ROADMAP 18) ------------------------------------------------------ #


@router.get("/api/library/documents/{doc_id}/source")
def document_source(doc_id: str) -> SourceDocumentPayload:
    """Whether this document can be shown, and at what size — the pane's header (ADR-050).

    **404 only for an unknown document.** A file that has moved, or a drive that is unplugged, is
    a 200 carrying ``available=False`` and a reason naming the path: the app still knows
    everything about this document except where its bytes are, and saying so is the whole point of
    the availability gate (D4).
    """
    from doc_assistant.library import get_source_view

    view = get_source_view(doc_id)
    if view is None:
        raise HTTPException(status_code=404, detail="document not found")
    return SourceDocumentPayload.from_view(view)


@router.get("/api/library/documents/{doc_id}/contents")
def document_contents(doc_id: str) -> list[ContentsLinePayload]:
    """The contents the PDF itself carries, for *Source*; empty when it carries none."""
    from doc_assistant.library.source_view import get_contents

    lines = get_contents(doc_id)
    if lines is None:
        raise HTTPException(status_code=404, detail="document not found")
    return [ContentsLinePayload(**asdict(line)) for line in lines]


@router.get("/api/library/documents/{doc_id}/page/{page}")
def document_page(
    doc_id: str, page: int, dpi: int = PAGE_RENDER_DPI, clip: str | None = None
) -> Response:
    """One rendered page of the source document as a PNG (ADR-050 D1).

    Rendered on demand and cached nowhere — 19-31 ms and 140-261 KB a page measured, against
    ~760 MB and ~90 s to pre-render this corpus. ``page`` is 1-based, matching what is printed on
    the page and what the cache's ``<!-- page:N -->`` markers count.

    ``dpi`` is the zoom level: the viewer asks for a sharper render as the reader zooms in, rather
    than magnifying one image into blur. It is **clamped, not validated** (`library.clamp_dpi`) —
    the ceiling is what keeps this from being a work generator, since render cost grows with the
    square of dpi.

    Every failure is a 404 whose detail is a sentence meant for a person: an unknown document, a
    format that has no pages, a file that is not on disk, a page outside the document. The client
    renders the sentence rather than a broken image.
    """
    from doc_assistant.library import PageUnavailable, render_page

    # ``clip`` is ``x0,y0,x1,y1`` in points: a letter-spaced run's crop (ADR-056 point 9).
    box: tuple[float, float, float, float] | None = None
    if clip is not None:
        try:
            x0, y0, x1, y1 = (float(v) for v in clip.split(","))
        except ValueError as e:
            raise HTTPException(status_code=422, detail="clip is x0,y0,x1,y1 in points") from e
        box = (x0, y0, x1, y1)
    try:
        data = render_page(doc_id, page, dpi=dpi, clip=box)
    except PageUnavailable as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    # Immutable for the client's session: the same page of the same document renders identically
    # until the file itself changes, and the pane flips pages often enough for that to matter.
    return Response(
        content=data,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/api/library/chunk-page")
def chunk_page(request: Request, key: str) -> ChunkLocationPayload:
    """Where a cited chunk is — which document, and which page of it.

    The viewer's entry point from a chat citation, which carries a `chunk_key` and **no document
    id**: turning one into the other means reading the chunk store, so it happens here rather
    than by parsing the key's shape in the client.

    A key nothing knows is a 404. A chunk that is known but cannot be *placed* is not — it comes
    back with ``page: null``, because its document can still be opened, just at page 1 with no
    claim about where in it the passage sits (ADR-050 D2).
    """
    from doc_assistant.library import locate_chunk

    controller: ChatController = request.app.state.controller
    found = locate_chunk(key, controller.rag.db)
    if found is None:
        raise HTTPException(status_code=404, detail="no such chunk")
    return ChunkLocationPayload(document_id=found.document_id, page=found.page)


@router.get("/api/library/passage-place")
def passage_place_on_pages(request: Request, key: str) -> PassagePlacePayload:
    """Where a cited passage is printed on each of its pages, to mark on the picture (ROADMAP 24).

    Worked out when asked and stored nowhere. A page where it could not be found with certainty is
    in the list as ``not_found``: it is never marked somewhere likely. A key nothing knows is a
    404; a passage nothing can be said about is a 200 with no pages.
    """
    from doc_assistant.library import passage_place

    controller: ChatController = request.app.state.controller
    place = passage_place(key, controller.rag.db)
    if place is None:
        raise HTTPException(status_code=404, detail="no such passage")
    return PassagePlacePayload.from_place(place)


# --- per-part re-ingest (ADR-048, ROADMAP 20/21) ---------------------------------------------- #


@router.get("/api/library/reingest/options")
def reingest_options() -> ReingestOptionsPayload:
    """What a re-run can do, straight from the registry — the client never hardcodes a cost.

    Also names the passes that have **no** per-document form, because a user who cannot find a
    button deserves to be told there is no button (ADR-048).
    """
    from doc_assistant.library.reingest import CORPUS_WIDE_PASSES, PARTS

    return ReingestOptionsPayload(
        parts=[
            ReingestPartPayload(
                id=p.id,
                label=p.label,
                blurb=p.blurb,
                cost=p.cost,
                moves_identity=p.moves_identity,
            )
            for p in PARTS
        ],
        corpus_wide=list(CORPUS_WIDE_PASSES),
    )


@router.post("/api/library/documents/reingest", status_code=202)
def reingest_start(request: Request, body: ReingestRequest) -> dict[str, object]:
    """Re-run parts of documents: one row per document at the end of the engine's one list (A8″).

    Never refused because something else runs: the rows wait their turn, and the answer says how
    many rows are ahead of them. The parts are validated *before* the 202 so a bad body is an error
    rather than a row that fails later out of sight. An unknown id gets a row named by its id,
    which the re-run then reports as nothing done.
    """
    from sqlalchemy import select

    from apps.api.services import ingest_queue
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.library.reingest import PART_IDS, PARTS

    unknown = sorted(set(body.parts) - PART_IDS)
    if unknown:
        raise HTTPException(status_code=400, detail={"error": "unknown parts", "parts": unknown})

    parts = [p.id for p in PARTS if p.id in set(body.parts)]  # the registry's order: text last
    with session_scope() as session:
        names = {
            str(d.id): d.filename
            for d in session.execute(
                select(Document).where(Document.id.in_(body.document_ids))
            ).scalars()
        }
    documents = [(d, names.get(d, d)) for d in body.document_ids]
    queue = ingest_queue(request.app)
    ids = queue.add_rerun(documents, parts)
    return {
        "started": True,
        "total": len(ids),
        "waiting_behind": queue.ahead_of(ids[0]) if ids else 0,
    }


@router.get("/api/library/documents/{doc_id}/rerun")
def document_rerun(request: Request, doc_id: str) -> DocumentRerunPayload:
    """Where this document's re-run stands in the list, and the report of its last one.

    The list is the engine's memory; the report is kept with the document, so it is still here
    after the list is gone or the app was closed. Reads only: no list is made to answer.
    """
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.library.rerun_reports import last_report

    with session_scope() as session:
        if session.get(Document, doc_id) is None:
            raise HTTPException(status_code=404, detail="document not found")

    # The list first, the report second: a re-run that ends in between has written its report
    # before its row changed, so it is never read as neither running nor finished.
    live: RerunLivePayload | None = None
    queue: IngestQueue | None = getattr(request.app.state, "ingest_queue", None)
    run = queue.run if queue is not None else None
    row = run.rerun_of(doc_id) if run is not None else None
    if queue is not None and run is not None and row is not None:
        if row.state == "reading":
            live = RerunLivePayload(state="running", ahead=0, detail=None)
        elif row.state == "waiting":
            live = RerunLivePayload(state="waiting", ahead=run.ahead_of(row.id), detail=None)
        elif row.state == "not_started":
            live = RerunLivePayload(state="not_started", ahead=0, detail=None)
        elif row.state == "failed" and not queue.outcomes.get(row.id):
            live = RerunLivePayload(state="failed", ahead=0, detail=row.detail)
    report = last_report(doc_id)
    return DocumentRerunPayload(
        document_id=doc_id,
        live=live,
        report=RerunReportPayload(
            started_at=_as_utc(report.started_at),
            finished_at=_as_utc(report.finished_at) if report.finished_at is not None else None,
            parts=list(report.parts),
            outcomes=rerun_outcomes(report.outcomes),
        )
        if report is not None
        else None,
    )
