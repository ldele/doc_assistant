"""Repair router: what keeps a library closed, and what can be done about it (ADR-062).

Served while no library is open too. It never repairs: the shell starts the engine again with
``DOC_REPAIR``, because an engine that is up holds the files a repair moves. What is wrong and what
would move is ``doc_assistant.services.library_fault`` and ``library_repair``; handlers map it.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import structlog
from fastapi import APIRouter, FastAPI, HTTPException, Request

from apps.api.models.repair import OpenFolderRequest, RepairStatePayload
from apps.api.opening import Opening
from apps.api.services import ingest_queue, live_controller
from doc_assistant.services import library_repair
from doc_assistant.services.library_fault import LibraryPaths

log = structlog.get_logger(__name__)

router = APIRouter()


def _opening(app: FastAPI) -> Opening:
    """This engine's, or an empty one when the whole app is served without the front (tests)."""
    opening: Opening | None = getattr(app.state, "opening", None)
    if opening is None:
        opening = Opening(safe=False, asked=None)
        app.state.opening = opening
    return opening


@router.get("/api/repair")
def repair_state(request: Request) -> RepairStatePayload:
    """The fault, the repairs it offers with what each would move, and what earlier ones left."""
    opening = _opening(request.app)
    paths = LibraryPaths.current()
    done = opening.outcome
    reset = library_repair.preview("reset-settings", paths)
    files, gone = _unindexed(request.app)
    return RepairStatePayload.model_validate(
        {
            "data_home": str(paths.home),
            "fault": opening.kind,
            "checked": opening.checked,
            "repairs": [asdict(p) for p in library_repair.previews(opening.kind, paths)],
            "reset": asdict(reset) if reset.moves else None,
            "outcome": None
            if done is None
            else {
                "action": done.action,
                "moves": [{"source": str(m.source), "target": str(m.target)} for m in done.moves],
                "refused": done.refused,
            },
            "set_aside": [asdict(s) for s in library_repair.set_aside(paths)],
            "unindexed": None if files is None else len(files),
            "unindexed_gone": gone,
        }
    )


@router.post("/api/repair/check")
def check_library(request: Request) -> RepairStatePayload:
    """Read the whole library for damage. Changes nothing in it; takes seconds on a large one."""
    opening = _opening(request.app)
    if live_controller(request.app) is None:
        raise HTTPException(status_code=503, detail=opening.sentence)
    opening.check()
    return repair_state(request)


@router.post("/api/repair/show")
def show_set_aside(request: Request, body: OpenFolderRequest) -> dict[str, bool]:
    """Show something set aside in the file manager. Only a path this library's repairs left."""
    if body.path not in {s.path for s in library_repair.set_aside(LibraryPaths.current())}:
        raise HTTPException(status_code=404, detail="That is not something a repair set aside.")
    from doc_assistant.library import documents  # after the library has opened, or failed to

    documents._reveal_in_file_manager(Path(body.path))
    return {"shown": True}


@router.post("/api/repair/index", status_code=202)
def index_unindexed(request: Request) -> dict[str, int]:
    """Read again every document the library lists and search cannot reach."""
    if live_controller(request.app) is None:
        raise HTTPException(status_code=503, detail=_opening(request.app).sentence)
    return {"queued": index_again(request.app)}


def _unindexed(app: FastAPI) -> tuple[list[Path] | None, int]:
    """The files to read again and how many are gone; ``None`` when what search reaches is not
    known (no library open, or no keyword index)."""
    controller = live_controller(app)
    searchable = getattr(getattr(controller, "rag", None), "indexed_doc_hashes", None)
    if controller is None or searchable is None:
        return None, 0
    from doc_assistant.library.unindexed import unindexed_documents

    try:
        found = unindexed_documents(searchable)
    except Exception as e:  # a count that fails must not hide the repairs
        log.warning("unindexed_count_failed", error=str(e))
        return None, 0
    return found.files, found.gone


def index_again(app: FastAPI) -> int:
    """Put them at the end of the engine's one list; returns how many."""
    files, gone = _unindexed(app)
    if files:
        ingest_queue(app).add_files(files)
    log.info("index_rebuild_queued", documents=len(files or []), gone=gone)
    return len(files or [])
