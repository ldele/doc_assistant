"""Shared app-state helpers for the FastAPI shell — the cross-router glue (APIRouter split).

Everything here is **router-agnostic**: the background-job status dataclasses that ride on
``app.state``, the two ``202 + poll`` status serializers, the settings read view, and the lazy
default job runners. Kept in one module (imported by ``main`` and by the routers, importing
neither back) so the split has no circular imports — ``main`` wires ``app.state`` from these and
each router reads them via ``request.app.state``.

No route lives here. ``apps/`` stays a thin shell (CONTEXT rule 3): these functions only read
``ChatController``/``app_settings``/config and format a dict — they own no retrieval, provenance,
or ingest logic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from fastapi import FastAPI

from apps.api.models.library import ReingestOutcomePayload
from doc_assistant import app_settings
from doc_assistant.config import DATA_PATH
from doc_assistant.providers.embeddings import get_active_model_name

if TYPE_CHECKING:  # these pull the torch chain, and the engine's light front imports this module
    from doc_assistant.chat_controller import ChatController
    from doc_assistant.ingest.queue import IngestQueue
    from doc_assistant.ingest.run import RunSink

log = structlog.get_logger(__name__)


def _supported_note() -> str:
    """The formats line Settings shows, from the extractor registry rather than a second list.

    It was a hand-written string that had drifted: it left out ODT and RTF while the uploader's
    own hard-coded line left out TXT (found 2026-09-16).
    """
    from doc_assistant.library.add import accepted_input

    return " · ".join(e.lstrip(".") for e in accepted_input()["extensions"] if e != ".htm")


def _settings_view() -> dict[str, Any]:
    """A read-only view of the locked + env-toggleable knobs (Phase-8 settings UI is later)."""
    from doc_assistant.config import (
        BM25_WEIGHT,
        CANDIDATE_K,
        CHILD_CHUNK_OVERLAP,
        CHILD_CHUNK_SIZE,
        PARENT_CHUNK_OVERLAP,
        PARENT_CHUNK_SIZE,
        REVIEWER_EVIDENCE_CHARS,
        SYNTHESIS_MODE,
        TOP_K,
        USE_MULTI_QUERY,
        USE_PARENT_CHILD,
    )
    from doc_assistant.providers.llm import provider_available
    from doc_assistant.providers.providers import answer_provider_ids, describe

    # ADR-011 (U1c): the *effective* provider/model — the persisted selection if the user has
    # switched, else the config default — never the import-time LLM_PROVIDER/LLM_MODEL constants
    # (those would go stale the moment a switch happens).
    eff_provider, eff_model = app_settings.effective_llm()

    return {
        "provider": eff_provider,
        "model": eff_model,
        "embedding_model": get_active_model_name(),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "use_parent_child": USE_PARENT_CHILD,
        "synthesis_mode": SYNTHESIS_MODE,
        # The locked defaults for the RAG-sandbox toggles (ADR-010 + the U1b amendment) — the
        # sandbox section needs these to render each control's un-overridden state correctly.
        "use_multi_query": USE_MULTI_QUERY,
        # ADR-027 D2 (E3): the *effective* answer-layer default (persisted choice if set, else
        # the config default) — never the raw constant, which would go stale the moment the
        # user toggles it (the same rule as provider/model above). Doubles as the sandbox
        # baseline: U1b's un-overridden state IS the persisted default now.
        "epistemics_markers_enabled": app_settings.effective_markers_enabled(),
        "reviewer_evidence_chars": REVIEWER_EVIDENCE_CHARS,
        "parent_chunk": [PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP],
        "child_chunk": [CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP],
        # ADR-010 "fix in passing": sourced from config, not a hardcoded literal — the
        # read-only display can no longer silently drift from the real BM25_WEIGHT.
        "retrieval_weights": {"bm25": BM25_WEIGHT, "vector": round(1 - BM25_WEIGHT, 3)},
        # ADR-011 (U1c) — the provider picker's option list: availability (fork E) + paid/local
        # labeling (fork D/KI-4), so a keyless provider renders disabled with its reason. Since
        # ADR-060 `paid` is the guard's test, billed or not known, from local state only.
        "providers": [
            {
                "id": p,
                "available": provider_available(p),
                "paid": describe(p).billing.guard_trips,
            }
            for p in answer_provider_ids()
        ],
    }


def _full_settings(app: FastAPI) -> dict[str, Any]:
    """Read view: the locked knobs plus the data home, the user's source folder, corpus facts."""
    controller: ChatController = app.state.controller
    source = app_settings.get_source_dir()
    chunks = controller.chunk_count()
    return {
        **_settings_view(),
        "data_home": str(DATA_PATH),
        "source_dir": str(source),
        "source_dir_exists": source.is_dir(),
        "supported_formats": _supported_note(),
        "chunk_count": chunks,
        # ADR-037: what this corpus costs on this machine. Assembled by the controller (it needs
        # the live pipeline's arm, not the presence of a file); the shell only serializes it.
        "corpus": controller.corpus_stats().as_dict(),
    }


def live_controller(app: FastAPI) -> ChatController | None:
    """The controller behind ``app``, or ``None`` while the library is not open.

    ``app`` may be the engine's light front (``apps/api/start``), which holds no controller and is
    given the whole app once there is one. Read per call and never kept: an ingest replaces it."""
    whole: FastAPI = getattr(app.state, "whole", None) or app
    controller: ChatController | None = getattr(whole.state, "controller", None)
    return controller


def setup_state_dict(app: FastAPI, *, probe: bool = True) -> dict[str, Any]:
    """Serialize ``readiness.setup_state`` for ``GET /api/setup`` (ADR-034).

    The counts come from here because the shell is what holds the controller and the library
    session; the *judgement* (what is ready, what to do next) is entirely
    ``doc_assistant.services.readiness`` — this function adds no rules of its own.

    ``document_count`` degrades to 0 if the library cannot be read: a first-run install may have no
    schema yet, and a setup view that 500s is worse than one reporting "nothing indexed" — which is
    the truth in that state anyway. Before the library is open nothing is counted: the documents
    step says the library is opening, or why it could not be.
    """
    from dataclasses import asdict

    from doc_assistant.services.readiness import setup_state

    controller = live_controller(app)
    if controller is None:
        opening = app.state.opening
        return asdict(
            setup_state(
                chunk_count=0,
                probe=probe,
                library_closed=opening.sentence,
                library_fault=opening.fault is not None,
            )
        )
    try:
        from doc_assistant.library import count_documents

        documents = count_documents()
    except Exception as e:
        log.warning("setup_document_count_failed", error=str(e))
        documents = 0
    state = setup_state(
        chunk_count=controller.chunk_count(), document_count=documents, probe=probe
    )
    return asdict(state)


@dataclass
class _IngestStatus:
    """Background-ingest progress, read by GET /api/ingest/status (guarded by a lock)."""

    state: str = "idle"  # idle | running | done | error
    source_dir: str | None = None
    added: int = 0
    skipped: int = 0
    errors: int = 0
    message: str | None = None
    #: Progress, written per document by the `on_progress` sink the route installs. `total` is
    #: known before the first document, so this is a real fraction rather than a spinner. `added`
    #: / `skipped` / `errors` stay end-of-run totals — they are the *outcome*, not the position,
    #: and reporting a partial outcome as if it were final is the failure this pair avoids.
    total: int = 0
    done: int = 0
    #: The file in flight, or None when nothing is (before the first document, and after the last).
    current: str | None = None


@dataclass
class _BackgroundStatus:
    """A background run with nothing to report but its state (the concept suggestions' run)."""

    state: str = "idle"  # idle | running | done | error
    message: str | None = None


@dataclass
class _GraphRebuildStatus:
    """Background concept-skeleton rebuild progress, read by the rebuild status route.

    Mirrors ``_IngestStatus`` deliberately (ADR-017 B1): the rebuild is ~7s of deterministic,
    zero-LLM work, and this repo's established shape for a derived-data build triggered from the
    app is 202 + poll, not a blocking request.
    """

    state: str = "idle"  # idle | running | done | error
    graph_version: str | None = None
    message: str | None = None


def ingest_queue(app: FastAPI) -> IngestQueue:
    """The engine's one list (A8″, `docs/specs/ingestion-queue.md`), made on first use.

    Lazily, because importing anything under `doc_assistant.ingest` pulls the torch chain, which
    this module keeps out of an import. ``ingest_fn`` and ``reingest_fn`` are read from
    ``app.state`` at call time, so a test that swaps either after `create_app` is honoured."""
    queue: IngestQueue | None = getattr(app.state, "ingest_queue", None)
    if queue is None:
        from doc_assistant.ingest.queue import IngestQueue

        def drained(superseded: list[str], changed: bool) -> None:
            # The run's end, once, when the list is empty: forget what the re-runs replaced, at
            # once, then reload so the new corpus is live (as after an ingest; S18).
            controller = app.state.controller
            for doc_hash in superseded:
                forget = getattr(controller, "forget_document", None)
                if forget is not None:
                    forget(doc_hash)
            if not (changed or superseded):
                return
            try:
                release = getattr(controller, "release_keyword_index", None)
                if release is not None:
                    release()  # KI-77: Windows keeps an open file
                app.state.controller = app.state.controller_factory()
            except Exception:
                log.exception("controller_reload_failed_after_ingest")

        queue = IngestQueue(
            ingest_fn=lambda **kw: app.state.ingest_fn(**kw),
            rerun_fn=lambda ids, parts: app.state.reingest_fn(ids, parts),
            on_drained=drained,
        )
        app.state.ingest_queue = queue
    return queue


def _ingest_status_dict(app: FastAPI) -> dict[str, Any]:
    """The one list's status (A8″): its state, outcome totals, position and counts.

    The same fields as before the list was one, so the status bar and the indexing screen read it
    unchanged; ``total`` grows as items are added."""
    st: _IngestStatus = app.state.ingest_status
    queue: IngestQueue | None = getattr(app.state, "ingest_queue", None)
    run = queue.run if queue is not None else None
    if queue is None or run is None:
        return {
            "state": "idle",
            "source_dir": st.source_dir,
            "added": 0,
            "skipped": 0,
            "errors": 0,
            "message": None,
            "total": 0,
            "done": 0,
            "current": None,
            "control": "none",
            "counts": None,
        }
    counts = run.counts()
    finished = counts["added"] + counts["unchanged"] + counts["done"] + counts["failed"]
    tally = dict(queue.tally)
    message: str | None = None
    if queue.state == "error":
        message = queue.error
    elif queue.state in ("done", "stopped"):
        # The files as the list shows them, not the tally: the tally counts a document with no
        # passages as added, and its row reads failed, so the two named one file twice (KI-107).
        message = (
            f"indexed {counts['added']} new, {counts['unchanged']} unchanged, "
            f"{counts['failed']} failed"
        )
        if counts["done"]:
            message = f"{counts['done']} re-run, " + message
    return {
        "state": queue.state,
        "source_dir": st.source_dir,
        "added": tally["added"],
        "skipped": tally["skipped"],
        "errors": tally["error"],
        "message": message,
        "total": counts["total"],
        "done": finished,
        "current": run.current(),
        # ROADMAP 31: what pause or stop has been asked, and each state's count of files.
        # Counts only, never the files: at 10,000 documents a poll cannot carry the list, so
        # the screen reads it a page at a time from GET /api/ingest/files.
        "control": run.control() if queue.state == "running" else "none",
        "counts": counts,
    }


def rerun_outcomes(outcomes: Iterable[tuple[str, str, str]]) -> list[ReingestOutcomePayload]:
    """Per-part outcomes as the report shows them, each named as the dialog names its part."""
    from doc_assistant.library.reingest import PARTS

    labels = {p.id: p.label for p in PARTS}
    return [
        ReingestOutcomePayload(part=part, label=labels.get(part, part), status=status, detail=why)
        for part, status, why in outcomes
    ]


def _graph_rebuild_status_dict(app: FastAPI) -> dict[str, Any]:
    st: _GraphRebuildStatus = app.state.graph_rebuild_status
    with app.state.graph_rebuild_lock:
        return {"state": st.state, "graph_version": st.graph_version, "message": st.message}


def _default_reingest(
    document_ids: list[str],
    parts: list[str],
    *,
    on_progress: Callable[[int, int, str | None], None] | None = None,
) -> Any:
    """Lazy wrapper over ``reingest.rerun`` — same reason as ``_default_ingest``: importing this
    module must not pull the ingest -> torch chain, and only the `text` part ever needs it."""
    from doc_assistant.library.reingest import rerun

    return rerun(document_ids, parts, on_progress=on_progress)


def _default_ingest(
    *,
    scope: str | None = None,
    files: list[Path] | None = None,
    on_progress: Callable[[int, int, str | None], None] | None = None,
    run: RunSink | None = None,
) -> dict[str, int]:
    """Lazy wrapper so importing this module doesn't pull the heavy ingest -> torch chain.

    ``scope`` = the whole source dir (honoring exclusions); ``files`` = an explicit, pre-resolved
    selection (selective ingestion, S1). The two are mutually exclusive at the ``main()`` layer.
    ``on_progress`` is forwarded verbatim; the type is spelled out here rather than imported so
    this module keeps its lazy-import property. ``run`` carries each file's outcome and the
    pause and stop controls (ROADMAP 31).
    """
    from doc_assistant.ingest import main as ingest_main

    return ingest_main(scope=scope, files=files, on_progress=on_progress, run=run)


def _default_build_suggestions() -> None:
    """Lazy wrapper, for the reason ``_default_rebuild_graph`` is one."""
    from doc_assistant.knowledge.concept_suggestions import build_concept_suggestions

    build_concept_suggestions(apply=True)


def _default_rebuild_graph() -> str:
    """Lazy wrapper so importing this module doesn't pull the heavy concept-skeleton chain.

    Returns the new ``graph_version``. The CLI runners (``build_concept_skeleton`` then
    ``build_gaps``) stay the canonical seam — this is a second caller of the *same* idempotent
    functions, which is what ADR-017 B1 decided the Enrichment-Layer Pattern permits (it constrains
    what derived data is, not who triggers it).

    E0.3 / KI-21: the skeleton rebuild is chained into ``build_gaps`` so the acquire loop the
    button exists to close (gap → ingest → rebuild → gap closes) actually closes in-app — otherwise
    ``load_graph_view`` keeps serving gaps computed against the *previous* skeleton, including a
    gap the user just closed. ``min_degree`` is derived from the rebuilt skeleton's own degree
    distribution (E0.3 — no hardcoded literal). Both passes are deterministic + zero-LLM; the plain
    ``build_concept_skeleton(apply=True)`` preserves Node-B stance (E0.5b), so a rebuild does not
    silently darken epistemics.
    """
    from doc_assistant.knowledge.concept_skeleton import build_concept_skeleton
    from doc_assistant.knowledge.gaps import build_gaps, derive_min_degree

    result = build_concept_skeleton(apply=True)
    build_gaps(apply=True, min_degree=derive_min_degree(result.skeleton))
    return str(result.skeleton.meta.get("graph_version", ""))
