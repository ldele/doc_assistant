"""FastAPI desktop backend — a thin HTTP/SSE renderer over ``ChatController`` (PR-M2).

FastAPI is *just another shell* (like ``apps/cli.py``): it maps ``TurnEvent`` → HTTP/SSE and HTTP
requests → controller calls, and owns no retrieval/provenance/claim logic. One ``ChatController``
is built per process in the ``lifespan`` (model load is expensive); the test path injects a fake
controller via ``create_app(controller=...)`` so no real pipeline / LLM / network runs (cpc §13).

**Layout (APIRouter split).** The routes live in ``apps/api/routers/*`` — one module per domain
(``health`` · ``chat`` · ``conversations`` · ``library`` · ``concepts`` · ``settings`` ·
``sources``). Cross-router glue — the ``app.state`` status dataclasses, their ``202 + poll``
serializers, the settings read view, and the lazy default job runners — lives in
``apps/api/services``. This module owns only ``create_app``: the lifespan (schema migration +
controller construction), the ``app.state`` wiring + test seams, CORS, the host guard (security
S-5), the launch token (S-6, ``apps/api/launch_token``), the 500 that keeps its CORS headers
(``apps/api/server_errors``; all four in ``apps/api/guards``), and the router mounts.
The installed engine and the dev recipes do not serve this app directly: ``apps/api/start`` answers
first and hands over to it once the library is open (ADR-062, choice 8).
``_settings_view`` / ``_default_rebuild_graph`` are re-exported below because tests import them by
name from here.

Streaming: ``/api/chat`` returns ``text/event-stream`` — each ``TurnEvent`` becomes one SSE event
(``token`` / ``step`` / terminal ``result`` / ``done``). ``handle_message`` is a **sync, blocking**
generator; ``chat._event_stream`` bridges it to the event loop through a worker thread + queue so
tokens flush as they are produced (M2 ADR-2). A multi-client server would offload differently —
noted there, not needed for the desktop target.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from apps.api.guards import add_guards, allowed_hosts
from apps.api.routers import (
    chat,
    concept_suggestions,
    concepts,
    conversations,
    definitions,
    health,
    libraries,
    library,
    mcp,
    modes,
    repair,
    settings,
    setup,
    sources,
    taxonomy,
    updates,
)
from apps.api.services import (
    _BackgroundStatus,
    _default_build_suggestions,
    _default_ingest,
    _default_rebuild_graph,
    _default_reingest,
    _GraphRebuildStatus,
    _IngestStatus,
    _settings_view,
)
from apps.api.sessions import SessionStore
from doc_assistant.chat_controller import ChatController
from doc_assistant.config import LOG_JSON, LOG_LEVEL
from doc_assistant.db.migrations import init_db
from doc_assistant.logging_config import configure_logging

# ``_settings_view`` / ``_default_rebuild_graph`` are re-exported (listed in ``__all__``) so
# ``from apps.api.main import _settings_view`` / ``_default_rebuild_graph`` keeps working for the
# two tests that import them by name from here — the public seam is ``create_app``; these are the
# only internals a test reaches for. ``_default_rebuild_graph`` also serves as the rebuild default.
# ``init_db`` is imported so the startup-migration test's
# ``monkeypatch.setattr("apps.api.main.init_db", …)`` target is preserved.
__all__ = [
    "_default_rebuild_graph",
    "_settings_view",
    "allowed_hosts",
    "app",
    "create_app",
    "migrate_library",
    "settle_rereads",
]

log = structlog.get_logger(__name__)


def migrate_library() -> None:
    """Bring the library's schema up to date, or raise: no route serves a half-migrated one.

    KI-23: `init_db` is idempotent and purely additive (create_all + ALTER ... ADD COLUMN), and it
    once ran only from `ingest`, so a user who updated the app and just chatted never got new
    columns. That was survivable while additive columns fed sidecars; ADR-025 F2 put one on the
    answer path (`answer_records.retrieval_scope_json`), where a stale schema breaks every turn.
    Logged loudly when it changes something, so a silent drift like `concepts.graph_include`
    (missing here for ~2 weeks) can't repeat unnoticed.

    E0.5a: a FAILED migration is never swallowed. What happens next is the caller's: this app's own
    lifespan ends the boot, and the engine's front (``apps/api/start``) stays up with the library
    closed and says why (ADR-062, choice 1).
    """
    try:
        added = init_db()
    except Exception as e:
        log.error("schema_migration_failed", error=str(e))
        raise RuntimeError(
            "database migration failed at startup; refusing to serve a stale schema (every "
            "turn would 500). Fix the DB or run `python -m doc_assistant.db.migrations`."
        ) from e
    if added:
        log.warning("schema_migrated_at_startup", columns=added)
    else:
        log.info("schema_current")


def settle_rereads() -> None:
    """Finish or undo a *Text & chunks* re-run the app was closed in the middle of, before the
    search index is read. One directory listing when there is none (`ingest.reread`)."""
    from doc_assistant.ingest.reread import settle_all

    settle_all()


def create_app(
    controller: ChatController | None = None,
    *,
    ingest_fn: Callable[..., dict[str, int]] | None = None,
    controller_factory: Callable[[], ChatController] | None = None,
    rebuild_graph_fn: Callable[[], str] | None = None,
) -> FastAPI:
    """Build the FastAPI app. ``controller`` is injected in tests (a fake) and set on
    ``app.state`` eagerly so the test client needs no lifespan; in production it is
    ``None`` and a real ``ChatController`` is built once in ``lifespan`` (lazy — so
    importing this module / ``app = create_app()`` does not load models)."""
    # FastAPI is an app entrypoint (this runs for both `uvicorn ...:app` and `python -m
    # apps.api`, which imports `app`). The env-driven LOG_JSON is the "deployed/observed
    # context" signal (ADR-003 Decision 7). Idempotent, so the test's create_app() is safe.
    configure_logging(json=LOG_JSON, level=LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        migrate_library()
        settle_rereads()
        if getattr(app.state, "controller", None) is None:
            app.state.controller = ChatController()
        yield

    app = FastAPI(title="doc_assistant desktop API", lifespan=lifespan)
    app.state.sessions = SessionStore()
    app.state.ingest_status = _IngestStatus()
    app.state.ingest_lock = threading.Lock()
    #: The engine's one list (A8″) is made on first use: `services.ingest_queue`.
    app.state.ingest_queue = None
    app.state.graph_rebuild_status = _GraphRebuildStatus()
    app.state.graph_rebuild_lock = threading.Lock()
    app.state.suggestions_status = _BackgroundStatus()
    app.state.suggestions_lock = threading.Lock()
    app.state.build_suggestions_fn = _default_build_suggestions
    # Injectable for the same reason `ingest_fn` is: a test drives the route without importing
    # the heavy ingest -> torch chain.
    app.state.reingest_fn = _default_reingest
    # Test seams (cpc §13): default to the real ingest + a fresh ChatController; tests inject
    # fakes so /api/ingest runs no real ingest / model reload.
    app.state.ingest_fn = ingest_fn or _default_ingest
    app.state.rebuild_graph_fn = rebuild_graph_fn or _default_rebuild_graph
    app.state.controller_factory = controller_factory or ChatController
    if controller is not None:
        app.state.controller = controller
    add_guards(app)

    # Domain routers (APIRouter split). Include order is preserved from the pre-split file;
    # route-matching order that matters (e.g. `/api/concepts/gaps` before the parameterised
    # `/api/concepts/{concept_id}/…`) is kept *within* each router's own declaration order.
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(conversations.router)
    app.include_router(modes.router)
    app.include_router(library.router)
    app.include_router(libraries.router)
    app.include_router(concepts.router)
    app.include_router(concept_suggestions.router)
    app.include_router(definitions.router)
    app.include_router(taxonomy.router)
    app.include_router(settings.router)
    app.include_router(setup.router)
    app.include_router(sources.router)
    app.include_router(updates.router)
    app.include_router(repair.router)
    # ADR-066 / A4: the MCP endpoint (its own token) and the window's routes that switch it.
    app.include_router(mcp.router)

    return app


# Module-level app for `uvicorn apps.api.main:app`: the whole API, answering only once the library
# is open. `just api` and the installed engine run `apps.api.start:app`, which answers first.
app = create_app()
