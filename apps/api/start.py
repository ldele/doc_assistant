"""The engine's front: it answers at once, and opens the library behind that (ADR-062, choice 8).

What answers questions is two separate things. Choosing a model, saving a key and asking Ollama
whether it is there need the web server and a settings file. Searching the library needs torch, the
embedding model and the vector store, which take most of a launch to load. Served together, the
quick part waited for the slow one: nobody could set up a provider until the search stack was up.

So the port opens on a small app that serves:

* ``/api/health``, as a 503 whose body says ``starting`` with the stage, or ``repair`` with why;
* provider setup (``/api/setup``), the update check, the look inside another library, and what can
  be repaired (``/api/repair``).

Every other route answers 503 with the same sentence. One thread carries out a repair when one was
asked for (``DOC_REPAIR``), imports ``apps.api.main``, migrates the database and opens the index;
then every request goes to the whole app. A library that cannot be opened leaves the small app
answering, with the reason, where the engine used to exit and leave the window waiting (ADR-062,
choice 1). ``DOC_SAFE_START=1`` opens nothing: the shell asks for it once, after a start that ended
the engine.

**503 and not 200 while opening:** the release harness, the container's health check and the
latency script all read a 200 as *ready to answer*, and it is not.

This module must stay light: importing it may pull in no torch, Chroma or LangChain
(``tests/integration/api/test_api_start.py`` checks a fresh process).
"""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from apps.api.guards import add_guards
from apps.api.launch_token import from_this_launch
from apps.api.opening import Opening, refuse_without_a_folder
from apps.api.routers import libraries, repair, setup, updates

# Imported here though only handlers use them: a handler importing them for itself could meet the
# opening thread half way through the same modules.
from doc_assistant.config import LOG_JSON, LOG_LEVEL
from doc_assistant.logging_config import configure_logging
from doc_assistant.providers import compatible  # noqa: F401
from doc_assistant.services import library_repair, readiness  # noqa: F401
from doc_assistant.services.library_fault import LibraryPaths, refuse_blank_database

log = structlog.get_logger(__name__)

_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]


def _update_tables(*, create: bool = False) -> None:
    """Bring ``library.db`` up to date as every start does, then let go of the file: a repair may
    be about to rename it. ``create`` makes a new one where a library had to exist."""
    from doc_assistant.db.migrations import init_db
    from doc_assistant.db.session import get_engine

    try:
        init_db(create=create)
    finally:
        get_engine().dispose()


def repair_first(opening: Opening) -> None:
    """Carry out the repair this start was asked for, before anything opens the files it moves."""
    if opening.asked is None:
        return
    opening.at("setting the damaged part aside", "database")
    opening.outcome = library_repair.carry_out(
        opening.asked, LibraryPaths.current(), update_tables=_update_tables
    )
    if opening.outcome.makes_library:
        # At once, before the seconds of imports: an app closed in between would otherwise leave a
        # folder with no library in it, which reads as a library that has gone.
        opening.at("making the new library", "database")
        _update_tables(create=True)


def open_library(opening: Opening) -> FastAPI:
    """Repair when asked, import the whole app, then migrate and open the library. Returns the app,
    ready to serve.

    Plain ``import`` statements, so PyInstaller's analysis finds the stack from here."""
    repair_first(opening)
    opening.at("loading the search tools", "search tools")
    from apps.api import main

    opening.at("opening your library", "database")
    refuse_blank_database(LibraryPaths.current())
    main.migrate_library()
    opening.at("opening your library", "search index")
    main.settle_rereads()
    controller = main.app.state.controller_factory()
    # Searched once, so an index whose vectors are damaged is a fault here and not at every
    # question: opening it reads the counts only.
    search_once = getattr(controller, "search_once", None)
    if search_once is not None:
        search_once()
    main.app.state.controller = controller
    return main.app


class EngineFront:
    """The ASGI app on the port: the light app until the library is open, the whole one after.

    ``load`` is the test seam: it stands in for :func:`open_library`."""

    def __init__(self, load: Callable[[Opening], FastAPI] = open_library) -> None:
        self.opening = Opening()
        self._load = load
        self._whole: ASGIApp | None = None
        self._light = self._light_app()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The light app keeps the lifespan: it is the one the server started.
        whole = None if scope["type"] == "lifespan" else self._whole
        await (whole or self._light)(scope, receive, send)

    def _light_app(self) -> FastAPI:
        configure_logging(json=LOG_JSON, level=LOG_LEVEL)

        @asynccontextmanager
        async def lifespan(_: FastAPI) -> AsyncIterator[None]:
            self.opening.started = time.monotonic()
            threading.Thread(target=self._open, name="open-library", daemon=True).start()
            yield

        app = FastAPI(lifespan=lifespan, openapi_url=None)
        app.state.opening = self.opening
        add_guards(app)

        @app.get("/api/health")
        def health(request: Request) -> JSONResponse:
            body = {**self.opening.health(), "this_launch": from_this_launch(request)}
            return JSONResponse(body, status_code=503)

        saves = [Depends(refuse_without_a_folder)]
        app.include_router(setup.router, dependencies=saves)
        app.include_router(updates.router, dependencies=saves)
        app.include_router(libraries.router)
        app.include_router(repair.router)

        @app.api_route("/{path:path}", methods=_METHODS)
        def library_not_open(request: Request) -> JSONResponse:
            return JSONResponse(
                {"detail": self.opening.sentence}, status_code=503, headers={"Retry-After": "2"}
            )

        return app

    def _open(self) -> None:
        if self.opening.safe:
            self.opening.stay_closed()
            log.warning("library_kept_closed", fault=self.opening.kind)
            return
        try:
            whole = self._load(self.opening)
        except Exception as e:
            log.exception("library_not_opened", part=self.opening.part)
            self.opening.fail(e)
            log.warning("library_fault", fault=self.opening.kind, reason=self.opening.fault)
            return
        # The light app learns of the whole one before any request moves over, and the model is
        # refreshed after: a provider or key saved while the library opened is then seen either by
        # this refresh or by its own handler (`services.live_controller`), never by neither.
        whole.state.opening = self.opening
        self._light.state.whole = whole
        self._whole = whole
        seconds = round(time.monotonic() - self.opening.started, 1)
        log.info("library_open", seconds=seconds)
        prepare = getattr(whole.state.controller, "prepare_chat_model", None)
        if prepare is not None:
            prepare()
        outcome = self.opening.outcome
        if outcome is not None and outcome.moves and outcome.action == "rebuild-index":
            repair.index_again(whole)


# `uvicorn apps.api.start:app` (the `just api` recipe) and the installed engine (`apps.api`).
app = EngineFront()
