"""The engine's front: it answers at once, and opens the library behind that (ADR-062, choice 8).

What answers questions is two separate things. Choosing a model, saving a key and asking Ollama
whether it is there need the web server and a settings file. Searching the library needs torch, the
embedding model and the vector store, which take most of a launch to load. Served together, the
quick part waited for the slow one: nobody could set up a provider until the search stack was up.

So the port opens on a small app that serves:

* ``/api/health``, as a 503 whose body says ``starting`` with the stage, or ``repair`` with why;
* provider setup (``/api/setup``), the update check and the look inside another library.

Every other route answers 503 with the same sentence. One thread imports ``apps.api.main``,
migrates the database and opens the index; then every request goes to the whole app. A library that
cannot be opened leaves the small app answering, with the reason, where the engine used to exit and
leave the window waiting (ADR-062, choice 1; what a repair may do is not built).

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
from dataclasses import dataclass, field
from typing import Any, Literal

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from apps.api.guards import add_guards
from apps.api.routers import libraries, setup, updates

# Imported here though only handlers use them: a handler importing them for itself could meet the
# opening thread half way through the same modules.
from doc_assistant import __version__, app_settings
from doc_assistant.config import LOG_JSON, LOG_LEVEL
from doc_assistant.logging_config import configure_logging
from doc_assistant.providers import compatible  # noqa: F401
from doc_assistant.providers.embeddings import get_active_model_name
from doc_assistant.services import readiness  # noqa: F401

log = structlog.get_logger(__name__)

Part = Literal["search tools", "database", "search index"]

_CANNOT_OPEN: dict[Part, str] = {
    "search tools": "The search tools could not load",
    "database": "This library's database could not be opened",
    "search index": "This library's search index could not be opened",
}

_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]


def _cause(error: BaseException) -> str:
    """One line for what went wrong: the first cause's own words, without SQLAlchemy's page of
    statement and link."""
    while error.__cause__ is not None:
        error = error.__cause__
    text = str(getattr(error, "orig", None) or error).strip()
    return text.splitlines()[0].rstrip(".") if text else type(error).__name__


@dataclass
class Opening:
    """How far the library has got. Written by the opening thread, read by every light route."""

    stage: str = "loading the search tools"
    part: Part = "search tools"
    """What the stage works on, so a failure can name it."""
    fault: str | None = None
    """Why the library could not be opened, as one sentence; ``None`` while it is opening."""
    started: float = field(default_factory=time.monotonic)

    def at(self, stage: str, part: Part) -> None:
        self.stage, self.part = stage, part
        log.info("library_opening", stage=stage, seconds=round(time.monotonic() - self.started, 1))

    def fail(self, error: BaseException) -> None:
        self.fault = f"{_CANNOT_OPEN[self.part]} ({_cause(error)})."

    @property
    def sentence(self) -> str:
        """What a library route answers until the library is open."""
        return self.fault or "Your library is still opening."

    def health(self) -> dict[str, Any]:
        provider, model = app_settings.effective_llm()
        return {
            "status": "repair" if self.fault else "starting",
            "stage": self.stage,
            "seconds": round(time.monotonic() - self.started, 1),
            "part": self.part if self.fault else None,
            "reason": self.fault,
            "model": f"{provider}/{model}",
            "embedding_model": get_active_model_name(),
            "version": __version__,
        }


def open_library(opening: Opening) -> FastAPI:
    """Import the whole app, then migrate and open the library. Returns the app, ready to serve.

    Plain ``import`` statements, so PyInstaller's analysis finds the stack from here."""
    opening.at("loading the search tools", "search tools")
    from apps.api import main

    opening.at("opening your library", "database")
    main.migrate_library()
    opening.at("opening your library", "search index")
    main.app.state.controller = main.app.state.controller_factory()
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
        def health() -> JSONResponse:
            return JSONResponse(self.opening.health(), status_code=503)

        app.include_router(setup.router)
        app.include_router(updates.router)
        app.include_router(libraries.router)

        @app.api_route("/{path:path}", methods=_METHODS)
        def library_not_open(request: Request) -> JSONResponse:
            return JSONResponse(
                {"detail": self.opening.sentence}, status_code=503, headers={"Retry-After": "2"}
            )

        return app

    def _open(self) -> None:
        try:
            whole = self._load(self.opening)
        except Exception as e:
            self.opening.fail(e)
            log.exception("library_not_opened", part=self.opening.part)
            return
        # The light app learns of the whole one before any request moves over, and the model is
        # refreshed after: a provider or key saved while the library opened is then seen either by
        # this refresh or by its own handler (`services.live_controller`), never by neither.
        self._light.state.whole = whole
        self._whole = whole
        seconds = round(time.monotonic() - self.opening.started, 1)
        log.info("library_open", seconds=seconds)
        prepare = getattr(whole.state.controller, "prepare_chat_model", None)
        if prepare is not None:
            prepare()


# `uvicorn apps.api.start:app` (the `just api` recipe) and the installed engine (`apps.api`).
app = EngineFront()
