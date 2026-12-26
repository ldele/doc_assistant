"""How far the library has got with opening, and what keeps it closed (ADR-062).

One :class:`Opening` per engine. The front (``apps/api/start``) writes it from the opening thread;
health, provider setup and the repair routes read it, before and after the library is open.
Light: no torch, Chroma or LangChain (``tests/integration/api/test_api_start.py``).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import structlog
from fastapi import HTTPException, Request

from doc_assistant import __version__, app_settings
from doc_assistant.providers.embeddings import get_active_model_name
from doc_assistant.services import library_fault, library_repair
from doc_assistant.services.library_fault import Fault, Finding, LibraryPaths
from doc_assistant.services.library_repair import Action, RepairOutcome

log = structlog.get_logger(__name__)

Part = Literal["search tools", "database", "search index"]

_CANNOT_OPEN: dict[Part, str] = {
    "search tools": "The search tools could not load",
    "database": "This library's database could not be opened",
    "search index": "This library's search index could not be opened",
}

_SAFE = "The engine stopped while it was opening this library, so it started without opening it."


def _asked_safe() -> bool:
    return os.environ.get("DOC_SAFE_START", "").strip() == "1"


def _asked_repair() -> Action | None:
    return library_repair.parse_action(os.environ.get("DOC_REPAIR"))


@dataclass
class Opening:
    """Written by the opening thread, read by every light route."""

    stage: str = "loading the search tools"
    part: Part = "search tools"
    """What the stage works on, so a failure can name it."""
    fault: str | None = None
    """Why the library could not be opened, as one sentence; ``None`` while it is opening."""
    kind: Fault | None = None
    """Which of the five faults it is; ``None`` when it could not be sorted. A check asked for
    while the library is open writes it too."""
    checked: str | None = None
    """What the last asked-for check of an open library said, or ``None`` before any."""
    safe: bool = field(default_factory=_asked_safe)
    """The shell asked for a start that opens no library: the last one ended the engine."""
    asked: Action | None = field(default_factory=_asked_repair)
    """The repair to carry out before anything is opened."""
    outcome: RepairOutcome | None = None
    started: float = field(default_factory=time.monotonic)

    def at(self, stage: str, part: Part) -> None:
        self.stage, self.part = stage, part
        log.info("library_opening", stage=stage, seconds=round(time.monotonic() - self.started, 1))

    def fail(self, error: BaseException) -> None:
        """Sort what went wrong and say it. ``fault`` is written last: it ends the wait."""
        cause = library_fault.cause_in_words(error)
        finding = Finding(None, cause)
        paths = LibraryPaths.current()
        if self.part == "database":
            finding = Finding(library_fault.sort_error(error), cause)
        elif self.part == "search index":
            self.at("checking the search index", "search index")
            # Its own check, not the error: the vector stores' messages are no contract.
            finding = library_fault.check_index(paths) or finding
        self.kind = finding.fault
        said = library_fault.sentence(finding, paths.home)
        if said is None or finding.fault in ("damaged", "index_damaged"):
            said = f"{_CANNOT_OPEN[self.part]} ({finding.detail})."
        self.fault = said

    def stay_closed(self) -> None:
        """A safe start: read the library without opening it, and say what was found."""
        paths = LibraryPaths.current()
        self.at("checking your library", "database")
        finding = library_fault.check_database(paths)
        if finding is None:
            self.at("checking the search index", "search index")
            finding = library_fault.check_index(paths)
        said = library_fault.sentence(finding, paths.home) if finding is not None else None
        self.kind = finding.fault if finding is not None else None
        self.fault = f"{_SAFE} {said or 'Its files can be read, so it may open the next time.'}"

    def check(self) -> None:
        """Check a library that is open: some damage shows only when its page is read."""
        paths = LibraryPaths.current()
        finding = library_fault.check_database(paths) or library_fault.check_index(paths)
        self.kind = finding.fault if finding is not None else None
        if finding is None:
            self.checked = "No damage found."
            return
        self.checked = library_fault.sentence(finding, paths.home) or (
            f"The library could not be checked ({finding.detail})."
        )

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
            "fault": self.kind if self.fault else None,
            "reason": self.fault,
            "model": f"{provider}/{model}",
            "embedding_model": get_active_model_name(),
            "version": __version__,
        }


def refuse_without_a_folder(request: Request) -> None:
    """Nothing is saved while the library's folder is missing: saving a setting would make the
    folder, and an empty library with it at the next start (ADR-062, choice 7)."""
    opening: Opening | None = getattr(request.app.state, "opening", None)
    if opening is None or opening.kind != "missing" or request.method == "GET":
        return
    if request.url.path != "/api/setup/probe":  # asks the model server; saves nothing
        raise HTTPException(status_code=503, detail=opening.sentence)
