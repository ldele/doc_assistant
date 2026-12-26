"""The single logging-configuration seam (ADR-003 / `docs/specs/structlog-observability.md`).

``configure_logging`` is the **only** place that configures logging. It wires
``structlog`` on top of the standard library (``structlog.stdlib.LoggerFactory`` +
``ProcessorFormatter``) so the library's own ``structlog.get_logger`` events and any
third-party stdlib logs (chromadb, httpx, transformers, …) flow through one renderer.

Pure setup only — **no business logic and no app imports** (this module must stay
importable without pulling in ``doc_assistant.config`` or any ``apps/`` code). Each app
entrypoint (``apps/cli.py``, ``apps/api``) and the ``python -m``
program entrypoints (``doc_assistant.ingest``, ``doc_assistant.db.migrations``) call it
once, early. ``src/`` *library* code never calls it: importing a library module must have
no logging side effect, and if ``configure_logging`` never runs, structlog falls back to
its own defaults — loggers still work, just unconfigured.

**What a line may hold** (`docs/security.md` § Logs). The installed app keeps these lines in a file
a person may send to somebody, so no question, passage, key or document text goes into them. Three
libraries put one there by themselves, and each is stopped here: structlog's console renderer
prints every local variable of a failing function when ``rich`` is installed (it comes with
chromadb), pydantic's errors quote the value they refuse, and uvicorn's access line repeats the
words typed in a search box.
"""

from __future__ import annotations

import logging
import sys
import traceback
from typing import Any, TextIO

import structlog

# Third-party loggers that emit chatty INFO/DEBUG noise (model downloads, HTTP
# round-trips, telemetry). Pin them to WARNING so the app's own events stay
# readable. They still flow through the same renderer when they do fire.
_NOISY_LIBRARIES = (
    "chromadb",
    "httpx",
    "httpcore",
    "urllib3",
    "transformers",
    "sentence_transformers",
    "huggingface_hub",
    "filelock",
)

# Marks the handler this module installs, so a re-call removes only our own handler
# (idempotent) without disturbing handlers another framework (e.g. pytest) added.
_HANDLER_FLAG = "_doc_assistant_handler"


def _quoting_errors(error: BaseException | None) -> list[BaseException]:
    """The validation errors in ``error``'s chain: pydantic's and FastAPI's, told by the ``errors``
    method they share, since this module imports neither."""
    found: list[BaseException] = []
    seen: set[int] = set()
    queue = [error]
    while queue:
        e = queue.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if callable(getattr(e, "errors", None)):
            found.append(e)
        queue += [e.__cause__, e.__context__, *getattr(e, "exceptions", ())]
    return found


def describe_validation_error(error: BaseException) -> str:
    """Which fields a validation error refused and why, without the values: ``str(error)`` quotes
    them, and a value here can be an answer, a passage or a key."""
    rows = error.errors()  # type: ignore[attr-defined]
    fields = [f"{'.'.join(map(str, r.get('loc', ())))}: {r.get('type', '')}" for r in rows]
    return f"{len(fields)} refused ({'; '.join(fields[:5])})"


def traceback_text(exc_info: Any) -> str:
    """A traceback with its code lines and its error's words, and **no local variables**."""
    text = "".join(traceback.format_exception(*exc_info)).rstrip("\n")
    for error in _quoting_errors(exc_info[1]):
        said = str(error)
        if said:
            text = text.replace(said, describe_validation_error(error))
    return text


def _write_traceback(out: TextIO, exc_info: Any) -> None:
    out.write("\n" + traceback_text(exc_info))


def _drop_document_text(_logger: Any, _name: str, event: Any) -> Any:
    """Take a document's words out of the one event that names some. It is dropped here and not
    where it is logged: that function's code is part of the extraction fingerprint, so editing it
    would read every PDF of every library again (KI-40)."""
    if event.get("event") == "letter_spacing_entry_rejected":
        event.pop("run", None)
        event.pop("spacing", None)
    return event


class _AccessLineWithoutQuery(logging.Filter):
    """uvicorn's line per request, without what follows the ``?``: the words of a search."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                a.partition("?")[0] if isinstance(a, str) and a.startswith("/") else a
                for a in record.args
            )
        return True


class _ErrorWithoutValues(logging.Filter):
    """uvicorn formats an unhandled error itself, outside the renderer below."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.exc_info, tuple) and record.exc_info[1] is not None:
            record.exc_text = traceback_text(record.exc_info)
        return True


def _guard_uvicorn() -> None:
    """uvicorn's loggers keep their own handlers; a filter on the logger outlives its setup."""
    for name, guard in (
        ("uvicorn.access", _AccessLineWithoutQuery),
        ("uvicorn.error", _ErrorWithoutValues),
    ):
        logger = logging.getLogger(name)
        if not any(type(f) is guard for f in logger.filters):
            logger.addFilter(guard())


def _shared_processors() -> list[Any]:
    """Processors applied to BOTH structlog events and foreign stdlib records, so a
    log line looks the same whoever emitted it."""
    return [
        structlog.contextvars.merge_contextvars,  # bound context (bind_contextvars)
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        _drop_document_text,
    ]


def configure_logging(*, json: bool = False, level: str = "INFO") -> None:
    """Configure structlog + stdlib logging for one process. Idempotent (last call wins).

    Args:
        json: ``True`` renders newline-delimited JSON (machine consumption / a deployed,
            observed FastAPI context); ``False`` renders human-readable console lines
            (dev/CLI default) so converted ``print()`` progress stays visible.
        level: Root log level name (e.g. ``"INFO"``, ``"WARNING"``). ``"INFO"`` keeps
            the migrated progress lines visible.
    """
    shared = _shared_processors()

    # structlog's chain ends by handing the event dict to the stdlib formatter; the
    # actual rendering happens in that formatter (below). So the json/console choice
    # lives entirely in the handler's formatter — re-calling with a different `json`
    # just swaps the formatter, and cached structlog loggers keep working.
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    if json:
        render_processors: list[Any] = [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.ExceptionRenderer(traceback_text),
            structlog.processors.JSONRenderer(),
        ]
    else:
        render_processors = [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            # ConsoleRenderer renders exc_info itself; only colour a real TTY so piped
            # output / the frozen sidecar's captured stderr stays clean ASCII.
            structlog.dev.ConsoleRenderer(
                colors=sys.stderr.isatty(), exception_formatter=_write_traceback
            ),
        ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=render_processors,
    )

    handler = logging.StreamHandler()  # stderr by default
    handler.setFormatter(formatter)
    setattr(handler, _HANDLER_FLAG, True)

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, _HANDLER_FLAG, False):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level.upper())
    _guard_uvicorn()

    for name in _NOISY_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)
