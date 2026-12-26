"""Tests for the logging seam (ADR-003 / `docs/specs/structlog-observability.md`).

Covers the four behaviours the spec's DoD calls out: renderer selection (console vs
JSON), level filtering, idempotency, and that the module configures logging without
importing any app code. Output is captured by swapping the installed handler's stream
to a buffer — deterministic, independent of pytest's stdout/stderr capture.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest
import structlog

from doc_assistant.logging_config import _HANDLER_FLAG, configure_logging


def _installed_handler() -> logging.Handler:
    root = logging.getLogger()
    return next(h for h in root.handlers if getattr(h, _HANDLER_FLAG, False))


def _capture(*, json: bool, level: str = "INFO") -> io.StringIO:
    """Configure logging then redirect the installed handler at a buffer."""
    configure_logging(json=json, level=level)
    buf = io.StringIO()
    handler = _installed_handler()
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(buf)
    return buf


def test_console_renderer_is_human_readable() -> None:
    buf = _capture(json=False)
    structlog.get_logger("test.console").warning("collection_missing", collection="bge")
    out = buf.getvalue()
    assert "collection_missing" in out
    assert "collection" in out and "bge" in out
    # Console output is not JSON.
    with pytest.raises(json.JSONDecodeError):
        json.loads(out.strip().splitlines()[-1])


def test_json_renderer_emits_structured_event() -> None:
    buf = _capture(json=True)
    structlog.get_logger("test.json").warning("collection_missing", collection="bge", count=3)
    line = buf.getvalue().strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["event"] == "collection_missing"
    assert payload["collection"] == "bge"
    assert payload["count"] == 3
    assert payload["level"] == "warning"


def test_level_filters_below_threshold() -> None:
    buf = _capture(json=True, level="WARNING")
    log = structlog.get_logger("test.level")
    log.info("suppressed_event")
    log.warning("kept_event")
    out = buf.getvalue()
    assert "kept_event" in out
    assert "suppressed_event" not in out


def test_configure_is_idempotent() -> None:
    configure_logging(json=False)
    configure_logging(json=True)
    configure_logging(json=False)
    root = logging.getLogger()
    flagged = [h for h in root.handlers if getattr(h, _HANDLER_FLAG, False)]
    assert len(flagged) == 1


def test_exc_info_is_rendered_in_json() -> None:
    buf = _capture(json=True)
    log = structlog.get_logger("test.exc")
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("operation_failed", op="x")
    payload = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert payload["event"] == "operation_failed"
    assert payload["level"] == "error"  # .exception() logs at ERROR
    assert "boom" in payload.get("exception", "")


def test_module_imports_no_app_code() -> None:
    """Decision 1: the seam is pure setup — no business logic, no app imports. Importing
    it must never pull in config or app code (so it stays a trivially-importable
    wiring module)."""
    import doc_assistant.logging_config as mod

    text = Path(mod.__file__).read_text(encoding="utf-8")
    forbidden = (
        "from doc_assistant",
        "import doc_assistant",
        "from apps",
        "import apps",
    )
    offending = [line.strip() for line in text.splitlines() if line.strip().startswith(forbidden)]
    assert offending == [], f"logging_config must not import app code, found: {offending}"


# --- what a line may not hold (docs/security.md, Logs) ------------------------------------------

_TYPED = "ZEBRAQUESTION what does it say about my diagnosis?"
_KEY = "made-up-key"


@pytest.mark.parametrize("as_json", [False, True])
def test_a_traceback_shows_the_code_and_no_local_variable(as_json: bool) -> None:
    """`rich` comes with chromadb, and structlog's console renderer then prints every local
    variable of every frame: the question, the passages, whatever a failing function holds."""
    pytest.importorskip("rich")

    def fails(question: str, api_key: str) -> None:
        raise ValueError(f"boom {len(question + api_key)}")

    buf = _capture(json=as_json)
    try:
        fails(_TYPED, _KEY)
    except ValueError:
        structlog.get_logger("test.locals").exception("turn_failed")
    out = buf.getvalue()
    assert "ValueError: boom" in out and "in fails" in out  # still a traceback worth reading
    assert "ZEBRAQUESTION" not in out
    assert "made-up-key" not in out


@pytest.mark.parametrize("as_json", [False, True])
def test_a_validation_error_names_the_field_and_not_the_value(as_json: bool) -> None:
    from pydantic import BaseModel

    class Answer(BaseModel):
        pages: int

    buf = _capture(json=as_json)
    try:
        try:
            Answer.model_validate({"pages": _TYPED})
        except ValueError as e:
            raise RuntimeError("the turn failed") from e
    except RuntimeError:
        structlog.get_logger("test.validation").exception("turn_failed")
    out = buf.getvalue()
    assert "the turn failed" in out and "pages: int_parsing" in out
    assert "ZEBRAQUESTION" not in out


def _uvicorn_line(name: str, record: logging.LogRecord) -> str:
    """What uvicorn's own handler would write for ``record``, set up as the engine sets it up."""
    import uvicorn

    configure_logging(json=False)
    uvicorn.Config("nowhere:app", log_level="info")  # its logging setup runs here, after ours
    logger = logging.getLogger(name)
    owner = logger if logger.handlers else logging.getLogger("uvicorn")
    assert logger.filter(record)
    formatter = owner.handlers[0].formatter
    assert formatter is not None
    return formatter.format(record)


def test_the_line_of_a_request_leaves_out_the_words_searched_for() -> None:
    args = ("127.0.0.1:5000", "GET", "/api/concepts/search?q=ZEBRAQUESTION&limit=20", "1.1", 200)
    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, "x", 1, '%s - "%s %s HTTP/%s" %d', args, None
    )
    line = _uvicorn_line("uvicorn.access", record)
    assert "GET /api/concepts/search HTTP/1.1" in line and "200" in line
    assert "ZEBRAQUESTION" not in line


def test_an_unhandled_error_in_a_request_does_not_quote_a_refused_answer() -> None:
    from fastapi.exceptions import ResponseValidationError

    row = {"type": "int_type", "loc": ("response", "pages"), "msg": "", "input": _TYPED}
    try:
        raise ResponseValidationError([row], body={"answer": _TYPED})
    except ResponseValidationError as e:
        info = (type(e), e, e.__traceback__)
    record = logging.LogRecord(
        "uvicorn.error", logging.ERROR, "x", 1, "Exception in ASGI application\n", (), info
    )
    line = _uvicorn_line("uvicorn.error", record)
    assert "response.pages: int_type" in line
    assert "ZEBRAQUESTION" not in line


def test_a_refused_spacing_entry_is_logged_without_the_documents_words() -> None:
    buf = _capture(json=False)
    structlog.get_logger("test.spacing").warning(
        "letter_spacing_entry_rejected", run="Z E B R A", spacing="ZE BRA"
    )
    out = buf.getvalue()
    assert "letter_spacing_entry_rejected" in out
    assert "Z E B R A" not in out and "ZE BRA" not in out
