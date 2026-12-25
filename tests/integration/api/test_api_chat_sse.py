"""Integration tests for the FastAPI/SSE boundary (PR-M2).

A **fake ChatController** yields canned ``TurnEvent``s — the API layer is exercised for
request→call mapping, SSE framing, and JSON serialization only; never a real pipeline,
LLM, or network (cpc §13). Uses FastAPI's ``TestClient``.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Iterator

from apps.api.main import create_app
from fastapi.testclient import TestClient

from doc_assistant import __version__
from doc_assistant.chat_controller import (
    ClaimView,
    Failure,
    FoundDocument,
    Result,
    SourceView,
    Step,
    Token,
    TurnResult,
    UsageView,
)


def _turn_result() -> TurnResult:
    return TurnResult(
        answer="Hello world [1].",
        mode="ai",
        sources=[
            SourceView(1, "[1] a.pdf · p.1", "…", None, "d1:0", ["contested"]),
        ],
        flagged_claims=[ClaimView("c1", 1, "a claim", "unsupported")],
        usage=UsageView(10, 20, 30, None, True),
        standalone_query="hi",
        record_id="rec-1",
        provenance_card_md="P",
        claim_review_md="C",
        sources_md="S",
        usage_md="U",
        citation_note_md="",
    )


class _FakeRag:
    """The pipeline surface the settings payload needs: which sparse arm is live (ADR-036/037)."""

    def __init__(self, on_disk: bool = True) -> None:
        self.sparse_index_active = on_disk
        self.rebuilds = 0

    def rebuild_sparse_index(self) -> int:
        if not self.sparse_index_active:
            raise RuntimeError("the on-disk keyword index is not active; nothing to rebuild")
        self.rebuilds += 1
        return 4242


class FakeController:
    """Canned TurnEvent stream — no pipeline, no DB, no LLM."""

    def __init__(self) -> None:
        self.adjudicated: list[tuple[str, str, str | None]] = []
        # ADR-010: every handle_message call's `overrides` arg, in call order.
        self.received_overrides: list[object] = []
        self.received_scopes: list[list[str] | None] = []
        self.rag = _FakeRag()

    def chunk_count(self) -> int:
        return 7

    def corpus_stats(self):
        from doc_assistant.services import corpus_stats as stats

        return stats.corpus_stats(
            documents=1,
            chunks=self.chunk_count(),
            keyword_index_on_disk=self.rag.sparse_index_active,
        )

    def rebuild_keyword_index(self) -> int:
        return self.rag.rebuild_sparse_index()

    def handle_message(
        self,
        session: object,
        text: str,
        *,
        overrides: object = None,
        scope_folder_ids: list[str] | None = None,
        mode_id: str | None = None,
        stop: object = None,
    ) -> Iterator[object]:
        self.received_overrides.append(overrides)
        self.received_scopes.append(scope_folder_ids)
        yield Step(
            "Searching documents",
            "Found 1 passage",
            phase="found",
            passages=1,
            documents=[FoundDocument("d1", "a.pdf", 1)],
        )
        yield Token("Hello ")
        yield Token("world [1].")
        yield Result(_turn_result())

    def adjudicate(self, claim_id: str, decision: str, edited_text: str | None = None) -> None:
        self.adjudicated.append((claim_id, decision, edited_text))

    def export_conversation(self, session: object, *, dev: bool) -> tuple[str, object]:
        return ("Nothing to export yet. Ask a question first.", None)


def _client(controller: FakeController | None = None) -> TestClient:
    return TestClient(create_app(controller=controller or FakeController()))


def _parse_sse(lines: Iterator[str]) -> list[dict[str, str]]:
    """Parse an SSE byte/line stream into a list of ``{event, data}`` dicts."""
    events: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if current:
                events.append(current)
                current = {}
            continue
        if line.startswith(":"):  # comment / heartbeat
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            current["event"] = value
        elif field == "data":
            current["data"] = current.get("data", "") + value
    if current:
        events.append(current)
    return events


# ============================================================
# Tests
# ============================================================


def test_health():
    r = _client().get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["chunk_count"] == 7
    assert "model" in body and "embedding_model" in body
    # What the status bar says: how many documents, and where an answer's text goes.
    assert body["document_count"] is None or body["document_count"] >= 0
    assert body["text_reach"] in {"this_computer", "local_network", "elsewhere"}
    assert body["text_sentence"]
    assert body["version"] == __version__  # the About dialog's version, the one preflight checks


def test_chat_streams_sse_events_in_order():
    with _client().stream("POST", "/api/chat", json={"text": "hi", "session_id": "s1"}) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        events = _parse_sse(resp.iter_lines())

    kinds = [e["event"] for e in events]
    assert "token" in kinds
    assert kinds.count("result") == 1
    assert kinds[-1] == "done"
    # token order preserved
    tokens = [e["data"] for e in events if e["event"] == "token"]
    assert "".join(tokens) == "Hello world [1]."
    # the step says what the turn is doing, and what the search found
    step = json.loads(next(e for e in events if e["event"] == "step")["data"])
    assert step == {
        "name": "Searching documents",
        "status": "Found 1 passage",
        "phase": "found",
        "scope_documents": None,
        "passages": 1,
        "documents": [{"document_id": "d1", "filename": "a.pdf", "passages": 1}],
        "little": False,
    }
    # the result event carries a valid TurnResult payload
    result = next(e for e in events if e["event"] == "result")
    payload = json.loads(result["data"])
    assert payload["answer"] == "Hello world [1]." and payload["mode"] == "ai"
    assert payload["sources"][0]["markers"] == ["contested"]


class _FailingController(FakeController):
    """A turn that stops after one token: by a ``Failure`` the controller yields, or by an
    exception that escapes it."""

    def __init__(self, *, escapes: bool) -> None:
        super().__init__()
        self.escapes = escapes

    def handle_message(
        self,
        session: object,
        text: str,
        *,
        overrides: object = None,
        scope_folder_ids: list[str] | None = None,
        mode_id: str | None = None,
        stop: object = None,
    ) -> Iterator[object]:
        yield Token("Partial ")
        if self.escapes:
            raise RuntimeError("internal detail")
        yield Failure("No answer: Ollama is not answering at http://localhost:11434.")


def _stream_events(controller: FakeController) -> list[dict[str, str]]:
    body = {"text": "q", "session_id": "s1"}
    with _client(controller).stream("POST", "/api/chat", json=body) as resp:
        assert resp.status_code == 200
        return _parse_sse(resp.iter_lines())


def test_a_failed_turn_streams_its_sentence_as_an_error_event():
    """The window showed nothing under the question when the engine was down (2026-10-26)."""
    events = _stream_events(_FailingController(escapes=False))
    assert [e["event"] for e in events] == ["token", "error", "done"]
    assert events[1]["data"] == "No answer: Ollama is not answering at http://localhost:11434."


def test_an_exception_that_escapes_the_controller_still_ends_with_a_sentence():
    """A crashed worker thread used to end the stream with nothing said."""
    from apps.api.routers.chat import _WORKER_FAILED

    events = _stream_events(_FailingController(escapes=True))
    assert [e["event"] for e in events] == ["token", "error", "done"]
    assert events[1]["data"] == _WORKER_FAILED
    assert "internal detail" not in events[1]["data"]


def test_chat_creates_session_for_unknown_id():
    # An unknown session_id on /chat is fine — it starts a new conversation.
    with _client().stream("POST", "/api/chat", json={"text": "q", "session_id": "new"}) as resp:
        assert resp.status_code == 200


def test_adjudicate_maps_to_controller():
    fake = FakeController()
    client = _client(fake)
    r = client.post("/api/claims/claim-1/adjudicate", json={"decision": "accepted"})
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert fake.adjudicated == [("claim-1", "accepted", None)]


def test_adjudicate_rejects_bad_decision():
    r = _client().post("/api/claims/c1/adjudicate", json={"decision": "bogus"})
    assert r.status_code == 422  # pydantic Literal validation


def test_export_empty_session_is_400():
    # Export now sources from the durable transcript by session_id (so a past/reopened chat is
    # exportable), so an id with no turns is "nothing to export" (400), not "unknown session".
    r = _client().post("/api/export", json={"session_id": "nope", "dev": False})
    assert r.status_code == 400


def test_export_unsafe_session_id_is_400():
    # The controller refuses an id that cannot name a file (export.UnsafeExportName); the route
    # answers 400 with the reason, never a 500.
    from doc_assistant.services.export import UnsafeExportName

    class RefusingController(FakeController):
        def export_conversation(self, session: object, *, dev: bool) -> tuple[str, object]:
            raise UnsafeExportName("session id '../x' cannot name an export file")

    r = _client(RefusingController()).post(
        "/api/export", json={"session_id": "../x", "dev": False}
    )
    assert r.status_code == 400
    assert "cannot name an export file" in r.json()["detail"]


def test_figure_served_and_missing(tmp_path, monkeypatch):
    # The /api/figures route lives in the chat router (APIRouter split), so its
    # load_figure_image_paths reference is patched there, not on apps.api.main.
    import apps.api.routers.chat as chat_router

    png = tmp_path / "fig.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")  # PNG magic — enough for a served-bytes check
    monkeypatch.setattr(chat_router, "load_figure_image_paths", lambda ids: {"fig1": str(png)})
    client = _client()
    ok = client.get("/api/figures/fig1")
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/png"

    monkeypatch.setattr(chat_router, "load_figure_image_paths", lambda ids: {})
    assert client.get("/api/figures/missing").status_code == 404


def test_settings_read_and_post_validation():
    client = _client()
    body = client.get("/api/settings").json()
    assert "top_k" in body  # locked knobs still present in the read view
    assert "data_home" in body and "source_dir" in body and "chunk_count" in body
    # POST now wires the write path (set the source folder) — an empty body fails validation.
    assert client.post("/api/settings", json={}).status_code == 422


# ============================================================
# ADR-010 / SPRINT-010 (U1) — /api/chat overrides
# ============================================================


def test_chat_absent_overrides_reaches_controller_as_none():
    fake = FakeController()
    client = _client(fake)
    with client.stream("POST", "/api/chat", json={"text": "hi", "session_id": "s1"}):
        pass
    assert fake.received_overrides == [None]  # backward compat


def test_chat_overrides_reach_controller_as_rag_overrides():
    fake = FakeController()
    client = _client(fake)
    body = {
        "text": "hi",
        "session_id": "s1",
        "overrides": {
            "top_k": 3,
            "synthesis_mode": "human",
            "use_multi_query": True,
            "epistemics_markers_enabled": False,
            "reviewer_evidence_chars": 500,
        },
    }
    with client.stream("POST", "/api/chat", json=body):
        pass
    (received,) = fake.received_overrides
    assert received is not None
    assert (
        received.top_k,
        received.synthesis_mode,
        received.use_multi_query,
        received.epistemics_markers_enabled,
        received.reviewer_evidence_chars,
    ) == (3, "human", True, False, 500)


def test_chat_reviewer_evidence_chars_out_of_range_is_422():
    client = _client()
    body = {"text": "hi", "session_id": "s1", "overrides": {"reviewer_evidence_chars": 100}}
    r = client.post("/api/chat", json=body)
    assert r.status_code == 422


def test_chat_top_k_override_out_of_range_is_422():
    client = _client()
    body = {"text": "hi", "session_id": "s1", "overrides": {"top_k": 0}}
    r = client.post("/api/chat", json=body)
    assert r.status_code == 422


def test_settings_post_still_writable_only_via_source_dir():
    # Overrides are never persisted (ADR-010 Decision 1) — /api/settings has no overrides
    # field; sending one is simply ignored by pydantic (extra fields not forwarded), the
    # write path stays source_dir-only.
    client = _client()
    r = client.post("/api/settings", json={"source_dir": "/nonexistent/path/xyz"})
    assert r.status_code == 400  # rejected for not-a-directory, not for the shape


def test_stop_ends_the_running_turn_with_its_result() -> None:
    """``/api/chat/stop`` reaches the turn, whose own stream then ends with what it returns."""
    answering = threading.Event()

    class Slow(FakeController):
        def handle_message(self, session, text, *, stop=None, **kw):  # type: ignore[no-untyped-def]
            asked = threading.Event()
            stop.on_stop(asked.set)
            yield Token("Hello ")
            answering.set()
            assert asked.wait(10), "the stop never arrived"
            yield Result(dataclasses.replace(_turn_result(), answer="Hello ", stopped=True))

    client = _client(Slow())
    body = {"text": "hi", "session_id": "s1"}
    assert client.post("/api/chat/stop", json={"session_id": "s1"}).json() == {"stopping": False}
    streamed: list[str] = []
    turn = threading.Thread(
        target=lambda: streamed.append(client.post("/api/chat", json=body).text), daemon=True
    )
    turn.start()
    assert answering.wait(10)
    other = client.post("/api/chat/stop", json={"session_id": "another chat"})
    assert other.json() == {"stopping": False}
    assert client.post("/api/chat/stop", json={"session_id": "s1"}).json() == {"stopping": True}
    turn.join(10)
    events = _parse_sse(iter(streamed[0].splitlines()))
    assert [e["event"] for e in events] == ["token", "result", "done"]
    assert json.loads(events[1]["data"])["stopped"] is True
    # The turn is over, so there is nothing left to stop.
    assert client.post("/api/chat/stop", json={"session_id": "s1"}).json() == {"stopping": False}


def test_prepare_says_whether_a_load_was_started() -> None:
    class Ready(FakeController):
        asked = 0

        def prepare_search(self) -> bool:
            self.asked += 1
            return self.asked == 1

    client = _client(Ready())
    assert client.post("/api/chat/prepare").json() == {"loading": True}
    assert client.post("/api/chat/prepare").json() == {"loading": False}
