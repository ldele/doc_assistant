"""The per-part re-ingest routes (ADR-048, ROADMAP 20/21).

Drives the API shell with an injected `reingest_fn`, so nothing here loads torch or touches a
vector store — the core's own behaviour is covered by `test_reingest_parts.py`. What is tested
here is what the *shell* owns: validation before the 202, the row a re-run is in the engine's one
list, its report on that row, and where a document's own re-run stands (ROADMAP 121).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from doc_assistant.db.models import Base, Document
from doc_assistant.db.session import session_scope
from doc_assistant.library import rerun_reports


class _FakeController:
    def chunk_count(self) -> int:
        return 0


class _FakeOutcome:
    def __init__(self, part: str, status: str) -> None:
        self.document_id = "doc-1"
        self.filename = "paper.pdf"
        self.part = part
        self.status = status
        self.detail = f"{part} {status}"


class _FakeResult:
    def __init__(self, outcomes: list[_FakeOutcome]) -> None:
        self.outcomes = outcomes
        self.ok = sum(1 for o in outcomes if o.status == "ok")
        self.skipped = sum(1 for o in outcomes if o.status == "skipped")
        self.errors = sum(1 for o in outcomes if o.status == "error")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from doc_assistant.db import session as session_mod

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    with session_scope() as session:
        for n in (1, 2):
            session.add(
                Document(
                    id=f"doc-{n}",
                    filename=f"paper-{n}.pdf",
                    source_original=f"/lib/paper-{n}.pdf",
                    doc_hash=f"h{n}",
                    format="pdf",
                )
            )
    app = create_app(controller=_FakeController())  # type: ignore[arg-type]
    with TestClient(app) as c:
        yield c
    engine.dispose()


def _install(client: TestClient, fn: Any) -> None:
    client.app.state.reingest_fn = fn  # type: ignore[attr-defined]


def _wait_for_done(client: TestClient, timeout: float = 5.0) -> dict[str, Any]:
    """Poll until the job leaves `running` — the route is 202 + poll by design."""
    deadline = threading.Event()
    for _ in range(int(timeout / 0.02)):
        body = client.get("/api/ingest/status").json()
        if body["state"] != "running":
            return body
        deadline.wait(0.02)
    raise AssertionError("re-ingest never left the running state")


def _rows(client: TestClient) -> list[dict[str, Any]]:
    return client.get("/api/ingest/files").json()["files"]  # type: ignore[no-any-return]


def _ask(client: TestClient, doc: str = "doc-1", parts: tuple[str, ...] = ("metadata",)) -> Any:
    return client.post(
        "/api/library/documents/reingest", json={"document_ids": [doc], "parts": list(parts)}
    )


def test_options_serve_the_registry_including_what_is_declined(client: TestClient) -> None:
    """The client must not hardcode a cost — that is the whole honesty of the control."""
    body = client.get("/api/library/reingest/options").json()
    assert [p["id"] for p in body["parts"]] == [
        "checks",
        "metadata",
        "crops",
        "figures",
        "references",
        "text",
    ]
    for part in body["parts"]:
        assert part["cost"], part["id"]
    assert [p["id"] for p in body["parts"] if p["moves_identity"]] == ["text"]
    # Named, not hidden: a user who cannot find the button is told there is no button.
    assert "Connections" in body["corpus_wide"]


def test_an_unknown_part_is_400_before_any_job_starts(client: TestClient) -> None:
    started: list[Any] = []
    _install(client, lambda *a, **k: started.append(a) or _FakeResult([]))

    r = client.post(
        "/api/library/documents/reingest",
        json={"document_ids": ["doc-1"], "parts": ["metadata", "nonsense"]},
    )
    assert r.status_code == 400
    assert "nonsense" in str(r.json()["detail"])
    assert started == [], "a bad body must not start a job"
    assert client.get("/api/ingest/status").json()["state"] == "idle"


def test_an_empty_body_is_refused_by_the_schema(client: TestClient) -> None:
    for body in (
        {"document_ids": [], "parts": ["metadata"]},
        {"document_ids": ["d"], "parts": []},
    ):
        assert client.post("/api/library/documents/reingest", json=body).status_code == 422


def test_a_re_runs_row_carries_its_report_part_by_part(client: TestClient) -> None:
    _install(
        client,
        lambda ids, parts, on_progress=None: _FakeResult(
            [_FakeOutcome("metadata", "ok"), _FakeOutcome("figures", "skipped")]
        ),
    )
    r = client.post(
        "/api/library/documents/reingest",
        json={"document_ids": ["doc-1"], "parts": ["metadata", "figures"]},
    )
    assert r.status_code == 202
    assert r.json() == {"started": True, "total": 1, "waiting_behind": 0}, "one row per document"

    body = _wait_for_done(client)
    assert body["state"] == "done"
    assert body["message"].startswith("1 re-run, "), body["message"]
    [row] = _rows(client)
    assert (row["document_id"], row["state"]) == ("doc-1", "done")
    # Named as the dialog names them, and a skip carries its reason all the way to the client.
    assert row["outcomes"] == [
        {"part": "metadata", "label": "Metadata", "status": "ok", "detail": "metadata ok"},
        {"part": "figures", "label": "Figures", "status": "skipped", "detail": "figures skipped"},
    ]


def test_a_re_run_is_a_row_of_the_indexing_list(client: TestClient) -> None:
    """A8″: the re-run joins the engine's one list, so the indexing screen shows it."""
    _install(
        client, lambda ids, parts, on_progress=None: _FakeResult([_FakeOutcome("metadata", "ok")])
    )
    client.post(
        "/api/library/documents/reingest", json={"document_ids": ["doc-1"], "parts": ["metadata"]}
    )
    _wait_for_done(client)
    rows = client.get("/api/ingest/files").json()["files"]
    assert [(r["kind"], r["state"]) for r in rows] == [("rerun", "done")]
    assert rows[0]["name"].endswith("· Metadata"), rows[0]["name"]


def test_a_second_re_run_joins_the_list_and_waits_its_turn(client: TestClient) -> None:
    release = threading.Event()
    calls: list[list[str]] = []

    def runner(ids: list[str], parts: list[str], on_progress: Any = None) -> _FakeResult:
        calls.append(ids)
        release.wait(5.0)
        return _FakeResult([_FakeOutcome("metadata", "ok")])

    _install(client, runner)
    first = {"document_ids": ["doc-1"], "parts": ["metadata"]}
    second = {"document_ids": ["doc-2"], "parts": ["metadata"]}
    assert client.post("/api/library/documents/reingest", json=first).status_code == 202
    try:
        r = client.post("/api/library/documents/reingest", json=second)
        assert r.status_code == 202, "never refused because something else runs"
        assert r.json()["waiting_behind"] == 1
    finally:
        release.set()
    _wait_for_done(client)
    assert calls == [["doc-1"], ["doc-2"]]


def test_a_re_run_during_an_ingest_waits_behind_it(client: TestClient) -> None:
    """Both write the same chunk stores and rows; they run one after the other, never together."""
    release = threading.Event()
    order: list[str] = []

    def slow_ingest(
        *, run: Any, on_progress: Any = None, files: Any = None, scope: Any = None
    ) -> dict[str, int]:
        order.append("ingest")
        run.begin([])
        release.wait(5.0)
        return {"added": 0, "skipped": 0, "error": 0}

    client.app.state.ingest_fn = slow_ingest  # type: ignore[attr-defined]
    _install(
        client,
        lambda ids, parts, on_progress=None: (
            order.append("rerun"),
            _FakeResult([_FakeOutcome("metadata", "ok")]),
        )[1],
    )
    assert client.post("/api/ingest").status_code == 202
    r = client.post(
        "/api/library/documents/reingest", json={"document_ids": ["doc-1"], "parts": ["metadata"]}
    )
    assert r.status_code == 202
    release.set()
    _wait_for_done(client)
    assert order == ["ingest", "rerun"]


def test_a_crashed_re_run_says_why_on_its_row_and_on_the_document(client: TestClient) -> None:
    def boom(ids: list[str], parts: list[str], on_progress: Any = None) -> _FakeResult:
        raise RuntimeError("simulated failure")

    _install(client, boom)
    _ask(client)
    body = _wait_for_done(client)
    assert body["current"] is None, "a finished run must not still name a file in flight"
    [row] = _rows(client)
    assert row["state"] == "failed" and "simulated failure" in row["detail"]
    live = client.get("/api/library/documents/doc-1/rerun").json()["live"]
    assert live["state"] == "failed" and "simulated failure" in live["detail"]


def test_a_document_says_where_its_re_run_stands(client: TestClient) -> None:
    """The page follows its own document: running, then waiting behind it, then the report."""
    started, release = threading.Event(), threading.Event()

    def runner(ids: list[str], parts: list[str], on_progress: Any = None) -> _FakeResult:
        rerun_reports.begin(ids[0], parts)
        started.set()
        release.wait(5.0)
        rerun_reports.finish(ids[0], [("metadata", "ok", "title and year")])
        return _FakeResult([_FakeOutcome("metadata", "ok")])

    _install(client, runner)
    url = "/api/library/documents/{}/rerun"
    assert client.get(url.format("doc-1")).json() == {
        "document_id": "doc-1",
        "live": None,
        "report": None,
    }
    _ask(client, "doc-1")
    _ask(client, "doc-2")
    try:
        assert started.wait(5.0)
        first = client.get(url.format("doc-1")).json()
        assert first["live"] == {"state": "running", "ahead": 0, "detail": None}
        assert first["report"]["finished_at"] is None
        second = client.get(url.format("doc-2")).json()
        assert second["live"] == {"state": "waiting", "ahead": 1, "detail": None}
    finally:
        release.set()
    _wait_for_done(client)
    done = client.get(url.format("doc-1")).json()
    assert done["live"] is None
    assert done["report"]["finished_at"].endswith(("Z", "+00:00")), "an offset, or it reads local"
    assert done["report"]["outcomes"] == [
        {"part": "metadata", "label": "Metadata", "status": "ok", "detail": "title and year"}
    ]


def test_a_report_outlives_the_engine_that_made_it(client: TestClient) -> None:
    """A new engine has no list; the report is still with the document. One the old engine did not
    finish has no end, which the page says."""
    rerun_reports.begin("doc-1", ["metadata"])
    rerun_reports.finish("doc-1", [("metadata", "error", "no title found")])
    rerun_reports.begin("doc-2", ["references"])
    with TestClient(create_app(controller=_FakeController())) as fresh:  # type: ignore[arg-type]
        one = fresh.get("/api/library/documents/doc-1/rerun").json()
        two = fresh.get("/api/library/documents/doc-2/rerun").json()
    assert one["live"] is None and one["report"]["outcomes"][0]["detail"] == "no title found"
    assert two["live"] is None and two["report"]["finished_at"] is None


def test_an_unknown_document_has_no_re_run_to_ask_about(client: TestClient) -> None:
    assert client.get("/api/library/documents/nope/rerun").status_code == 404


def test_retry_asks_again_for_the_re_runs_that_failed(client: TestClient) -> None:
    """*Retry the one that failed* answered 400 when the failure was a re-run."""
    calls: list[tuple[list[str], list[str]]] = []

    def fails_once(ids: list[str], parts: list[str], on_progress: Any = None) -> _FakeResult:
        calls.append((ids, list(parts)))
        return _FakeResult([_FakeOutcome("metadata", "error" if len(calls) == 1 else "ok")])

    _install(client, fails_once)
    _ask(client)
    _wait_for_done(client)
    assert [r["state"] for r in _rows(client)] == ["failed"]
    assert client.post("/api/ingest", json={"rerun": "failed"}).status_code == 202
    _wait_for_done(client)
    assert calls == [(["doc-1"], ["metadata"])] * 2
    [row] = _rows(client)
    assert row["state"] == "done" and row["name"] == "paper-1.pdf · Metadata"
