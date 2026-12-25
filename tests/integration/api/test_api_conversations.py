"""Integration tests for the conversation-history endpoints (feature-conversation-history.md).

Seed ``AnswerRecord`` rows into a temp DB, then hit the endpoints via ``TestClient``. The
endpoints never touch the controller (they read the store directly), so a minimal fake suffices.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient

from doc_assistant.db.models import AnswerRecord
from doc_assistant.db.session import session_scope


class FakeController:
    def chunk_count(self) -> int:
        return 0


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(session_mod, "_SessionLocal", factory)
    yield
    engine.dispose()


def _seed(
    session_id: str | None, query: str, when: datetime, chunks: list[dict] | None = None
) -> None:
    with session_scope() as session:
        session.add(
            AnswerRecord(
                session_id=session_id,
                query=query,
                answer="an answer",
                retrieved_chunks_json=json.dumps(chunks or []),
                created_at=when,
            )
        )


def _client() -> TestClient:
    return TestClient(create_app(controller=FakeController()))  # type: ignore[arg-type]


def test_list_conversations_endpoint(temp_db: None) -> None:
    _seed("s1", "hello world", datetime(2026, 7, 13, 10, 0, 0))
    _seed("s1", "again", datetime(2026, 7, 13, 10, 5, 0))
    _seed(None, "orphan pre-fix row", datetime(2026, 7, 1, 9, 0, 0))

    body = _client().get("/api/conversations").json()
    assert len(body) == 1
    assert body[0]["session_id"] == "s1"
    assert body[0]["title"] == "hello world"
    assert body[0]["turn_count"] == 2
    # UTC-tagged so a browser doesn't read it as local time.
    assert body[0]["started_at"].endswith("Z") or "+00:00" in body[0]["started_at"]


def test_get_conversation_endpoint(temp_db: None) -> None:
    _seed(
        "s1",
        "q one",
        datetime(2026, 7, 13, 10, 0, 0),
        chunks=[{"filename": "p.pdf", "page": 3, "chunk_excerpt": "ex"}],
    )
    body = _client().get("/api/conversations/s1").json()
    assert body["title"] == "q one"
    assert len(body["turns"]) == 1
    assert body["turns"][0]["sources"][0]["citation"] == "[1] p.pdf \xb7 p.3"
    assert body["turns"][0]["sources"][0]["excerpt"] == "ex"


def test_get_conversation_unknown_returns_404(temp_db: None) -> None:
    assert _client().get("/api/conversations/nope").status_code == 404


def test_patch_conversation_pin_archive_soft_delete(temp_db: None) -> None:
    _seed("s1", "keep", datetime(2026, 7, 13, 10, 0, 0))
    _seed("s2", "pin then delete", datetime(2026, 7, 13, 11, 0, 0))
    client = _client()

    # pin s1 (the older one) → it sorts first and carries the flag
    assert client.patch("/api/conversations/s1", json={"pinned": True}).json() == {"ok": True}
    body = client.get("/api/conversations").json()
    assert body[0]["session_id"] == "s1" and body[0]["pinned"] is True

    # archive surfaces as a flag but stays listed
    client.patch("/api/conversations/s1", json={"archived": True})
    assert client.get("/api/conversations").json()[0]["archived"] is True

    # soft-delete s2 → drops from the list, then restore brings it back
    client.patch("/api/conversations/s2", json={"deleted": True})
    assert [c["session_id"] for c in client.get("/api/conversations").json()] == ["s1"]
    client.patch("/api/conversations/s2", json={"deleted": False})
    assert {c["session_id"] for c in client.get("/api/conversations").json()} == {"s1", "s2"}


# ============================================================
# Chat-history cleanup — POST /api/conversations/export + /bulk
# ============================================================


def test_export_history_endpoint_returns_a_markdown_file(temp_db: None) -> None:
    _seed("s1", "first question", datetime(2026, 7, 13, 10, 0, 0))
    _seed("s2", "second question", datetime(2026, 7, 13, 11, 0, 0))

    r = _client().post("/api/conversations/export")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert "provenote-chat-history.md" in r.headers.get("content-disposition", "")
    body = r.text
    assert "Chat history export" in body
    assert "first question" in body and "second question" in body


def test_each_export_is_its_own_temp_file_and_is_removed_once_sent(
    temp_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-10: no fixed name in the shared temp folder, and nothing left behind."""
    import tempfile

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    planted = temp / "provenote-chat-history.md"
    planted.write_text("planted by another program", encoding="utf-8")
    _seed("s1", "first question", datetime(2026, 7, 13, 10, 0, 0))
    client = _client()
    first = client.post("/api/conversations/export")
    second = client.post("/api/conversations/export")
    assert "first question" in first.text and "planted" not in first.text
    assert first.text == second.text
    assert "provenote-chat-history.md" in first.headers.get("content-disposition", "")
    assert [f.name for f in temp.iterdir()] == [planted.name], "the exports were removed"
    assert planted.read_text(encoding="utf-8") == "planted by another program"


def test_export_history_on_empty_history_is_200_not_400(temp_db: None) -> None:
    # A first-run backup should be a file that says there is nothing yet, not an error.
    r = _client().post("/api/conversations/export")
    assert r.status_code == 200
    assert "No conversations to export yet" in r.text


def test_export_route_is_not_shadowed_by_the_session_id_route(temp_db: None) -> None:
    # `/export` and `/bulk` are literals declared before `/{session_id}`. If that order ever
    # slipped, this POST would 404 as "conversation not found" instead of returning a file.
    _seed("s1", "a question", datetime(2026, 7, 13, 10, 0, 0))
    assert _client().post("/api/conversations/export").status_code == 200


def test_bulk_delete_endpoint_hides_the_selected_conversations(temp_db: None) -> None:
    for sid in ("a", "b", "c"):
        _seed(sid, f"question {sid}", datetime(2026, 7, 13, 10, 0, 0))
    client = _client()

    r = client.post("/api/conversations/bulk", json={"session_ids": ["a", "b"]})
    assert r.status_code == 200 and r.json() == {"updated": 2}
    assert [c["session_id"] for c in client.get("/api/conversations").json()] == ["c"]

    # Restored by the same route — a mis-click is undoable.
    assert client.post(
        "/api/conversations/bulk", json={"session_ids": ["a", "b"], "deleted": False}
    ).json() == {"updated": 2}
    assert len(client.get("/api/conversations").json()) == 3


def test_bulk_delete_with_an_empty_list_changes_nothing(temp_db: None) -> None:
    _seed("a", "a question", datetime(2026, 7, 13, 10, 0, 0))
    client = _client()
    r = client.post("/api/conversations/bulk", json={"session_ids": []})
    assert r.json() == {"updated": 0}
    assert len(client.get("/api/conversations").json()) == 1


def test_search_inside_chats_endpoint(temp_db: None) -> None:
    _seed("s1", "hello world", datetime(2026, 7, 13, 10, 0, 0))
    _seed("s2", "the zebrafish question", datetime(2026, 7, 13, 11, 0, 0))

    body = _client().post("/api/conversations/search", json={"text": "zebrafish"}).json()
    assert body["more"] is False
    assert [c["session_id"] for c in body["chats"]] == ["s2"]
    chat = body["chats"][0]
    assert chat["last_at"].endswith("Z") or "+00:00" in chat["last_at"]
    assert chat["excerpts"][0]["where"] == "question"
    assert (chat["excerpts"][0]["before"], chat["excerpts"][0]["match"]) == ("the ", "zebrafish")


def test_search_inside_chats_with_no_chats(temp_db: None) -> None:
    r = _client().post("/api/conversations/search", json={"text": "zebrafish"})
    assert r.json() == {"chats": [], "more": False}


def test_what_is_searched_stays_out_of_the_address(temp_db: None) -> None:
    """The engine's log keeps every address it is asked for."""
    assert _client().get("/api/conversations/search?text=zebrafish").status_code in (404, 405)
