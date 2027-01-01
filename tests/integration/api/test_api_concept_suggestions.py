"""The suggested-concepts and mentions routes (ADR-080, ADR-059), over a temporary database and a
small keyword index. The rules are unit-tested in ``tests/unit/knowledge``."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient

from doc_assistant.db.models import Concept, ConceptPresenceRow, Document
from doc_assistant.db.session import session_scope
from doc_assistant.knowledge import concept_suggestions as cs
from doc_assistant.knowledge.definitions import MentioningPage

_TEXT = {
    "a": "We study dense retrieval for search.",
    "b": "A model for dense retrieval is trained. The dense retrievals differ.",
}


class FakeController:
    def chunk_count(self) -> int:
        return 0


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    passages = [(f"{d}:p0", d, text) for d, text in _TEXT.items()]
    monkeypatch.setattr(
        "doc_assistant.knowledge.concept_skeleton.load_presence_inputs", lambda: passages
    )
    cited = ["Dense retrieval of passages", "A survey of dense retrieval"]
    monkeypatch.setattr(cs, "_load_titles", lambda: ({}, cited))

    def _page(_names: Any, *, start: int, size: int, also: Any = (), **_kw: Any) -> MentioningPage:
        # The two documents of the index, then the ones a graph counted that it cannot name.
        ids = [*sorted(_TEXT, reverse=True), *sorted(set(also) - set(_TEXT))]
        page = ids[start : start + size]
        return MentioningPage([p for p in passages if p[1] in page], page, len(ids))

    monkeypatch.setattr("doc_assistant.knowledge.mention_lookup.page_mentioning", _page)
    with session_scope() as s:
        for d in _TEXT:
            s.add(Document(id=d, filename=f"{d}.pdf", source_original=d, doc_hash=d, format="pdf"))
    yield TestClient(create_app(controller=FakeController()))  # type: ignore[arg-type]
    engine.dispose()


def _wait(client: TestClient) -> dict[str, Any]:
    for _ in range(200):
        status: dict[str, Any] = client.get("/api/concepts/suggestions/build/status").json()
        if status["state"] != "running":
            return status
        time.sleep(0.02)
    raise AssertionError("the run never ended")


def test_look_answer_and_take_back(client: TestClient) -> None:
    before = client.get("/api/concepts/suggestions").json()
    assert before == {"built_at": None, "waiting": [], "answered": [], "n_documents_added": 0}

    assert client.post("/api/concepts/suggestions/build").status_code == 202
    assert _wait(client)["state"] == "done"
    offered = client.get("/api/concepts/suggestions").json()
    assert offered["built_at"] is not None and offered["n_documents_added"] == 0
    row = next(w for w in offered["waiting"] if w["label"] == "dense retrieval")
    assert row["document_ids"] == ["a", "b"] and row["term_id"] is None and row["evidence"]

    answer = {"key": row["key"], "answer": "taken"}
    made = client.post("/api/concepts/suggestions/answer", json=answer).json()["concept_id"]
    assert made
    assert client.get("/api/concepts/suggestions").json()["answered"][0]["answer"] == "taken"

    back = {"key": row["key"], "answer": None}
    assert client.post("/api/concepts/suggestions/answer", json=back).status_code == 200
    assert client.post("/api/concepts/suggestions/answer", json=back).status_code == 404
    with session_scope() as s:
        assert s.get(Concept, made) is None


def test_an_unknown_suggestion_or_answer_is_refused(client: TestClient) -> None:
    post = client.post
    unknown = {"key": "nope", "answer": "taken"}
    assert post("/api/concepts/suggestions/answer", json=unknown).status_code == 404
    other = {"key": "nope", "answer": "maybe"}
    assert post("/api/concepts/suggestions/answer", json=other).status_code == 422


def test_one_run_at_a_time_and_a_failed_one_says_so(client: TestClient) -> None:
    release = threading.Event()

    def _slow_then_fail() -> None:
        release.wait(5)
        raise RuntimeError("the store is locked")

    client.app.state.build_suggestions_fn = _slow_then_fail  # type: ignore[attr-defined]
    assert client.post("/api/concepts/suggestions/build").status_code == 202
    assert client.post("/api/concepts/suggestions/build").status_code == 409
    release.set()
    assert _wait(client) == {"state": "error", "message": "the store is locked"}


def test_mentions_of_a_concept(client: TestClient) -> None:
    with session_scope() as s:
        s.add(Concept(id="d", label="dense retrieval", kind="concept", graph_include=True))
        s.add(Concept(id="t", label="a term", kind="concept", graph_include=False))
    body = client.get("/api/concepts/d/mentions").json()
    assert [(d["document_id"], d["counted"]) for d in body["documents"]] == [("b", 2), ("a", 1)]
    first = body["documents"][0]["places"][0]
    assert first["before"] + first["text"] + first["after"] == _TEXT["b"]
    assert first["text"] == "dense retrieval" and first["chunk_key"] == "b:p0"
    assert body["documents_using"] == 2 and body["index_missing"] is False
    past = client.get("/api/concepts/d/mentions?offset=20").json()
    assert past["documents"] == [] and past["documents_using"] == 2
    assert client.get("/api/concepts/t/mentions").status_code == 404  # a term is not on the graph
    assert client.get("/api/concepts/nope/mentions").status_code == 404
    assert client.get("/api/concepts/d/mentions?offset=-1").status_code == 422


def test_the_list_says_how_many_documents_came_after_it(client: TestClient) -> None:
    assert client.post("/api/concepts/suggestions/build").status_code == 202
    assert _wait(client)["state"] == "done"
    with session_scope() as s:
        for d, archived in (("new", False), ("gone", True)):
            s.add(
                Document(
                    id=d,
                    filename=f"{d}.pdf",
                    source_original=d,
                    doc_hash=d,
                    format="pdf",
                    is_archived=archived,
                )
            )
    assert client.get("/api/concepts/suggestions").json()["n_documents_added"] == 1


def test_mentions_read_every_document_the_graph_counted(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index cannot name a document that writes the concept only broken; the graph build, which
    reads them all, can. Mentions reads it too, or the two screens disagree."""
    broken = [("c:p0", "c", "We train a dense re-\ntrieval model.")]
    monkeypatch.setattr(
        "doc_assistant.knowledge.mention_lookup.load_presence_inputs",
        lambda ids: [p for p in broken if p[1] in ids],
    )
    with session_scope() as s:
        s.add(Concept(id="d", label="dense retrieval", kind="concept", graph_include=True))
        s.add(Document(id="c", filename="c.pdf", source_original="c", doc_hash="c", format="pdf"))

    def counted() -> dict[str, int]:
        body = client.get("/api/concepts/d/mentions").json()
        return {d["document_id"]: d["counted"] for d in body["documents"]}

    assert counted() == {"a": 1, "b": 2}
    with session_scope() as s:
        s.add(
            ConceptPresenceRow(
                concept_id="d", document_id="c", chunk_keys_json="[]", graph_version="v"
            )
        )
    assert counted() == {"a": 1, "b": 2, "c": 1}


def test_the_index_is_asked_for_the_name_as_one_word_too() -> None:
    from doc_assistant.knowledge.mention_lookup import index_names
    from doc_assistant.knowledge.mentions import MentionConcept

    assert "reranking" in index_names(MentionConcept("r", "re-ranking"))
    assert index_names(MentionConcept("b", "BERT")) == ["BERT"]


def test_mentions_without_an_index_say_nothing_was_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_scope() as s:
        s.add(Concept(id="d", label="dense retrieval", kind="concept", graph_include=True))
    monkeypatch.setattr(
        "doc_assistant.knowledge.mention_lookup.page_mentioning", lambda _n, **_kw: None
    )
    body = client.get("/api/concepts/d/mentions").json()
    assert body["index_missing"] is True and body["documents"] == []
