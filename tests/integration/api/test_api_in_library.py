"""``POST /api/library/in-library``: the search window's *In your library?*."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from langchain_core.documents import Document as Chunk

from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope


class _Rag:
    found: list[tuple[Chunk, float]]

    def __init__(self) -> None:
        self.found = []
        self.asked: list[str] = []

    def retrieve_with_scores(
        self, question: str, top_k: int, *, scope: Any = None
    ) -> list[tuple[Chunk, float]]:
        self.asked.append(question)
        return self.found

    def library_holds(self, spellings: Iterable[str], *, scope: Any = None) -> bool:
        return "retrieval" in set(spellings)


class _Controller:
    def __init__(self) -> None:
        self.rag = _Rag()

    def chunk_count(self) -> int:
        return 1


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, _Rag]]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'lib.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    controller = _Controller()
    yield TestClient(create_app(controller=controller)), controller.rag  # type: ignore[arg-type]
    engine.dispose()


def _ask(client: TestClient, question: str) -> dict[str, Any]:
    r = client.post("/api/library/in-library", json={"question": question})
    assert r.status_code == 200, r.text
    return dict(r.json())


def test_an_empty_library_says_so_without_a_search(env: tuple[TestClient, _Rag]) -> None:
    client, rag = env
    assert _ask(client, "retrieval") == {
        "outcome": "empty",
        "missing_words": [],
        "documents": [],
    }
    assert rag.asked == []


def test_the_nearest_passages_are_doors_in_plain_text(env: tuple[TestClient, _Rag]) -> None:
    client, rag = env
    with session_scope() as session:
        doc = Document(
            filename="a.pdf", source_original="C:/a.pdf", doc_hash="h", format="pdf", title="A"
        )
        session.add(doc)
        session.flush()
        doc_id = str(doc.id)
    rag.found = [
        (
            Chunk(
                page_content="## **2 Method**\n\nWe *halve* the **learning rate**."
                "\n\n----- Start of picture text -----<br>\nEpoch<br>"
                "----- End of picture text -----",
                metadata={"document_id": doc_id, "filename": "a.pdf", "page": 3, "chunk_index": 2},
            ),
            0.02,
        )
    ]
    body = _ask(client, "How does YOLO detect objects?")
    assert body["outcome"] == "not_found"
    assert body["missing_words"] == ["YOLO", "detect", "objects"]
    (near,) = body["documents"]
    assert (near["document_id"], near["title"]) == (doc_id, "A")
    (passage,) = near["passages"]
    assert (passage["chunk_key"], passage["page"]) == (f"{doc_id}:2", 3)
    assert passage["excerpt"].startswith("2 Method") and passage["excerpt"].endswith("Epoch")
    assert "**" not in passage["excerpt"] and "<br>" not in passage["excerpt"]


def test_a_blank_question_is_refused(env: tuple[TestClient, _Rag]) -> None:
    client, _ = env
    assert client.post("/api/library/in-library", json={"question": ""}).status_code == 422
