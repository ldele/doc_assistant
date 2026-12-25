"""The abstract route (interface review item 13), over the wire.

What counts as an abstract is `tests/unit/library/test_abstract.py`'s; this file checks what the
HTTP layer and the read add: the 404, the text found through the document's cache path, and a
document whose extracted text is not on disk.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from doc_assistant.db.models import Base, Document
from doc_assistant.db.session import session_scope

_ABSTRACT = (
    "We study how small libraries answer questions over their own papers, and we measure how "
    "often a cited passage backs the sentence that cites it across three separate collections."
)


class FakeController:
    """The minimum surface `create_app` needs; the abstract route touches none of it."""

    chunk_count = 0

    def corpus_stats(self) -> dict[str, int]:
        return {"chunk_count": 0}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    from doc_assistant.db import session as session_module

    monkeypatch.setattr(session_module, "_engine", engine)
    monkeypatch.setattr(
        session_module,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    Base.metadata.create_all(engine)
    # The cached text is read only inside the library's cache folder (S-7).
    monkeypatch.setattr("doc_assistant.config.CACHE_PATH", tmp_path)
    yield TestClient(create_app(controller=FakeController()))
    engine.dispose()
    with contextlib.suppress(OSError):
        os.unlink(db_path)


def _doc(tmp_path: Path, text: str | None) -> str:
    cached = tmp_path / "a.md"
    if text is not None:
        cached.write_text(text, encoding="utf-8")
    with session_scope() as session:
        doc = Document(
            doc_hash="h1",
            filename="a.pdf",
            source_original=str(tmp_path / "a.pdf"),
            source_cache=str(cached),
            format="pdf",
        )
        session.add(doc)
        session.flush()
        return doc.id


def _get(client: TestClient, doc_id: str) -> dict[str, object]:
    r = client.get(f"/api/library/documents/{doc_id}/abstract")
    assert r.status_code == 200
    body: dict[str, object] = r.json()
    return body


def test_unknown_document_is_a_404(client: TestClient) -> None:
    assert client.get("/api/library/documents/nope/abstract").status_code == 404


def test_the_abstract_is_read_from_the_extracted_text(client: TestClient, tmp_path: Path) -> None:
    doc_id = _doc(tmp_path, f"## Abstract\n**Methods** {_ABSTRACT}\n\n## 1 Introduction\nBody.\n")
    assert _get(client, doc_id) == {
        "document_id": doc_id,
        "state": "found",
        "parts": [{"label": "Methods", "text": _ABSTRACT, "cut": False}],
    }


def test_a_document_without_one_says_none(client: TestClient, tmp_path: Path) -> None:
    body = _get(client, _doc(tmp_path, "# A note\nJust some words.\n"))
    assert (body["state"], body["parts"]) == ("none", [])


def test_text_not_on_disk_is_its_own_state(client: TestClient, tmp_path: Path) -> None:
    assert _get(client, _doc(tmp_path, None))["state"] == "no_text"
