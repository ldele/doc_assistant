"""An index run keeps each document's average, so a new document has its similar papers at once
(`ingest._average_documents`, ADR-080).

Offline: `.md` sources, a fake embedder, a real Chroma store and SQLite in a temporary folder.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config, ingest
from doc_assistant.db.models import Base, Document, DocumentAverage
from doc_assistant.db.session import session_scope
from doc_assistant.library import averages


@pytest.fixture
def docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    for name in ("sources", "cache", "chroma", "chroma_pc"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "PC_CHROMA_PATH", str(tmp_path / "chroma_pc"))
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda _n=None: DeterministicFakeEmbedding(size=8)
    )
    monkeypatch.setattr(averages, "_given_up", set())
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )
    yield tmp_path / "sources"
    engine.dispose()


def _write(docs: Path, name: str, about: str) -> None:
    body = f"A paragraph about {about}, long enough to be cut into a passage of its own.\n\n"
    (docs / name).write_text(f"# On {about}\n\n" + body * 30, encoding="utf-8")


def _kept() -> dict[str, tuple[bool, int, bytes]]:
    """By file name: whether the row is of the present text, its passages and its vector."""
    with session_scope() as session:
        rows = session.execute(
            select(Document.filename, Document.doc_hash, DocumentAverage).join(
                DocumentAverage, DocumentAverage.document_id == Document.id
            )
        ).all()
        return {n: (a.doc_hash == h, a.n_passages, a.vector) for n, h, a in rows}


def test_each_new_document_has_its_average_when_the_run_ends(docs: Path) -> None:
    _write(docs, "bats.md", "bats")
    _write(docs, "stars.md", "stars")
    ingest.main()
    kept = _kept()
    assert set(kept) == {"bats.md", "stars.md"} and averages.missing() == []
    for current, passages, vector in kept.values():
        assert current and passages > 1
        assert np.frombuffer(vector, np.float32).shape == (8,)


def test_a_changed_document_has_the_average_of_its_new_text(docs: Path) -> None:
    _write(docs, "bats.md", "bats")
    ingest.main()
    before = _kept()["bats.md"]
    _write(docs, "bats.md", "bats that sing at night")
    ingest.main()
    after = _kept()["bats.md"]
    assert after[0] and after[2] != before[2] and averages.missing() == []


def test_a_failure_costs_the_list_and_not_the_document(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_ids: object) -> int:
        raise RuntimeError("no store")

    monkeypatch.setattr(averages, "average_documents", broken)
    _write(docs, "bats.md", "bats")
    assert ingest.main()["added"] == 1
    assert _kept() == {} and len(averages.missing()) == 1  # made when a list is asked for
