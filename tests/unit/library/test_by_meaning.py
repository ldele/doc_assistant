"""Documents ranked by meaning (`library.by_meaning`): one line a document, the closest first."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope
from doc_assistant.library.by_meaning import MAX_DOCUMENTS, closest_documents


@pytest.fixture(autouse=True)
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )
    yield
    engine.dispose()


def _doc(name: str, *, archived: bool = False) -> str:
    with session_scope() as session:
        row = Document(
            filename=name,
            source_original=name,
            doc_hash=name,
            format="pdf",
            is_archived=archived,
        )
        session.add(row)
        session.flush()
        return str(row.id)


class Store:
    """Passages already in order of distance, as the vector store returns them."""

    def __init__(self, passages: list[tuple[str | None, str]]) -> None:
        self.passages = passages
        self.asked: list[int] = []

    def similarity_search_with_score(
        self, query: str, k: int = 4, filter: dict[str, Any] | None = None
    ) -> list[tuple[Any, float]]:
        assert filter == {"keep_for_retrieval": {"$ne": False}}
        self.asked.append(k)
        return [
            (SimpleNamespace(page_content=text, metadata={"document_id": doc}), 0.1 * n)
            for n, (doc, text) in enumerate(self.passages[:k])
        ]


def test_a_document_stands_where_its_closest_passage_does():
    a, b = _doc("a.pdf"), _doc("b.pdf")
    found = closest_documents(Store([(b, "first  of\nb"), (a, "of a"), (b, "later")]), "memory")
    assert [(d.document_id, d.passage) for d in found] == [(b, "first of b"), (a, "of a")]


def test_a_long_document_does_not_hide_the_others():
    long, *others = [_doc(f"{n}.pdf") for n in range(4)]
    store = Store([(long, "x")] * 60 + [(d, "y") for d in others])
    assert [d.document_id for d in closest_documents(store, "memory")] == [long, *others]
    assert len(store.asked) == 2


def test_one_look_is_enough_when_it_names_enough_documents():
    docs = [_doc(f"{n}.pdf") for n in range(MAX_DOCUMENTS + 3)]
    store = Store([(d, "x") for d in docs] * 20)
    assert [d.document_id for d in closest_documents(store, "m")] == docs[:MAX_DOCUMENTS]
    assert len(store.asked) == 1


def test_an_archived_document_and_a_passage_of_none_are_left_out():
    live, gone = _doc("live.pdf"), _doc("gone.pdf", archived=True)
    found = closest_documents(Store([(gone, "x"), (None, "x"), (live, "y")]), "memory")
    assert [d.document_id for d in found] == [live]


def test_no_words_ask_nothing_and_an_empty_library_finds_nothing():
    store = Store([])
    assert closest_documents(store, "  ") == []
    assert store.asked == []
    assert closest_documents(store, "memory") == []


def test_a_long_passage_is_cut_at_a_whole_word():
    doc = _doc("a.pdf")
    (found,) = closest_documents(Store([(doc, "words " * 100)]), "memory")
    assert found.passage.endswith("words…")
    assert len(found.passage) < 170


def test_a_passage_reads_as_plain_text():
    doc = _doc("a.pdf")
    passage = ". ## **Memory** is _kept_ in `slots` of keep_alive"
    (found,) = closest_documents(Store([(doc, passage)]), "memory")
    assert found.passage == "Memory is kept in slots of keep_alive"
