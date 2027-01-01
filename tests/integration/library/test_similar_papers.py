"""The papers similar to one paper (ADR-080): which stand out, and keeping the averages in step.

Made-up vectors and a fake passage store on a temporary library; no model, no network.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, update
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant.db.models import Base, Citation, Document, DocumentAverage
from doc_assistant.db.session import session_scope
from doc_assistant.library import averages, similar_papers, similarity

#: Three fields far apart; a paper is its field plus a little of its own.
FIELDS = {"bats": [1.0, 0.0, 0.0], "stars": [0.0, 1.0, 0.0], "money": [0.0, 0.0, 1.0]}


class FakeStore:
    """The passages by text hash, and how often they were asked for."""

    def __init__(self) -> None:
        self.passages: dict[str, list[list[float]]] = {}
        self.broken: set[str] = set()
        self.asked: list[str] = []

    def get(self, where: dict[str, str], include: list[str]) -> dict[str, Any]:
        h = where["doc_hash"]
        self.asked.append(h)
        if h in self.broken:
            raise RuntimeError("unreadable")
        return {"embeddings": np.array(self.passages.get(h, []))}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeStore]:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'library.db'}",
        future=True,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, future=True, expire_on_commit=False),
    )
    fake = FakeStore()
    monkeypatch.setattr(averages, "baseline_store", lambda: fake)
    monkeypatch.setattr(averages, "_worker", None)
    monkeypatch.setattr(averages, "_given_up", set())
    yield fake
    _wait()
    engine.dispose()


def _wait() -> None:
    worker = averages._worker
    if worker is not None:
        worker.join(10)
        assert not worker.is_alive()


def _add(store: FakeStore, name: str, *passages: list[float], title: str | None = None) -> str:
    with session_scope() as s:
        s.add(
            Document(
                id=name,
                filename=f"{name}.pdf",
                source_original=f"{name}.pdf",
                doc_hash=f"h-{name}",
                format="pdf",
                title=title,
            )
        )
    store.passages[f"h-{name}"] = list(passages)
    return name


def _paper(store: FakeStore, field: str, n: int) -> str:
    own = np.random.default_rng(n + 10 * list(FIELDS).index(field)).normal(0, 0.05, 3)
    return _add(store, f"{field}{n}", list(np.array(FIELDS[field]) + own))


def _list(doc_id: str) -> similarity.SimilarPapers:
    """The list, once the averages are made."""
    similar_papers(doc_id)
    _wait()
    found = similar_papers(doc_id)
    assert found is not None
    return found


def _ids(rows: list[similarity.SimilarPaper]) -> list[str]:
    return [p.document_id for p in rows]


def test_the_papers_of_its_field_stand_out_and_the_others_are_only_nearest(
    store: FakeStore,
) -> None:
    for field in FIELDS:
        for n in range(3):
            _paper(store, field, n)
    found = _list("bats0")
    assert found.state == "ready"
    assert sorted(_ids(found.close)) == ["bats1", "bats2"] and found.n_close == 2
    assert len(found.nearest) == 3 and not {"bats0", "bats1", "bats2"} & set(_ids(found.nearest))


def test_a_paper_with_no_relative_has_an_empty_list_and_three_names(store: FakeStore) -> None:
    for field in ("bats", "stars"):
        for n in range(4):
            _paper(store, field, n)
    _paper(store, "money", 0)
    found = _list("money0")
    assert found.close == [] and found.n_close == 0 and len(found.nearest) == 3


def test_small_libraries(store: FakeStore) -> None:
    assert similar_papers("nobody") is None  # 0 documents
    _paper(store, "bats", 0)
    assert _list("bats0").state == "alone"
    _paper(store, "bats", 1)
    two = _list("bats0")
    assert (two.state, two.close, _ids(two.nearest)) == ("ready", [], ["bats1"])
    _paper(store, "bats", 2)
    three = _list("bats0")
    assert sorted(_ids(three.close + three.nearest)) == ["bats1", "bats2"]


def test_the_same_text_twice_is_not_an_error(store: FakeStore) -> None:
    _add(store, "a", [1.0, 0.0])
    _add(store, "b", [1.0, 0.0])
    assert _ids(_list("a").nearest) == ["b"]


def test_the_longest_list_is_cut_and_counted(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(similarity, "MOST", 2)
    for n in range(5):
        _paper(store, "bats", n)
        _paper(store, "stars", n)
    found = _list("bats0")
    assert len(found.close) == 2 and found.n_close == 4
    assert all(i.startswith("stars") for i in _ids(found.nearest))


def test_it_says_who_cites_whom(store: FakeStore) -> None:
    for name in ("bats0", "bats1", "bats2"):
        _add(store, name, [1.0, 0.0], title=f"A long enough title about {name}")
    with session_scope() as s:
        for source, target in (("bats0", "bats1"), ("bats2", "bats0")):
            s.add(
                Citation(
                    source_document_id=source,
                    target_document_id=target,
                    target_title=f"A long enough title about {target}",
                )
            )
    found = _list("bats0")
    said = {p.document_id: (p.cites_it, p.cited_by_it) for p in found.close + found.nearest}
    assert said == {"bats1": (False, True), "bats2": (True, False)}


def test_an_older_library_is_caught_up_once_in_the_background(store: FakeStore) -> None:
    for n in range(3):
        _paper(store, "bats", n)
    first = similar_papers("bats0")
    assert first is not None and first.state == "working"
    _wait()
    assert sorted(store.asked) == ["h-bats0", "h-bats1", "h-bats2"]
    assert _list("bats1").state == "ready" and len(store.asked) == 3


def test_a_document_read_again_gets_a_new_average(store: FakeStore) -> None:
    for n in range(3):
        _paper(store, "bats", n)
    _list("bats0")
    store.passages["h-new"] = [[0.0, 5.0, 0.0]]
    with session_scope() as s:
        s.execute(update(Document).where(Document.id == "bats1").values(doc_hash="h-new"))
    assert averages.missing() == ["bats1"]
    _list("bats0")
    with session_scope() as s:
        row = s.get(DocumentAverage, ("bats1", averages.get_active_model_name()))
        assert row is not None and row.doc_hash == "h-new"
        assert np.frombuffer(row.vector, np.float32).tolist() == [0.0, 5.0, 0.0]


def test_another_search_model_has_averages_of_its_own(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    for n in range(2):
        _paper(store, "bats", n)
    _list("bats0")
    for module in (averages, similarity):
        monkeypatch.setattr(module, "get_active_model_name", lambda: "another")
    first = similar_papers("bats0")
    assert first is not None and first.state == "working"
    assert _list("bats0").state == "ready"


def test_a_removed_document_takes_its_average_with_it(store: FakeStore) -> None:
    for n in range(2):
        _paper(store, "bats", n)
    _list("bats0")
    with session_scope() as s:
        s.delete(s.get(Document, "bats1"))
    with session_scope() as s:
        assert s.scalar(select(func.count()).select_from(DocumentAverage)) == 1


def test_a_document_without_text_says_so_and_is_looked_at_once(store: FakeStore) -> None:
    _add(store, "scan")
    _paper(store, "bats", 0)
    assert _list("scan").state == "no_text"
    assert _list("scan").state == "no_text" and store.asked.count("h-scan") == 1
    assert _list("bats0").state == "alone"


def test_a_document_the_store_cannot_read_does_not_hold_up_the_others(store: FakeStore) -> None:
    for n in range(3):
        _paper(store, "bats", n)
    store.broken.add("h-bats1")
    assert _list("bats0").state == "ready"
    assert _list("bats1").state == "no_text" and store.asked.count("h-bats1") == 1


def test_the_route(store: FakeStore) -> None:
    for n in range(3):
        _paper(store, "bats", n)
        _paper(store, "stars", n)
    client = TestClient(create_app(controller=object()))
    assert client.get("/api/library/documents/nobody/similar").status_code == 404
    assert client.get("/api/library/documents/bats0/similar").json()["state"] == "working"
    _wait()
    body = client.get("/api/library/documents/bats0/similar").json()
    assert body["state"] == "ready" and body["n_close"] == 2
    assert set(body["close"][0]) == {"document_id", "cites_it", "cited_by_it"}  # no score
