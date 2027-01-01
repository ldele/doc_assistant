"""Marking a reference list over the wire (ADR-077): the entries of a page, a try that keeps
nothing, *Use this list*, *Use the app's own list*, and every refusal as a sentence."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config
from doc_assistant.db.models import Base, Document

NAMES = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir")
# What the app stored of it: two entries run into one.
STORED = """<!-- page:1 -->
Trees grow in parks [1-6].

<!-- page:2 -->
## References

1. Alder, A. B. (1991). The growth of the alder in a small park. Journal of Trees 1, 12.
2. Birch, A. B. (1992). The growth of the birch in a small park. Journal of Trees 2, 12.
3. Cedar, A. B. (1993). The growth of the cedar in a small park. Journal of Trees 3, 12.
5. Dogwood, A. B. (1994). The growth of the dogwood in a small park. Journal of Trees 4, 12.
6. Fir, A. B. (1996). The growth of the fir in a small park. Journal of Trees 6, 12.
"""


class FakeController:
    chunk_count = 0

    def corpus_stats(self) -> dict[str, int]:
        return {"chunk_count": 0}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for name in ("sources", "cache"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(config, "DATA_PATH", tmp_path)
    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    doc = pymupdf.open()
    doc.new_page(width=600, height=800).insert_text((50, 100), "Trees grow in parks [1-6].")
    page = doc.new_page(width=600, height=800)
    page.insert_text((50, 80), "References", fontsize=16)
    for i, name in enumerate(NAMES):
        y = 110 + 26 * i
        page.insert_text((50, y), f"{i + 1}. {name}, A. B. ({1991 + i}). The growth of the")
        page.insert_text(
            (64, y + 13), f"{name.lower()} in a small park. Journal of Trees {i + 1}, 12."
        )
    doc.set_toc([[1, "Trees", 1], [2, "References", 2]])
    doc.save(tmp_path / "sources" / "trees.pdf")
    (tmp_path / "sources" / "notes.md").write_text("# Notes", encoding="utf-8")
    (tmp_path / "cache" / "trees.md").write_text(STORED, encoding="utf-8")
    with session_mod.session_scope() as s:
        for doc_id, name, fmt in (("trees", "trees.pdf", "pdf"), ("notes", "notes.md", "md")):
            s.add(
                Document(
                    id=doc_id,
                    filename=name,
                    source_original=str(tmp_path / "sources" / name),
                    source_cache=str(tmp_path / "cache" / "trees.md"),
                    doc_hash=f"hash-{doc_id}",
                    format=fmt,
                    page_count=2,
                )
            )
    from doc_assistant.library import reingest

    reingest.rerun(["trees"], ["references"])
    yield TestClient(create_app(controller=FakeController()))
    engine.dispose()


URL = "/api/library/documents/trees/reference-list"


def _refs(client: TestClient, doc_id: str = "trees") -> dict[str, Any]:
    got = client.get(f"/api/library/documents/{doc_id}/references")
    assert got.status_code == 200
    body: dict[str, Any] = got.json()
    return body


def test_the_whole_way_and_back(client: TestClient) -> None:
    before = _refs(client)
    assert [r["number"] for r in before["references"]] == ["1", "2", "3", "5", "6"]
    assert (before["place"], before["cannot_mark"]) == (None, None)

    page = client.get(f"{URL}/entries").json()
    assert (page["page"], page["page_count"], page["columns"]) == (2, 2, 1)
    entries = [s for s in page["spots"] if s["text"][0].isdigit()]
    assert len(entries) == 6

    mark = {"first": entries[0]["press"], "last": entries[-1]["press"]}
    tried = client.post(f"{URL}/try", json=mark).json()
    assert [e["change"] for e in tried["entries"]] == [None, None, None, "renumbered", "new", None]
    assert (tried["now"], tried["gone"], tried["skipped"]) == (5, 0, [])
    assert tried["areas"][0]["page"] == 2
    assert _refs(client) == before

    keep = {**mark, "columns": tried["columns"]}
    assert client.put(URL, json=keep).status_code == 204
    after = _refs(client)
    assert [r["number"] for r in after["references"]] == ["1", "2", "3", "4", "5", "6"]
    assert (after["place"]["first_page"], after["place"]["lost"]) == (2, False)
    record = client.get("/api/library/documents/trees/extraction-record").json()["record"]
    assert record["references"]["mark"] == "read"

    assert client.delete(URL).status_code == 204
    assert _refs(client) == before
    assert client.delete(URL).status_code == 404


def test_refusals_are_sentences(client: TestClient) -> None:
    press = {"page": 2, "x": 0.1, "y": 0.13}
    up = {"page": 1, "x": 0.1, "y": 0.12}
    wrong = client.post(f"{URL}/try", json={"first": press, "last": up})
    assert (wrong.status_code, wrong.json()["detail"]) == (
        422,
        "The last entry comes before the first.",
    )
    assert client.get(f"{URL}/entries", params={"page": 9}).status_code == 422
    assert client.get(f"{URL}/entries", params={"columns": 7}).status_code == 422
    assert client.put(URL, json={"first": press, "last": press}).status_code == 422

    notes = "/api/library/documents/notes/reference-list/entries"
    assert client.get(notes).json()["detail"] == "Only a PDF has pages to mark."
    assert _refs(client, "notes")["cannot_mark"] == "Only a PDF has pages to mark."
    assert client.get(URL.replace("trees", "nobody") + "/entries").status_code == 404


def test_nothing_is_kept_while_the_paper_is_re_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apps.api.routers.library import reference_list

    monkeypatch.setattr(reference_list, "_busy", lambda _request: {"trees"})
    press = {"page": 2, "x": 0.1, "y": 0.13}
    got = client.put(URL, json={"first": press, "last": press, "columns": 1})
    assert got.status_code == 409
    assert "re-run" in got.json()["detail"]
    assert client.delete(URL).status_code == 409


def test_the_pdfs_own_contents(client: TestClient) -> None:
    got = client.get("/api/library/documents/trees/contents").json()
    assert got == [
        {"title": "Trees", "level": 1, "page": 1},
        {"title": "References", "level": 2, "page": 2},
    ]
    assert client.get("/api/library/documents/notes/contents").json() == []
    assert client.get("/api/library/documents/nobody/contents").status_code == 404
