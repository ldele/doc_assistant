"""*Needs a look*, reading older documents again and *find in this paper*, over the wire."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from doc_assistant import __version__, config
from doc_assistant.db.models import Base, Document
from doc_assistant.db.session import session_scope


class FakeController:
    chunk_count = 0

    def corpus_stats(self) -> dict[str, int]:
        return {"chunk_count": 0}


class FakeQueue:
    """The engine's list as these routes use it: what is asked for, and what is under way."""

    def __init__(self) -> None:
        self.asked: list[tuple[list[tuple[str, str]], list[str]]] = []
        self.run = self

    def reruns_under_way(self) -> set[str]:
        return {d for documents, _ in self.asked for d, _ in documents}

    def add_rerun(self, documents: list[tuple[str, str]], parts: list[str]) -> list[str]:
        self.asked.append((documents, parts))
        return [d for d, _ in documents]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from doc_assistant.db import session as session_module

    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(session_module, "_engine", engine)
    monkeypatch.setattr(session_module, "_SessionLocal", factory)
    Base.metadata.create_all(engine)
    for name, folder in (("CACHE_PATH", "cache"), ("DOCS_PATH", "sources")):
        (tmp_path / folder).mkdir()
        monkeypatch.setattr(config, name, tmp_path / folder)
    app = create_app(controller=FakeController())
    app.state.ingest_queue = FakeQueue()
    yield TestClient(app)
    engine.dispose()


def _paper(home: Path, title: str | None = "On rings") -> str:
    cache = home / "cache" / "rings.md"
    cache.write_text("<!-- page:1 -->\nA detached ring, and a ring.\n", encoding="utf-8")
    (home / "sources" / "rings.pdf").write_bytes(b"%PDF")
    with session_scope() as session:
        doc = Document(
            filename="rings.pdf",
            source_original=str(home / "sources" / "rings.pdf"),
            source_cache=str(cache),
            doc_hash="h",
            format="pdf",
            title=title,
            chunk_count=3,
            extraction_health="healthy",
        )
        session.add(doc)
        session.flush()
        return str(doc.id)


def test_an_empty_library(client: TestClient) -> None:
    body = client.get("/api/library/needs-a-look").json()
    assert (body["documents"], body["metadata"], body["older"]) == ([], [], 0)
    assert body["offer"].startswith(f"{__version__} ")
    assert client.post("/api/library/older/read-again").json() == {"total": 0}


def test_fine_and_its_undo(client: TestClient, tmp_path: Path) -> None:
    doc = _paper(tmp_path, title=None)
    [listed] = client.get("/api/library/needs-a-look").json()["documents"]
    assert listed["document_id"] == doc
    [finding] = listed["findings"]
    assert (finding["kind"], finding["action"]) == ("details", "metadata")
    said = {"document_id": doc, "kind": "details", "finding": finding["finding"]}
    settle = "/api/library/needs-a-look/settle"
    assert client.post(settle, json={**said, "fine": True}).status_code == 204
    assert client.get("/api/library/needs-a-look").json()["documents"] == []
    assert client.post(settle, json={**said, "fine": False}).status_code == 204
    assert len(client.get("/api/library/needs-a-look").json()["documents"]) == 1
    assert client.post(settle, json={**said, "kind": "x", "fine": True}).status_code == 400
    assert client.post(settle, json={**said, "document_id": "x", "fine": True}).status_code == 404


def test_metadata_to_check_and_fine_on_one_field(client: TestClient, tmp_path: Path) -> None:
    doc = _paper(tmp_path)
    [listed] = client.get("/api/library/needs-a-look").json()["metadata"]
    assert listed["document_id"] == doc
    fields = {f["field"]: f for f in listed["fields"]}
    assert (fields["year"]["missing"], fields["year"]["label"]) == (True, "missing")
    said = {k: fields["year"][k] for k in ("kind", "finding")}
    answer = client.post(
        "/api/library/needs-a-look/settle", json={"document_id": doc, **said, "fine": True}
    )
    assert answer.status_code == 204
    left = client.get("/api/library/needs-a-look").json()["metadata"]
    assert "year" not in [f["field"] for m in left for f in m["fields"]]


def test_older_papers_are_read_again_once(client: TestClient, tmp_path: Path) -> None:
    doc = _paper(tmp_path)
    assert client.get("/api/library/needs-a-look").json()["older"] == 1
    answer = client.post("/api/library/older/read-again")
    assert (answer.status_code, answer.json()) == (202, {"total": 1})
    queue = client.app.state.ingest_queue  # type: ignore[attr-defined]
    assert queue.asked == [([(doc, "rings.pdf")], ["text"])]
    # In the list now: neither offered nor added twice.
    assert client.get("/api/library/needs-a-look").json()["older"] == 0
    assert client.post("/api/library/older/read-again").json() == {"total": 0}
    assert len(queue.asked) == 1


def test_find_in_a_paper(client: TestClient, tmp_path: Path) -> None:
    doc = _paper(tmp_path)
    body = client.get(f"/api/library/documents/{doc}/find", params={"q": "ring"}).json()
    assert (body["state"], body["total"]) == ("found", 2)
    assert client.get("/api/library/documents/x/find", params={"q": "ring"}).status_code == 404
    long = client.get(f"/api/library/documents/{doc}/find", params={"q": "a" * 201})
    assert long.status_code == 422
    # The "file" here is no PDF: the picture's marks say so, and nothing fails.
    on_page = client.get(f"/api/library/documents/{doc}/find/pages/1", params={"q": "ring"})
    assert on_page.status_code in (200, 404)
    if on_page.status_code == 200:
        assert on_page.json()["state"] == "not_found"


def test_a_text_that_is_not_on_disk(client: TestClient, tmp_path: Path) -> None:
    doc = _paper(tmp_path)
    (tmp_path / "cache" / "rings.md").unlink()
    body = client.get(f"/api/library/documents/{doc}/find", params={"q": "ring"}).json()
    assert (body["state"], body["lines"]) == ("no_text", [])
