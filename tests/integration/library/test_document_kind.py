"""What a document is (ADR-079): the user's kind, else Zotero's, else nothing."""

from __future__ import annotations

from pathlib import Path

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from doc_assistant import config
from doc_assistant.adapters.catalogue import ExternalDocument, record_external
from doc_assistant.adapters.zotero import SOURCE, kind_of
from doc_assistant.db import session as session_mod
from doc_assistant.db.models import Base, Document, DocumentMeta
from doc_assistant.db.session import session_scope
from doc_assistant.library import clear_document_meta, list_documents, set_document_meta
from doc_assistant.library.kinds import KINDS


@pytest.fixture
def lib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(config, "DOCS_PATH", tmp_path)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )
    yield tmp_path
    engine.dispose()


def _paper(lib: Path, name: str = "a", *, pages: int = 12) -> str:
    with session_scope() as session:
        doc = Document(
            filename=f"{name}.pdf",
            source_original=str(lib / f"{name}.pdf"),
            doc_hash=name,
            format="pdf",
            title=name,
            page_count=pages,
        )
        session.add(doc)
        session.flush()
        return str(doc.id)


def _zotero_says(lib: Path, item_type: str | None, name: str = "a") -> None:
    with session_scope() as session:
        record = ExternalDocument(path=lib / f"{name}.pdf", item_type=item_type)
        record_external(session, [record], source=SOURCE)


def _kind(doc_id: str) -> tuple[str | None, bool]:
    row = next(d for d in list_documents() if d.id == doc_id)
    return row.kind, "kind" in row.edited_fields


def test_nobody_said_it_so_there_is_none_however_long(lib: Path) -> None:
    assert list_documents() == []
    assert _kind(_paper(lib, pages=900)) == (None, False)


def test_yours_wins_over_zoteros_and_not_set_gives_it_back(lib: Path) -> None:
    doc = _paper(lib)
    _zotero_says(lib, "journalArticle")
    assert _kind(doc) == ("paper", False)
    set_document_meta(doc, title="a", kind="thesis")
    assert _kind(doc) == ("thesis", True)
    set_document_meta(doc, title="a", kind=None)
    assert _kind(doc) == ("paper", False)
    with session_scope() as session:
        assert session.get(DocumentMeta, doc) is None


def test_the_same_kind_as_zoteros_is_still_yours(lib: Path) -> None:
    """Chosen, it stays when the catalogue later says something else."""
    doc = _paper(lib)
    _zotero_says(lib, "thesis")
    set_document_meta(doc, title="a", kind="thesis")
    _zotero_says(lib, "book")
    assert _kind(doc) == ("thesis", True)


def test_reset_clears_it_and_correcting_a_title_does_not(lib: Path) -> None:
    doc = _paper(lib)
    set_document_meta(doc, title="a", kind="report")
    set_document_meta(doc, title="A better title", kind="report")
    assert _kind(doc) == ("report", True)
    clear_document_meta(doc)
    assert _kind(doc) == (None, False)


@pytest.mark.parametrize(
    ("item_type", "kind"),
    [
        ("journalArticle", "paper"),
        ("conferencePaper", "paper"),
        ("preprint", "paper"),
        ("book", "book"),
        ("bookSection", "book"),
        ("thesis", "thesis"),
        ("report", "report"),
        ("aTypeAddedLater", "other"),
        ("attachment", None),
        ("", None),
        (None, None),
    ],
)
def test_zoteros_types(lib: Path, item_type: str | None, kind: str | None) -> None:
    assert kind_of(item_type) == kind
    assert kind is None or kind in KINDS
    doc = _paper(lib)
    _zotero_says(lib, item_type)
    assert _kind(doc) == (kind, False)


def test_zoteros_records_cost_the_list_no_query_per_document(lib: Path) -> None:
    statements: list[str] = []

    def count(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
        statements.append(statement)

    def asked() -> int:
        statements.clear()
        assert all(d.kind == "thesis" for d in list_documents())
        return len(statements)

    def add(names: range) -> None:
        for n in names:
            _paper(lib, str(n))
            _zotero_says(lib, "thesis", str(n))

    add(range(2))
    event.listen(session_mod._engine, "before_cursor_execute", count)
    few = asked()
    add(range(2, 30))
    assert asked() == few


def test_a_kind_that_does_not_exist_is_refused(lib: Path) -> None:
    doc = _paper(lib)
    with pytest.raises(ValueError, match="unknown kind"):
        set_document_meta(doc, kind="novel")
    client = TestClient(create_app())
    url = f"/api/library/documents/{doc}"
    assert client.patch(url, json={"title": "a", "kind": "novel"}).status_code == 422
    assert client.patch(url, json={"title": "a", "kind": "thesis"}).status_code == 200
    row = client.get("/api/library/documents").json()[0]
    assert (row["kind"], row["edited_fields"], row["title"]) == ("thesis", ["kind"], "a")
