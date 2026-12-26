"""Four faults found by reading ``ingest/`` as a whole (ROADMAP 70, 2026-12-24).

* Every passage's page number in the flat store came from a search that began past the passage it
  was looking for. Passages overlap, so it missed, guessed, and drifted further with each one.
* A document with more passages than one Chroma write takes could not be indexed at all.
* A library folder that was not there (an unplugged drive) read as every document deleted.
* A lone carriage return gave a document one hash when read and another from its cache.

Offline: a fake embedder, temporary data folders and a temporary SQLite.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config, ingest
from doc_assistant.db.models import Base
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import figures, store
from doc_assistant.ingest.cache import doc_hash, load_or_extract, write_cache

_PROSE = "# A paper\n\n" + "Some words about retrieval and the ranking of passages. " * 20


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The library folder of an empty, isolated library."""
    docs = tmp_path / "sources"
    docs.mkdir()
    monkeypatch.setattr(config, "DOCS_PATH", docs)
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "PC_CHROMA_PATH", str(tmp_path / "chroma_pc"))
    monkeypatch.setattr(figures, "FIGURE_DIR", tmp_path / "figures")
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda name=None: DeterministicFakeEmbedding(size=8)
    )
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    saved = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)
    try:
        yield docs
    finally:
        session_mod._engine, session_mod._SessionLocal = saved
        engine.dispose()


def _store(path: str) -> Chroma:
    return Chroma(
        persist_directory=path,
        embedding_function=DeterministicFakeEmbedding(size=8),
        collection_name=ingest.get_collection_name(ingest.get_active_model_name()),
    )


def _filenames() -> set[str]:
    with session_scope() as session:
        return {str(n) for n in session.execute(select(DBDocument.filename)).scalars()}


def test_a_flat_passage_keeps_the_page_it_is_printed_on(library: Path) -> None:
    """Forty pages of short lines, each line naming its page: the shape of a PDF's text."""
    source = library / "paper.md"
    source.write_text("the cache below is what is read", encoding="utf-8")
    text = "".join(
        f"\n<!-- page:{page} -->\n"
        + "\n".join(f"page {page} line {line} " + "words " * 12 for line in range(30))
        for page in range(1, 41)
    )
    cached = ingest.get_cache_path(source)
    cached.parent.mkdir(parents=True, exist_ok=True)
    write_cache(cached, text, source=source)

    ingest.main(workers=1)

    got = _store(config.CHROMA_PATH).get(include=["documents", "metadatas"])
    assert len(got["ids"]) > 40
    for passage, meta in zip(got["documents"], got["metadatas"], strict=True):
        named = [int(p) for p in re.findall(r"page (\d+) line", passage)]
        assert meta["page"] == max(named)
        span = text[meta["char_start"] : meta["char_end"]]
        assert ingest.clean_chunk_text(span) == passage


def test_a_document_longer_than_one_write_is_indexed_whole(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chroma's own refusal, brought down to a size a test can reach."""
    real = Chroma.add_documents

    def refuses_more_than_three(
        self: Chroma, documents: list[Document], **kw: object
    ) -> list[str]:
        if len(documents) > 3:
            raise ValueError("Batch size is greater than max batch size of 3")
        return real(self, documents, **kw)

    monkeypatch.setattr(Chroma, "add_documents", refuses_more_than_three)
    monkeypatch.setattr(store, "ADD_BATCH", 3)
    (library / "book.md").write_text(_PROSE * 8, encoding="utf-8")

    assert ingest.main(workers=1)["added"] == 1
    assert len(_store(config.PC_CHROMA_PATH).get()["ids"]) > 3


def test_the_write_size_is_one_the_pinned_chroma_takes(tmp_path: Path) -> None:
    client = _store(str(tmp_path / "chroma"))._client
    assert client.get_max_batch_size() >= store.ADD_BATCH


def test_a_write_that_fails_part_way_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some passages of a document read as all of them on the next run."""
    db = _store(str(tmp_path / "chroma"))
    real = Chroma.add_documents
    calls: list[int] = []

    def fails_the_second_time(self: Chroma, documents: list[Document], **kw: object) -> list[str]:
        calls.append(len(documents))
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(self, documents, **kw)

    monkeypatch.setattr(Chroma, "add_documents", fails_the_second_time)
    monkeypatch.setattr(store, "ADD_BATCH", 2)
    passages = [
        Document(page_content=f"passage {i}", metadata={"doc_hash": "h"}) for i in range(5)
    ]

    with pytest.raises(RuntimeError, match="disk full"):
        store.add_in_batches(db, passages)
    assert calls == [2, 2]
    assert db.get()["ids"] == []


def test_a_book_cut_short_between_two_writes_is_stored_whole_by_the_next_run(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its row already names the text, so half a book in both stores read as all of it."""
    monkeypatch.setattr(store, "ADD_BATCH", 3)
    (library / "book.md").write_text(_PROSE * 8, encoding="utf-8")
    real = Chroma.add_documents
    writes: list[int] = []

    def counted(self: Chroma, documents: list[Document], **kw: object) -> list[str]:
        writes.append(len(documents))
        return real(self, documents, **kw)

    with monkeypatch.context() as whole_run:
        whole_run.setattr(Chroma, "add_documents", counted)
        ingest.main(workers=1)
    last = len(writes)
    whole = len(_store(config.PC_CHROMA_PATH).get()["ids"])
    for path in (config.CHROMA_PATH, config.PC_CHROMA_PATH):  # what a rebuild empties
        emptied = _store(path)
        emptied.delete(ids=emptied.get()["ids"])

    writes.clear()

    def ends_the_program(self: Chroma, documents: list[Document], **kw: object) -> list[str]:
        if len(writes) == last - 1:
            raise KeyboardInterrupt
        return counted(self, documents, **kw)

    with monkeypatch.context() as cut:
        cut.setattr(Chroma, "add_documents", ends_the_program)
        with pytest.raises(KeyboardInterrupt):
            ingest.main(workers=1)
    assert 0 < len(_store(config.PC_CHROMA_PATH).get()["ids"]) < whole

    ingest.main(workers=1)
    assert len(_store(config.PC_CHROMA_PATH).get()["ids"]) == whole
    assert not list((Path(config.CACHE_PATH) / ".storing").iterdir())


def test_a_library_folder_that_is_not_there_deletes_no_document(library: Path) -> None:
    for name in ("a", "b"):
        (library / f"{name}.md").write_text(_PROSE + name, encoding="utf-8")
    ingest.main(workers=1)
    away = library.rename(library.parent / "unplugged")

    ingest.main(workers=1)
    assert _filenames() == {"a.md", "b.md"}

    away.rename(library)
    (library / "a.md").unlink()
    ingest.main(workers=1)
    assert _filenames() == {"b.md"}, "a deleted file still goes once its folder is there"


def test_a_file_renamed_and_found_by_its_text_shows_its_new_name(library: Path) -> None:
    source = library / "old name.md"
    source.write_text(_PROSE, encoding="utf-8")
    ingest.main(workers=1)
    for path in (config.CHROMA_PATH, config.PC_CHROMA_PATH):  # what a rebuild empties
        emptied = _store(path)
        emptied.delete(ids=emptied.get()["ids"])
    renamed = source.rename(library / "new name.md")

    ingest.main(files=[renamed], workers=1)
    assert _filenames() == {"new name.md"}


def test_a_carriage_return_does_not_give_a_document_two_hashes(library: Path) -> None:
    page = library / "page.html"
    page.write_bytes(b"<html><body><p>one&#13;two</p><p>three&#13;&#10;four</p></body></html>")
    first = load_or_extract(page)
    assert doc_hash(first) == doc_hash(load_or_extract(page))
    assert first.split() == ["one", "two", "three", "four"]
