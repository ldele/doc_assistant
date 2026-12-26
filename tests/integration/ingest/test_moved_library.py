"""A library that was copied or moved as a folder: everything in it still names the old place.

Each document and each passage keeps the full path its files had when it was indexed. Before
2026-12-24 a moved library showed no passage in context and no page, called every file new, and an
index run removed every document with its folders and tags, because no file was where it had been.

The library is made by a real index run, copied, and opened at the new place, as a person does it.
Offline: a fake embedder, temp folders, a temp SQLite.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config, ingest
from doc_assistant.db.models import LIBRARY_ROOT_ID, Base, Document, Folder, SourceRoot
from doc_assistant.db.session import session_scope
from doc_assistant.ingest.cache import get_cache_path, write_cache

_TEXTS = {
    "top.md": (
        "<!-- page:1 -->\n# Top\n\nThe paper at the top.\n\n<!-- page:2 -->\nIts second page.\n"
    ),
    "neuro/paper.md": "<!-- page:7 -->\n# Paper\n\nA paper in a folder of its own.\n",
}


def _open(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, folder in (("DOCS_PATH", "sources"), ("CACHE_PATH", "cache"), ("DATA_PATH", "")):
        monkeypatch.setattr(config, name, home / folder)
    for name, folder in (("CHROMA_PATH", "chroma"), ("PC_CHROMA_PATH", "chroma_pc")):
        monkeypatch.setattr(config, name, str(home / folder))
    engine = create_engine(f"sqlite:///{home / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )


@pytest.fixture
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The open library: a copy, in another folder, of one indexed where it was made."""
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda name=None: DeterministicFakeEmbedding(size=16)
    )
    monkeypatch.delenv("DOC_SOURCE_DIR", raising=False)
    old, new = tmp_path / "old", tmp_path / "new"
    _open(_made(old), monkeypatch)
    for name, text in _TEXTS.items():
        source = old / "sources" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("read from the cache\n", encoding="utf-8")
        write_cache(get_cache_path(source), text, source=source)
    ingest.main()
    with session_scope() as session:
        session.merge(SourceRoot(id=LIBRARY_ROOT_ID, path=str(old / "sources"), kind="library"))
        paper = session.scalars(select(Document).where(Document.filename == "paper.md")).one()
        paper.folders.append(Folder(name="Thesis"))
    shutil.copytree(old, new)
    _open(new, monkeypatch)
    yield new
    if session_mod._engine is not None:
        session_mod._engine.dispose()


@pytest.fixture
def moved(copied: Path) -> Path:
    """The same, with nothing left at the old place."""
    old = copied.parent / "old"
    for folder in ("sources", "cache"):
        (old / folder).rename(old / f"{folder}-away")
    return copied


def _made(home: Path) -> Path:
    for folder in ("sources", "cache", "chroma", "chroma_pc"):
        (home / folder).mkdir(parents=True, exist_ok=True)
    return home


def _passages() -> Chroma:
    return Chroma(
        persist_directory=config.PC_CHROMA_PATH,
        embedding_function=DeterministicFakeEmbedding(size=16),
        collection_name=ingest.get_collection_name(ingest.get_active_model_name()),
    )


def _documents() -> dict[str, tuple[str, list[str]]]:
    with session_scope() as session:
        rows = session.scalars(select(Document)).all()
        return {str(d.filename): (str(d.id), [f.name for f in d.folders]) for d in rows}


def test_every_passage_is_shown_in_its_place_and_on_its_page(moved: Path) -> None:
    from doc_assistant.library import get_chunk_context
    from doc_assistant.library.source_view import page_for_chunk

    store = _passages()
    pages = {}
    for meta in store.get(include=["metadatas"])["metadatas"]:
        assert str(moved) not in meta["source_cache"], "the passages name the old folder"
        key = f"{meta['document_id']}:p{meta['parent_index']}"
        found = get_chunk_context(key, store)
        assert found is not None and found.text.strip()
        pages[meta["filename"]] = (found.page, page_for_chunk(key, store))
    assert pages == {"top.md": (1, 1), "paper.md": (7, 7)}


def test_a_copy_reads_its_own_text_and_not_the_originals(copied: Path) -> None:
    from doc_assistant.library import get_chunk_context

    original = copied.parent / "old" / "cache" / "neuro" / "paper.md.md"
    original.write_text("x" * 5000, encoding="utf-8")  # read again since the copy was made
    store = _passages()
    for meta in store.get(include=["metadatas"])["metadatas"]:
        found = get_chunk_context(f"{meta['document_id']}:p{meta['parent_index']}", store)
        assert found is not None and "x" * 50 not in found.text + found.after


def test_a_text_read_again_shows_no_passage_at_the_old_place(moved: Path) -> None:
    from doc_assistant.library import get_chunk_context

    text = moved / "cache" / "neuro" / "paper.md.md"
    text.write_text("Another beginning, longer than before. " * 9, encoding="utf-8")
    store = _passages()
    paper = next(
        m for m in store.get(include=["metadatas"])["metadatas"] if m["filename"] == "paper.md"
    )
    assert get_chunk_context(f"{paper['document_id']}:p{paper['parent_index']}", store) is None


def test_an_index_run_keeps_every_document_and_its_folders(moved: Path) -> None:
    before = _documents()
    assert before["paper.md"][1] == ["Thesis"]
    stats = ingest.main()
    assert _documents() == before
    assert stats["added"] == 0, "nothing was read again"
    assert len(_passages().get()["ids"]) == 2


def test_a_file_that_now_reads_otherwise_is_still_the_same_document(moved: Path) -> None:
    before = _documents()
    source = moved / "sources" / "neuro" / "paper.md"
    write_cache(get_cache_path(source), _TEXTS["neuro/paper.md"] + "\nMore.\n", source=source)
    ingest.main()
    assert _documents() == before
    with session_scope() as session:
        paper = session.scalars(select(Document).where(Document.filename == "paper.md")).one()
        assert Path(paper.source_original) == source


def test_no_file_is_called_new_or_missing(moved: Path) -> None:
    from doc_assistant.ingest.registry import scan_sources
    from doc_assistant.library.documents import resolve_source_path
    from doc_assistant.library.missing_files import missing_files

    assert missing_files() == ({}, 2)
    with session_scope() as session:
        assert {v.status for v in scan_sources(session, moved / "sources")} == {"ingested"}
        paper = session.scalars(select(Document).where(Document.filename == "paper.md")).one()
        found = resolve_source_path(paper.source_original, paper.filename)
    assert found == moved / "sources" / "neuro" / "paper.md"


def test_the_originals_files_are_not_this_librarys(copied: Path) -> None:
    """The registry's row for the library folder is copied with the rest, and named the original's
    folder as one whose files the app may open and delete."""
    from doc_assistant.checks.stored_paths import is_confined
    from doc_assistant.library.documents import resolve_source_path

    original = copied.parent / "old" / "sources" / "top.md"
    assert not is_confined(original, "source")
    assert resolve_source_path(str(original), "top.md") == copied / "sources" / "top.md"


def test_the_cached_text_is_found_for_the_other_readers(moved: Path) -> None:
    from doc_assistant.ingest.cache import locate_cache, own_cache
    from doc_assistant.knowledge.keywords import load_document_texts

    old = moved.parent / "old"
    want = moved / "cache" / "neuro" / "paper.md.md"
    stored = str(old / "cache" / "neuro" / "paper.md.md")
    assert own_cache(stored, "") == locate_cache(stored, "") == want
    assert own_cache("D:\\elsewhere\\cache\\neuro\\paper.md.md", "") == want
    assert own_cache(str(old / "cache" / ".." / "neuro" / "paper.md.md"), "") is None
    assert {name for _, name, _ in load_document_texts()} == {"top.md", "paper.md"}


def test_the_cached_text_of_another_library_is_never_given(copied: Path) -> None:
    from doc_assistant.ingest.cache import locate_cache

    stored = copied.parent / "old" / "cache" / "only-there.md"
    stored.write_text("the original's own", encoding="utf-8")
    source = copied.parent / "old" / "sources" / "only-there.pdf"
    assert locate_cache(str(stored), str(source)) is None


def test_after_the_index_is_set_aside_the_librarys_own_files_are_read(copied: Path) -> None:
    from doc_assistant.library.unindexed import unindexed_documents

    found = unindexed_documents(set())
    assert found.gone == 0
    assert set(found.files) == {copied / "sources" / name for name in _TEXTS}


def test_a_catalogues_answer_follows_a_file_read_again(moved: Path) -> None:
    from doc_assistant.adapters.catalogue import external_for_path
    from doc_assistant.db.models import ExternalMetadata
    from doc_assistant.ingest.registry import pathkey

    old = moved.parent / "old" / "sources" / "top.md"
    with session_scope() as session:
        session.add(ExternalMetadata(source="zotero", path_key=pathkey(old), title="As filed"))
    with session_scope() as session:
        found = external_for_path(session, moved / "sources" / "top.md")
        assert found is not None and found.title == "As filed"
