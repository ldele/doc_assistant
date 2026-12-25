"""The Library's own look at which files are gone (ROADMAP 35): right, and cheap."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config
from doc_assistant.db.models import Base, Document, SourceRoot
from doc_assistant.db.session import session_scope
from doc_assistant.library.documents import resolve_source_path
from doc_assistant.library.missing_files import missing_files


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(session_mod, "_SessionLocal", sessionmaker(bind=engine, future=True))
    docs = tmp_path / "sources"
    docs.mkdir()
    monkeypatch.setattr(config, "DOCS_PATH", docs)
    monkeypatch.setattr("doc_assistant.app_settings.get_source_dir", lambda: docs)
    yield docs
    engine.dispose()


def _add(name: str, path: Path, *, on_disk: bool = True) -> None:
    if on_disk:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-1.4")
    with session_scope() as session:
        session.add(
            Document(
                id=name,
                filename=path.name,
                source_original=str(path),
                doc_hash=name,
                format="pdf",
            )
        )


def _root(path: Path) -> None:
    with session_scope() as session:
        session.add(SourceRoot(path=str(path), kind="referenced"))


def test_an_empty_library_has_none(sources: Path) -> None:
    assert missing_files() == ({}, 0)


def test_each_reason_and_the_same_answer_as_the_document_page(
    sources: Path, tmp_path: Path
) -> None:
    theirs, away = tmp_path / "theirs", tmp_path / "unplugged"
    theirs.mkdir()
    _root(theirs)
    _root(away)
    _add("here", sources / "here.pdf")
    _add("gone", sources / "gone.pdf", on_disk=False)
    _add("theirs", theirs / "sub" / "theirs.pdf")
    _add("theirs-gone", theirs / "sub" / "theirs-gone.pdf", on_disk=False)
    _add("folder-gone", theirs / "was" / "x.pdf", on_disk=False)
    _add("away", away / "away.pdf", on_disk=False)
    _add("outside", tmp_path / "elsewhere" / "outside.pdf")
    # A copied library: the stored path names the original's folder, the file is in its own.
    _add("copied", tmp_path / "original" / "copied.pdf", on_disk=False)
    (sources / "copied.pdf").write_bytes(b"%PDF-1.4")

    missing, checked = missing_files()

    assert missing == {
        "gone": "file",
        "theirs-gone": "file",
        "folder-gone": "file",
        "away": "drive",
        "outside": "outside",
    }
    assert checked == 8
    with session_scope() as session:
        for doc in session.query(Document):
            opens = resolve_source_path(doc.source_original, doc.filename) is not None
            assert opens == (doc.id not in missing), doc.id


def test_one_listing_per_folder_whatever_the_number_of_documents(
    sources: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    away = tmp_path / "unplugged"
    _root(away)
    for i in range(40):
        _add(f"a{i}", sources / f"a{i}.pdf")
        _add(f"b{i}", away / f"b{i}.pdf", on_disk=False)
    listed: list[str] = []
    real = os.scandir

    def scandir(path: str) -> object:
        listed.append(str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    missing, _ = missing_files()

    assert len(missing) == 40
    assert listed == [str(sources)], "no file is looked for on a drive that is not there"
