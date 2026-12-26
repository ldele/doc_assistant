"""A *Text & chunks* re-run cut short anywhere leaves the document whole, old or new.

The re-run used to delete the cached text before reading the file, so an app closed in between left
a document with passages and no text. Rather than pick the moments that looked dangerous, these
tests stop the run before **every** write it makes, one run per write: files moved or removed,
passages added or deleted, rows committed. Then the library is opened again (`settle_all`) and the
document must be one text everywhere: the row, the cached text, both stores and its figures.

Deterministic and offline: fake embedder, temp data dirs, temp SQLite, a ``.md`` source.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config, ingest
from doc_assistant.db.models import Base, Figure
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import figures as figures_mod
from doc_assistant.ingest import reread
from doc_assistant.library import reingest

_OLD = "# A short paper\n\nBackground prose with enough text to chunk and embed.\n"
_NEW = _OLD.replace("Background prose", "Rewritten prose")


class Closed(BaseException):
    """The app went away. Not an ``Exception``: nothing in the run may catch it and tidy up."""


class Clock:
    """Counts the writes of a run and closes the app just before number ``at``."""

    def __init__(self) -> None:
        self.at: int | None = None
        self.seen = 0

    def tick(self) -> None:
        self.seen += 1
        if self.at is not None and self.seen == self.at:
            raise Closed

    def start(self, at: int | None) -> None:
        self.at, self.seen = at, 0


@contextmanager
def _library(home: Path, clock: Clock) -> Iterator[Path]:
    """One library of one indexed document with one figure, every write of it on ``clock``."""
    with pytest.MonkeyPatch.context() as patch:
        docs = home / "sources"
        for name in ("sources", "cache", "chroma", "chroma_pc", "figures"):
            (home / name).mkdir(parents=True)
        patch.setattr(config, "DOCS_PATH", docs)
        patch.setattr(config, "CACHE_PATH", home / "cache")
        patch.setattr(config, "CHROMA_PATH", str(home / "chroma"))
        patch.setattr(config, "PC_CHROMA_PATH", str(home / "chroma_pc"))
        patch.setattr(figures_mod, "FIGURE_DIR", home / "figures")
        fake = DeterministicFakeEmbedding(size=16)
        patch.setattr(ingest, "get_embeddings", lambda name=None: fake)
        # What runs once the document is in: each is a pass of its own, with its own transaction.
        for step in (
            "_assign_demo_folder",
            "_apply_imported_metadata",
            "_fill_missing_metadata",
            "_check_document_text",
        ):
            patch.setattr(ingest, step, lambda *_a: None)
        patch.setattr(ingest, "_read_whole_documents", lambda *_a: None)
        engine = create_engine(f"sqlite:///{home / 'library.db'}", future=True)
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
        patch.setattr(session_mod, "_engine", engine)
        patch.setattr(session_mod, "_SessionLocal", factory)
        event.listen(factory, "before_commit", lambda _s: clock.tick())

        def timed(owner: Any, name: str) -> None:
            real: Callable[..., Any] = getattr(owner, name)

            def call(*args: Any, **kwargs: Any) -> Any:
                clock.tick()
                return real(*args, **kwargs)

            patch.setattr(owner, name, call)

        for owner, name in (
            (os, "replace"),
            (Path, "rename"),
            (Path, "unlink"),
            (shutil, "rmtree"),
            (Chroma, "add_documents"),
            (Chroma, "delete"),
        ):
            timed(owner, name)
        clock.start(None)
        (docs / "paper.md").write_text(_OLD, encoding="utf-8")
        assert ingest.main()["added"] == 1
        with session_scope() as session:
            row = session.scalars(select(DBDocument)).one()
            folder = figures_mod.figure_dir(row.doc_hash)
            folder.mkdir()
            (folder / "page1_fig0.png").write_bytes(b"png")
            session.add(
                Figure(
                    document_id=row.id,
                    doc_hash=row.doc_hash,
                    page=1,
                    kind="figure",
                    image_path=str(folder / "page1_fig0.png"),
                )
            )
        (docs / "paper.md").write_text(_NEW, encoding="utf-8")
        try:
            yield docs
        finally:
            engine.dispose()


def _only_document() -> tuple[str, str]:
    with session_scope() as session:
        row = session.scalars(select(DBDocument)).one()
        return str(row.id), str(row.doc_hash)


def _rerun_until(clock: Clock, at: int | None) -> bool:
    """Re-run the text, closing the app before write ``at``. Whether it ran to its end."""
    document_id, _ = _only_document()
    clock.start(at)
    with pytest.MonkeyPatch.context() as patch:

        def let_go(self: reread.Reread, stores: Any = None) -> None:
            assert self._held is not None  # what the system does when a process ends
            self._held.close()

        if at is not None:
            # A process that is gone tidies nothing: only the note and the lock are left.
            real = reread.Reread.close

            def close(self: reread.Reread, stores: Any = None) -> None:
                if clock.at is not None and clock.seen >= clock.at:
                    let_go(self)
                else:
                    real(self, stores)

            patch.setattr(reread.Reread, "close", close)
        try:
            reingest.rerun([document_id], ["text"])
        except Closed:
            clock.start(None)
            return False
    clock.start(None)
    return True


def _hashes(path: str) -> set[str]:
    name = ingest.get_collection_name(ingest.get_active_model_name())
    store = Chroma(persist_directory=path, embedding_function=None, collection_name=name)
    return ingest.get_indexed_hashes(store)


def _one_text_everywhere(docs: Path) -> str:
    """Assert the document is whole and return its text."""
    _, row = _only_document()
    cached = ingest.get_cache_path(docs / "paper.md")
    text = cached.read_text(encoding="utf-8")
    assert text in (_OLD, _NEW)
    assert ingest.doc_hash(text) == row, "the cached text is not the one the library holds"
    assert _hashes(config.CHROMA_PATH) == {row}
    assert _hashes(config.PC_CHROMA_PATH) == {row}
    with session_scope() as session:
        figure = session.scalars(select(Figure)).one()
        assert figure.doc_hash == row
        assert Path(str(figure.image_path)).read_bytes() == b"png", "the figure lost its image"
    assert not list((config.CACHE_PATH / ".rereading").glob("*"))
    return text


@pytest.fixture(scope="module")
def ended(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """The text the document ends with, for an app closed before write 1, 2, 3... of a re-run and
    opened again. The document is checked whole each time; the last run was not cut."""
    home = tmp_path_factory.mktemp("cut")
    clock = Clock()
    ended: list[str] = []
    at = 1
    while True:
        with _library(home / str(at), clock) as docs:
            finished = _rerun_until(clock, at)
            cached = ingest.get_cache_path(docs / "paper.md")
            assert cached.read_text(encoding="utf-8").strip(), f"no text after write {at}"
            reread.settle_all()
            ended.append(_one_text_everywhere(docs))
        if finished:
            return ended
        at += 1


def test_an_app_closed_before_any_write_leaves_the_document_whole(ended: list[str]) -> None:
    """The run was cut on both sides of the one moment the document changes: every cut before it
    ends with the old text, every cut after it with the new."""
    turn = ended.index(_NEW)
    assert turn > 3
    assert ended == [_OLD] * turn + [_NEW] * (len(ended) - turn)
    assert len(ended) - turn > 3


@pytest.mark.parametrize("kept", [_OLD, _NEW])
def test_settling_can_itself_be_cut_short(tmp_path: Path, ended: list[str], kept: str) -> None:
    """The library is opened again and closed again, before each write of the settling: after the
    last cut that keeps the old text, and after the first that keeps the new."""
    clock = Clock()
    cut = ended.index(_NEW) + (1 if kept == _NEW else 0)
    second = 1
    while True:
        with _library(tmp_path / f"cut{second}", clock) as docs:
            _rerun_until(clock, cut)
            clock.start(second)
            try:
                reread.settle_all()
                finished = True
            except Closed:
                finished = False
            clock.start(None)
            reread.settle_all()
            assert _one_text_everywhere(docs) == kept
        if finished:
            break
        second += 1
    assert second > 2


def test_a_file_that_cannot_be_read_again_keeps_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report said *the document is unchanged* after its cached text had been deleted."""
    with _library(tmp_path / "lib", Clock()) as docs:
        document_id, _ = _only_document()

        def broken(*_a: object, **_k: object) -> str:
            raise ValueError("not a file this can read")

        monkeypatch.setattr("doc_assistant.ingest.cache.extract_to_markdown", broken)
        outcome = reingest.rerun([document_id], ["text"]).outcomes[0]
        assert outcome.status == "error"
        assert "not a file this can read" in outcome.detail
        assert _one_text_everywhere(docs) == _OLD


def test_a_file_that_gives_no_text_this_time_keeps_what_it_had(tmp_path: Path) -> None:
    with _library(tmp_path / "lib", Clock()) as docs:
        (docs / "paper.md").write_text("  \n", encoding="utf-8")
        document_id, _ = _only_document()
        outcome = reingest.rerun([document_id], ["text"]).outcomes[0]
        assert outcome.status == "error"
        assert "keeps what it had" in outcome.detail
        assert _one_text_everywhere(docs) == _OLD


def test_a_file_that_became_a_copy_of_another_is_left_alone(tmp_path: Path) -> None:
    with _library(tmp_path / "lib", Clock()) as docs:
        document_id, before = _only_document()
        (docs / "other.md").write_text(_NEW, encoding="utf-8")
        assert ingest.main(files=[docs / "other.md"])["added"] == 1
        outcome = reingest.rerun([document_id], ["text"]).outcomes[0]
        assert outcome.status == "skipped"
        assert "same as another document" in outcome.detail
        assert ingest.get_cache_path(docs / "paper.md").read_text(encoding="utf-8") == _OLD
        assert before in _hashes(config.PC_CHROMA_PATH)


def test_a_re_run_in_another_process_is_not_undone_under_it(tmp_path: Path) -> None:
    with _library(tmp_path / "lib", Clock()) as docs:
        document_id, _ = _only_document()
        running = reread.Reread(document_id, docs / "paper.md")
        running.extract()
        assert reread.settle_all() == 0
        assert any((config.CACHE_PATH / ".rereading").iterdir())
        running.close()
        assert _one_text_everywhere(docs) == _OLD
