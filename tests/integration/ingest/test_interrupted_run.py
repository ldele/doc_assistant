"""A run that dies before its last steps leaves them to the next run (KI-121).

`ingest.main` reads every file, and only then fills the metadata and runs the figure and reference
passes. A program killed in between left documents that both stores and the library knew, so no
later run looked at them again. Each document now carries a mark until its last steps are done
(`ingest.unfinished`).

Offline: a fake embedder, temporary data folders and a temporary SQLite.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import app_settings, config, ingest
from doc_assistant.db.models import (
    Base,
    Citation,
    Document,
    ExtractionRecord,
    Figure,
    UnfinishedDocument,
)
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import figures, record
from doc_assistant.library import reingest

_PROSE = "Some words about retrieval and the ranking of passages. " * 20
_REFERENCES = (
    "\n\n## References\n\n"
    "Roe, R. (2019). On other things. Journal of Things, 3, 1-9.\n\n"
    "Doe, J. (2020). On more things. Journal of Things, 4, 10-19.\n"
)


class Killed(BaseException):
    """The program went away. Not an ``Exception``: nothing in the run may catch it."""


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
    monkeypatch.setattr(app_settings, "get_source_dir", lambda: docs)
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda name=None: DeterministicFakeEmbedding(size=8)
    )
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )
    try:
        yield docs
    finally:
        from chromadb.api.client import SharedSystemClient

        for system in list(getattr(SharedSystemClient, "_identifier_to_system", {}).values()):
            with contextlib.suppress(Exception):
                system.stop()
        SharedSystemClient.clear_system_cache()
        engine.dispose()


def _paper(path: Path, title: str) -> Path:
    path.write_text(f"# {title}\n\n{_PROSE}{_REFERENCES}", encoding="utf-8")
    return path


def _pdf(path: Path, title: str) -> Path:
    """A page with a drawing over its caption: one figure for the figure pass to find."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), title, fontsize=20)
    page.insert_textbox(pymupdf.Rect(72, 100, 520, 260), _PROSE, fontsize=10)
    for i in range(12):
        page.draw_line((100, 300 + 12 * i), (450, 440 - 9 * i), width=2)
    page.draw_rect(pymupdf.Rect(100, 290, 460, 450), width=2)
    page.insert_text((100, 475), "Figure 1. How the ranking changes with depth.", fontsize=10)
    doc.save(path)
    doc.close()
    return path


def _kill(*_args: Any, **_kwargs: Any) -> None:
    raise Killed


def _run_and_kill(monkeypatch: pytest.MonkeyPatch, owner: Any, step: str) -> None:
    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(owner, step, _kill)
        ingest.main(workers=1)


def _found() -> dict[str, dict[str, int]]:
    """For each document, what its last steps left: title, references, figures, records."""
    with session_scope() as session:

        def rows(model: Any, key: Any, doc_id: str) -> int:
            count = select(func.count()).select_from(model).where(key == doc_id)
            return session.scalar(count) or 0

        return {
            doc.filename: {
                "title": int(bool(doc.title)),
                "references": rows(Citation, Citation.source_document_id, doc.id),
                "figures": rows(Figure, Figure.document_id, doc.id),
                "records": rows(ExtractionRecord, ExtractionRecord.document_id, doc.id),
            }
            for doc in session.scalars(select(Document)).all()
        }


def _marks() -> int:
    with session_scope() as session:
        return session.scalar(select(func.count()).select_from(UnfinishedDocument)) or 0


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of each document the reference pass runs on, in order."""
    seen: list[str] = []
    real = reingest._rerun_references

    def counted(doc: Any, facts: dict[str, Any] | None = None) -> tuple[str, str]:
        seen.append(doc.filename)
        return real(doc, facts)

    monkeypatch.setattr(reingest, "_rerun_references", counted)
    monkeypatch.setitem(reingest._RECORDED, "references", counted)
    return seen


_WHOLE = {"title": 1, "references": 2, "figures": 0, "records": 1}


def test_the_next_run_finishes_what_a_killed_run_had_read(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killed after its first two files, one a PDF with a figure; the third is read next time."""
    _pdf(library / "a.pdf", "A paper on ranking")
    _paper(library / "b.md", "A paper on sorting")
    _paper(library / "c.md", "A paper on searching")
    real = ingest.process_document
    read: list[str] = []

    def two_then_killed(path: Path, *args: Any, **kwargs: Any) -> Any:
        if len(read) == 2:
            raise Killed
        read.append(path.name)
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(ingest, "process_document", two_then_killed)
        ingest.main(workers=1)
    left = _found()
    assert set(left) == set(read) and len(left) == 2
    assert all(not any(steps.values()) for steps in left.values()), "the last steps never ran"

    stats = ingest.main(workers=1)

    assert (stats["added"], stats["skipped"]) == (1, 2), "nothing is read twice"
    found = _found()
    assert found["b.md"] == found["c.md"] == _WHOLE
    assert found["a.pdf"]["title"] == found["a.pdf"]["records"] == 1
    assert found["a.pdf"]["figures"] >= 1
    assert _marks() == 0


def test_a_run_with_nothing_new_finishes_them_too(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paper(library / "a.md", "A paper on ranking")
    _run_and_kill(monkeypatch, ingest, "_apply_imported_metadata")
    ingest.main(workers=1)
    assert _found() == {"a.md": _WHOLE}


def test_a_library_from_before_the_marks_is_left_alone(library: Path, passes: list[str]) -> None:
    """A library made before 0.9.0: rows and passages, no record, no mark. Not asked, not done."""
    _paper(library / "a.md", "A paper on ranking")
    ingest.main(workers=1)
    with session_scope() as session:
        for model in (ExtractionRecord, UnfinishedDocument, Citation):
            session.execute(delete(model))
        for doc in session.scalars(select(Document)).all():
            doc.title = None
    passes.clear()
    _paper(library / "b.md", "A paper on sorting")

    ingest.main(workers=1)

    assert passes == ["b.md"]
    assert _found() == {
        "a.md": {"title": 0, "references": 0, "figures": 0, "records": 0},
        "b.md": _WHOLE,
    }


def test_a_whole_run_leaves_nothing_to_do_again(library: Path, passes: list[str]) -> None:
    _paper(library / "a.md", "A paper on ranking")
    _paper(library / "b.md", "A paper on sorting")
    ingest.main(workers=1)
    assert sorted(passes) == ["a.md", "b.md"] and _marks() == 0

    ingest.main(workers=1)

    assert len(passes) == 2, "a document whose last steps are done gets none again"
    assert _found() == {"a.md": _WHOLE, "b.md": _WHOLE}


def test_only_what_was_not_done_is_done_after_a_kill_between_two_documents(
    library: Path, passes: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killed as the second document's record is written: the first one is not done again."""
    _paper(library / "a.md", "A paper on ranking")
    _paper(library / "b.md", "A paper on sorting")
    real, written = record.write_record, []

    def second_is_killed(document_id: str, *args: Any) -> Any:
        if written:
            raise Killed
        written.append(document_id)
        return real(document_id, *args)

    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(record, "write_record", second_is_killed)
        ingest.main(workers=1)
    first, second = passes
    linked: list[set[str]] = []
    monkeypatch.setattr(
        "doc_assistant.library.reference_links.refresh_references",
        lambda ids: linked.append(set(ids)),
    )

    ingest.main(workers=1)

    assert passes == [first, second, second]
    assert _found() == {"a.md": _WHOLE, "b.md": _WHOLE}
    assert len(linked) == 1 and written[0] in linked[0], "the first one's links were still owed"


def test_a_document_that_ends_the_program_is_not_tried_for_ever(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file a native reader dies on would otherwise end every later run."""
    _paper(library / "a.md", "A paper on ranking")
    for _ in range(2):
        _run_and_kill(monkeypatch, reingest, "_rerun_references")
    with monkeypatch.context() as patch:
        patch.setattr(reingest, "_rerun_references", _kill)
        ingest.main(workers=1)  # ends well: the document is left as it is
    assert _found()["a.md"]["records"] == 0


def test_re_running_one_document_does_not_start_on_the_others(
    library: Path, passes: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """*Re-run… > Text & chunks* on one document is that document's; the next index run has the
    rest. A re-run of every last step takes the mark off, so they are not done twice."""
    _paper(library / "a.md", "A paper on ranking")
    _paper(library / "b.md", "A paper on sorting")
    _run_and_kill(monkeypatch, ingest, "_apply_imported_metadata")
    with session_scope() as session:
        ids = {d.filename: d.id for d in session.scalars(select(Document)).all()}

    reingest.rerun([ids["a.md"]], ["text"])
    assert passes == []
    reingest.rerun([ids["a.md"]], ["checks", "metadata", "figures", "references"])
    assert passes == ["a.md"]
    ingest.main(workers=1)

    assert passes == ["a.md", "b.md"]
    # The text re-run wrote a record of its own.
    assert _found() == {"a.md": {**_WHOLE, "records": 2}, "b.md": _WHOLE}
