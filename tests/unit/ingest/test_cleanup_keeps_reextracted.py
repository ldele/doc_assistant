"""The orphan sweep must not delete a document that merely re-extracted (ADR-047).

This is the regression test for a real data loss. `_existing_document_id`'s source-path fallback
was in place and verified in isolation, but `main()` runs the orphan cleanup *first*, and that
pass was hash-keyed too: it classified every re-extracted document as `stale` and deleted its row,
FK-cascading the sidecars, before the fallback was ever consulted.

Measured on a 97-document library the day it happened: **767 of 881 figure rows destroyed**, along
with 1,170 keywords and 381 epistemics rows, while the run reported `exit=0`.

The distinction that fixes it is the one these tests pin: a source file that is **gone** ends its
document; a source file that is **still there** and merely extracts differently does not.
"""

from __future__ import annotations

import contextlib
import os
import tempfile

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def temp_database(monkeypatch, tmp_path):
    # The library's folder: what the sweep may read is only what is inside it.
    monkeypatch.setattr("doc_assistant.config.DOCS_PATH", tmp_path)
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    engine = create_engine(f"sqlite:///{path}", future=True)

    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    from doc_assistant.db import session as session_module

    monkeypatch.setattr(session_module, "_engine", engine)
    monkeypatch.setattr(
        session_module,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    from doc_assistant.db.models import Base

    Base.metadata.create_all(engine)
    yield path
    engine.dispose()
    with contextlib.suppress(OSError):
        os.unlink(path)


class _FakeChroma:
    """Stands in for the metadata read; the sweep only ever asks for `metadatas`."""

    def __init__(self, metadatas):
        self._metadatas = metadatas
        self.deleted: list[dict] = []

    def get(self, *_a, **_k):
        return {"metadatas": self._metadatas, "ids": [str(i) for i in range(len(self._metadatas))]}

    def delete(self, where=None, **_k):
        self.deleted.append(where or {})


def _seed(doc_id: str, doc_hash: str, source: str) -> None:
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        s.add(
            Document(
                id=doc_id,
                filename=os.path.basename(source),
                source_original=source,
                source_cache=None,
                doc_hash=doc_hash,
                format="pdf",
            )
        )


def test_a_re_extracted_document_keeps_its_row(temp_database, tmp_path, monkeypatch):
    """The exact failure. Source present, text changed -> `stale` -> must NOT be deleted."""
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest import cleanup

    src = tmp_path / "paper.pdf"
    src.write_bytes(b"%PDF-1.4")
    _seed("doc-1", "hash-OLD", str(src))

    monkeypatch.setattr(cleanup, "load_or_extract", lambda _p: "the NEW extracted text")
    monkeypatch.setattr(cleanup, "document_hash", lambda _t, _p: "hash-NEW")

    db = _FakeChroma([{"doc_hash": "hash-OLD", "source_original": str(src)}])
    result = cleanup.cleanup_orphans_sqlite(db)

    assert result.stale == ["hash-OLD"], "a changed extraction is stale"
    assert result.gone == [], "the file is still on disk"
    with session_scope() as s:
        assert s.execute(select(Document)).scalars().all(), "the row must survive"


def test_a_vanished_document_is_still_removed(temp_database, tmp_path, monkeypatch):
    """The fix must not neuter the sweep — a deleted file still ends its document."""
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest import cleanup

    missing = tmp_path / "deleted.pdf"  # never created
    _seed("doc-2", "hash-GONE", str(missing))

    db = _FakeChroma([{"doc_hash": "hash-GONE", "source_original": str(missing)}])
    result = cleanup.cleanup_orphans_sqlite(db)

    assert result.gone == ["hash-GONE"]
    assert result.stale == []
    with session_scope() as s:
        assert not s.execute(select(Document)).scalars().all(), "the row must go"


def test_both_kinds_of_dead_hash_lose_their_vectors(temp_database, tmp_path, monkeypatch):
    """Chunks are keyed by hash, so neither kind still describes the file."""
    from doc_assistant.ingest import cleanup

    src = tmp_path / "here.pdf"
    src.write_bytes(b"%PDF-1.4")
    gone = tmp_path / "vanished.pdf"
    _seed("doc-3", "h-stale", str(src))
    _seed("doc-4", "h-gone", str(gone))

    monkeypatch.setattr(cleanup, "load_or_extract", lambda _p: "new text")
    monkeypatch.setattr(cleanup, "document_hash", lambda _t, _p: "h-new")

    db = _FakeChroma(
        [
            {"doc_hash": "h-stale", "source_original": str(src)},
            {"doc_hash": "h-gone", "source_original": str(gone)},
        ]
    )
    result = cleanup.cleanup_orphans_sqlite(db)
    assert set(result.dead_chunk_hashes) == {"h-stale", "h-gone"}


def test_figures_are_swept_for_gone_only(temp_database, tmp_path, monkeypatch):
    """A figure is a crop of the PDF's page — changing the TEXT extractor cannot invalidate it.

    Deleting stale figure dirs is what turned a re-extraction into the loss of 767 figure rows.
    """
    from doc_assistant.ingest import cleanup, figures

    monkeypatch.setattr(figures, "figure_dir", lambda h: tmp_path / "figs" / h)
    monkeypatch.setattr(cleanup, "figure_dir", lambda h: tmp_path / "figs" / h)
    for h in ("h-stale", "h-gone"):
        d = tmp_path / "figs" / h
        d.mkdir(parents=True)
        (d / "page1_fig0.png").write_bytes(b"png")

    cleanup.cleanup_orphan_figures(["h-gone"])  # gone only, as `main` now passes

    assert not (tmp_path / "figs" / "h-gone").exists(), "a vanished document's crops go"
    assert (tmp_path / "figs" / "h-stale").exists(), "a re-extracted document's crops stay"


def test_a_transient_extract_failure_deletes_nothing(temp_database, tmp_path, monkeypatch):
    """Pre-existing guarantee, re-asserted: a read error must never remove live data."""
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest import cleanup

    src = tmp_path / "locked.pdf"
    src.write_bytes(b"%PDF-1.4")
    _seed("doc-5", "h-1", str(src))

    def boom(_p):
        raise OSError("file is locked")

    monkeypatch.setattr(cleanup, "load_or_extract", boom)
    db = _FakeChroma([{"doc_hash": "h-1", "source_original": str(src)}])
    result = cleanup.cleanup_orphans_sqlite(db)

    assert result.gone == [] and result.stale == []
    with session_scope() as s:
        assert s.execute(select(Document)).scalars().all()


# --- A document with no passages (KI-46): the vector store cannot name it ----------------------


def _seed_empty(doc_id: str, doc_hash: str, source: str, *, chunks: int | None = 0) -> None:
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope

    _seed(doc_id, doc_hash, source)
    with session_scope() as s:
        s.get(Document, doc_id).chunk_count = chunks


def _ids() -> set[str]:
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        return {str(i) for i in s.execute(select(Document.id)).scalars()}


def _recovered(tmp_path):
    """A scan recorded empty, then listed a second time once its text came through."""
    src = tmp_path / "scan.pdf"
    src.write_bytes(b"%PDF-1.4")
    _seed_empty("empty", "h-empty", str(src))
    _seed_empty("read", "h-read", str(src), chunks=12)
    return src, _FakeChroma([{"doc_hash": "h-read", "source_original": str(src)}])


def test_a_recovered_files_empty_row_goes_and_hands_over_its_folder(
    temp_database, tmp_path, monkeypatch
):
    from doc_assistant.db.models import Document, Folder, Tag
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest import cleanup

    _src, db = _recovered(tmp_path)
    with session_scope() as s:
        row = s.get(Document, "empty")
        row.folders.append(Folder(id="f1", name="Thesis"))
        row.tags.append(Tag(id="t1", name="to read"))
    monkeypatch.setattr(cleanup, "load_or_extract", lambda _p: "the text")
    monkeypatch.setattr(cleanup, "document_hash", lambda _t, _p: "h-read")

    result = cleanup.cleanup_orphans_sqlite(db)

    assert _ids() == {"read"}
    assert result.gone == ["h-empty"] and result.stale == []
    with session_scope() as s:
        kept = s.get(Document, "read")
        assert [f.name for f in kept.folders] == ["Thesis"]
        assert [t.name for t in kept.tags] == ["to read"]


@pytest.mark.parametrize("failure", ["raises", "empty"])
def test_a_source_that_merely_failed_this_time_keeps_both_rows(
    temp_database, tmp_path, monkeypatch, failure
):
    from doc_assistant.ingest import cleanup

    def read(_p):
        if failure == "raises":
            raise OSError("in use by another program")
        return "  \n"

    _src, db = _recovered(tmp_path)
    monkeypatch.setattr(cleanup, "load_or_extract", read)
    assert cleanup.cleanup_orphans_sqlite(db).dead_chunk_hashes == []
    assert _ids() == {"empty", "read"}


def test_an_empty_row_alone_for_its_file_stays_and_is_not_read_again(
    temp_database, tmp_path, monkeypatch
):
    """Once its text comes through, the run finds this row by its path and keeps its id
    (ADR-047); the sweep must not remove it first, nor pay for a second reading of a scan."""
    from doc_assistant.ingest import cleanup

    src = tmp_path / "scan.pdf"
    src.write_bytes(b"%PDF-1.4")
    _seed_empty("empty", "h-empty", str(src))
    monkeypatch.setattr(cleanup, "load_or_extract", lambda _p: pytest.fail("read again"))
    assert cleanup.cleanup_orphans_sqlite(_FakeChroma([])).gone == []
    assert _ids() == {"empty"}


def test_an_empty_row_whose_file_is_gone_goes(temp_database, tmp_path):
    from doc_assistant.ingest import cleanup

    _seed_empty("empty", "h-empty", str(tmp_path / "deleted.pdf"))
    assert cleanup.cleanup_orphans_sqlite(_FakeChroma([])).gone == ["h-empty"]
    assert _ids() == set()


def test_a_hash_another_document_still_holds_is_not_reported_gone(temp_database, tmp_path):
    """Two scans with the same number of empty pages read the same, so share a hash. The caller
    deletes that hash's figure folder, which the one still there uses."""
    from doc_assistant.ingest import cleanup

    here = tmp_path / "here.pdf"
    here.write_bytes(b"%PDF-1.4")
    _seed_empty("gone", "h-same", str(tmp_path / "deleted.pdf"))
    _seed_empty("here", "h-same", str(here))
    assert cleanup.cleanup_orphans_sqlite(_FakeChroma([])).gone == []
    assert _ids() == {"here"}


@pytest.mark.parametrize("chunks", [12, None])
def test_a_row_whose_passages_the_store_does_not_hold_is_left_alone(
    temp_database, tmp_path, chunks
):
    """Another search model's collection, or a count never recorded: not a file without text."""
    from doc_assistant.ingest import cleanup

    _seed_empty("elsewhere", "h-1", str(tmp_path / "deleted.pdf"), chunks=chunks)
    assert cleanup.cleanup_orphans_sqlite(_FakeChroma([])).gone == []
    assert _ids() == {"elsewhere"}


# --- What a person typed or filed (review of 2026-12-24, findings 4 and 5) ---------------------


def _type_on(doc_id: str, what: str) -> None:
    from doc_assistant.db.models import (
        Concept,
        Document,
        DocumentField,
        DocumentMeta,
        Folder,
        PlaceMark,
        Tag,
    )
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        row = s.get(Document, doc_id)
        if what == "folder":
            row.folders.append(Folder(name="Thesis"))
        elif what == "tag":
            row.tags.append(Tag(name="to read"))
        elif what == "title":
            s.add(DocumentMeta(document_id=doc_id, title_override="The right title"))
        elif what == "kind":
            s.add(DocumentMeta(document_id=doc_id, kind_override="thesis"))
        elif what == "note":
            row.notes = "Read the methods again."
        elif what == "archive":
            row.is_archived = True
        elif what == "marked list":
            s.add(PlaceMark(document_id=doc_id, kind="reference_list", place_json="{}"))
        else:
            s.add(Concept(id="c1", label="Neuroscience"))
            s.flush()
            origin = "curated" if what == "field" else "proposed"
            s.add(DocumentField(document_id=doc_id, concept_id="c1", origin=origin))


_TYPED = ["folder", "tag", "title", "kind", "note", "archive", "field", "marked list"]


@pytest.mark.parametrize("what", _TYPED)
@pytest.mark.parametrize("empty", [False, True])
def test_a_document_somebody_worked_on_outlives_its_file(temp_database, tmp_path, what, empty):
    from doc_assistant.ingest import cleanup

    gone = str(tmp_path / "deleted.pdf")
    _seed_empty("mine", "h-1", gone, chunks=0 if empty else 12)
    _type_on("mine", what)
    db = _FakeChroma([] if empty else [{"doc_hash": "h-1", "source_original": gone}])

    result = cleanup.cleanup_orphans_sqlite(db)

    assert _ids() == {"mine"}
    assert result.dead_chunk_hashes == []


def test_what_the_app_put_there_by_itself_does_not_keep_a_document(temp_database, tmp_path):
    from doc_assistant.ingest import cleanup

    gone = str(tmp_path / "deleted.pdf")
    _seed("theirs", "h-1", gone)
    _type_on("theirs", "proposed")
    db = _FakeChroma([{"doc_hash": "h-1", "source_original": gone}])
    assert cleanup.cleanup_orphans_sqlite(db).gone == ["h-1"]


def test_a_recovered_files_empty_row_hands_over_everything_typed_on_it(
    temp_database, tmp_path, monkeypatch
):
    from doc_assistant.db.models import Document, DocumentField, DocumentMeta
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest import cleanup

    _src, db = _recovered(tmp_path)
    for what in ("title", "note", "archive", "field"):
        _type_on("empty", what)
    with session_scope() as s:
        s.get(DocumentMeta, "empty").kind_override = "thesis"
    with session_scope() as s:
        s.add(DocumentMeta(document_id="read", year_override=1999))
        s.get(Document, "read").notes = "Mine too."
    monkeypatch.setattr(cleanup, "load_or_extract", lambda _p: "the text")
    monkeypatch.setattr(cleanup, "document_hash", lambda _t, _p: "h-read")

    cleanup.cleanup_orphans_sqlite(db)

    assert _ids() == {"read"}
    with session_scope() as s:
        kept, meta = s.get(Document, "read"), s.get(DocumentMeta, "read")
        assert (meta.title_override, meta.year_override) == ("The right title", 1999)
        assert meta.kind_override == "thesis"
        assert kept.notes == "Mine too.\n\nRead the methods again."
        assert kept.is_archived
        assert [f.origin for f in s.scalars(select(DocumentField))] == ["curated"]


@pytest.mark.parametrize("empty", [False, True])
def test_a_drive_that_is_not_connected_deletes_nothing(temp_database, tmp_path, empty):
    """Files referenced on another drive. The library's own folder is there, so the run cleans up;
    the drive is not, so its files are not deleted ones."""
    from doc_assistant.db.models import SourceRoot
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest import cleanup

    drive = tmp_path / "drive" / "Papers"
    with session_scope() as s:
        s.add(SourceRoot(path=str(drive), kind="referenced"))
    away = str(drive / "sub" / "paper.pdf")
    _seed_empty("away", "h-1", away, chunks=0 if empty else 12)
    db = _FakeChroma([] if empty else [{"doc_hash": "h-1", "source_original": away}])

    assert cleanup.cleanup_orphans_sqlite(db).dead_chunk_hashes == []
    assert _ids() == {"away"}

    drive.mkdir(parents=True)  # connected, and the file really is gone
    assert cleanup.cleanup_orphans_sqlite(db).gone == ["h-1"]
    assert _ids() == set()


def test_two_rows_of_one_text_do_not_stop_the_sweep(temp_database, tmp_path):
    from doc_assistant.ingest import cleanup

    gone = str(tmp_path / "deleted.pdf")
    _seed("one", "h-1", gone)
    _seed("two", "h-1", gone)
    db = _FakeChroma([{"doc_hash": "h-1", "source_original": gone}])
    assert cleanup.cleanup_orphans_sqlite(db).gone == ["h-1"]
    assert _ids() == set()
