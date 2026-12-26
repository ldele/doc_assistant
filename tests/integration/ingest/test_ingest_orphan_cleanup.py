"""Regression: incremental ingest must drop a document's OLD hash when its
cached *content* changes — not only when its source file is deleted.

Bug (DEVLOG 2026-06-13 "Full-corpus Marker table extraction + re-ingest (step 2)"):
document identity is ``doc_hash(text)`` over the cached markdown. Splicing tables
into a cached ``.md`` changes that hash, so a plain ``python -m doc_assistant.ingest``
*added* the new-hash document but left the pre-splice copy behind — two hashes per
changed file in both Chroma stores and SQLite, retrieval seeing duplicates. The only
cure was ``ingest --rebuild`` (a full wipe + re-embed). The orphan sweep now also
removes hashes no current source still produces, so an incremental run cleans the
stale copy.

Deterministic and offline: a fake embedder (no HuggingFace download), isolated temp
data dirs, and a temp SQLite bound to the global session machinery.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config, ingest
from doc_assistant.db.models import Base, Figure
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.ingest import figures
from doc_assistant.ingest.cache import write_cache

_DOC_V1 = """<!-- page:1 -->
# Retrieval study

Background prose on dense retrieval, written for the first ingest.

## Results
The accuracy numbers live in a table on the next page.
"""

# Same document after a (simulated) Marker table-splice: extra content => new hash.
_DOC_V2 = (
    _DOC_V1
    + """
<!-- table:marker:page=2:begin -->

| Model | Top-20 | Top-100 |
| --- | --- | --- |
| DPR | 78.4 | 85.4 |

<!-- table:marker:page=2:end -->
"""
)


@pytest.fixture
def isolated_ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point ``ingest`` at temp data dirs + a temp SQLite, with a fake embedder.

    Yields the temp DOCS_PATH so a test can drop source files under it.
    """
    docs = tmp_path / "sources"
    cache = tmp_path / "cache"
    chroma = tmp_path / "chroma"
    pc_chroma = tmp_path / "chroma_pc"
    for d in (docs, cache, chroma, pc_chroma):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "DOCS_PATH", docs)
    monkeypatch.setattr(config, "CACHE_PATH", cache)
    monkeypatch.setattr(config, "CHROMA_PATH", str(chroma))
    monkeypatch.setattr(config, "PC_CHROMA_PATH", str(pc_chroma))
    # Fake embedder: stable vectors, no HF download. Dimension is arbitrary.
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda name=None: DeterministicFakeEmbedding(size=16)
    )

    # Rebind the global session machinery to a fresh, isolated SQLite.
    db_path = tmp_path / "library.db"
    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{db_path}", echo=False, future=True)
    Base.metadata.create_all(engine)
    orig_engine, orig_factory = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )
    try:
        yield docs
    finally:
        session_mod._engine = orig_engine
        session_mod._SessionLocal = orig_factory
        engine.dispose()


def _write_cached_source(docs: Path, name: str, content: str) -> Path:
    """Create a ``.md`` source and a *fresh* cache so ingest reads ``content`` verbatim.

    The cache is written after the source, so ``is_cache_fresh`` is True and the real
    extractor never runs — the test controls the document text directly.
    """
    src = docs / name
    src.write_text("placeholder — bypassed by the fresh cache\n", encoding="utf-8")
    cached = ingest.get_cache_path(src)
    cached.parent.mkdir(parents=True, exist_ok=True)
    write_cache(cached, content, source=src)
    return src


def _store_hashes(persist_dir: str) -> set[str]:
    """Read the set of ``doc_hash`` values present in a Chroma store."""
    db = Chroma(
        persist_directory=persist_dir,
        embedding_function=DeterministicFakeEmbedding(size=16),
        collection_name=ingest.get_collection_name(ingest.get_active_model_name()),
    )
    return ingest.get_indexed_hashes(db)


def _doc_hashes_for(filename: str) -> list[str]:
    """Every SQLite ``Document.doc_hash`` recorded for ``filename``."""
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        rows = session.execute(
            select(DBDocument.doc_hash).where(DBDocument.filename == filename)
        ).all()
    return [r[0] for r in rows]


def test_content_change_leaves_exactly_one_hash(isolated_ingest: Path) -> None:
    """Mutating a doc's cache then re-ingesting incrementally drops the stale copy."""
    docs = isolated_ingest
    src = _write_cached_source(docs, "paper.md", _DOC_V1)
    old_hash = ingest.doc_hash(_DOC_V1)

    ingest.main()  # first ingest — establishes the old hash
    assert _doc_hashes_for("paper.md") == [old_hash]

    # Simulate a Marker table-splice: rewrite the cache (source untouched, so the
    # cache stays fresh and the new content is what the re-ingest sees).
    write_cache(ingest.get_cache_path(src), _DOC_V2, source=src)
    new_hash = ingest.doc_hash(_DOC_V2)
    assert new_hash != old_hash

    ingest.main()  # incremental re-ingest — no --rebuild

    # Exactly one Document survives for the file, and it is the NEW content.
    assert _doc_hashes_for("paper.md") == [new_hash]
    # Both vector stores agree: only the new hash, the stale copy is gone.
    assert _store_hashes(config.CHROMA_PATH) == {new_hash}
    assert _store_hashes(config.PC_CHROMA_PATH) == {new_hash}
    # A content change must NOT delete the live cache the new hash came from.
    assert ingest.get_cache_path(src).read_text(encoding="utf-8") == _DOC_V2


def test_deleted_source_still_cleaned_and_cache_removed(isolated_ingest: Path) -> None:
    """The original orphan path (source file gone) still works after the refactor."""
    docs = isolated_ingest
    src = _write_cached_source(docs, "paper.md", _DOC_V1)
    cache = ingest.get_cache_path(src)

    ingest.main()
    assert _doc_hashes_for("paper.md") == [ingest.doc_hash(_DOC_V1)]
    assert cache.exists()

    # Source removed entirely; cache left behind (the real cleanup deletes it).
    src.unlink()
    ingest.main()

    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        remaining = session.execute(select(func.count()).select_from(DBDocument)).scalar_one()
    assert remaining == 0
    assert _store_hashes(config.CHROMA_PATH) == set()
    assert _store_hashes(config.PC_CHROMA_PATH) == set()
    # Gone source => its orphaned cache is swept too.
    assert not cache.exists()


def test_orphan_cleanup_sweeps_figure_dir_for_gone_source(
    isolated_ingest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gone document's on-disk figure PNG dir is swept; a live document's is kept (G1).

    Figure *rows* FK-cascade with the Document; the cropped PNGs under
    ``FIGURE_DIR/{doc_hash}/`` have no DB cascade, so the orphan sweep must remove them
    or they leak forever.
    """
    docs = isolated_ingest
    fig_root = docs.parent / "figures"
    monkeypatch.setattr(figures, "FIGURE_DIR", fig_root)

    gone = _write_cached_source(docs, "gone.md", _DOC_V1)
    _write_cached_source(docs, "keep.md", _DOC_V2)  # distinct content => distinct hash
    ingest.main()
    gone_hash = ingest.doc_hash(_DOC_V1)
    keep_hash = ingest.doc_hash(_DOC_V2)

    # Simulate extract_figures having written a PNG dir per document.
    for h in (gone_hash, keep_hash):
        d = figures.figure_dir(h)
        d.mkdir(parents=True, exist_ok=True)
        (d / "page1_fig0.png").write_bytes(b"\x89PNG fake")

    gone.unlink()  # source removed => gone_hash becomes a 'gone' orphan
    ingest.main()

    assert not figures.figure_dir(gone_hash).exists()  # swept with the orphan
    assert figures.figure_dir(keep_hash).exists()  # live document untouched
    assert (figures.figure_dir(keep_hash) / "page1_fig0.png").exists()


def test_a_figure_dir_with_no_rows_is_swept_on_content_change(
    isolated_ingest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead directory nothing claims is still garbage-collected (G1, narrowed by ADR-047).

    The sweep used to take every stale hash's directory. Since ADR-047 a re-extracted document
    keeps its figures and `store.repoint_figures` MOVES them, so only a directory with no
    `Figure` row behind it — nothing to move it, nothing to read it — is genuinely dead.
    """
    docs = isolated_ingest
    fig_root = docs.parent / "figures"
    monkeypatch.setattr(figures, "FIGURE_DIR", fig_root)

    src = _write_cached_source(docs, "paper.md", _DOC_V1)
    ingest.main()
    old_hash = ingest.doc_hash(_DOC_V1)
    old_dir = figures.figure_dir(old_hash)
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / "page1_fig0.png").write_bytes(b"fake")  # no Figure ROW references it

    # Splice tables into the cache (source untouched, cache stays fresh) => new hash.
    write_cache(ingest.get_cache_path(src), _DOC_V2, source=src)
    ingest.main()

    assert not old_dir.exists()


def test_a_re_extracted_documents_figures_move_rather_than_die(
    isolated_ingest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ADR-047 half: crops of the PDF's pages survive a TEXT extractor change.

    Deleting them is what destroyed 767 figure rows on the live library. Here the directory
    follows the document to its new hash, PNG and all, and the row follows with it.
    """
    from doc_assistant.db.models import Figure
    from doc_assistant.db.session import session_scope

    docs = isolated_ingest
    fig_root = docs.parent / "figures"
    monkeypatch.setattr(figures, "FIGURE_DIR", fig_root)

    src = _write_cached_source(docs, "paper.md", _DOC_V1)
    ingest.main()
    old_hash = ingest.doc_hash(_DOC_V1)
    old_dir = figures.figure_dir(old_hash)
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / "page1_fig0.png").write_bytes(b"fake")

    with session_scope() as session:
        doc_id = session.execute(select(DBDocument.id)).scalars().first()
        session.add(
            Figure(
                document_id=doc_id,
                doc_hash=old_hash,
                page=1,
                kind="figure",
                image_path=str(old_dir / "page1_fig0.png"),
            )
        )

    write_cache(ingest.get_cache_path(src), _DOC_V2, source=src)
    ingest.main()

    new_hash = ingest.doc_hash(_DOC_V2)
    new_dir = figures.figure_dir(new_hash)
    assert new_dir.exists(), "the directory must follow the document to its new hash"
    assert (new_dir / "page1_fig0.png").exists(), "the crop itself must survive"
    with session_scope() as session:
        (fig,) = session.execute(select(Figure)).scalars().all()
        assert fig.doc_hash == new_hash, "the row must be repointed"
        assert Path(str(fig.image_path)).exists(), "and its stored path must still resolve"


def test_figure_rows_cascade_on_document_delete(isolated_ingest: Path) -> None:
    """Deleting a Document removes its Figure rows — the cascade orphan cleanup relies on.

    ``cleanup_orphans_sqlite`` deletes orphan Document rows; the figure-dir sweep (G1)
    only handles the on-disk PNGs because the rows are expected to cascade. Asserted here
    directly since nothing else covered it.
    """
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        doc = DBDocument(filename="f.pdf", source_original="/x/f.pdf", doc_hash="hh", format="pdf")
        session.add(doc)
        session.flush()
        doc_id = doc.id
        session.add(Figure(document_id=doc_id, doc_hash="hh", page=1, kind="figure"))

    def _figure_count() -> int:
        with session_scope() as session:
            return session.execute(
                select(func.count()).select_from(Figure).where(Figure.document_id == doc_id)
            ).scalar_one()

    assert _figure_count() == 1

    with session_scope() as session:
        session.delete(session.get(DBDocument, doc_id))

    assert _figure_count() == 0


def test_figure_dir_delete_failure_does_not_abort_sweep(
    isolated_ingest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked/undeletable figure dir is logged and skipped — the sweep continues (G1).

    Guards the per-hash try/except (not ``rmtree(ignore_errors=True)``): one orphan's
    failed delete must neither raise nor stop the remaining orphans being swept.
    """
    docs = isolated_ingest
    fig_root = docs.parent / "figures"
    monkeypatch.setattr(figures, "FIGURE_DIR", fig_root)

    g1 = _write_cached_source(docs, "gone1.md", _DOC_V1)
    g2 = _write_cached_source(docs, "gone2.md", _DOC_V2)
    ingest.main()
    h1 = ingest.doc_hash(_DOC_V1)
    h2 = ingest.doc_hash(_DOC_V2)
    for h in (h1, h2):
        d = figures.figure_dir(h)
        d.mkdir(parents=True, exist_ok=True)
        (d / "page1_fig0.png").write_bytes(b"fake")

    g1.unlink()
    g2.unlink()  # both sources gone => both are orphans

    real_rmtree = ingest.cleanup.shutil.rmtree

    def selective_rmtree(path: object, *args: object, **kwargs: object) -> None:
        if str(h1) in str(path):
            raise OSError("simulated locked figure dir")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(ingest.cleanup.shutil, "rmtree", selective_rmtree)

    ingest.main()  # must not raise despite the h1 rmtree failure

    assert figures.figure_dir(h1).exists()  # delete failed -> dir kept, no crash
    assert not figures.figure_dir(h2).exists()  # loop continued -> h2 swept


# ── Files that give no words ──────────────────────────────────────────────────

_SCAN = "".join(f"\n<!-- page:{n} -->\n\n\n" for n in range(1, 4))


def _write_scan(docs: Path, name: str) -> Path:
    src = _write_cached_source(docs, name, "")
    src.write_text(f"the image of {name}\n", encoding="utf-8")
    write_cache(ingest.get_cache_path(src), _SCAN, source=src)
    return src


def _names_and_hashes() -> dict[str, str]:
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        rows = session.execute(select(DBDocument.filename, DBDocument.doc_hash)).all()
    return {name: h for name, h in rows}


def test_two_scans_of_the_same_length_are_two_documents(isolated_ingest: Path) -> None:
    """Their extracted text is the same (page marks and nothing else), and it must not make them
    one: in one run the second was passed over in silence, in two runs it took the first one's
    row, name and all (KI-79)."""
    _write_scan(isolated_ingest, "first.md")
    _write_scan(isolated_ingest, "second.md")
    ingest.main()
    _write_scan(isolated_ingest, "third.md")
    ingest.main()

    found = _names_and_hashes()
    assert set(found) == {"first.md", "second.md", "third.md"}
    assert len(set(found.values())) == 3, "a shared hash would share their figures folder too"


def test_a_scan_recorded_under_its_page_marks_alone_keeps_its_row(isolated_ingest: Path) -> None:
    """A library indexed before the fix: the document keeps its id, and stays one document."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest.cache import doc_hash

    _write_scan(isolated_ingest, "first.md")
    ingest.main()
    with session_scope() as session:
        row = session.execute(select(DBDocument)).scalar_one()
        row.doc_hash, before = doc_hash(_SCAN), row.id

    ingest.main()

    with session_scope() as session:
        row = session.execute(select(DBDocument)).scalar_one()
        assert (row.id, row.filename) == (before, "first.md")
        assert row.doc_hash != doc_hash(_SCAN)


# ── What a person filed or typed is never lost by a clean-up ──────────────────


def _file_in_folder(filename: str) -> str:
    from doc_assistant.db.models import Folder
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        row = session.scalars(select(DBDocument).where(DBDocument.filename == filename)).one()
        row.folders.append(Folder(name="Thesis"))
        return str(row.id)


def _rows() -> list[tuple[str, str, list[str]]]:
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        rows = session.scalars(select(DBDocument)).all()
        return [(str(r.id), str(r.filename), [f.name for f in r.folders]) for r in rows]


def test_a_filed_document_whose_file_is_deleted_stays_with_its_passages(
    isolated_ingest: Path,
) -> None:
    src = _write_cached_source(isolated_ingest, "paper.md", _DOC_V1)
    ingest.main()
    doc_id = _file_in_folder("paper.md")
    src.unlink()

    ingest.main()
    ingest.main()  # and again: it is not taken for new, or gone, the second time

    assert _rows() == [(doc_id, "paper.md", ["Thesis"])]
    assert _store_hashes(config.PC_CHROMA_PATH) == {ingest.doc_hash(_DOC_V1)}
    assert ingest.get_cache_path(src).exists()


def test_a_filed_document_whose_file_is_renamed_is_the_same_document(
    isolated_ingest: Path,
) -> None:
    src = _write_cached_source(isolated_ingest, "paper.md", _DOC_V1)
    ingest.main()
    doc_id = _file_in_folder("paper.md")
    src.unlink()
    (isolated_ingest / "read").mkdir()
    renamed = _write_cached_source(isolated_ingest, "read/Smith 2020.md", _DOC_V1)

    ingest.main()

    assert _rows() == [(doc_id, "Smith 2020.md", ["Thesis"])]
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        assert session.scalars(select(DBDocument.source_original)).all() == [str(renamed)]


def _let_go_of_the_index() -> None:
    """As a program that ends does: Chroma keeps one system per folder for the whole process."""
    from chromadb.api.client import SharedSystemClient

    for system in list(getattr(SharedSystemClient, "_identifier_to_system", {}).values()):
        with contextlib.suppress(Exception):
            system.stop()
    SharedSystemClient.clear_system_cache()


def test_a_rebuild_keeps_a_filed_document_whose_file_is_gone(isolated_ingest: Path) -> None:
    src = _write_cached_source(isolated_ingest, "paper.md", _DOC_V1)
    _write_cached_source(isolated_ingest, "other.md", _DOC_V2)
    ingest.main()
    doc_id = _file_in_folder("paper.md")
    src.unlink()
    _let_go_of_the_index()  # a rebuild is refused while a program holds it

    ingest.main(force_rebuild=True)

    assert (doc_id, "paper.md", ["Thesis"]) in _rows()
