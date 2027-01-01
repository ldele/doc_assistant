"""A marked reference list through its whole life (ADR-077): tried, kept, read again after every
kind of re-read, refused when the file changes, dropped.

A real PDF, really indexed (fake embedder, temp home). Its list has no heading, so the app's own
reader finds none: what the list shows can only come from the mark.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config, ingest
from doc_assistant.db.models import Base, Citation, Document, PlaceMark
from doc_assistant.ingest.marked_list import MarkError, Press
from doc_assistant.ingest.record import current_record
from doc_assistant.library import document_references, reference_marks, reingest
from doc_assistant.library.documents import delete_document
from doc_assistant.library.needs_a_look import needs_a_look

W, H = 600, 800
NAMES = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel")


def _draw(path: Path, *, top: float = 100, preface: int = 0) -> None:
    """A page of text, then a page whose list starts ``top`` points down.

    Lower than usual, it is a second edition. ``preface``: pages of text before both."""
    doc = pymupdf.open()
    for n in range(preface):
        page = doc.new_page(width=W, height=H)
        for i in range(20):
            page.insert_text((50, 80 + 14 * i), f"Preface {n}, line {i}, on the parks we saw.")
    page = doc.new_page(width=W, height=H)
    page.insert_text((50, 80), "How trees grow in parks", fontsize=18)
    for i in range(12):
        page.insert_text((50, 120 + 14 * i), f"Trees grow in parks, line {i} of the text.")
    page = doc.new_page(width=W, height=H)
    if top != 100:
        page.insert_text((50, 80), "Second edition, corrected.")
    y = top
    for i, name in enumerate(NAMES):
        page.insert_text((50, y), f"{name}, A. B. ({1990 + i}). The growth of the {name.lower()}")
        page.insert_text((64, y + 13), f"in a small park. Journal of Trees {i + 1}, 12-15.")
        y += 26
    doc.save(path)
    doc.close()


def _press(line: int, top: float = 100) -> Press:
    return Press(2, 60 / W, (top + 26 * line - 3) / H)


FIRST, LAST = _press(0), _press(7)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    docs = tmp_path / "sources"
    for d in (docs, tmp_path / "cache", tmp_path / "chroma", tmp_path / "chroma_pc"):
        d.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_PATH", tmp_path)
    monkeypatch.setattr(config, "DOCS_PATH", docs)
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "PC_CHROMA_PATH", str(tmp_path / "chroma_pc"))
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda name=None: DeterministicFakeEmbedding(size=16)
    )
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    from sqlalchemy import event

    event.listen(engine, "connect", lambda c, _r: c.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    orig = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )
    try:
        yield tmp_path
    finally:
        session_mod._engine, session_mod._SessionLocal = orig
        engine.dispose()


@pytest.fixture
def paper(home: Path) -> str:
    _draw(home / "sources" / "trees.pdf")
    assert ingest.main()["added"] == 1
    with session_mod.session_scope() as s:
        return str(s.execute(select(Document.id)).scalar_one())


def _listed(doc_id: str) -> list[str]:
    view = document_references(doc_id)
    assert view is not None
    return [(r.raw_text or "").split(",")[0] for r in view.references]


def _passages(home: Path) -> list[tuple[str, str]]:
    store = Chroma(
        persist_directory=str(home / "chroma_pc"),
        embedding_function=DeterministicFakeEmbedding(size=16),
    ).get()
    flat = Chroma(
        persist_directory=str(home / "chroma"),
        embedding_function=DeterministicFakeEmbedding(size=16),
    ).get()
    return sorted(
        (i, d) for got in (store, flat) for i, d in zip(got["ids"], got["documents"], strict=True)
    )


def _texts(home: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (home / "cache").rglob("*.md")}


def _looks(doc_id: str) -> list[str]:
    return [f.kind for f in needs_a_look().documents.get(doc_id, [])]


def test_a_place_is_tried_without_being_kept(paper: str) -> None:
    page = reference_marks.page_spots(paper, 2)
    assert page is not None
    assert (page.page_count, page.columns, page.has_words) == (2, 1, True)
    assert [s.text.split(",")[0] for s in page.spots] == list(NAMES)

    tried = reference_marks.try_place(paper, page.spots[0].press, page.spots[-1].press)
    assert tried is not None
    assert [e.text.split(",")[0] for e in tried.entries] == list(NAMES)
    assert {e.change for e in tried.entries} == {"new"}
    assert (tried.now, tried.gone, tried.skipped) == (0, 0, [])
    assert _listed(paper) == []
    assert reference_marks.saved_place(paper) is None


def test_a_marked_list_survives_every_re_read(home: Path, paper: str) -> None:
    before = _texts(home), _passages(home), (home / "sources" / "trees.pdf").read_bytes()
    assert reference_marks.keep(paper, FIRST, LAST, 1)
    assert _listed(paper) == list(NAMES)
    assert (_texts(home), _passages(home), (home / "sources" / "trees.pdf").read_bytes()) == before

    for part in ("references", "text"):
        assert reingest.rerun([paper], [part]).errors == 0
        assert _listed(paper) == list(NAMES), part
    # The text part's index run reads the references itself; so does a later one of both.
    reingest.rerun([paper], ["text", "references"])
    assert _listed(paper) == list(NAMES)

    record = current_record(paper)
    assert record is not None
    assert record["references"]["mark"] == "read"
    assert record["states"]["references"] == "found"
    assert not any(w["id"].startswith("references") for w in record["warnings"])
    assert (_texts(home), _passages(home)) == before[:2]


def test_a_changed_file_is_not_read_at_the_old_place(home: Path, paper: str) -> None:
    source = home / "sources" / "trees.pdf"
    shutil.copy(source, home / "first.pdf")
    reference_marks.keep(paper, FIRST, LAST, 1)

    _draw(source, top=100 + 3 * 26)  # the same list, three entries lower
    assert reingest.rerun([paper], ["text"]).errors == 0
    assert _listed(paper) == []
    place = reference_marks.saved_place(paper)
    assert place is not None
    assert place.lost
    assert "mark_lost" in _looks(paper)
    record = current_record(paper)
    assert record is not None
    assert record["references"]["mark"] == "lost"

    shutil.copy(home / "first.pdf", source)
    reingest.rerun([paper], ["text"])
    assert _listed(paper) == list(NAMES)
    assert "mark_lost" not in _looks(paper)


def test_a_lost_place_does_not_choose_the_page_to_mark_on(home: Path, paper: str) -> None:
    """The old page says nothing about the new file: marking opens where its list seems to be."""
    reference_marks.keep(paper, FIRST, LAST, 1)
    _draw(home / "sources" / "trees.pdf", preface=4)
    reingest.rerun([paper], ["text", "references"])

    found = reference_marks.page_spots(paper)
    assert found is not None
    assert (found.page, found.page_count) == (6, 6)


def test_a_file_out_of_reach_keeps_the_list(home: Path, paper: str) -> None:
    reference_marks.keep(paper, FIRST, LAST, 1)
    (home / "sources" / "trees.pdf").rename(home / "elsewhere.pdf")
    (outcome,) = reingest.rerun([paper], ["references"]).outcomes
    assert outcome.status == "skipped"
    assert _listed(paper) == list(NAMES)
    with pytest.raises(reference_marks.MarkUnavailable, match="not where"):
        reference_marks.page_spots(paper, 2)


def test_the_apps_own_list_comes_back(paper: str) -> None:
    reference_marks.keep(paper, FIRST, LAST, 1)
    assert reference_marks.drop(paper)
    assert _listed(paper) == []
    assert reference_marks.saved_place(paper) is None
    assert not reference_marks.drop(paper)
    record = current_record(paper)
    assert record is not None
    assert record["references"]["mark"] is None
    # The person asked for the shorter list: that is no fault to warn of.
    assert "references_fewer_than_before" not in {w["id"] for w in record["warnings"]}


def test_marking_again_replaces_the_place(paper: str) -> None:
    reference_marks.keep(paper, FIRST, _press(3), 1)
    assert _listed(paper) == list(NAMES[:4])
    tried = reference_marks.try_place(paper, _press(1), LAST, 1)
    assert tried is not None
    assert (tried.now, tried.gone) == (4, 1)
    assert sum(e.change == "new" for e in tried.entries) == 4
    reference_marks.keep(paper, FIRST, LAST, 1)
    assert _listed(paper) == list(NAMES)


def test_what_cannot_be_marked(home: Path, paper: str) -> None:
    (home / "sources" / "notes.md").write_text("# Notes\n\nSome words on trees.", encoding="utf-8")
    ingest.main()
    with session_mod.session_scope() as s:
        notes = str(s.execute(select(Document.id).where(Document.format == "md")).scalar_one())
    with pytest.raises(reference_marks.MarkUnavailable, match="Only a PDF"):
        reference_marks.try_place(notes, FIRST, LAST)
    with pytest.raises(MarkError, match="columns"):
        reference_marks.keep(paper, FIRST, LAST, 9)
    assert reference_marks.keep("nobody", FIRST, LAST, 1) is False
    assert reference_marks.page_spots("nobody", 1) is None


def test_the_button_says_why_a_pdf_cannot_be_marked(tmp_path: Path) -> None:
    _draw(tmp_path / "words.pdf")
    assert reference_marks.why_not("pdf", tmp_path / "words.pdf") is None

    scan = pymupdf.open()
    with pymupdf.open(tmp_path / "words.pdf") as words:
        for page in words:
            scan.new_page(width=W, height=H).insert_image(
                page.rect, pixmap=page.get_pixmap(dpi=40)
            )
    scan.save(tmp_path / "scan.pdf")
    assert "no words to press" in (reference_marks.why_not("pdf", tmp_path / "scan.pdf") or "")

    (tmp_path / "broken.pdf").write_bytes(b"not a PDF")
    assert reference_marks.why_not("pdf", tmp_path / "broken.pdf") == "The PDF cannot be opened."
    assert "Only a PDF" in (reference_marks.why_not("epub", tmp_path / "book.epub") or "")


def test_a_deleted_paper_takes_its_mark_along(home: Path, paper: str) -> None:
    reference_marks.keep(paper, FIRST, LAST, 1)
    store = Chroma(
        persist_directory=str(home / "chroma_pc"),
        embedding_function=DeterministicFakeEmbedding(size=16),
    )
    delete_document(paper, store)
    with session_mod.session_scope() as s:
        assert s.scalar(select(func.count()).select_from(PlaceMark)) == 0
        assert s.scalar(select(func.count()).select_from(Citation)) == 0


@pytest.mark.parametrize("merged_by", ["a run", "a rebuild"])
def test_a_mark_on_a_second_row_of_the_file_goes_to_the_one_kept(
    home: Path, paper: str, merged_by: str
) -> None:
    """The mark is carried over, and the kept row's list is read from it: it was read without."""
    assert reference_marks.keep(paper, FIRST, LAST, 1)
    with session_mod.session_scope() as s:
        kept = s.get_one(Document, paper)
        old = Document(
            id="second",
            filename=kept.filename,
            source_original=kept.source_original,
            doc_hash="h-old",
            format="pdf",
            chunk_count=0,
        )
        s.add(old)
        s.flush()
        place = s.get_one(PlaceMark, (paper, reference_marks.KIND)).place_json
        s.add(PlaceMark(document_id="second", kind=reference_marks.KIND, place_json=place))
        now = str(kept.doc_hash)
    assert reference_marks.drop(paper)
    assert _listed(paper) == []

    if merged_by == "a run":
        ingest.main()
    else:
        ingest._sweep_rebuild_rows({"h-old", now}, {now})

    with session_mod.session_scope() as s:
        assert [str(i) for i in s.scalars(select(Document.id))] == [paper]
    assert reference_marks.saved_place(paper) is not None
    assert _listed(paper) == list(NAMES)
