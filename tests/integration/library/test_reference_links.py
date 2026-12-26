"""Stored references stay right as the library changes (KI-45, ROADMAP 122)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config
from doc_assistant.db.models import Base, Citation, Document
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import record
from doc_assistant.ingest.reference_entry import READER_VERSION
from doc_assistant.library import (
    clear_document_meta,
    reference_links,
    reingest,
    set_document_meta,
)
from doc_assistant.library.bibtex import export_bibtex
from doc_assistant.library.citations import (
    DocumentReference,
    credible_citation_pairs,
    document_references,
)
from doc_assistant.library.reference_links import refresh_references

ATTENTION = "[3] A. Vaswani and N. Shazeer. Attention is all you need. In _NeurIPS_, 2017."
OTHER = "[4] J. Doe. Relational recurrent neural networks. In _NeurIPS_, 2018."


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    before = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)
    try:
        yield tmp_path
    finally:
        session_mod._engine, session_mod._SessionLocal = before
        engine.dispose()


def _document(tmp: Path, name: str, title: str | None, text: str = "# A paper\n\nText.") -> str:
    cache = tmp / f"{name}.md"
    cache.write_text(text, encoding="utf-8")
    with session_scope() as session:
        doc = Document(
            filename=f"{name}.md",
            source_original=str(tmp / f"{name}.src"),
            source_cache=str(cache),
            doc_hash=name,
            format="md",
            title=title,
        )
        session.add(doc)
        session.flush()
        return str(doc.id)


def _links(document_id: str) -> list[str | None]:
    with session_scope() as session:
        return list(
            session.scalars(
                select(Citation.target_document_id)
                .where(Citation.source_document_id == document_id)
                .order_by(Citation.position)
            )
        )


CITING = (
    f"# The citing paper\n\nText.\n\n## References\n\n{ATTENTION}\n\n{OTHER}\n\n"
    "[5] K. Lee. A third work of some kind. 2016.\n"
)


def test_adding_a_paper_links_the_references_that_already_name_it(db: Path) -> None:
    citing = _document(db, "citing", "The citing paper", CITING)
    record.run_index_passes([citing])
    assert _links(citing) == [None, None, None]

    cited = _document(db, "cited", "Attention Is All You Need")
    record.run_index_passes([cited])
    assert _links(citing) == [cited, None, None]


def test_the_rules_are_no_looser_when_the_paper_comes_second(db: Path) -> None:
    """One word apart is another paper, whichever of the two was added first."""
    citing = _document(db, "citing", "The citing paper", CITING)
    record.run_index_passes([citing])
    near = _document(db, "near", "Bidirectional recurrent neural networks")
    record.run_index_passes([near])
    assert _links(citing) == [None, None, None]


def test_a_paper_that_lists_itself_is_not_linked_to_itself(db: Path) -> None:
    own = _document(db, "own", "Attention is all you need", CITING)
    record.run_index_passes([own])
    assert _links(own) == [None, None, None]


def test_a_link_follows_the_title_it_rests_on(db: Path) -> None:
    citing = _document(db, "citing", "The citing paper", CITING)
    cited = _document(db, "cited", "Attention is all you need")
    record.run_index_passes([citing])
    assert _links(citing) == [cited, None, None]
    with session_scope() as session:
        doc = session.get(Document, cited)
        assert doc is not None
        doc.title = "Mamba-UNet: pure visual mamba"
    assert refresh_references([cited])["unlinked"] == 1
    assert _links(citing) == [None, None, None]


def test_a_metadata_rerun_links_the_references_its_new_title_answers(db: Path) -> None:
    citing = _document(db, "citing", "The citing paper", CITING)
    record.run_index_passes([citing])
    cited = _document(db, "cited", None, "# Attention Is All You Need\n\nA. Vaswani\n\n2017\n")
    assert _links(citing) == [None, None, None]
    reingest.rerun([cited], ["metadata"])
    assert _links(citing) == [cited, None, None]


def test_rows_an_older_reader_stored_are_read_again_once(db: Path) -> None:
    citing = _document(db, "citing", "The citing paper")
    cited = _document(db, "cited", "Attention is all you need")
    with session_scope() as session:
        session.add(
            Citation(
                source_document_id=citing,
                raw_citation_text=ATTENTION,
                target_title="Attention is",
                target_authors="[3] A. Vaswani and N. Shazeer",
                extraction_method="regex",
            )
        )
        # Not read from a text: left as it is.
        session.add(Citation(source_document_id=citing, target_title="Typed", position=9))
    assert refresh_references() == {"reread": 1, "linked": 1, "unlinked": 0}
    with session_scope() as session:
        row = session.scalars(
            select(Citation).where(Citation.raw_citation_text.is_not(None))
        ).one()
        assert row.target_title == "Attention is all you need"
        assert row.target_authors == "A. Vaswani and N. Shazeer"
        assert (row.entry_number, row.target_year) == ("3", 2017)
        assert (row.target_document_id, row.reader_version) == (cited, READER_VERSION)
    assert refresh_references() == {"reread": 0, "linked": 0, "unlinked": 0}


def test_a_large_library_is_read_again_over_several_runs(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reference_links, "REREAD_BATCH", 2)
    monkeypatch.setattr(reference_links, "REREAD_PER_RUN", 4)
    citing = _document(db, "citing", "The citing paper")
    with session_scope() as session:
        for _ in range(5):
            session.add(
                Citation(
                    source_document_id=citing, raw_citation_text=OTHER, extraction_method="regex"
                )
            )
    assert [refresh_references()["reread"] for _ in range(3)] == [4, 1, 0]


def test_the_stored_list_keeps_the_papers_order_and_numbers(db: Path) -> None:
    text = (
        "# P\n\nText.\n\n## References\n\n1. Smith J. One work of some kind. 2016.\n"
        "2. Doe A. Two works of some kind. 2015.\n3. Lee K. Three works of some kind. 2014.\n"
    )
    doc = _document(db, "p", "P", text)
    record.run_index_passes([doc])
    with session_scope() as session:
        rows = session.execute(
            select(Citation.entry_number, Citation.target_year).order_by(Citation.position)
        ).all()
    assert [tuple(r) for r in rows] == [("1", 2016), ("2", 2015), ("3", 2014)]


def test_a_failed_refresh_does_not_lose_the_index_run(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_ids: object) -> None:
        raise RuntimeError("the database is busy")

    monkeypatch.setattr(reference_links, "refresh_references", boom)
    assert record.run_index_passes([_document(db, "a", "A")]) == 1


def test_an_empty_library_refreshes_to_nothing(db: Path) -> None:
    assert refresh_references(["gone"]) == {"reread": 0, "linked": 0, "unlinked": 0}


def test_a_title_corrected_by_hand_is_the_one_references_are_matched_with(db: Path) -> None:
    """The one the app read no longer counts: a wrong one would keep its wrong links."""
    citing = _document(db, "citing", "The citing paper", CITING)
    cited = _document(db, "cited", "Relational recurrent neural networks")  # read wrongly
    record.run_index_passes([citing, cited])
    assert _links(citing) == [None, cited, None]

    set_document_meta(cited, title="Attention Is All You Need", authors="A. Vaswani", year=2017)
    record.link_references_to([cited])
    assert _links(citing) == [cited, None, None]
    assert [r.library_title for r in _references(citing)] == [
        "Attention Is All You Need",
        None,
        None,
    ]
    assert credible_citation_pairs() == [(citing, cited)]

    clear_document_meta(cited)
    record.link_references_to([cited])
    assert _links(citing) == [None, cited, None]


def _references(document_id: str) -> list[DocumentReference]:
    view = document_references(document_id)
    assert view is not None
    return view.references


def test_the_citation_export_has_what_the_person_wrote(db: Path) -> None:
    paper = _document(db, "paper", "Read wrongly")
    with session_scope() as session:
        doc = session.get(Document, paper)
        assert doc is not None
        doc.format = "pdf"
    set_document_meta(paper, title="Attention Is All You Need", authors="Vaswani, A.", year=2017)
    out = export_bibtex()
    assert "@article{vaswani_2017," in out
    assert "title = {Attention Is All You Need}" in out and "Read wrongly" not in out
