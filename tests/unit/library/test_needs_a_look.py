"""Guard tests for *Needs a look* and the older documents (`library.needs_a_look`, ROADMAP 127).

A temp SQLite with invented documents. The rules: a finding says what it changes and has one
action; *It's fine* lasts until the finding changes; a paper an older version read is offered,
never listed as a fault; the Summary's tile is this list's length."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config
from doc_assistant.checks.source_checks import CHECKS_VERSION
from doc_assistant.db.models import (
    Base,
    Document,
    DocumentMeta,
    DocumentTextCheck,
    Folder,
    PlaceMark,
    RerunReport,
    SettledLook,
)
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import record
from doc_assistant.library import needs_a_look as looks
from doc_assistant.library.summary import summarise_collection


@pytest.fixture
def lib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    old = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True, expire_on_commit=False
    )
    for name in ("sources", "cache"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    try:
        yield tmp_path
    finally:
        session_mod._engine, session_mod._SessionLocal = old
        engine.dispose()


def _doc(home: Path, name: str, *, pages: int = 10, empty: int = 0, **kw: Any) -> str:
    """One document this version read: a file, its text, a record and a check of that text."""
    title = kw.get("title", f"The rings of {name}")
    text = "".join(
        f"<!-- page:{n} -->\n{'' if n <= empty else f'{title} text {n}'}\n"
        for n in range(1, pages + 1)
    )
    (home / "sources" / f"{name}.pdf").write_bytes(b"%PDF")
    (home / "cache" / f"{name}.md").write_text(text, encoding="utf-8")
    fields: dict[str, Any] = {
        "filename": f"{name}.pdf",
        "source_original": str(home / "sources" / f"{name}.pdf"),
        "source_cache": str(home / "cache" / f"{name}.md"),
        "doc_hash": hashlib.sha256(text.encode()).hexdigest(),
        "format": "pdf",
        "title": title,
        "authors": "A. Author",
        "year": 2020,
        "extraction_health": "healthy",
        "chunk_count": 10,
        "page_count": pages,
        **kw,
    }
    with session_scope() as session:
        doc = Document(**fields)
        session.add(doc)
        session.flush()
        doc_id = str(doc.id)
        session.add(
            DocumentTextCheck(
                document_id=doc_id, doc_hash=fields["doc_hash"], checks_version=CHECKS_VERSION
            )
        )
    record.write_record(doc_id, "index", {})
    return doc_id


def _kinds(busy: tuple[str, ...] = ()) -> dict[str, list[str]]:
    return {d: [f.kind for f in fs] for d, fs in looks.needs_a_look(busy).documents.items()}


def _report(doc_id: str, *outcomes: tuple[str, str], ended: bool = True) -> None:
    with session_scope() as session:
        session.merge(
            RerunReport(
                document_id=doc_id,
                parts_json=json.dumps([p for p, _ in outcomes]),
                finished_at=looks_now() if ended else None,
                outcomes_json=json.dumps([[p, s, ""] for p, s in outcomes] if ended else []),
            )
        )


def looks_now() -> Any:
    from doc_assistant.db.models import _utcnow

    return _utcnow()


def test_an_empty_library_has_nothing(lib: Path) -> None:
    assert looks.needs_a_look() == looks.Looks({}, [], {})


def test_a_good_paper_is_in_neither_list(lib: Path) -> None:
    _doc(lib, "good")
    assert looks.needs_a_look() == looks.Looks({}, [], {})


def test_each_finding_says_what_it_changes(lib: Path) -> None:
    scan = _doc(lib, "scan", chunk_count=0, extraction_health="broken")
    part = _doc(lib, "part", empty=4, extraction_health="marginal")
    thin = _doc(lib, "thin", extraction_health="marginal")
    bare = _doc(lib, "bare", title=None)
    moved = _doc(lib, "moved")
    ai = _doc(lib, "ai")
    with session_scope() as session:
        check = session.get(DocumentTextCheck, ai)
        assert check is not None
        check.n_marked = 2
        session.add(
            PlaceMark(
                document_id=moved, kind="reference_list", place_json="{}", lost_at=looks_now()
            )
        )
    got = looks.needs_a_look().documents
    assert {d: [f.kind for f in fs] for d, fs in got.items()} == {
        scan: ["no_text"],
        ai: ["addressed_to_ai"],
        part: ["pages"],  # not also "hard to read": the pages say why
        thin: ["hard_to_read"],
        moved: ["mark_lost"],
        bare: ["details"],
    }
    assert [fs[0].kind for fs in got.values()] == [k for k in looks.KINDS if k != "rerun_failed"]
    [pages] = got[part]
    assert (pages.text, pages.page) == ("4 pages have no text.", 1)
    assert all(f.text.endswith(".") and f.effect.endswith(".") for fs in got.values() for f in fs)


def test_a_failed_and_a_stopped_rerun(lib: Path) -> None:
    whole, half, cut, fine = (_doc(lib, n) for n in ("whole", "half", "cut", "fine"))
    _report(whole, ("text", "error"))
    _report(half, ("figures", "ok"), ("references", "error"))
    _report(cut, ("text", "ok"), ended=False)
    _report(fine, ("text", "ok"), ("figures", "skipped"))
    got = looks.needs_a_look().documents
    assert {d: fs[0].text for d, fs in got.items()} == {
        whole: "The last re-run failed.",
        half: "Part of the last re-run failed.",
        cut: "The last re-run was stopped before its end.",
    }
    assert cut not in _kinds(busy=(cut,))  # still working: nothing was stopped


def test_fine_lasts_until_the_finding_changes(lib: Path) -> None:
    doc = _doc(lib, "wrong", title="HHS Public Access")
    [finding] = looks.needs_a_look().documents[doc]
    assert looks.settle(doc, finding.kind, finding.finding, fine=True)
    assert _kinds() == {}
    assert [f.kind for f in looks.needs_a_look().documents.get(doc, [])] == []
    with session_scope() as session:  # read again: another wrong title
        row = session.get(Document, doc)
        assert row is not None
        row.title = None
    assert _kinds() == {doc: ["details"]}


def test_fine_is_undone(lib: Path) -> None:
    doc = _doc(lib, "bare", title=None)
    [finding] = looks.needs_a_look().documents[doc]
    looks.settle(doc, finding.kind, finding.finding, fine=True)
    looks.settle(doc, finding.kind, finding.finding, fine=False)
    assert _kinds() == {doc: ["details"]}
    assert looks.settle(doc, finding.kind, finding.finding, fine=False)  # twice does no harm


def test_fine_on_what_is_not_there(lib: Path) -> None:
    assert not looks.settle("gone", "pages", "x", fine=True)
    with pytest.raises(ValueError, match="unknown kind"):
        looks.settle("gone", "colour", "x", fine=True)


def test_a_title_the_person_wrote_settles_it(lib: Path) -> None:
    doc = _doc(lib, "bare", title=None)
    with session_scope() as session:
        session.add(DocumentMeta(document_id=doc, title_override="The rings of Saturn"))
    assert _kinds() == {}


def test_a_deleted_paper_takes_its_word_along(lib: Path) -> None:
    doc = _doc(lib, "bare", title=None)
    [finding] = looks.needs_a_look().documents[doc]
    looks.settle(doc, finding.kind, finding.finding, fine=True)
    with session_scope() as session:
        from sqlalchemy import text

        session.execute(text("PRAGMA foreign_keys=ON"))
        session.delete(session.get(Document, doc))
        session.flush()
        assert session.scalars(select(SettledLook)).all() == []


def test_older_papers_are_offered_not_faulted(lib: Path) -> None:
    from sqlalchemy import delete

    from doc_assistant.db.models import ExtractionRecord

    old, unchecked, tried, new = (_doc(lib, n) for n in ("old", "unchecked", "tried", "new"))
    with session_scope() as session:
        session.execute(
            delete(ExtractionRecord).where(ExtractionRecord.document_id.in_([old, tried]))
        )
        session.execute(
            delete(DocumentTextCheck).where(DocumentTextCheck.document_id == unchecked)
        )
    _report(tried, ("text", "skipped"))
    got = looks.needs_a_look()
    assert set(got.older) == {old, unchecked}  # "tried" was read again already, "new" is current
    assert new not in got.older
    assert got.documents == {}
    assert looks.needs_a_look(busy=[old]).older == [unchecked]


def test_a_paper_whose_file_is_gone_is_read_from_its_stored_text(lib: Path) -> None:
    here, gone = _doc(lib, "here"), _doc(lib, "gone")
    (lib / "sources" / "gone.pdf").unlink()
    assert looks.read_again_parts([here, gone]) == [
        ([here], ["text"]),
        ([gone], ["checks", "references"]),
    ]


def test_the_summary_counts_this_list(lib: Path) -> None:
    bare, other = _doc(lib, "bare", title=None), _doc(lib, "other", empty=5)
    with session_scope() as session:
        folder = Folder(name="Rings")
        session.add(folder)
        session.flush()
        row = session.get(Document, bare)
        assert row is not None
        row.folders.append(folder)
        folder_id = str(folder.id)
    whole, part = summarise_collection(), summarise_collection(folder_id)
    assert whole is not None and part is not None
    assert (whole.needs_a_look, part.needs_a_look) == (len(_kinds()), 1) == (2, 1)
    [finding] = looks.needs_a_look().documents[other]
    looks.settle(other, finding.kind, finding.finding, fine=True)
    after = summarise_collection()
    assert after is not None and after.needs_a_look == 1


def _checks() -> dict[str, dict[str, str]]:
    return {d: {c.field: c.label for c in cs} for d, cs in looks.needs_a_look().metadata.items()}


def test_metadata_to_check_is_missing_or_does_not_read_right(lib: Path) -> None:
    bare = _doc(lib, "bare", authors=None, year=None)
    odd = _doc(lib, "odd", authors="PART I. DISCUSSION OF EXPERIMENTAL RESULTS")
    _doc(lib, "good")
    assert _checks() == {
        bare: {"authors": "missing", "year": "missing"},
        odd: {"authors": "not names?"},
    }
    # It costs an answer little, so it is not on the list of what needs a look.
    assert _kinds() == {}


def test_what_the_person_wrote_is_never_questioned(lib: Path) -> None:
    doc = _doc(lib, "odd", authors=None)
    with session_scope() as session:
        session.add(DocumentMeta(document_id=doc, authors_override="The Ring Society of 1901"))
    assert _checks() == {}


def test_fine_on_a_field_lasts_until_its_value_changes(lib: Path) -> None:
    doc = _doc(lib, "odd", authors="Rings Institute", year=None)
    [authors, year] = looks.needs_a_look().metadata[doc]
    assert looks.settle(doc, authors.kind, authors.finding, fine=True)
    assert _checks() == {doc: {"year": "missing"}}
    with session_scope() as session:
        row = session.get(Document, doc)
        assert row is not None
        row.authors = "Rings Laboratory"
    assert _checks() == {doc: {"authors": "more than names?", "year": "missing"}}
    assert looks.settle(doc, year.kind, year.finding, fine=True)
    assert _checks() == {doc: {"authors": "more than names?"}}


def test_details_called_fine_are_not_said_again_on_the_field(
    lib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = _doc(lib, "old")
    warned = {"year_before_references": "It cites papers newer than its year"}
    monkeypatch.setattr(looks, "_said", lambda d: warned)
    assert _checks() == {doc: {"year": "older than its references"}}
    [finding] = looks.needs_a_look().documents[doc]
    assert looks.settle(doc, finding.kind, finding.finding, fine=True)
    assert _checks() == {}
