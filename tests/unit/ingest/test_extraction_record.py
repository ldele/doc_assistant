"""Guard tests for the extraction record (`ingest.record`, spec `docs/specs/ingestion-record.md`).

A temp SQLite bound to the global session machinery, invented documents and cached text, no
Chroma, no model. The passes themselves are `reingest`'s and are tested there; what is pinned here
is what the record says about them: each state, each warning and its near miss, the carry-over of
a pass a run did not run, the bound on kept rows, and that a failing pass never loses the record.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config
from doc_assistant.db.models import Base, Document, ExtractionRecord
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import cache, record
from doc_assistant.ingest.tables import ExtractedTable, splice_tables
from doc_assistant.library import reingest


@pytest.fixture
def lib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    orig_engine, orig_factory = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True, expire_on_commit=False
    )
    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    try:
        yield tmp_path
    finally:
        session_mod._engine, session_mod._SessionLocal = orig_engine, orig_factory
        engine.dispose()


def _pages(texts: list[str]) -> str:
    return "".join(f"\n<!-- page:{i} -->\n{t}" for i, t in enumerate(texts, start=1))


def _doc(
    home: Path, name: str, text: str, *, fmt: str = "pdf", splice: Any = "ran", **kw: Any
) -> str:
    cached = home / "cache" / (Path(name).stem + ".md")
    cached.write_text(text, encoding="utf-8")
    if splice == "ran":
        splice = {
            "version": 1,
            "extracted": 0,
            "candidate_pages": [],
            "seconds": 0.1,
            "error": None,
        }
    if splice is not None:
        cache.tables_record_path(cached).write_text(json.dumps(splice), encoding="utf-8")
    fields: dict[str, Any] = {
        "filename": name,
        "source_original": str(home / name),
        "source_cache": str(cached),
        "doc_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "format": fmt,
        "title": "A title",
        "authors": "A. Author",
        "year": 2020,
        **kw,
    }
    with session_scope() as s:
        d = Document(**fields)
        s.add(d)
        s.flush()
        return str(d.id)


def _refs(
    entries: int,
    *,
    heading: bool = True,
    notes: list[str] | None = None,
    numbered: bool | None = None,
    cited_up_to: int | None = None,
) -> tuple[str, dict[str, Any]]:
    return "ok", {
        "heading": heading,
        "entries": entries,
        "without_year": 0,
        "matched": 0,
        "numbered": numbered,
        "cited_up_to": cited_up_to,
        "notes": notes or [],
        "seconds": 0.0,
    }


def _figs(found: int, captioned: int) -> tuple[str, dict[str, Any]]:
    return "ok", {
        "found": found,
        "cropped": found,
        "with_caption": captioned,
        "caption_only": 0,
        "seconds": 0.0,
    }


def test_dropped_descriptions_are_the_first_warning_and_none_dropped_warns_of_nothing(
    lib: Path,
) -> None:
    doc = _doc(lib, "a.pdf", _pages(["Intro"]))
    status, facts = _figs(3, 3)
    passes = {"references": _refs(2), "figures": (status, {**facts, "descriptions_dropped": 2})}
    record.write_record(doc, "index", passes)
    first = record.current_record(doc)["warnings"][0]  # type: ignore[index]
    assert first == {
        "id": "figures_descriptions_dropped",
        "text": "2 figure descriptions dropped because the figure areas changed",
    }
    record.write_record(doc, "rerun", {"figures": (status, {**facts, "descriptions_dropped": 0})})
    assert "figures_descriptions_dropped" not in _ids(record.current_record(doc))  # type: ignore[arg-type]


def _ids(rec: dict[str, Any]) -> set[str]:
    return {w["id"] for w in rec["warnings"]}


def test_a_full_document_records_found_everywhere_and_warns_of_nothing(lib: Path) -> None:
    tables = [ExtractedTable(page=2, index=1, rows=[["a", "b"], ["1", "2"]])]
    text = splice_tables(_pages(["A title\n\nIntro", "Table 1: means\nrow"]), tables)
    doc = _doc(lib, "a.pdf", text)
    record.write_record(doc, "index", {"references": _refs(30), "figures": _figs(3, 3)})
    rec = record.current_record(doc)
    assert rec is not None
    assert rec["states"] == {"references": "found", "figures": "found", "tables": "found"}
    assert rec["text"]["pages"] == 2 and rec["tables"]["extracted"] == 1
    assert rec["warnings"] == []
    assert rec["summary"] == "30 references · 3 figures · 1 table"


def test_a_heading_with_no_entries_and_no_heading_are_two_different_warnings(lib: Path) -> None:
    a = _doc(lib, "a.pdf", _pages(["x"]))
    b = _doc(lib, "b.pdf", _pages(["y"]))
    record.write_record(a, "index", {"references": _refs(0, heading=True), "figures": _figs(0, 0)})
    record.write_record(
        b,
        "index",
        {
            "references": _refs(0, heading=False, notes=["no references heading detected"]),
            "figures": _figs(0, 0),
        },
    )
    ra, rb = record.current_record(a), record.current_record(b)
    assert ra and rb
    assert "references_heading_only" in _ids(ra) and "references_none" not in _ids(ra)
    assert "references_none" in _ids(rb) and "references_heading_only" not in _ids(rb)
    assert "no references heading detected" in next(
        w["text"] for w in rb["warnings"] if w["id"] == "references_none"
    )


def test_a_short_list_is_partial_and_a_full_one_is_not(lib: Path) -> None:
    a = _doc(lib, "a.pdf", _pages(["x"]))
    record.write_record(a, "index", {"references": _refs(2), "figures": _figs(0, 0)})
    rec = record.current_record(a)
    assert rec and rec["states"]["references"] == "partial"
    assert "references_few" in _ids(rec)
    record.write_record(
        a, "index", {"references": _refs(record.REFERENCES_FEW), "figures": _figs(0, 0)}
    )
    rec = record.current_record(a)
    assert rec and rec["states"]["references"] == "found" and "references_few" not in _ids(rec)


# --- the body's citations against the list (record version 4) --------------------------------- #


def _refs_warnings(lib: Path, refs: tuple[str, dict[str, Any]]) -> list[dict[str, str]]:
    doc = _doc(lib, "c.pdf", _pages(["x"]))
    record.write_record(doc, "index", {"references": refs, "figures": _figs(0, 0)})
    rec = record.current_record(doc)
    assert rec is not None
    return [w for w in rec["warnings"] if w["id"].startswith("references_")]


def test_a_body_citing_a_list_that_was_not_found_says_so_once(lib: Path) -> None:
    """KI-101: the list is on the page but not found. One warning, the one that says it exists."""
    refs = _refs(0, heading=False, notes=["no references heading detected"], cited_up_to=47)
    assert _refs_warnings(lib, refs) == [
        {
            "id": "references_short_of_cited",
            "text": "The text cites references up to [47], but none were found",
        }
    ]


def test_a_run_that_stored_fewer_references_than_it_replaced_is_named(lib: Path) -> None:
    """KI-102. Fewer than before warns; as many, or more, does not; a record from before version
    7 (no ``replaced``) never does."""
    status, facts = _refs(21)
    assert _refs_warnings(lib, (status, {**facts, "replaced": 24})) == [
        {
            "id": "references_fewer_than_before",
            "text": "21 references found, where 24 were stored before",
        }
    ]
    assert _refs_warnings(lib, (status, {**facts, "replaced": 21})) == []
    assert _refs_warnings(lib, (status, {**facts, "replaced": 0})) == []
    assert _refs_warnings(lib, _refs(21)) == []


def test_a_numbered_list_one_short_of_the_body_is_named_and_a_full_one_is_not(lib: Path) -> None:
    short = _refs_warnings(lib, _refs(59, numbered=True, cited_up_to=60))
    assert [w["text"] for w in short] == [
        "The text cites references up to [60], but only 59 were found"
    ]
    assert _refs_warnings(lib, _refs(60, numbered=True, cited_up_to=60)) == []


def test_a_short_list_the_body_cites_past_is_named_once_not_twice(lib: Path) -> None:
    ids = [w["id"] for w in _refs_warnings(lib, _refs(1, numbered=True, cited_up_to=30))]
    assert ids == ["references_short_of_cited"]


def test_bracketed_numbers_beside_an_author_year_list_are_footnotes(lib: Path) -> None:
    assert _refs_warnings(lib, _refs(37, numbered=False, cited_up_to=40)) == []


def test_a_record_without_the_cited_number_warns_as_before(lib: Path) -> None:
    """Records written before version 4 have no ``cited_up_to``: nothing new fires."""
    ids = [w["id"] for w in _refs_warnings(lib, _refs(0, heading=False))]
    assert ids == ["references_none"]


# --- the year against the newest references (record version 5) ------------------------------- #


def _year_warnings(lib: Path, year: int | None, newest: list[int]) -> list[str]:
    doc = _doc(lib, f"y{year}-{'-'.join(map(str, newest))}.pdf", _pages(["x"]), year=year)
    status, facts = _refs(30)
    record.write_record(doc, "index", {"references": (status, {**facts, "newest_years": newest})})
    rec = record.current_record(doc)
    assert rec is not None
    return [w["text"] for w in rec["warnings"] if w["id"] == "year_before_references"]


def test_a_year_earlier_than_two_of_its_references_is_named(lib: Path) -> None:
    assert _year_warnings(lib, 2021, [2025, 2024]) == [
        "Year 2021, but two of its references are from 2024 or later"
    ]


def test_one_later_reference_or_one_year_later_is_no_contradiction(lib: Path) -> None:
    """A single entry can be a misread (a *2030 Agenda*); a year later is a preprint's lag."""
    assert _year_warnings(lib, 2021, [2030, 2020]) == []
    assert _year_warnings(lib, 2024, [2025, 2025]) == []
    assert _year_warnings(lib, None, [2025, 2024]) == []


def test_a_corrected_year_clears_the_warning_without_a_re_run(lib: Path) -> None:
    from doc_assistant.db.models import DocumentMeta

    doc = _doc(lib, "late.pdf", _pages(["x"]), year=2021)
    status, facts = _refs(30)
    late = {**facts, "newest_years": [2025, 2024]}
    record.write_record(doc, "index", {"references": (status, late)})
    assert "year_before_references" in _ids(record.current_record(doc))  # type: ignore[arg-type]
    with session_scope() as s:
        s.add(DocumentMeta(document_id=doc, year_override=2025))
    assert "year_before_references" not in _ids(record.current_record(doc))  # type: ignore[arg-type]
    with session_scope() as s:
        assert "year_before_references" not in _ids(record.latest_records(s, {doc})[doc])


def test_the_real_references_pass_keeps_the_two_newest_years_and_the_cited_number(
    lib: Path,
) -> None:
    text = _pages(
        [
            "Shown before [1, 2] and [3].",
            "## References\n\n"
            "1. Smith J. On things. Journal of Things. 2018;1:1-2.\n"
            "2. Doe J. On more things. Journal of Things. 2025;2:3-4.\n"
            "3. Roe R. On other things. Journal of Things. 2024;3:5-6.\n",
        ]
    )
    doc = _doc(lib, "real.pdf", text)
    (row,) = reingest._load_docs([doc])
    facts: dict[str, Any] = {}
    assert reingest._rerun_references(row, facts)[0] == "ok"
    assert facts["entries"] == 3 and facts["numbered"] is True
    assert facts["newest_years"] == [2025, 2024] and facts["cited_up_to"] == 3


# --- the title against the head of the first page (record version 6) -------------------------- #

_OTHER = "Neural Message Passing for Quantum Chemistry"


def _title_warnings(lib: Path, title: str | None, first: str, *, fmt: str = "pdf") -> list[str]:
    text = _pages([first, "More text."]) if fmt == "pdf" else first
    name = f"t{len(list((lib / 'cache').glob('t*.md')))}.{fmt}"
    doc = _doc(lib, name, text, fmt=fmt, title=title)
    record.write_record(doc, "index", {"references": _refs(30)})
    rec = record.current_record(doc)
    assert rec is not None
    return [w["text"] for w in rec["warnings"] if w["id"] == "title_not_on_first_page"]


def test_another_papers_title_is_named_and_the_documents_own_is_not(lib: Path) -> None:
    page = "Journal of Things 12\n\n# Deep Residual Learn-\ning for IMAGE Recognition\nK. He"
    assert _title_warnings(lib, _OTHER, page) == ["The title is not on the first page"]
    assert _title_warnings(lib, "Deep Residual Learning for Image Recognition", page) == []
    assert _title_warnings(lib, None, page) == []


def test_a_scans_misread_letters_do_not_hide_the_title(lib: Path) -> None:
    """The case behind the share: a scan drops a letter and reads a *c* as *e*."""
    page = "Reprinted from a book.\n\n# A Revised Anatom of Cortieal Loop Cireuits"
    title = "A Revised Anatomy of Cortical Loop Circuits"
    assert _title_warnings(lib, title, page) == []


def test_text_with_no_pages_is_read_from_its_start(lib: Path) -> None:
    assert _title_warnings(lib, _OTHER, "# An HTML article\n\nBody.", fmt="html") == [
        "The title is not on the start of the text"
    ]


def test_a_typed_title_is_not_checked_and_an_imported_one_is_without_a_re_run(lib: Path) -> None:
    from doc_assistant.db.models import DocumentMeta

    doc = _doc(lib, "typed.pdf", _pages(["# On Things\n\nBody"]), title="On Things")
    record.write_record(doc, "index", {"references": _refs(30)})
    assert "title_not_on_first_page" not in _ids(record.current_record(doc))  # type: ignore[arg-type]
    with session_scope() as s:  # a catalogue import writes the machine's slot
        d = s.get(Document, doc)
        assert d is not None
        d.title = _OTHER
    assert "title_not_on_first_page" in _ids(record.current_record(doc))  # type: ignore[arg-type]
    with session_scope() as s:  # the user's own title is theirs
        s.add(DocumentMeta(document_id=doc, title_override="Something Else Entirely"))
    assert "title_not_on_first_page" not in _ids(record.current_record(doc))  # type: ignore[arg-type]
    with session_scope() as s:
        assert "title_not_on_first_page" not in _ids(record.latest_records(s, {doc})[doc])


def test_a_title_that_is_page_text_is_named_once_and_a_typed_one_is_not(lib: Path) -> None:
    from doc_assistant.db.models import DocumentMeta

    doc = _doc(lib, "banner.pdf", _pages(["# On Things\n\nBody"]), title="Disclaimer")
    record.write_record(doc, "index", {"references": _refs(30)})
    rec = record.current_record(doc)
    assert rec is not None
    titled = [w for w in rec["warnings"] if w["id"].startswith("title_")]
    assert titled == [
        {
            "id": "title_is_boilerplate",
            "text": "The title "
            + chr(0x201C)
            + "Disclaimer"
            + chr(0x201D)
            + " is page text, not a title",
        }
    ]
    with session_scope() as s:
        s.add(DocumentMeta(document_id=doc, title_override="Disclaimer"))
    assert "title_is_boilerplate" not in _ids(record.current_record(doc))  # type: ignore[arg-type]


def test_the_opening_is_bounded_and_a_record_without_it_warns_as_before(lib: Path) -> None:
    assert len(record.opening(_pages(["word " * 2000]))) == record.OPENING_CHARS
    assert record.opening("") == ""
    doc = _doc(lib, "v5.pdf", _pages(["x"]), title=_OTHER)
    record.write_record(doc, "index", {"references": _refs(30)})
    with session_scope() as s:  # a version 5 row has no opening
        row = s.execute(select(ExtractionRecord)).scalars().one()
        detail = json.loads(row.detail_json)
        del detail["metadata"]["opening"]
        row.detail_json = json.dumps(detail)
    assert "title_not_on_first_page" not in _ids(record.current_record(doc))  # type: ignore[arg-type]


def test_a_page_naming_a_table_none_was_extracted_from_is_named(lib: Path) -> None:
    doc = _doc(
        lib, "a.pdf", _pages(["Table 1: results\nrow", "as Table 1 shows", "Table 2. Means"])
    )
    record.write_record(doc, "index", {"references": _refs(10), "figures": _figs(0, 0)})
    rec = record.current_record(doc)
    assert rec and rec["states"]["tables"] == "none_found"
    assert rec["tables"]["pages_without_one"] == [1, 3]  # page 2 only cites it mid-line
    assert any(w["text"].startswith("Pages 1, 3 name a table") for w in rec["warnings"])


def test_a_table_left_out_as_uncertain_is_said_and_not_called_missed(lib: Path) -> None:
    """ADR-071 point 7: a table the finder is unsure of stays out of the passages, the record
    says so, and its page is not also reported as naming a table that wasn't extracted."""
    splice = {
        "version": 2,
        "extracted": 1,
        "pages_read": [1, 2],
        "uncertain": [{"page": 2, "reasons": ["a caption inside"]}],
        "captions_without_table": [{"page": 3, "caption": "Table 3. Odds"}],
        "seconds": 0.2,
        "error": None,
    }
    tables = [ExtractedTable(page=1, index=1, rows=[["a", "b"], ["1", "2"]])]
    text = splice_tables(_pages(["Table 1: means", "Table 2: odds", "Table 3. Odds"]), tables)
    doc = _doc(lib, "a.pdf", text, splice=splice)
    record.write_record(doc, "index", {"references": _refs(10), "figures": _figs(0, 0)})
    rec = record.current_record(doc)
    assert rec and rec["states"]["tables"] == "partial"
    assert rec["tables"]["uncertain_pages"] == [2]
    assert rec["tables"]["pages_without_one"] == [3]
    assert rec["tables"]["captions_without_table"] == [{"page": 3, "caption": "Table 3. Odds"}]
    assert {"tables_missed", "tables_uncertain"} <= _ids(rec)
    text_of = {w["id"]: w["text"] for w in rec["warnings"]}
    assert text_of["tables_uncertain"].startswith("Page 2 has a table whose columns are uncertain")


def test_a_non_pdf_skips_figures_and_tables_with_a_reason(lib: Path) -> None:
    doc = _doc(lib, "a.rtf", "# A note\n\nText.", fmt="rtf", splice=None)
    record.run_index_passes([doc])
    rec = record.current_record(doc)
    assert rec is not None
    assert rec["states"]["figures"] == "skipped" and rec["states"]["tables"] == "skipped"
    assert "PDF" in rec["figures"]["reason"] and "PDF" in rec["tables"]["reason"]
    assert rec["states"]["references"] == "none_found"  # read from its text, none in it


@pytest.mark.parametrize("fmt", ["docx", "odt", "html", "epub"])
def test_a_document_counts_the_tables_its_text_carries(lib: Path, fmt: str) -> None:
    grid = (
        f"<!-- table:{fmt}:table=1:begin -->\n<!-- table-extracted-by: {fmt} table=1 -->\n"
        f"| a | b |\n| --- | --- |\n| 1 | 2 |\n<!-- table:{fmt}:table=1:end -->"
    )
    # "Table 2" is named in the text and has no grid: these formats have no pages to say where,
    # so it is not reported as missed.
    with_one = _doc(lib, f"a.{fmt}", f"Table 1. Values.\n\n{grid}\n\nSee Table 2.", fmt=fmt)
    without = _doc(lib, f"b.{fmt}", "Prose only.", fmt=fmt, splice=None)
    record.run_index_passes([with_one, without])
    rec = record.current_record(with_one)
    assert rec is not None
    assert rec["states"]["tables"] == "found" and rec["tables"]["extracted"] == 1
    assert rec["tables"]["reason"] is None and "tables_missed" not in _ids(rec)
    assert rec["states"]["figures"] == "skipped"
    rec = record.current_record(without)
    assert rec is not None and rec["states"]["tables"] == "none_found"


def test_a_pass_that_raises_leaves_the_record_with_its_reason(
    lib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = _doc(lib, "a.pdf", _pages(["x"]))

    def boom(_doc: Any, _facts: Any = None) -> tuple[str, str]:
        raise RuntimeError("page 3 is unreadable")

    monkeypatch.setattr(reingest, "_rerun_figures", boom)
    assert record.run_index_passes([doc]) == 1
    rec = record.current_record(doc)
    assert rec and rec["states"]["figures"] == "error"
    assert "page 3 is unreadable" in rec["figures"]["reason"]
    assert rec["states"]["references"] == "none_found"  # the other pass still ran


def test_a_pass_this_run_did_not_run_is_carried_from_the_newest_record(lib: Path) -> None:
    doc = _doc(lib, "a.pdf", _pages(["x"]))
    record.write_record(doc, "index", {"references": _refs(20), "figures": _figs(4, 2)})
    record.write_record(doc, "rerun", {"references": _refs(25)})
    rec = record.current_record(doc)
    assert rec and rec["run_kind"] == "rerun"
    assert rec["references"]["entries"] == 25
    assert rec["states"]["figures"] == "found" and rec["figures"]["found"] == 4
    assert "carried_from" in rec["figures"]
    assert "figures_uncaptioned" in _ids(rec)


def test_never_looked_for_is_not_run_not_none_found(lib: Path) -> None:
    doc = _doc(lib, "a.pdf", _pages(["A title"]), splice=None)
    record.write_record(doc, "rerun", {})
    rec = record.current_record(doc)
    assert rec and rec["states"] == {
        "references": "not_run",
        "figures": "not_run",
        "tables": "not_run",
    }
    assert rec["warnings"] == []


def test_only_the_newest_records_are_kept(lib: Path) -> None:
    doc = _doc(lib, "a.pdf", _pages(["x"]))
    for n in range(record.RECORDS_KEPT + 3):
        record.write_record(doc, "rerun", {"references": _refs(n + 5)})
    with session_scope() as s:
        kept = s.execute(select(func.count()).select_from(ExtractionRecord)).scalar_one()
    assert kept == record.RECORDS_KEPT
    rec = record.current_record(doc)
    assert rec and rec["references"]["entries"] == record.RECORDS_KEPT + 7


def test_a_record_of_an_earlier_text_reads_as_stale(lib: Path) -> None:
    doc = _doc(lib, "a.pdf", _pages(["x"]))
    record.write_record(doc, "index", {"references": _refs(10), "figures": _figs(0, 0)})
    with session_scope() as s:
        row = s.get(Document, doc)
        assert row is not None
        row.doc_hash = "0" * 16
    rec = record.current_record(doc)
    assert rec and rec["stale"] and "stale" in _ids(rec)


def test_latest_records_reads_one_row_per_document_and_none_for_the_unrecorded(lib: Path) -> None:
    a = _doc(lib, "a.pdf", _pages(["x"]))
    b = _doc(lib, "b.pdf", _pages(["y"]))
    _doc(lib, "c.pdf", _pages(["z"]))
    record.write_record(a, "index", {"references": _refs(1)})
    record.write_record(a, "rerun", {"references": _refs(9)})
    record.write_record(b, "index", {"references": _refs(0)})
    with session_scope() as s:
        latest = record.latest_records(s, None)
    assert set(latest) == {a, b}
    assert latest[a]["references"]["entries"] == 9


def test_an_unknown_document_has_no_record(lib: Path) -> None:
    assert record.write_record("nope", "index", {}) is None
    assert record.current_record("nope") is None


def test_load_or_extract_splices_a_pdfs_tables_and_records_the_splice(
    lib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import doc_assistant.ingest.tables as tables

    source = lib / "paper.pdf"
    source.write_bytes(b"%PDF-1.4 not really")
    monkeypatch.setattr(cache, "get_cache_path", lambda _p: lib / "cache" / "paper.md")
    monkeypatch.setattr(cache, "ingest_refusal", lambda _p: None)
    monkeypatch.setattr(cache, "extract_to_markdown", lambda *_a, **_k: _pages(["Table 1: x"]))
    monkeypatch.setattr(
        tables,
        "find_tables",
        lambda _p: tables.TableFindings(
            tables=[ExtractedTable(page=1, index=1, rows=[["a", "b"], ["1", "2"]])], pages_read=[1]
        ),
    )
    text = cache.load_or_extract(source)
    assert tables.has_spliced_tables(text)
    facts = cache.read_tables_record(lib / "cache" / "paper.md")
    assert facts is not None and facts["extracted"] == 1 and facts["error"] is None


def test_a_failing_splice_keeps_the_text_and_records_the_error(
    lib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import doc_assistant.ingest.tables as tables

    source = lib / "paper.pdf"
    source.write_bytes(b"%PDF-1.4 not really")
    monkeypatch.setattr(cache, "get_cache_path", lambda _p: lib / "cache" / "paper.md")
    monkeypatch.setattr(cache, "ingest_refusal", lambda _p: None)
    monkeypatch.setattr(cache, "extract_to_markdown", lambda *_a, **_k: _pages(["body"]))

    def boom(_p: str) -> list[int]:
        raise ValueError("bad xref")

    monkeypatch.setattr(tables, "find_tables", boom)
    assert "body" in cache.load_or_extract(source)
    facts = cache.read_tables_record(lib / "cache" / "paper.md")
    assert facts is not None and "bad xref" in facts["error"]


def test_a_change_to_the_table_splice_moves_the_pdf_fingerprint_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import doc_assistant.ingest.tables as tables

    def clear() -> None:
        cache._table_fingerprint.cache_clear()
        cache.extraction_fingerprint.cache_clear()  # type: ignore[attr-defined]

    clear()
    pdf, epub = cache.extraction_fingerprint(".pdf"), cache.extraction_fingerprint(".epub")

    def other(markdown: str) -> bool:
        return "changed" in markdown

    monkeypatch.setattr(tables, "has_spliced_tables", other)
    clear()
    try:
        assert cache.extraction_fingerprint(".pdf") != pdf
        assert cache.extraction_fingerprint(".epub") == epub
    finally:
        monkeypatch.undo()
        clear()


def test_a_change_to_the_finders_caption_pattern_moves_the_pdf_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADR-071: the finder's patterns are string constants so the fingerprint sees them; a
    compiled pattern alone would not be hashed."""
    import doc_assistant.ingest.table_rules as table_rules

    def clear() -> None:
        cache._table_fingerprint.cache_clear()
        cache.extraction_fingerprint.cache_clear()  # type: ignore[attr-defined]

    clear()
    pdf = cache.extraction_fingerprint(".pdf")
    monkeypatch.setattr(
        table_rules, "TABLE_CAPTION_PATTERN", table_rules.TABLE_CAPTION_PATTERN + "x"
    )
    clear()
    try:
        assert cache.extraction_fingerprint(".pdf") != pdf
    finally:
        monkeypatch.undo()
        clear()


def test_the_real_figures_pass_fills_the_record(
    lib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index run's first real use raised: the counts read committed (expired) rows."""
    import pymupdf

    import doc_assistant.ingest.figures as figures
    from doc_assistant.ingest.figures import FigureRegion

    pdf = lib / "a.pdf"
    handle = pymupdf.open()  # type: ignore[no-untyped-call]
    handle.new_page()  # type: ignore[no-untyped-call]
    handle.save(str(pdf))  # type: ignore[no-untyped-call]
    handle.close()  # type: ignore[no-untyped-call]
    doc = _doc(lib, "a.pdf", _pages(["Figure 1: a thing"]))
    monkeypatch.setattr(reingest, "_source_path", lambda _d: pdf)
    monkeypatch.setattr(figures, "figure_dir", lambda _h: lib / "figures")
    monkeypatch.setattr(
        figures,
        "detect_figure_regions",
        lambda _p: [
            FigureRegion(1, None, "figure", "Figure 1: a thing", None, "caption_only"),
            FigureRegion(1, None, "figure", None, None, "caption_only"),
        ],
    )
    record.run_index_passes([doc])
    rec = record.current_record(doc)
    assert rec and rec["states"]["figures"] == "found"
    assert rec["figures"]["found"] == 2 and rec["figures"]["with_caption"] == 1
    assert rec["figures"]["caption_only"] == 2
    assert "figures_uncaptioned" in _ids(rec)


def test_a_finished_row_gets_the_records_line_and_first_warning_and_others_do_not() -> None:
    from doc_assistant.ingest.run import DocumentResult, IngestRun

    run = IngestRun()
    run.begin([Path("C:/lib/a.pdf"), Path("C:/lib/b.pdf")])
    run.record(0, DocumentResult("added", passages=12))
    run.record(1, DocumentResult("error", reason="not a PDF"))
    run.found("C:/lib/a.pdf", "30 references · 3 figures · 1 table", "3 figures without a caption")
    run.found("C:/lib/b.pdf", "should not land", None)
    rows, _ = run.page(0, 10)
    by_name = {r.name: r for r in rows}
    assert by_name["a.pdf"].detail == "12 passages · 30 references · 3 figures · 1 table"
    assert by_name["a.pdf"].warning == "3 figures without a caption"
    assert by_name["b.pdf"].detail == "not a PDF" and by_name["b.pdf"].warning is None


def test_the_summary_counts_each_state_and_its_issue_opens_the_same_documents(lib: Path) -> None:
    from doc_assistant.library.summary import issue_document_ids, summarise_collection

    heading = _doc(lib, "h.pdf", _pages(["x"]))
    listed = _doc(lib, "l.pdf", _pages(["Table 1: x"]))
    _doc(lib, "old.pdf", _pages(["y"]), splice=None)  # never recorded: not looked for
    record.write_record(heading, "index", {"references": _refs(0), "figures": _figs(2, 1)})
    record.write_record(listed, "index", {"references": _refs(30), "figures": _figs(0, 0)})
    s = summarise_collection()
    assert s is not None
    r = s.found.record
    assert (r.recorded, r.references_listed, r.references_heading_only) == (2, 1, 1)
    assert r.references_not_looked_for == 1
    assert (r.figures_uncaptioned, r.figures_uncaptioned_documents) == (1, 1)
    assert (r.tables_missed, r.tables_not_looked_for) == (1, 1)
    assert issue_document_ids("references_heading_only") == {heading}
    assert issue_document_ids("tables_missed") == {listed}
    assert len(issue_document_ids("references_not_looked_for")) == 1


def test_the_summary_at_zero_documents_has_no_record_counts(lib: Path) -> None:
    from doc_assistant.library.summary import RecordCounts, summarise_collection

    s = summarise_collection()
    assert s is not None and s.documents == 0 and s.found.record == RecordCounts()


# --- the year, authors and DOI against what the document states (record version 8) ------------ #

_STATES = (
    "## CITATION\n\nDoe J and Roe R (2026) On things. _J. Things_ 1:2\n\nBody.\n\n"
    "J. Things | https://doi.org/10.1000/own"
)
_OWN = {"title": None, "year": 2026, "authors": "Jane Doe, Rita Roe", "doi": "10.1000/own"}
_STATED_IDS = {"year_disagrees", "authors_disagree", "doi_disagrees"}


def _stated_warnings(lib: Path, page: str = _STATES, **stored: Any) -> dict[str, str]:
    name = f"s{len(list((lib / 'cache').glob('s*.md')))}.pdf"
    doc = _doc(lib, name, _pages([page, "More text."]), **{**_OWN, **stored})
    record.write_record(doc, "index", {"references": _refs(30)})
    rec = record.current_record(doc)
    assert rec is not None
    return {w["id"]: w["text"] for w in rec["warnings"] if w["id"] in _STATED_IDS}


def test_values_the_document_states_raise_nothing(lib: Path) -> None:
    assert _stated_warnings(lib) == {}
    assert _stated_warnings(lib, year=None, authors=None, doi=None) == {}
    assert _stated_warnings(lib, page="Body.", year=1999, authors="Nobody", doi="10.1/x") == {}


def test_each_value_the_document_contradicts_is_named(lib: Path) -> None:
    wrong = _stated_warnings(lib, year=2021, authors="Received: March", doi="10.1000/cited")
    assert wrong == {
        "year_disagrees": "Year 2021, but its own citation says 2026",
        "authors_disagree": "The authors don't include Doe, "
        "the first author in the document's own citation",
        "doi_disagrees": "The DOI is 10.1000/cited, but the document's pages print 10.1000/own",
    }


def test_a_copyright_line_alone_contradicts_no_year(lib: Path) -> None:
    """It can be a template's, or the venue's on a preprint."""
    assert _stated_warnings(lib, page="Body. © 2018 The Authors", year=2025) == {}
    # And a year it does state is not off, though the citation gives the issue's.
    page = f"{_STATES}\n\n© 2025 The Authors"
    assert "year_disagrees" not in _stated_warnings(lib, page=page, year=2025)


def test_a_version_of_record_date_settles_the_year_alone(lib: Path) -> None:
    page = "Version of Record 01 October 2027\n\n" + _STATES
    assert _stated_warnings(lib, page=page)["year_disagrees"] == (
        "Year 2026, but its version of record is dated 2027"
    )


def test_an_accent_the_page_prints_as_a_mark_is_the_same_name(lib: Path) -> None:
    page = _STATES.replace("Doe J", f"S{chr(0xB4)}anchez J")
    assert _stated_warnings(lib, page=page, authors=f"Ana S{chr(0xE1)}nchez") == {}


def test_a_typed_value_is_the_users_and_is_not_checked(lib: Path) -> None:
    from doc_assistant.db.models import DocumentMeta

    doc = _doc(lib, "typed2.pdf", _pages([_STATES, "x"]), **{**_OWN, "year": 2021, "authors": "X"})
    record.write_record(doc, "index", {"references": _refs(30)})
    assert {"year_disagrees", "authors_disagree"} <= set(_ids(record.current_record(doc)))  # type: ignore[arg-type]
    with session_scope() as s:
        s.add(DocumentMeta(document_id=doc, year_override=1998, authors_override="Someone Else"))
    assert not _STATED_IDS & set(_ids(record.current_record(doc)))  # type: ignore[arg-type]


def test_a_record_written_before_version_8_raises_none_of_them(lib: Path) -> None:
    doc = _doc(lib, "old.pdf", _pages([_STATES, "x"]), **{**_OWN, "year": 2021})
    record.write_record(doc, "index", {"references": _refs(30)})
    with session_scope() as s:
        row = s.execute(select(ExtractionRecord).filter_by(document_id=doc)).scalar_one()
        detail = json.loads(row.detail_json)
        del detail["metadata"]["stated"]
        row.detail_json = json.dumps(detail)
    assert not _STATED_IDS & set(_ids(record.current_record(doc)))  # type: ignore[arg-type]
