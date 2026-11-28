"""ADR-068: a PDF's passage text read as the page shows it, and what the reading leaves out.

Pure rules first (hyphens, running lines, figure text), then the whole reading on PDFs built inside
the test, so CI runs every case without a private file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from doc_assistant.ingest import cache, reading


def _md(pages: list[str]) -> str:
    """Markdown shaped as `extract_pdf_pymupdf` writes it: a marker line, then the page."""
    return "\n".join(f"\n<!-- page:{i} -->\n\n{text}\n" for i, text in enumerate(pages, 1))


def _pdf(path: Path, pages: list[str]) -> Path:
    import pymupdf

    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    for text in pages:
        page = doc.new_page()  # type: ignore[no-untyped-call]
        y = 72.0
        for line in text.split("\n"):
            page.insert_text((72, y), line, fontsize=11)
            y += 14
    doc.save(str(path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return path


# --- hyphens (point 1) ------------------------------------------------------------------------ #


def test_a_line_end_hyphen_comes_back_where_the_document_spells_the_compound_with_one() -> None:
    page = "a simple, positionwise fully connected layer"
    layer = "a simple, position-\nwise fully connected layer"
    text, kept = reading.keep_line_end_hyphens(page, layer, {"position-wise"})
    assert text == "a simple, position-wise fully connected layer"
    assert kept == ["position-wise"]


def test_a_break_the_document_gives_no_evidence_for_stays_joined() -> None:
    page = "the pretrained model"
    text, kept = reading.keep_line_end_hyphens(page, "the pre-\ntrained model", set())
    assert (text, kept) == (page, [])


def test_a_word_the_page_also_shows_closed_is_left_alone() -> None:
    # Two `multihead` on the page, one break: the other was printed closed, so neither changes.
    page = "multihead attention, and multihead again"
    layer = "multi-\nhead attention, and multihead again"
    text, kept = reading.keep_line_end_hyphens(page, layer, {"multi-head"})
    assert (text, kept) == (page, [])


def test_the_first_half_of_a_longer_compound_is_restored() -> None:
    page = "BLEU on the WMT 2014 Englishto-German task"
    layer = "BLEU on the WMT 2014 English-\nto-German task"
    text, _ = reading.keep_line_end_hyphens(page, layer, {"english-to"})
    assert "English-to-German" in text


# --- running lines (point 3) ------------------------------------------------------------------ #


_WORDS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"]


def _iclr(n: int) -> list[str]:
    """Each page's body differs by more than its digits, which the rule folds away."""
    return [
        f"Published as a conference paper at ICLR 2015\n\n{w} text.\n\n{i}"
        for i, w in enumerate(_WORDS[:n], 1)
    ]


def test_a_running_header_leaves_every_page_but_the_first_and_is_recorded() -> None:
    record = {"running_lines": []}
    head, pages = reading._split(_md(_iclr(5)))
    out = reading._take_out_running_lines(pages, record)
    texts = [t for _, _, t in out]
    assert "Published as a conference paper" in texts[0]
    assert all("Published as a conference paper" not in t for t in texts[1:])
    assert all(f"{w} text." in t for w, t in zip(_WORDS, texts, strict=False))
    assert record["running_lines"] == [
        {"line": "Published as a conference paper at ICLR 2015", "pages": [2, 3, 4, 5]}
    ]
    assert head == chr(10)  # what precedes the first page marker is put back as it was


def test_a_table_header_repeated_over_pages_is_not_a_running_line() -> None:
    pages = [f"| Model | BLEU |\n|---|---|\n| a | {i} |" for i in range(5)]
    _, split = reading._split(_md(pages))
    assert reading._take_out_running_lines(split, {"running_lines": []}) == split


def test_a_caption_label_on_its_own_line_is_not_a_running_line() -> None:
    pages = [f"{w} text.\n\nFigure {i}." for i, w in enumerate(_WORDS[:5], 1)]
    _, split = reading._split(_md(pages))
    assert reading._take_out_running_lines(split, {"running_lines": []}) == split


def test_two_pages_never_make_a_running_line() -> None:
    _, split = reading._split(_md(_iclr(2)))
    assert reading._take_out_running_lines(split, {"running_lines": []}) == split


# --- figure text (point 2) -------------------------------------------------------------------- #


def test_figure_text_leaves_the_passage_and_is_kept_in_the_record() -> None:
    block = (
        "**----- Start of picture text -----**<br>\n0 0 1 2 3<br>test error (%)<br>"
        "**----- End of picture text -----**<br>"
    )
    _, split = reading._split(_md([f"Intro text.\n\n{block}\n\nFigure 1. Training error."]))
    record: dict = {"figure_texts": []}
    ((_, _, text),) = reading._take_out_figure_text(split, record)
    assert "picture text" not in text and "test error (%)" not in text
    assert "Intro text." in text and "Figure 1. Training error." in text
    assert record["figure_texts"] == [{"page": 1, "text": block}]


# --- the whole reading, on real PDFs ---------------------------------------------------------- #


def test_a_page_repeating_the_one_before_is_read_again_from_the_pdf(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", ["Alpha page one", "Bravo page two", "Charlie page three"])
    markdown = _md(["Alpha page one", "Bravo page two", "Bravo page two"])
    text, record = reading.read_as_the_page_shows(pdf, markdown)
    assert record["pages_read_again"] == [3]
    assert "Charlie page three" in text
    assert record["error"] is None


def test_the_reading_keeps_hyphens_from_the_pdfs_own_layer(tmp_path: Path) -> None:
    pdf = _pdf(
        tmp_path / "a.pdf",
        ["The layer is position-wise here.\nA simple position-\nwise network."],
    )
    markdown = _md(["The layer is position-wise here.\nA simple positionwise network."])
    text, record = reading.read_as_the_page_shows(pdf, markdown)
    assert "A simple position-wise network." in text
    assert record["hyphens_kept"] == [{"page": 1, "word": "position-wise"}]


def test_text_with_no_page_markers_is_returned_as_it_is(tmp_path: Path) -> None:
    text, record = reading.read_as_the_page_shows(tmp_path / "missing.pdf", "plain text")
    assert text == "plain text"
    assert record["error"] is None


def test_a_reading_that_fails_returns_the_text_and_records_why(tmp_path: Path) -> None:
    markdown = _md(["one", "two"])
    text, record = reading.read_as_the_page_shows(tmp_path / "missing.pdf", markdown)
    assert text == markdown
    assert record["error"] and "missing.pdf" in record["error"]


def test_the_summary_counts_each_change_and_reads_no_sidecar_as_not_recorded() -> None:
    assert reading.summary(None)["recorded"] is False
    s = reading.summary(
        {
            "hyphens_kept": [{"page": 1, "word": "b-c"}, {"page": 2, "word": "a-b"}],
            "pages_read_again": [4],
            "figure_texts": [{"page": 1, "text": "x"}],
            "running_lines": [{"line": "Head", "pages": [2, 3, 4]}],
            "error": None,
        }
    )
    assert (s["hyphens_kept"], s["figure_texts"], s["running_lines"]) == (2, 1, 1)
    assert s["running_line_removals"] == 3 and s["pages_read_again"] == [4]
    assert s["examples"] == {"hyphens_kept": ["a-b", "b-c"], "running_lines": ["Head"]}


# --- the cache ------------------------------------------------------------------------------- #


def test_a_change_to_the_reading_moves_the_pdf_fingerprint_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def clear() -> None:
        cache._table_fingerprint.cache_clear()
        cache.extraction_fingerprint.cache_clear()  # type: ignore[attr-defined]

    clear()
    pdf, epub = cache.extraction_fingerprint(".pdf"), cache.extraction_fingerprint(".epub")
    monkeypatch.setattr(reading, "RUNNING_MIN_PAGES", 4)
    clear()
    try:
        assert cache.extraction_fingerprint(".pdf") != pdf
        assert cache.extraction_fingerprint(".epub") == epub
    finally:
        monkeypatch.undo()
        clear()


def test_the_cache_writes_the_reading_record_beside_the_text(tmp_path: Path) -> None:
    cached = tmp_path / "a.md"
    pdf = _pdf(tmp_path / "a.pdf", ["Alpha", "Bravo", "Charlie"])
    out = cache._read_as_the_page_shows(pdf, cached, _md(["Alpha", "Bravo", "Bravo"]))
    assert "Charlie" in out
    record = cache.read_reading_record(cached)
    assert record is not None and record["pages_read_again"] == [3]
    assert cache.reading_record_path(cached).name == "a.md.reading.json"
