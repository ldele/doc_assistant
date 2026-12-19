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
    assert kept == [("position-wise", "spelled")]


def test_a_break_the_document_gives_no_evidence_for_stays_joined() -> None:
    page = "the pretrained model"
    text, kept = reading.keep_line_end_hyphens(page, "the pre-\ntrained model", set())
    assert (text, kept) == (page, [])


def test_a_hyphen_is_kept_when_both_halves_are_words_and_the_closed_form_never_occurs() -> None:
    # The amendment of 2026-12-08: no `time-restricted` inside a line, but `time` and
    # `restricted` are words of the document and `timerestricted` is not.
    layers = ["a time-\nrestricted diet", "the time it took", "restricted access"]
    words = reading.document_words(layers)
    text, kept = reading.keep_line_end_hyphens("a timerestricted diet", layers[0], set(), words)
    assert text == "a time-restricted diet"
    assert kept == [("time-restricted", "words")]


def test_a_break_whose_closed_form_the_document_writes_stays_joined() -> None:
    # `framework` printed closed on another page: the break at `frame-` is typesetting.
    layers = ["our frame-\nwork is", "the framework, the frame and the work"]
    words = reading.document_words(layers)
    text, kept = reading.keep_line_end_hyphens("our framework is", layers[0], set(), words)
    assert (text, kept) == ("our framework is", [])


def test_a_half_the_document_never_uses_alone_gives_no_evidence() -> None:
    # `whitney` occurs only inside the break: no word evidence, so the reader's join stands.
    layers = ["a Mann-\nWhitney test", "Mann said"]
    words = reading.document_words(layers)
    text, kept = reading.keep_line_end_hyphens("a MannWhitney test", layers[0], set(), words)
    assert (text, kept) == ("a MannWhitney test", [])


def test_a_drawn_hyphen_followed_by_a_soft_hyphen_is_still_a_break() -> None:
    layer = "visual processing-\u00ad\nrelated neurons"
    text, kept = reading.keep_line_end_hyphens(
        "visual processingrelated neurons", layer, {"processing-related"}
    )
    assert text == "visual processing-related neurons"
    assert kept == [("processing-related", "spelled")]


def test_a_soft_hyphen_alone_is_a_typesetting_break_and_stays_joined() -> None:
    layer = "visual process\u00ad\ning of neurons"
    text, kept = reading.keep_line_end_hyphens(
        "visual processing of neurons", layer, {"process-ing"}
    )
    assert (text, kept) == ("visual processing of neurons", [])


def test_the_hyphen_pass_reads_ligatures_as_letters() -> None:
    # The layer writes `speci\ufb01c` with the ligature; the markdown writes `specific`.
    layer = "a region-\nspeci\ufb01c rule".translate(reading._LIGATURES)
    assert layer == "a region-\nspecific rule"
    text, kept = reading.keep_line_end_hyphens("a regionspecific rule", layer, {"region-specific"})
    assert (text, kept) == ("a region-specific rule", [("region-specific", "spelled")])


def test_document_words_leave_out_the_halves_of_a_break() -> None:
    words = reading.document_words(["a pre-\ntrained model", "naïve Bayes, 3 runs"])
    assert words["pre"] == words["trained"] == words["pretrained"] == 0
    assert words["model"] == words["naïve"] == words["runs"] == 1
    assert reading.document_words([]) == {}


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
    assert record["hyphens_kept"] == [{"page": 1, "word": "position-wise", "by": "spelled"}]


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
            "hyphens_kept": [
                {"page": 1, "word": "b-c", "by": "words"},
                {"page": 2, "word": "a-b", "by": "spelled"},
            ],
            "pages_read_again": [4],
            "figure_texts": [{"page": 1, "text": "x"}],
            "running_lines": [{"line": "Head", "pages": [2, 3, 4]}],
            "error": None,
        }
    )
    assert (s["hyphens_kept"], s["figure_texts"], s["running_lines"]) == (2, 1, 1)
    assert s["hyphens_from_words"] == 1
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
