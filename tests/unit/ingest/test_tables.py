"""Tests for the table splice (Feature 4a, ADR-071): rendering, the in-page splice, the strip of
both block formats, and ``find_tables`` over small PDFs drawn with PyMuPDF.

The finder's own rules are tested in ``test_table_rules.py``.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from doc_assistant.ingest.tables import (
    ExtractedTable,
    extract_tables,
    extract_tables_from_pages,
    find_tables,
    has_spliced_tables,
    render_table_markdown,
    splice_tables,
    strip_spliced_tables,
)
from doc_assistant.ingest.tables_marker import TABLE_BLOCK_RE


def _table(rows: list[list[str]], *, page: int = 1, index: int = 1) -> ExtractedTable:
    return ExtractedTable(page=page, index=index, rows=rows)


def _pages(texts: list[str]) -> str:
    return "".join(f"\n<!-- page:{i} -->\n{t}\n" for i, t in enumerate(texts, start=1))


# ============================================================
# Rendering
# ============================================================


def test_render_basic_table_is_github_markdown() -> None:
    lines = render_table_markdown(
        _table([["h1", "h2"], ["a", "b"], ["c", "d"]], page=3, index=2)
    ).splitlines()
    assert lines[0] == "<!-- table-extracted-by: rules page=3 table=2 -->"
    assert lines[1:] == ["| h1 | h2 |", "| --- | --- |", "| a | b |", "| c | d |"]


def test_render_pads_ragged_rows() -> None:
    assert "| a |  |  |" in render_table_markdown(_table([["h1", "h2", "h3"], ["a"]]))


def test_dims_properties() -> None:
    t = _table([["a", "b", "c"], ["d", "e"]])
    assert (t.n_rows, t.n_cols) == (2, 3)


# ============================================================
# Splice / strip: the table goes on its page, after its caption, and splicing is idempotent
# ============================================================


def test_a_table_is_spliced_on_its_page_after_its_caption() -> None:
    md = _pages(
        ["Intro text.", "Results.\n\nTable 1: Means.\n\nMore text on page two.", "Page three."]
    )
    out = splice_tables(md, [_table([["h1", "h2"], ["a", "b"]], page=2)])
    caption, block, after, three = (
        out.index("Table 1: Means."),
        out.index("<!-- table:rules:page=2:begin -->"),
        out.index("More text on page two."),
        out.index("<!-- page:3 -->"),
    )
    assert caption < block < after < three
    assert "Results." in out and "Page three." in out


def test_the_spliced_block_is_one_the_chunker_keeps_whole() -> None:
    out = splice_tables(_pages(["Table 1: x"]), [_table([["h1", "h2"], ["a", "b"]])])
    blocks = TABLE_BLOCK_RE.findall(out)
    assert len(blocks) == 1 and "| a | b |" in blocks[0]


def test_tables_on_one_page_share_its_block() -> None:
    out = splice_tables(
        _pages(["Table 1: x\n\nTable 2: y"]),
        [_table([["a", "b"], ["1", "2"]], index=1), _table([["c", "d"], ["3", "4"]], index=2)],
    )
    assert out.count(":begin -->") == 1 and "page=1 table=2" in out


def test_a_text_without_page_markers_gets_the_block_at_its_end() -> None:
    out = splice_tables("# Title\n\nBody text.\n", [_table([["h1", "h2"], ["a", "b"]])])
    assert out.index("Body text.") < out.index(":begin -->")


def test_splice_is_idempotent() -> None:
    md = _pages(["Intro.", "Table 1: Means.\n\nText."])
    tables = [_table([["h1", "h2"], ["a", "b"]], page=2)]
    once = splice_tables(md, tables)
    assert splice_tables(once, tables) == once
    assert once.count(":begin -->") == 1


def test_resplice_replaces_old_blocks() -> None:
    md = _pages(["Table 1: x"])
    first = splice_tables(md, [_table([["h1", "h2"], ["a", "b"]])])
    second = splice_tables(first, [_table([["x", "y"], ["1", "2"]])])
    assert second.count(":begin -->") == 1
    assert "| x | y |" in second and "| a | b |" not in second


def test_strip_leaves_the_text_and_no_table() -> None:
    md = _pages(["Intro.", "Table 1: Means.\n\nText."])
    stripped = strip_spliced_tables(
        splice_tables(md, [_table([["h1", "h2"], ["a", "b"]], page=2)])
    )
    assert not has_spliced_tables(stripped)
    assert "Table 1: Means." in stripped and "Text." in stripped and "| a | b |" not in stripped


def test_strip_is_noop_without_block() -> None:
    md = "# Title\n\nNo tables here.\n"
    assert strip_spliced_tables(md) == md


def test_a_block_written_before_adr_071_is_stripped_and_replaced() -> None:
    legacy = (
        _pages(["Body."]).rstrip()
        + "\n\n<!-- tables:pdfplumber:begin -->\n\n## Tables extracted by pdfplumber\n\n"
        + "<!-- table-extracted-by: pdfplumber page=1 table=1 -->\n| a | b |\n| --- | --- |\n"
        + "<!-- tables:pdfplumber:end -->\n"
    )
    assert has_spliced_tables(legacy)
    assert "pdfplumber" not in strip_spliced_tables(legacy)
    out = splice_tables(legacy, [_table([["h1", "h2"], ["x", "y"]])])
    assert "pdfplumber" not in out and "| x | y |" in out


def test_splice_empty_tables_clears_blocks() -> None:
    spliced = splice_tables(_pages(["Table 1: x"]), [_table([["h1", "h2"], ["a", "b"]])])
    cleared = splice_tables(spliced, [])
    assert not has_spliced_tables(cleared) and "Table 1: x" in cleared


# ============================================================
# find_tables over drawn PDFs
# ============================================================


def _ruled_table(
    page: pymupdf.Page, top: float, caption: str | None, rows: list[list[str]]
) -> None:
    """A table ruled across only: a rule above the heads, one under them, one at the foot."""
    x0, x1, xs, step = 72.0, 400.0, (80.0, 200.0, 320.0), 16.0
    y = top
    if caption:
        page.insert_text((x0, y), caption, fontsize=9)
        y += 10
    page.draw_line((x0, y), (x1, y), width=0.8)
    for i, row in enumerate(rows):
        y += step
        for x, cell in zip(xs, row, strict=False):
            page.insert_text((x, y - 4), cell, fontsize=9)
        if i == 0:
            page.draw_line((x0, y), (x1, y), width=0.5)
    page.draw_line((x0, y + 2), (x1, y + 2), width=0.8)


ROWS = [["Model", "Score", "Error"], ["Alpha", "0.91", "0.03"], ["Beta", "0.87", "0.05"]]
#: A column with no head: read only under a caption, or when its page is asked for.
UNHEADED = [["Model", "", "Error"], *ROWS[1:]]


def _pdf(tmp_path: Path, pages: list[tuple[str | None, list[list[str]]] | None]) -> str:
    doc = pymupdf.open()
    for spec in pages:
        page = doc.new_page()
        page.insert_text((72, 60), "Some running text at the top of the page.", fontsize=9)
        if spec is not None:
            _ruled_table(page, 120, spec[0], spec[1])
    path = tmp_path / "t.pdf"
    doc.save(path)
    doc.close()
    return str(path)


def test_find_tables_reads_a_ruled_table_under_its_caption(tmp_path: Path) -> None:
    found = find_tables(_pdf(tmp_path, [("Table 1: Scores of two models.", ROWS)]))
    assert found.pages_read == [1]
    assert [t.rows for t in found.tables] == [ROWS]
    assert (found.tables[0].page, found.tables[0].index) == (1, 1)
    assert found.uncertain == [] and found.captions_without_table == []


def test_without_a_caption_only_a_table_headed_in_every_column_is_read(tmp_path: Path) -> None:
    found = find_tables(_pdf(tmp_path, [(None, UNHEADED), (None, ROWS)]))
    assert found.pages_read == [2] and [t.rows for t in found.tables] == [ROWS]


def test_listed_pages_are_read_with_or_without_a_caption(tmp_path: Path) -> None:
    path = _pdf(tmp_path, [(None, UNHEADED), ("Table 2: Again.", ROWS)])
    assert [t.page for t in extract_tables_from_pages(path, [1])] == [1]
    assert extract_tables_from_pages(path, []) == []
    assert [t.page for t in extract_tables(path)] == [2]


def test_a_caption_with_no_table_is_reported(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Table 4: Measured in the appendix.", fontsize=9)
    path = tmp_path / "c.pdf"
    doc.save(path)
    doc.close()
    found = find_tables(str(path))
    assert found.tables == []
    assert found.captions_without_table == [
        {"page": 1, "caption": "Table 4: Measured in the appendix."}
    ]


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_a_table_on_a_page_saved_turned_is_read_like_the_upright_one(
    tmp_path: Path, turn: int
) -> None:
    """KI-119. The page is drawn sideways and stored with a turn, so it shows upright."""
    upright = _pdf(tmp_path, [("Table 1: Results.", [["Model", "Score"], ["Alpha", "0.91"]])])
    expected = find_tables(upright).tables
    turned = tmp_path / "turned.pdf"
    with pymupdf.open(upright) as source, pymupdf.open() as doc:
        width, height = source[0].rect.width, source[0].rect.height
        size = (height, width) if turn in (90, 270) else (width, height)
        page = doc.new_page(width=size[0], height=size[1])
        page.show_pdf_page(page.rect, source, 0, rotate=turn)
        page.set_rotation(turn)
        doc.save(turned)
    with pymupdf.open(turned) as doc:
        assert doc[0].rotation == turn and doc[0].rect.width == width  # shown as the upright one
    assert expected and find_tables(str(turned)).tables == expected


@pytest.mark.parametrize("caption", ["Supplementary Table 6. Tests", "TABLE II"])
def test_the_grid_follows_every_caption_the_finder_knows(caption: str) -> None:
    text = _pages([f"Before.\n\n{caption}\n\nAfter."])
    spliced = splice_tables(text, [_table([["a", "b"], ["1", "2"]])])
    assert spliced.index(caption) < spliced.index("| a | b |") < spliced.index("After.")
