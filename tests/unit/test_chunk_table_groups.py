"""ADR-072: a framed table longer than a passage is cut into row groups.

Each group repeats the caption and the header row and takes whole rows up to the passage size; a
row longer than a passage is a group of its own. Spans point into the cached text: a group's runs
from its first row to its last, and a piece inside a group gets an offset only where its text sits
in the cache there.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from doc_assistant import config
from doc_assistant.ingest import build_parent_child_chunks

CAPTION = "Table 3. Values per site."
HEADER = "| Site | Mass | Notes |"
SEPARATOR = "| --- | --- | --- |"


def _framed(rows: list[str], index: int = 1) -> str:
    return "\n".join(
        [
            f"<!-- table:docx:table={index}:begin -->",
            f"<!-- table-extracted-by: docx table={index} -->",
            HEADER,
            SEPARATOR,
            *rows,
            f"<!-- table:docx:table={index}:end -->",
        ]
    )


def _document(rows: list[str]) -> str:
    return f"Some prose before.\n\n{CAPTION}\n{_framed(rows)}\n\nProse after the table."


def _row(n: int, notes: str = "") -> str:
    return f"| site {n} | {n * 7}.25 | {notes or f'note {n}'} |"


def _parents(text: str) -> list[tuple[str, int | None, int | None]]:
    """Each distinct parent with its stored span, in document order."""
    seen: dict[str, tuple[int | None, int | None]] = {}
    for chunk in build_parent_child_chunks(text, {"filename": "t.docx"}):
        meta = chunk.metadata
        span = (meta.get("parent_char_start"), meta.get("parent_char_end"))
        seen.setdefault(meta["parent_text"], span)
    return [(p, s, e) for p, (s, e) in seen.items()]


def _groups(text: str) -> list[tuple[str, int | None, int | None]]:
    return [p for p in _parents(text) if "| site " in p[0]]


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_a_table_that_fits_a_passage_stays_one_parent() -> None:
    text = _document([_row(n) for n in range(5)])
    groups = _groups(text)
    assert len(groups) == 1
    assert groups[0][0].startswith(CAPTION) and groups[0][0].endswith(":end -->")


def test_a_long_table_is_cut_into_groups_that_fit_each_with_caption_and_header() -> None:
    rows = [_row(n) for n in range(3 * config.PARENT_CHUNK_SIZE // 30)]
    groups = _groups(_document(rows))
    assert len(groups) >= 3
    for text, _, _ in groups:
        assert len(text) <= config.PARENT_CHUNK_SIZE
        assert text.startswith(CAPTION)
        assert f"{HEADER}\n{SEPARATOR}\n" in text
        assert text.endswith("<!-- table:docx:table=1:end -->")
    placed = [row for row in rows if sum(row in g[0] for g in groups) == 1]
    assert placed == rows  # every row once, in order across the groups
    order = [next(i for i, g in enumerate(groups) if row in g[0]) for row in rows]
    assert order == sorted(order)


def test_a_row_longer_than_a_passage_is_kept_whole_in_a_group_of_its_own() -> None:
    long_note = "word " * (config.PARENT_CHUNK_SIZE // 5 + 50)
    rows = [_row(n) for n in range(40)]
    rows += [_row(99, long_note.strip())] + [_row(n) for n in range(40, 80)]
    groups = _groups(_document(rows))
    holding = [g[0] for g in groups if "| site 99 |" in g[0]]
    assert len(holding) == 1
    assert rows[40] in holding[0]
    assert "| site 39 |" not in holding[0] and "| site 40 |" not in holding[0]


def test_each_group_points_at_its_own_rows_in_the_cached_text() -> None:
    rows = [_row(n) for n in range(3 * config.PARENT_CHUNK_SIZE // 30)]
    text = _document(rows)
    groups = _groups(text)
    for n, (group, start, end) in enumerate(groups):
        assert start is not None and end is not None
        window = text[start:end]
        body = [line for line in group.split("\n") if line.startswith("| site ")]
        assert window.endswith(body[-1])
        if n == 0:
            assert window.startswith(CAPTION)
        else:
            assert window.startswith(body[0])


def test_a_piece_inside_a_group_gets_an_offset_only_where_its_text_is() -> None:
    rows = [_row(n) for n in range(3 * config.PARENT_CHUNK_SIZE // 30)]
    text = _document(rows)
    chunks = build_parent_child_chunks(text, {"filename": "t.docx"})
    table_pieces = [c for c in chunks if "| site " in c.metadata["parent_text"]]
    located = [c for c in table_pieces if "char_start" in c.metadata]
    assert located, "most pieces of the table should be locatable"
    for c in located:
        start, end = c.metadata["char_start"], c.metadata["char_end"]
        assert start >= c.metadata["parent_char_start"] and end <= c.metadata["parent_char_end"]
        assert _squash(c.page_content) in _squash(text[start:end])


def test_a_framed_block_without_a_header_row_stays_whole() -> None:
    lines = [f"line {n} " + "x" * 40 for n in range(3 * config.PARENT_CHUNK_SIZE // 40)]
    frame = ("<!-- table:docx:table=1:begin -->", "<!-- table:docx:table=1:end -->")
    block = "\n".join([frame[0], *lines, frame[1]])
    parents = _parents(f"Intro.\n\n{block}\n\nAfter.")
    holding = [p for p, _, _ in parents if "line 0 " in p]
    assert len(holding) == 1 and lines[-1] in holding[0]


@pytest.mark.parametrize(("cols", "framed"), [(3, True), (2, False)])
def test_a_docx_table_with_a_long_cell_is_a_grid_only_when_three_columns_wide(
    tmp_path: Path, cols: int, framed: bool
) -> None:
    """ADR-072 point 3: a label beside a paragraph stays text; a wider table keeps its columns."""
    from docx import Document as DocxDocument

    from doc_assistant.extractors import extract_docx

    doc = DocxDocument()
    grid = doc.add_table(rows=3, cols=cols)
    for r in range(3):
        for c in range(cols):
            grid.cell(r, c).text = f"r{r}c{c}"
    grid.cell(1, cols - 1).text = "A paragraph of guidance. " * 30  # over 500 characters
    doc.save(str(tmp_path / "t.docx"))

    md = extract_docx(tmp_path / "t.docx")
    assert ("table-extracted-by: docx" in md) is framed
    assert "A paragraph of guidance." in md
