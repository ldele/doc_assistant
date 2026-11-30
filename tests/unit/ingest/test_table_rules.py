"""The table finder's rules (ADR-071), each on a small page drawn with PyMuPDF.

One test per rule and per fault the measurements found: a chart's legend, a list inside a cell,
a caption wider than the rules, running text between a page rule and a table, a box inside a
box, a line of running text inside a table, a sentence that starts with *Table N*.
"""

from __future__ import annotations

import pymupdf
import pytest

from doc_assistant.ingest import table_rules

X0, X1 = 72.0, 400.0
COLS = (80.0, 200.0, 320.0)


def _row(page: pymupdf.Page, y: float, cells: list[str], xs: tuple[float, ...] = COLS) -> None:
    for x, cell in zip(xs, cells, strict=False):
        page.insert_text((x, y), cell, fontsize=9)


def _rule(page: pymupdf.Page, y: float, x0: float = X0, x1: float = X1) -> None:
    page.draw_line((x0, y), (x1, y), width=0.6)


def _table(page: pymupdf.Page, top: float, rows: list[list[str]]) -> float:
    """Rules above, under the heads and at the foot; returns the foot's y."""
    _rule(page, top)
    y = top
    for i, row in enumerate(rows):
        y += 16
        _row(page, y - 4, row)
        if i == 0:
            _rule(page, y)
    _rule(page, y + 2)
    return y + 2


@pytest.fixture
def page() -> pymupdf.Page:
    doc = pymupdf.open()
    return doc.new_page()


def test_a_table_ruled_across_only_is_found_with_its_rows(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    _table(
        page,
        110,
        [["Model", "Score", "Error"], ["Alpha", "0.91", "0.03"], ["Beta", "0.87", "0.05"]],
    )
    found = table_rules.find_on_page(page)
    assert found.read and len(found.tables) == 1
    assert found.tables[0].rows == [
        ["Model", "Score", "Error"],
        ["Alpha", "0.91", "0.03"],
        ["Beta", "0.87", "0.05"],
    ]


def test_a_chart_between_rules_is_not_a_table(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    _rule(page, 110)
    for i in range(10):  # a plotted line, drawn as short slanted strokes
        page.draw_line((90 + 20 * i, 200 - 7 * i), (110 + 20 * i, 193 - 7 * i), width=0.5)
    _row(page, 130, ["legend", "a", "b"])
    _rule(page, 220)
    assert table_rules.find_on_page(page).tables == []


def test_a_list_inside_a_cell_stays_one_cell(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 2: Orders.", fontsize=9)
    _table(page, 110, [["Task", "Orders", "Perplexity"], ["(1, 2, 3)", "1", "225"]])
    rows = table_rules.find_on_page(page).tables[0].rows
    assert rows[1] == ["(1, 2, 3)", "1", "225"]


def test_two_neighbouring_numbers_are_two_cells() -> None:
    words = [(80, 100, 95, 109, "12"), (98, 100, 113, 109, "34")]
    assert [c[2] for c in table_rules._split_cells(words, [])] == ["12", "34"]


def test_a_caption_wider_than_the_rules_separates_two_tables(page: pymupdf.Page) -> None:
    foot = _table(page, 100, [["A", "B", "C"], ["1", "2", "3"]])
    page.insert_text(
        (40, foot + 20), "Table 2: A caption that runs past the table's rules.", fontsize=9
    )
    _table(page, foot + 30, [["D", "E", "F"], ["4", "5", "6"]])
    page.insert_text((X0, 90), "Table 1: First.", fontsize=9)
    assert len(table_rules.find_on_page(page).tables) == 2


def test_running_text_between_a_page_rule_and_a_table_is_not_taken_in(page: pymupdf.Page) -> None:
    _rule(page, 60)  # the page's header rule, as wide as the table
    for i in range(4):
        page.insert_text(
            (X0, 80 + 12 * i),
            "This is a line of the paper's running text, set across the page.",
            fontsize=9,
        )
    page.insert_text((X0, 150), "Table 1: Results.", fontsize=9)
    _table(page, 160, [["Model", "Score", "Error"], ["Alpha", "0.91", "0.03"]])
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    assert all("running text" not in " ".join(r) for r in found.tables[0].rows)


def test_a_box_inside_another_box_is_the_same_table_once(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    _rule(page, 110)
    _row(page, 122, ["Model", "Train", "Test"])
    _rule(page, 126, 190, 400)  # a rule under a spanning head, narrower than the table…
    _row(page, 138, ["", "a", "b"])
    _rule(page, 142)
    _row(page, 154, ["Alpha", "0.91", "0.03"])
    _rule(page, 158, 190, 400)  # …pairing with another of the same width
    _rule(page, 160)
    assert len(table_rules.find_on_page(page).tables) == 1


def test_a_table_holding_a_line_of_running_text_is_uncertain() -> None:
    long = "This sentence is running text that a box took in by mistake, far too long for a cell."
    assert table_rules.checks([["A", "B"], [long, ""], ["1", "2"]]) == ["running text inside"]
    assert table_rules.checks([["Item", "Coding"], ["Grade", long]]) == []  # a table of sentences
    assert table_rules.checks([["A", "B"], ["Table 2: Next.", ""]]) == ["a caption inside"]


@pytest.mark.parametrize(
    ("line", "caption"),
    [
        ("Table 1: Results.", True),
        ("Table 2 Sociodemographic characteristics", True),
        ("Table 1 | Overview of the parameters", True),
        ("TABLE I. Assumptions regarding", True),
        ("Appendix 1—table 3. Simple effects", True),
        ("Key resources table", True),
        ("Table S2. Supplementary", True),
        ("Table 13 reports the paired bootstrap", False),
        ("Table I shows the results", False),
        ("Tables 2 and 3 list", False),
    ],
)
def test_what_reads_as_a_table_caption(line: str, caption: bool) -> None:
    assert bool(table_rules._TABLE_CAPTION.match(line)) is caption


def test_a_page_naming_a_table_only_in_a_sentence_is_not_read(page: pymupdf.Page) -> None:
    page.insert_text((X0, 80), "Table 3 shows the results of the second run.", fontsize=9)
    _table(page, 100, [["A", "B", "C"], ["1", "2", "3"]])
    found = table_rules.find_on_page(page)
    assert not found.read and found.tables == []
    assert table_rules.find_on_page(page, gated=False).tables != []


def test_a_cell_set_on_two_lines_is_one_cell(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Coding.", fontsize=9)
    _rule(page, 110)
    _row(page, 124, ["Item", "Coding", "Note"])
    _rule(page, 128)
    _row(page, 142, ["Grade", "reference grade 10", "a"])
    _row(page, 152, ["", "indicators for 11", ""])  # the cell's second line, tightly set
    _row(page, 170, ["Sex", "0 = male", "b"])
    _row(page, 188, ["Age", "in years", "c"])
    _rule(page, 194)
    rows = table_rules.find_on_page(page).tables[0].rows
    assert ["Grade", "reference grade 10 indicators for 11", "a"] in rows
    assert len(rows) == 4


def test_a_page_with_no_rules_has_no_table(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    _row(page, 120, ["Model", "Score", "Error"])
    found = table_rules.find_on_page(page)
    assert found.read and found.tables == []
    assert found.captions_without_table == ["Table 1: Results."]
