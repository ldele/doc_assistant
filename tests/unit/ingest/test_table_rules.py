"""The table finder's rules (ADR-071), each on a small page drawn with PyMuPDF.

One test per rule and per fault the measurements found: a chart's legend, a list inside a cell,
a caption wider than the rules, running text between a page rule and a table, a box inside a
box, a line of running text inside a table, a sentence that starts with *Table N*.
"""

from __future__ import annotations

import struct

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
    _table(page, 100, [["A", "", "C"], ["1", "2", "3"]])  # a head missing: it needs a caption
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


def _coding_table(
    page: pymupdf.Page, baselines: list[tuple[float, list[str]]], heads: float = 124
) -> list[list[str]]:
    page.insert_text((X0, 100), "Table 1: Coding.", fontsize=9)
    _rule(page, 110)
    _row(page, heads, ["Item", "Coding", "Note"])
    _rule(page, heads + 3)
    for y, cells in baselines:
        _row(page, y, cells)
    _rule(page, baselines[-1][0] + 6)
    return table_rules.find_on_page(page).tables[0].rows


def test_a_cell_on_two_lines_in_rows_padded_only_a_little_is_one_cell(page: pymupdf.Page) -> None:
    # Rows 17 points apart, a cell's second line 15 under its first (V04's Table 3 has 14.7 and
    # 12.5): the gaps differ by under 1.8 times, so they do not split in two, but the second
    # line sits closer than any row.
    rows = _coding_table(
        page,
        [
            (142, ["Grade", "reference grade 10", "a"]),
            (157, ["", "indicators for 11", ""]),
            (174, ["Sex", "0 = male", "b"]),
            (189, ["", "1 = female", ""]),
            (206, ["Age", "in years", "c"]),
            (223, ["Weight", "in kg", "d"]),
        ],
    )
    assert rows == [
        ["Item", "Coding", "Note"],
        ["Grade", "reference grade 10 indicators for 11", "a"],
        ["Sex", "0 = male 1 = female", "b"],
        ["Age", "in years", "c"],
        ["Weight", "in kg", "d"],
    ]


def test_a_row_with_an_empty_cell_set_like_the_others_stays_a_row(page: pymupdf.Page) -> None:
    rows = _coding_table(
        page,
        [
            (142, ["Grade", "reference", "a"]),
            (157, ["Sex", "0 = male", ""]),  # a value left blank, at the table's row pitch
            (172, ["Age", "in years", "c"]),
            (187, ["Weight", "in kg", "d"]),
        ],
        heads=127,  # every line 15 points apart, the heads included
    )
    assert ["Sex", "0 = male", ""] in rows
    assert len(rows) == 5


def test_a_short_line_between_two_rows_does_not_bring_the_next_row_up(page: pymupdf.Page) -> None:
    # A formula's exponent set between two rows: the row under it is far from the row above,
    # but close to the exponent, and fills a column the exponent leaves empty.
    page.insert_text((X0, 100), "Table 1: Fits.", fontsize=9)
    _rule(page, 110)
    _row(page, 124, ["Quantity", "Fit", "Scale"])
    _rule(page, 128)
    _row(page, 142, ["N", "0.73", "params"])
    _row(page, 160, ["B", "0.24 x B*", "tokens"])
    page.insert_text((COLS[1] + 30, 166), "1/a", fontsize=6)
    _row(page, 178, ["S", "", "steps"])
    _row(page, 196, ["D", "0.27", "tokens"])
    _rule(page, 202)
    rows = table_rules.find_on_page(page).tables[0].rows
    assert ["S", "", "steps"] in rows
    assert len(rows) == 5


def test_a_link_under_the_table_is_not_taken_in_down_to_the_page_footer_rule(
    page: pymupdf.Page,
) -> None:
    # PLOS sets the table's own DOI link under its foot rule, and the page's footer rule, the
    # same width, lies further down: the stretch between the two holds no row.
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    foot = _table(page, 110, [["Model", "Score", "Error"], ["Alpha", "0.91", "0.03"]])
    page.insert_text(
        (X0, foot + 12), "https://doi.org/10.1371/journal.pone.0000000.t001", fontsize=8
    )
    _rule(page, foot + 60)
    page.insert_text(
        (X0, foot + 72), "Journal | https://doi.org/10.1371/journal.pone.0000000", fontsize=8
    )
    rows = table_rules.find_on_page(page).tables[0].rows
    assert rows == [["Model", "Score", "Error"], ["Alpha", "0.91", "0.03"]]


def test_a_one_cell_row_filling_its_ruled_stretch_is_not_a_note_under_the_foot() -> None:
    # Rules every 15 points; a group's label alone in the last stretch fills it. A link under a
    # table's foot rule, with the page's footer rule 50 points down, does not.
    label = table_rules._visual_lines([(80, 130, 190, 139, "Level of consciousness")])
    rules = [(100.0, X0, X1), (115.0, X0, X1), (130.0 - 2, X0, X1), (141.0, X0, X1)]
    assert not table_rules._foot_holds_no_row(label, rules, [])
    link = table_rules._visual_lines([(80, 130, 300, 139, "https://doi.org/10.1371/x.t001")])
    rules = [(100.0, X0, X1), (115.0, X0, X1), (128.0, X0, X1), (190.0, X0, X1)]
    assert table_rules._foot_holds_no_row(link, rules, [])


def test_a_number_set_under_a_number_is_a_new_row(page: pymupdf.Page) -> None:
    # Closer than the other rows, and filling fewer columns, but a value under a value: two
    # rows (a label spanning both sits on the first).
    rows = _coding_table(
        page,
        [
            (142, ["Angles", "0.77", "0.62"]),
            (157, ["", "0.70", "0.65"]),
            (174, ["Coordinates", "0.48", "0.57"]),
            (191, ["Tracks", "0.51", "0.49"]),
            (208, ["Points", "0.33", "0.35"]),
        ],
    )
    assert ["", "0.70", "0.65"] in rows
    assert len(rows) == 6


def test_a_page_with_no_rules_has_no_table(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    _row(page, 120, ["Model", "Score", "Error"])
    found = table_rules.find_on_page(page)
    assert found.read and found.tables == []
    assert found.captions_without_table == ["Table 1: Results."]


# --- a caption tied to its table ------------------------------------------------------------ #


def test_a_caption_set_on_several_lines_owns_the_table_under_it(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results of the first run, held out.", fontsize=9)
    for i in range(1, 6):  # the caption runs on, tightly set, down to the table
        page.insert_text((X0, 100 + 11 * i), f"Line {i} of the caption goes on here.", fontsize=9)
    _table(page, 163, ROWS)
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    assert found.captions_without_table == []


def test_a_caption_ends_at_the_rule_over_its_table(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    _rule(page, 104)  # the rows below sit as close as the caption's own lines would
    for i, row in enumerate(ROWS):
        _row(page, 113 + 11 * i, row)
    _rule(page, 140)
    (caption,) = table_rules._captions(table_rules._read(page))
    assert len(caption[4]) == 1


def test_a_far_sentence_does_not_take_the_box_of_the_caption_beside_it(
    page: pymupdf.Page,
) -> None:
    page.insert_text((X0, 200), "Table 1.", fontsize=9)  # a sentence end at a line start
    for i in range(1, 7):
        page.insert_text((X0, 200 + 11 * i), "Running text of the next paragraph.", fontsize=9)
    foot = _table(page, 290, ROWS)
    page.insert_text((X0, foot + 14), "Table 1: Results.", fontsize=9)
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    assert found.captions_without_table == ["Table 1."]


# --- a table carried over from the page before -------------------------------------------- #

ROWS = [["Model", "Score", "Error"], ["Alpha", "0.91", "0.03"], ["Beta", "0.87", "0.05"]]
#: The same with a column that has no head: read only under a caption, or as a table carried on.
CARRIED = [["Model", "", "Error"], *ROWS[1:]]


def _pages() -> tuple[pymupdf.Document, pymupdf.Page, pymupdf.Page]:
    """Two blank pages; the document is returned so it outlives them, and both pages are made
    before either is drawn on (a new page invalidates the page objects taken before it)."""
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    return doc, doc[0], doc[1]


def _two_pages() -> tuple[pymupdf.Document, pymupdf.Page, pymupdf.Page]:
    doc, first, second = _pages()
    first.insert_text((X0, 600), "Table 1: Results.", fontsize=9)
    _table(first, 610, ROWS)
    return doc, first, second


def test_a_table_carried_onto_a_page_with_no_caption_is_read() -> None:
    _doc, first, second = _two_pages()
    second.insert_text((X0, 50), "Research article", fontsize=8)  # running head
    second.insert_text((X0, 64), "Continued", fontsize=8)
    _table(second, 72, CARRIED)
    assert not table_rules.find_on_page(second).read
    found = table_rules.find_on_page(second, previous=first)
    assert found.read and len(found.tables) == 1


def test_a_table_under_a_heading_and_a_paragraph_is_not_a_continuation() -> None:
    _doc, first, second = _two_pages()
    second.insert_text((X0, 60), "C.2 Notation", fontsize=11)
    second.insert_text(
        (X0, 80), "This part lists the notation of the paper, grouped by theme.", fontsize=9
    )
    _table(second, 100, CARRIED)
    assert not table_rules.find_on_page(second, previous=first).read


def test_a_table_with_other_edges_than_the_page_before_is_not_a_continuation() -> None:
    _doc, first, second = _two_pages()
    _rule(second, 72, 150, 560)
    y = 72
    for i, row in enumerate(CARRIED):
        y += 16
        _row(second, y - 4, row, (160.0, 300.0, 440.0))
        if i == 0:
            _rule(second, y, 150, 560)
    _rule(second, y + 2, 150, 560)
    assert not table_rules.find_on_page(second, previous=first).read


def test_header_rules_of_a_table_running_off_the_page_before_count() -> None:
    _doc, first, second = _pages()
    _rule(first, 72)
    _row(first, 84, ROWS[0])
    _rule(first, 88)  # no foot rule: the table runs on
    for k in range(5):
        _row(first, 104 + 16 * k, ROWS[1 + k % 2])
    _table(second, 72, CARRIED)
    assert table_rules.find_on_page(second, previous=first).read


# --- a table with no rule at its foot ------------------------------------------------------ #


def _open_table(page: pymupdf.Page, top: float, rows: list[list[str]]) -> float:
    """Rules above and under the heads only; returns the last row's baseline."""
    _rule(page, top)
    _row(page, top + 12, rows[0])
    _rule(page, top + 16)
    y = top + 16
    for row in rows[1:]:
        y += 12
        _row(page, y, row)
    return y


def test_a_table_with_no_foot_rule_is_carried_over_its_rows(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1. Atom features.", fontsize=9)
    _open_table(
        page, 110, [["Feature", "Description", "Kind"], *ROWS[1:], ["Gamma", "0.80", "0.07"]]
    )
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    assert found.tables[0].rows[-1] == ["Gamma", "0.80", "0.07"]


def test_rows_under_a_separator_rule_with_no_foot_rule_are_kept(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 4. Towers.", fontsize=9)
    _rule(page, 110)
    _row(page, 122, ["Model", "Ratio", "Rank"])
    _rule(page, 126)
    _row(page, 138, ["Alpha", "1.92", "2"])
    _rule(page, 142)  # separator, then two rows and no foot rule
    _row(page, 154, ["Beta", "1.53", "3"])
    _row(page, 166, ["Gamma", "1.37", "1"])
    rows = table_rules.find_on_page(page).tables[0].rows
    assert rows[-1] == ["Gamma", "1.37", "1"]


def test_heads_running_straight_into_running_text_are_not_a_table(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 7: Examples.", fontsize=9)
    _rule(page, 110)
    _row(page, 122, ["Question", "Answer", "Source"])
    _rule(page, 126)
    _row(page, 138, ["Who", "Alpha", "Beta"])  # two rows that look tabular...
    _row(page, 150, ["Why", "Gamma", "Delta"])
    for k in range(4):  # ...then running text at the same spacing, no gap
        page.insert_text(
            (X0, 162 + 12 * k),
            "a passage of running text that fills the whole width of the table here",
            fontsize=9,
        )
    assert table_rules.find_on_page(page).tables == []


def test_a_note_under_a_closed_table_is_not_taken_in(page: pymupdf.Page) -> None:
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    foot = _table(page, 110, ROWS)
    page.insert_text((X0, foot + 11), "* best result", fontsize=8)
    page.insert_text((X0, foot + 22), "Scores are means of three runs.", fontsize=8)
    rows = table_rules.find_on_page(page).tables[0].rows
    assert rows == ROWS


# --- a chart's strokes, counted without PyMuPDF ---------------------------------------------- #


@pytest.mark.parametrize(
    "point",
    [(72.0, 150.0), (400.0, 150.0), (200.0, 100.0), (200.0, 200.0), (399.9999694824219, 150.0)],
)
def test_a_stroke_is_inside_a_box_by_pymupdfs_own_rule(point: tuple[float, float]) -> None:
    """The chart check writes out MuPDF's point-in-rectangle test (top and left edges in, bottom
    and right out, single precision); a PyMuPDF that changed the rule would fail here. The last
    point is the largest single-precision value under 400, as MuPDF gives a stroke's start."""
    box = (72.0, 100.0, 400.0, 200.0)
    ink = table_rules._Ink([], [], [point] * table_rules.CHART_STROKES, [])
    inside = pymupdf.Rect(box).contains(pymupdf.Point(point))
    assert table_rules._is_chart(ink, box) == bool(inside)


def test_a_box_edge_is_compared_in_single_precision() -> None:
    """0.1 has no exact single-precision value: a stroke starting at its rounded value is on the
    right edge, so outside, as MuPDF has it."""
    edge = 0.1
    start = struct.unpack("f", struct.pack("f", edge))[0]
    box = (0.0, 0.0, edge, 1.0)
    ink = table_rules._Ink([], [], [(start, 0.5)] * table_rules.CHART_STROKES, [])
    assert not pymupdf.Rect(box).contains(pymupdf.Point(start, 0.5))
    assert not table_rules._is_chart(ink, box)


# --- a table cut at its header rule (plan 0.8.1 session 4) ----------------------------------- #

LABEL = "Alcohol consumption in standard drinks of ten grams a day, mean and range"


def test_a_long_label_among_the_rows_does_not_end_the_table_at_its_header_rule(
    page: pymupdf.Page,
) -> None:
    page.insert_text((X0, 100), "Table 1: Sample characteristics.", fontsize=9)
    _rule(page, 110)
    _row(page, 122, ["Variable", "Female", "Male"])
    _rule(page, 126)
    _row(page, 138, ["Age", "69.9", "71.4"])
    _row(page, 150, ["BMI", "24.9", "26.3"])
    page.insert_text((X0, 162), LABEL, fontsize=9)  # one wide line: a label, not page text
    _row(page, 174, ["Baseline", "1.50", "1.73"])
    _row(page, 186, ["Follow-up", "1.28", "1.28"])
    _rule(page, 190)
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    rows = found.tables[0].rows
    assert rows[0] == ["Variable", "Female", "Male"]
    assert rows[-1] == ["Follow-up", "1.28", "1.28"]


def test_a_paragraph_with_gapped_lines_between_a_page_rule_and_a_table_is_not_taken_in(
    page: pymupdf.Page,
) -> None:
    _rule(page, 60)  # the page's header rule, as wide as the table
    gapped = ("where x is the input", "(1)")  # a line with a wide gap: two cells
    page.insert_text((X0, 72), gapped[0], fontsize=9)
    page.insert_text((380, 72), gapped[1], fontsize=9)
    for i in range(3):
        page.insert_text(
            (X0, 84 + 12 * i),
            "This is a line of the paper's running text, set across the page.",
            fontsize=9,
        )
    page.insert_text((X0, 120), gapped[0], fontsize=9)
    page.insert_text((380, 120), gapped[1], fontsize=9)
    foot = _table(page, 140, ROWS)
    page.insert_text((X0, foot + 14), "Table 1: Results.", fontsize=9)  # caption under it
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    assert found.tables[0].rows == ROWS


def test_rows_of_figures_running_into_a_note_end_the_table_at_the_last_row(
    page: pymupdf.Page,
) -> None:
    page.insert_text((X0, 100), "Table 7: Hazard ratios.", fontsize=9)
    _rule(page, 110)
    _row(page, 122, ["Measure", "Ratio", "p-value"])
    _rule(page, 126)  # no rule at the foot
    _row(page, 138, ["BMI", "1.39 (1.18-1.63)", "< 0.0001"])
    _row(page, 150, ["Waist", "1.46 (1.23-1.72)", "0.0269"])
    _row(page, 162, ["SAD", "1.31 (1.12-1.54)", "0.0008"])
    page.insert_text(  # the table's note, straight under its last row
        (X0, 174),
        "Detailed results: the adjustment was done by stratification of the sample.",
        fontsize=9,
    )
    found = table_rules.find_on_page(page)
    assert len(found.tables) == 1
    rows = found.tables[0].rows
    assert rows[-1] == ["SAD", "1.31 (1.12-1.54)", "0.0008"]
    assert not any("stratification" in c for r in rows for c in r)


# --- captions the finder did not know, and tables with none ------------------------------------ #

HEADS = ["Model", "Score", "Error"]


@pytest.mark.parametrize(
    ("line", "caption"),
    [
        ("TABLE I", True),
        ("TABLE IV", True),
        ("TABLE 2", True),
        ("Table I", False),  # a sentence's last words, wrapped onto a line
        ("TABLE I shows the results", False),
        ("Supplementary Table 6. Related to Fig. 5.", True),
        ("Supplemental Table S2: Doses", True),
        ("Extended Data Table 1 | Cohorts", True),
        ("Supplementary Table 6 reports the tests", False),
    ],
)
def test_a_caption_alone_in_capitals_or_supplementary_is_one(line: str, caption: bool) -> None:
    assert bool(table_rules._TABLE_CAPTION.match(line)) is caption
    assert bool(table_rules._PAGE_GATE.search("Some text\n" + line + "\nMore")) is caption


def test_a_table_under_a_caption_in_capitals_is_read_and_owned(page: pymupdf.Page) -> None:
    """IEEE sets *TABLE I* on a line of its own and the title under it."""
    page.insert_text((200, 90), "TABLE I", fontsize=9)
    page.insert_text((170, 101), "SUMMARY OF METHODS", fontsize=9)
    _table(page, 110, ROWS)
    found = table_rules.find_on_page(page)
    assert [t.rows for t in found.tables] == [ROWS]
    assert found.captions_without_table == []


def test_two_tables_with_captions_in_capitals_stay_two(page: pymupdf.Page) -> None:
    page.insert_text((200, 90), "TABLE I", fontsize=9)
    foot = _table(page, 100, ROWS)
    page.insert_text((200, foot + 16), "TABLE II", fontsize=9)
    _table(page, foot + 24, ROWS)
    assert len(table_rules.find_on_page(page).tables) == 2


def test_a_table_with_no_caption_is_read_when_its_heads_say_so(page: pymupdf.Page) -> None:
    _table(page, 110, ROWS)
    found = table_rules.find_on_page(page)
    assert found.read and [t.rows for t in found.tables] == [ROWS]


@pytest.mark.parametrize(
    "rows",
    [
        [["Model", "", "Error"], *ROWS[1:]],  # a column with no head
        [["0.5", "0.4", "0.3"], *ROWS[1:]],  # a plot's scale
        [HEADS, ["Alpha", "", ""], ["Beta", "", ""]],  # a list under three words
    ],
)
def test_what_only_looks_like_a_table_needs_a_caption(
    page: pymupdf.Page, rows: list[list[str]]
) -> None:
    _table(page, 110, rows)
    assert not table_rules.find_on_page(page).read
    page.insert_text((X0, 100), "Table 1: Results.", fontsize=9)
    assert table_rules.find_on_page(page).read


def test_a_code_listing_between_two_rules_is_not_a_table(page: pymupdf.Page) -> None:
    _rule(page, 100)
    for i, row in enumerate((["def", "f(x):", "# add"], ["return", "x", "+ y"], ["f", "(1)", ""])):
        _row(page, 114 + 14 * i, row)
    _rule(page, 150)
    assert not table_rules.find_on_page(page).read


def test_a_plots_grid_has_more_rules_than_rows(page: pymupdf.Page) -> None:
    _table(page, 100, [["Public", "Private", "Mixed"], ["a", "b", "c"]])
    for i in range(12):
        _rule(page, 118 + i)
    assert not table_rules.find_on_page(page).read


def test_a_definitions_wrapped_lines_do_not_end_the_table(page: pymupdf.Page) -> None:
    """*Term | Definition* with no foot rule: a cell's next line is as long as running text, and
    starts under its own head."""
    _rule(page, 100)
    _row(page, 112, ["Term", "Definition"])
    _rule(page, 116)
    wide = (80.0, 170.0)
    for i, (term, text) in enumerate(
        [
            ("CNS", "the central nervous system and it"),
            ("", "holds the brain and the spinal cord in a man or"),
            ("Neuron", "a nerve cell, the unit of all nerves"),
            ("", "and each nerve is made up of many of them so"),
            ("PNS", "the nerves outside of the CNS"),
        ]
    ):
        _row(page, 128 + 11 * i, [term, text], xs=wide)
    rows = table_rules.find_on_page(page, gated=False).tables[0].rows
    assert rows[0] == ["Term", "Definition"]
    assert rows[-1][0] == "PNS"
