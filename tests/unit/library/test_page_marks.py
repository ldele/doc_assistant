"""Where a cited passage is printed on its page (ROADMAP 24): real pages, drawn here.

The rule under test is that the app marks the passage or declines, and never guesses: a passage
printed twice, half of it missing, or not there at all is declined, and no marked area holds a
word of the text beside it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from doc_assistant.library import page_marks as pm

pymupdf = pytest.importorskip("pymupdf")

LEFT = (
    "Retrieval begins with a question that is turned into a vector and compared with every "
    "passage of the collection, one after another. The closest passages are kept and read in "
    "full by a second model, which is slower and far more careful. Its order is the final one."
)
RIGHT = (
    "Training needs pairs of questions and the passages that answer them. Wrong passages are "
    "drawn from the same batch, which costs nothing and works better than drawing them at "
    "random. Larger batches therefore help twice over, until memory runs out on the machine."
)


@pytest.fixture
def page() -> Any:
    """A page of two columns under a title that crosses both, with a footnote."""
    doc = pymupdf.open()
    p = doc.new_page(width=600, height=800)
    p.insert_text((60, 60), "Dense search over a small collection of papers", fontsize=18)
    p.insert_textbox((50, 100, 290, 400), LEFT, fontsize=10, align=3)
    p.insert_textbox((310, 100, 550, 400), RIGHT, fontsize=10, align=3)
    yield p
    doc.close()


def _inside(page: Any, mark: pm.PageMark) -> str:
    """The words whose middle is in a marked area, read back from the page."""
    width, height = page.rect.width, page.rect.height
    return " ".join(
        w[4]
        for w in page.get_text("words")
        if any(
            a[0] <= (w[0] + w[2]) / 2 / width <= a[2]
            and a[1] <= (w[1] + w[3]) / 2 / height <= a[3]
            for a in mark.areas
        )
    )


def test_a_passage_is_marked_in_its_own_column_and_nowhere_else(page: Any) -> None:
    left, right = pm.mark_page(page, 1, LEFT), pm.mark_page(page, 1, RIGHT)
    assert (left.state, left.column) == ("marked", "left")
    assert (right.state, right.column) == ("marked", "right")
    assert _inside(page, left).split() == LEFT.split()
    assert _inside(page, right).split() == RIGHT.split()
    assert left.top is not None and 0.1 < left.top < 0.2


def test_a_passage_that_starts_and_ends_inside_lines_leaves_their_other_words_out(
    page: Any,
) -> None:
    passage = "compared with every passage of the collection, one after another. The closest"
    mark = pm.mark_page(page, 1, passage)
    assert mark.state == "marked"
    assert _inside(page, mark).split() == passage.split()


def test_markdown_ligatures_and_line_end_hyphens_do_not_hide_a_passage() -> None:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 100), "The efficient encoder is trained with an open-", fontsize=11)
    p.insert_text((72, 114), "domain set of questions, then kept as it is.", fontsize=11)
    passage = "The **e\ufb03cient** encoder is [trained](https://example.org/x) with an opendomain"
    mark = pm.mark_page(p, 1, passage)
    doc.close()
    assert mark.state == "marked"
    assert len(mark.areas) == 2  # the second line only as far as the passage goes


def test_a_passage_printed_twice_is_declined_not_guessed() -> None:
    doc = pymupdf.open()
    p = doc.new_page()
    line = "Values are means over five runs of the same model."
    p.insert_text((72, 100), line, fontsize=11)
    p.insert_text((72, 500), line, fontsize=11)
    mark = pm.mark_page(p, 1, line)
    doc.close()
    assert mark == pm.PageMark(1, "not_found")


def test_a_passage_that_is_not_on_the_page_is_declined(page: Any) -> None:
    other = "Nothing of this sentence was ever printed on the page that the reader is shown here."
    assert pm.mark_page(page, 1, other).state == "not_found"
    assert pm.mark_page(page, 1, other).areas == []


def test_a_passage_only_partly_there_is_declined_or_called_a_part(page: Any) -> None:
    lost = "This half was never printed here at all, whatever the stored text may say about it. "
    assert pm.mark_page(page, 1, LEFT + " " + lost).state == "part"
    assert pm.mark_page(page, 1, "Its order is the final one. " + lost).state == "not_found"


def test_a_short_heading_is_placed_whole_or_not_at_all(page: Any) -> None:
    p = page
    p.insert_text((50, 500), "4 Results", fontsize=12)
    assert _inside(p, pm.mark_page(p, 1, "## **4 Results**")) == "4 Results"
    p.insert_text((50, 600), "14 Results", fontsize=12)  # now "4 results" is printed twice
    assert pm.mark_page(p, 1, "## **4 Results**").state == "not_found"


def test_text_between_two_matches_is_marked_only_when_the_passage_has_it() -> None:
    before = "the first half of the sentence is here"
    after = "and the second half comes after it"
    words = [*before.split(), "x", "=", "a/b", *after.split()]
    formula, _ = pm.match_words(f"{before} a b x {after}", words)
    assert formula == set(range(len(words)))
    note = [*before.split(), "a", "floating", "caption", *after.split()]
    marked, share = pm.match_words(f"{before} {after}", note)
    assert share == 1.0
    assert "caption" not in {note[i] for i in marked}


def _table_page() -> tuple[Any, Any]:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 90), "Table 1: Error of each model on both sets.", fontsize=10)
    for y in (100, 116, 180):
        p.draw_line((72, y), (400, y))
    rows = [("Model", "Dev", "Test"), ("Small", "12.4", "13.0"), ("Medium", "10.1", "10.9")]
    rows += [("Large", "8.2", "8.8"), ("Ensemble", "7.5", "7.9")]
    for n, row in enumerate(rows):
        for x, cell in zip((76, 220, 320), row, strict=True):
            p.insert_text((x, 112 + 15 * n), cell, fontsize=10)
    p.insert_text((72, 260), "The large model is the best single one on the set.", fontsize=10)
    return doc, p


def test_a_table_is_marked_by_its_rows_with_its_caption() -> None:
    doc, p = _table_page()
    table = (
        "Table 1: Error of each model on both sets.\n"
        "<!-- table:rules:page=1:begin -->\n| Model | Dev | Test |\n| --- | --- | --- |\n"
        "| Small | 12.4 | 13.0 |\n| Medium | 10.1 | 10.9 |\n| Large | 8.2 | 8.8 |\n"
        "| Ensemble | 7.5 | 7.9 |\n<!-- table:rules:page=1:end -->"
    )
    whole = pm.mark_page(p, 1, table)
    inside = _inside(p, whole)
    # A later part of a long table is only its rows (ADR-072).
    part = pm.mark_page(p, 1, "| Large | 8.2 | 8.8 |\n| Ensemble | 7.5 | 7.9 |")
    of_part = _inside(p, part)
    doc.close()
    assert whole.state == "marked"
    assert inside.startswith("Table 1: Error") and inside.endswith("7.5 7.9")
    assert "best single" not in inside
    assert of_part == "Large 8.2 8.8 Ensemble 7.5 7.9"


def test_a_turned_page_is_marked_where_it_is_shown(page: Any) -> None:
    page.set_rotation(90)
    mark = pm.mark_page(page, 1, LEFT)
    assert mark.state == "marked"
    # Turned a quarter to the right, the left column runs along the top of what is shown.
    (x0, y0, x1, y1) = mark.areas[0]
    assert y1 < 0.55 and x1 <= 1.0 and x0 >= 0.0 and y0 >= 0.0


def test_one_column_names_no_column() -> None:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_textbox((72, 100, 520, 700), " ".join([LEFT, RIGHT] * 2), fontsize=11)
    p.insert_text((72, 60), "A line of its own above the text of the page", fontsize=11)
    mark = pm.mark_page(p, 1, "A line of its own above the text of the page")
    doc.close()
    assert (mark.state, mark.column) == ("marked", None)


def test_the_passage_is_cut_at_its_page_breaks() -> None:
    text = (
        "<!-- page:4 -->\nEarlier text.\n\nThe passage starts here and\n\n4\n\n"
        "<!-- page:5 -->\n\ngoes on over the break.\n"
    )
    start = text.index("The passage")
    slices = pm.page_slices(text, start, len(text))
    assert [n for n, _ in slices] == [4, 5]
    assert slices[0][1].strip() == "The passage starts here and"  # not the page number
    assert pm.page_slices(text.replace("page:", "leaf:"), start, len(text)) == []


def test_a_page_with_a_letter_or_two_of_the_passage_is_left_out() -> None:
    text = "<!-- page:4 -->\nThe passage is all on this page. (a)\n<!-- page:5 -->\nb)"
    assert [n for n, _ in pm.page_slices(text, 0, len(text))] == [4]


def test_a_page_that_cannot_be_read_is_declined_and_the_others_kept(
    page: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "paper.pdf"
    doc = page.parent
    doc.save(str(path))
    with pymupdf.open(path) as two:
        two.new_page()
        two.saveIncr()
    real = pm.mark_page

    def odd(p: Any, number: int, passage: str) -> pm.PageMark:
        if number == 2:
            raise RuntimeError("bad page")
        return real(p, number, passage)

    monkeypatch.setattr(pm, "mark_page", odd)
    marks = pm.mark_file(path, [(1, LEFT), (2, RIGHT), (9, RIGHT)])
    assert [(m.page, m.state) for m in marks] == [(1, "marked"), (2, "not_found")]
