"""The order a page's boxes are read in (`ingest.column_order`), on boxes shaped like the pages
the rule was written for."""

from __future__ import annotations

import inspect

import pytest
import structlog
from pymupdf4llm.helpers import utils

from doc_assistant.ingest import column_order

Box = tuple[float, float, float, float, str]


def _box(x0: float, y0: float, x1: float, y1: float, kind: str = "text") -> Box:
    return (x0, y0, x1, y1, kind)


def _order(named: dict[str, Box], vectors: tuple[()] = ()) -> list[str]:
    name = {box: key for key, box in named.items()}
    # Handed over in a scrambled order: the layout model promises none.
    boxes = sorted(named.values(), key=lambda b: (b[4], b[3], b[0]))
    return [name[b] for b in column_order.order_page(utils, boxes, vectors, 12)]


def test_two_columns_cut_by_a_blank_strip_are_read_column_by_column() -> None:
    """The fault itself: under a title, a blank strip as wide as the page cuts both columns, and
    the page was read top left, top right, bottom left, bottom right."""
    page = {
        "title": _box(50, 40, 550, 70, "title"),
        "left top": _box(50, 100, 290, 300),
        "right top": _box(310, 100, 550, 300),
        "left bottom": _box(50, 330, 290, 700),
        "right bottom": _box(310, 330, 550, 700),
    }
    assert _order(page) == ["title", "left top", "left bottom", "right top", "right bottom"]


def test_a_figure_across_the_page_still_parts_what_is_above_it_from_what_is_below() -> None:
    page = {
        "left top": _box(50, 60, 290, 200),
        "right top": _box(310, 60, 550, 200),
        "figure": _box(50, 230, 550, 400, "picture"),
        "left bottom": _box(50, 430, 290, 700),
        "right bottom": _box(310, 430, 550, 700),
    }
    assert _order(page) == ["left top", "right top", "figure", "left bottom", "right bottom"]


def test_a_logo_in_the_margin_is_not_a_second_column() -> None:
    page = {
        "abstract": _box(50, 100, 540, 300),
        "left top": _box(50, 330, 290, 420),
        "right top": _box(300, 330, 540, 420),
        "left bottom": _box(50, 450, 290, 730),
        "right bottom": _box(300, 450, 540, 730),
        "logo": _box(555, 40, 600, 75, "picture"),
    }
    order = _order(page)
    assert order == ["abstract", "left top", "left bottom", "right top", "right bottom", "logo"]


def test_a_journals_sidebar_is_read_after_the_title_and_the_abstract() -> None:
    page = {
        "journal": _box(50, 40, 120, 60, "picture"),
        "title": _box(200, 80, 550, 140, "section-header"),
        "abstract": _box(200, 200, 550, 500),
        "dates": _box(50, 220, 170, 260),
        "address": _box(50, 300, 170, 400),
        "text": _box(200, 530, 550, 700),
    }
    order = _order(page)
    assert order == ["title", "abstract", "text", "journal", "dates", "address"]


def test_a_sidebar_does_not_cut_the_paragraph_that_runs_on_to_the_next_page() -> None:
    page = {
        "title": _box(200, 80, 550, 140, "section-header"),
        "abstract": _box(200, 200, 550, 400),
        "introduction": _box(200, 430, 300, 445, "section-header"),
        "text": _box(200, 460, 550, 700),
        "dates": _box(50, 220, 170, 260),
        "address": _box(50, 300, 170, 400),
    }
    order = _order(page)
    assert order == ["title", "abstract", "dates", "address", "introduction", "text"]


def test_the_first_author_of_a_grid_stays_first() -> None:
    """A narrow column at the left of a part of the page is no sidebar."""
    page = {
        "title": _box(50, 40, 550, 70, "title"),
        "first": _box(100, 90, 160, 110),
        "second": _box(200, 90, 420, 110),
        "third": _box(100, 125, 160, 145),
        "fourth": _box(200, 125, 420, 145),
        "abstract": _box(80, 180, 520, 400),
    }
    order = _order(page)
    assert order[:2] == ["title", "first"] and order[-1] == "abstract"


def test_the_rows_of_a_grid_are_read_row_by_row() -> None:
    """Three rows of authors under a title: read down the columns, their order would be lost."""
    page = {
        "title": _box(50, 40, 550, 70, "title"),
        "1": _box(50, 100, 200, 120),
        "2": _box(300, 100, 450, 121),
        "3": _box(50, 139, 200, 159),
        "4": _box(300, 139, 450, 159),
        "5": _box(50, 178, 200, 198),
        "6": _box(300, 178, 450, 198),
        "abstract": _box(50, 230, 550, 400),
    }
    assert _order(page) == ["title", "1", "2", "3", "4", "5", "6", "abstract"]


def _two_rows_of_authors(second_row_starts: tuple[float, float]) -> list[str]:
    left, right = second_row_starts
    return _order(
        {
            "title": _box(134, 100, 478, 157, "title"),
            "1": _box(116, 201, 250, 243),
            "2 and 3": _box(263, 201, 496, 243),
            "4": _box(left, 262, 250, 283),
            "5": _box(right, 262, 441, 294),
            "abstract": _box(144, 349, 468, 522),
        }
    )


def test_centred_rows_of_authors_are_read_row_by_row() -> None:
    """The rows differ in height, and each is centred, so no column has a common left edge."""
    assert _two_rows_of_authors((171, 284)) == ["title", "1", "2 and 3", "4", "5", "abstract"]


def test_boxes_that_start_level_are_columns_of_text() -> None:
    assert _two_rows_of_authors((116, 263)) == ["title", "1", "4", "2 and 3", "5", "abstract"]


def _references_under_two_columns(right_restarts_at: float) -> dict[str, Box]:
    return {
        "conclusion": _box(50, 60, 290, 300),
        "funding head": _box(310, 60, 400, 72, "section-header"),
        "funding": _box(310, 85, 550, 200),
        "note": _box(310, 204, 550, 298),
        "references": _box(50, 335, 120, 347, "section-header"),
        "ref 1": _box(50, 355, 290, 380),
        "ref 2": _box(50, 384, 290, 410),
        "ref 3": _box(310, right_restarts_at, 550, 380),
        "ref 4": _box(310, 384, 550, 410),
    }


def test_a_reference_list_that_starts_in_new_columns_is_read_in_one_piece() -> None:
    """Frontiers ends a paper's text in two level columns, then starts the list in two new ones.
    Read as two full-height columns, half of the list came before the funding statement."""
    assert _order(_references_under_two_columns(355)) == [
        *("conclusion", "funding head", "funding", "note"),
        *("references", "ref 1", "ref 2", "ref 3", "ref 4"),
    ]


def test_a_heading_level_with_a_paragraph_of_the_next_column_starts_nothing_new() -> None:
    """A blank strip met by chance: the right column goes on beside the heading, not under it."""
    assert _order(_references_under_two_columns(335)) == [
        *("conclusion", "references", "ref 1", "ref 2"),
        *("funding head", "funding", "note", "ref 3", "ref 4"),
    ]


@pytest.mark.parametrize(("after", "one_piece"), [("text", True), ("table", False)])
def test_an_entry_misnamed_a_caption_still_starts_the_list_anew(
    after: str, one_piece: bool
) -> None:
    """The layout model named the right column's first entry a caption, the funding statement came
    after the list's heading, and 332 of 338 references were lost. A caption over a table is real:
    the table is that column's own reason for the strip."""
    page = _references_under_two_columns(355)
    page["ref 3"] = _box(310, 355, 550, 380, "caption")
    page["ref 4"] = _box(310, 384, 550, 410, after)
    order = _order(page)
    assert (order.index("funding") < order.index("references")) is one_piece


def test_a_formula_beside_its_label_is_read_as_a_row() -> None:
    page = {
        "text": _box(50, 60, 550, 100),
        "label 1": _box(50, 130, 120, 145),
        "formula 1": _box(200, 130, 400, 145, "formula"),
        "label 2": _box(50, 180, 120, 195),
        "formula 2": _box(200, 180, 400, 195, "formula"),
    }
    assert _order(page) == ["text", "label 1", "formula 1", "label 2", "formula 2"]


def test_a_caption_set_in_two_columns_is_read_whole() -> None:
    """The layout model classes a caption's second column as text."""
    page = {
        "figure": _box(50, 50, 550, 350, "picture"),
        "caption left": _box(50, 370, 290, 410, "caption"),
        "caption right": _box(310, 370, 550, 410),
        "text left": _box(50, 450, 290, 700),
        "text right": _box(310, 450, 550, 700),
    }
    assert _order(page)[1:] == ["caption left", "caption right", "text left", "text right"]


@pytest.mark.parametrize("count", [0, 1])
def test_a_page_with_one_box_or_none_is_left_as_it_is(count: int) -> None:
    boxes = [_box(50, 50, 550, 700)][:count]
    assert column_order.order_page(utils, boxes, (), 12) == boxes


def test_no_box_is_lost_or_read_twice() -> None:
    """A grid that no straight cut parts: the library's own reading takes over."""
    boxes = [_box(50 + 37 * i % 400, 40 + 61 * i % 600, 180 + 37 * i % 400, 90 + 61 * i % 600)
             for i in range(24)]  # fmt: skip
    assert sorted(column_order.order_page(utils, boxes, (), 12)) == sorted(boxes)


def test_the_library_reads_with_this_order_and_is_wrapped_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def plain(boxes, joined_boxes, vectors, vertical_gap=12):
        raise AssertionError("the library's own order was used")

    monkeypatch.setattr(utils, "compute_reading_order", plain)
    column_order.read_pages_column_by_column()
    first = utils.compute_reading_order
    column_order.read_pages_column_by_column()
    assert utils.compute_reading_order is first
    boxes = [_box(310, 40, 550, 700), _box(50, 40, 290, 700)]
    assert first(boxes, None, []) == [boxes[1], boxes[0]]


def test_an_upgrade_that_moves_a_function_is_logged_and_nothing_is_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def plain() -> None: ...

    monkeypatch.setattr(utils, "compute_reading_order", plain)
    monkeypatch.delattr(utils, "cluster_stripes")
    with structlog.testing.capture_logs() as logs:
        column_order.read_pages_column_by_column()
    assert utils.compute_reading_order is plain
    assert [entry["event"] for entry in logs] == ["reading_order_not_wrapped"]


def test_the_library_functions_keep_their_shape() -> None:
    """The order is built on these three. An upgrade that moves them fails here, before pages are
    read out of order again."""

    def params(name: str) -> list[str]:
        return list(inspect.signature(getattr(utils, name)).parameters)

    assert params("cluster_stripes") == ["boxes", "joined_boxes", "vectors", "vertical_gap"]
    assert params("cluster_columns_in_stripe") == ["stripe"]
    assert params("compute_reading_order") == ["boxes", "joined_boxes", "vectors", "vertical_gap"]
    assert "compute_reading_order(" in inspect.getsource(utils.find_reading_order)
