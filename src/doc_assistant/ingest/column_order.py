"""The order a PDF page's layout boxes are read in, when the page has columns.

pymupdf4llm sorts a page's boxes (`helpers.utils.compute_reading_order`) by cutting the page at
every blank strip as wide as the page, then reading each part column by column. Two parts of one
two-column page are then read top left, top right, bottom left, bottom right, and a sentence that
runs down a column is cut in two. Measured 2026-12-22 on 188 two-column pages of public papers: 15
had a tenth or more of their lines out of order.

:func:`read_columns` keeps the library's cuts and adds four rules:

1. **Parts that share a gutter are one part.** Two neighbouring parts, each set in columns, are
   read column by column as one when no box of either crosses the gutter between them. Formulas
   beside their labels are rows: a column that holds nothing else is not a column. So are the
   lines of a grid (authors, pictures): aligned boxes, as tall as the line above. A caption set
   in two columns under its figure is read whole, before the text below it.
2. **A column is ordered like a page.** Each column goes through the same steps, so a logo in the
   margin cannot make one column of the two beside it.
3. **A page's sidebar comes after its title and abstract.** A journal's first page sets dates and
   addresses in a narrow column at the left. They are read before the page's last heading, where
   they cut no paragraph. The page's own columns only: in a grid of authors the first one stays
   first.
4. **A new part can start in new columns.** Where a heading opens the first column under a strip
   blank across the page, and the text of every other column stops and starts again there for no
   reason of its own, what is above is read first, all its columns (a reference list that starts
   in the middle of the page under the paper's closing statements).

Only the order changes: the boxes, and so the letters stored, are the library's own.

The whole module is hashed into the PDF fingerprint (`cache._table_fingerprint`), so a change here
re-reads every PDF. The numbers below are structural or the library's own, none fitted to a set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import structlog

log = structlog.get_logger(__name__)

#: A layout box: x0, y0, x1, y1 in points, and its class (``text``, ``picture``, ``formula``...).
LayoutBox = tuple[Any, ...]

#: Two boxes further apart than this, side to side, stand in two columns (points). The library's
#: own number for a page set in clean columns.
GUTTER_MIN = 3.0
#: The class of a box that is read with what stands beside it, as a row.
ROW_CLASS = "formula"
#: The class of a figure's or a table's caption.
CAPTION_CLASS = "caption"
#: A column narrower than this share of the widest one is a sidebar.
SIDEBAR_SHARE = 0.5
#: A sidebar holds at least this many boxes; one box alone is a label or a mark in the margin.
SIDEBAR_BOXES = 2
#: The height of a strip that parts a page (points). The library's own number.
STRIP_MIN = 12.0
#: Boxes whose tops, bottoms or heights differ by no more than this are level (points).
LEVEL = 3.0
#: The classes of a heading, of a paper's title and of running text.
HEADING_CLASS = "section-header"
TITLE_CLASS = "title"
TEXT_CLASSES = ("text", "list-item")


def columns(boxes: Sequence[LayoutBox]) -> list[list[LayoutBox]]:
    """The boxes grouped into columns, left to right: a gap no box crosses parts two of them."""
    out: list[list[LayoutBox]] = []
    right = 0.0
    for box in sorted(boxes, key=lambda b: (b[0], b[1])):
        if out and box[0] - right <= GUTTER_MIN:
            out[-1].append(box)
            right = max(right, box[2])
        else:
            out.append([box])
            right = box[2]
    return out


def _set_in_columns(boxes: Sequence[LayoutBox]) -> bool:
    """Whether the boxes stand in two columns or more, none of them of formulas alone."""
    found = columns(boxes)
    return len(found) > 1 and all(any(b[4] != ROW_CLASS for b in column) for column in found)


def _caption_in_columns(part: Sequence[LayoutBox]) -> bool:
    """One caption set across the columns: a single box in each, the first of them a caption. The
    layout model classes the others as text."""
    found = columns(part)
    return all(len(column) == 1 for column in found) and found[0][0][4] == CAPTION_CLASS


def _is_row(part: Sequence[LayoutBox]) -> bool:
    """One box in each column, their tops level and their bottoms level."""
    tops, bottoms = [b[1] for b in part], [b[3] for b in part]
    return (
        all(len(column) == 1 for column in columns(part))
        and max(tops) - min(tops) <= LEVEL
        and max(bottoms) - min(bottoms) <= LEVEL
    )


def _is_centred_row(upper: Sequence[LayoutBox], lower: Sequence[LayoutBox]) -> bool:
    """Whether two parts are rows of names centred on the page: one box in each column, tops level
    in each row, and no column whose boxes start at the same place. Running text does."""
    rows = [columns(part) for part in (upper, lower)]
    if len(rows[0]) != len(rows[1]) or any(len(c) != 1 for row in rows for c in row):
        return False
    if any(max(c[0][1] for c in row) - min(c[0][1] for c in row) > LEVEL for row in rows):
        return False
    return all(abs(u[0][0] - w[0][0]) > LEVEL for u, w in zip(*rows, strict=True))


def _rows_of_a_grid(upper: Sequence[LayoutBox], lower: Sequence[LayoutBox]) -> bool:
    """Whether two parts are two rows of one grid: each a row, and as tall as the other. Two pieces
    of running text are cut wherever the strip falls, so their heights differ. Rows of authors,
    each centred, can differ in height too (:func:`_is_centred_row`)."""
    if _is_row(upper) and _is_row(lower):
        taller = (upper[0][3] - upper[0][1]) - (lower[0][3] - lower[0][1])
        return bool(abs(taller) <= LEVEL)
    return _is_centred_row(upper, lower)


def _runs_as_text(column: Sequence[LayoutBox]) -> bool:
    """Whether a column, top to bottom, starts with running text. A caption followed by text is
    text the layout model misnamed (an entry of a reference list): a real one has its figure or
    table next to it."""
    first = column[0][4]
    if first == CAPTION_CLASS and len(column) > 1:
        return column[1][4] in TEXT_CLASSES
    return first in TEXT_CLASSES


def _starts_anew(upper: Sequence[LayoutBox], lower: Sequence[LayoutBox]) -> bool:
    """Whether ``lower`` starts a new part of the page in new columns, under all of ``upper``.

    In one run of columns a blank strip across the page is chance: each column has its own reason
    for it, a heading or a figure. Here only the first column has one, its heading. In every other
    text stands above and below the strip, further apart than anywhere else in that column, and
    starts again under the heading's row: a paragraph level with the heading is chance too."""
    if not upper or not lower:
        return False
    if min(b[1] for b in lower) - max(b[3] for b in upper) < STRIP_MIN:
        return False
    found = columns([*upper, *lower])
    row_end = 0.0
    for i, column in enumerate(found):
        above = sorted((b for b in column if b in upper), key=lambda b: b[3])
        below = sorted((b for b in column if b in lower), key=lambda b: b[1])
        if not above or not below:
            return False
        if i == 0:
            if below[0][4] != HEADING_CLASS:
                return False
            row_end = below[0][3]
            continue
        if above[-1][4] not in TEXT_CLASSES or not _runs_as_text(below):
            return False
        if below[0][1] < row_end:
            return False
        others = [
            b[1] - a[3]
            for part in (above, below)
            for a, b in pairwise(sorted(part, key=lambda b: b[1]))
            if a[4] in TEXT_CLASSES and b[4] in TEXT_CLASSES
        ]
        if below[0][1] - above[-1][3] <= max(others, default=0.0):
            return False
    return len(found) > 1


def _new_part(boxes: Sequence[LayoutBox]) -> tuple[list[LayoutBox], list[LayoutBox]] | None:
    """The boxes above and below the first heading that starts a new part, or None."""
    for heading in sorted(columns(boxes)[0], key=lambda b: b[1]):
        if heading[4] == HEADING_CLASS:
            upper = [b for b in boxes if b[3] <= heading[1]]
            lower = [b for b in boxes if b[3] > heading[1]]
            if _starts_anew(upper, lower):
                return upper, lower
    return None


def _share_a_gutter(upper: Sequence[LayoutBox], lower: Sequence[LayoutBox]) -> bool:
    """Whether two parts of a page are one part cut in two: each set in columns, and still in
    columns when they are put together. Not when the lower one starts anew, nor
    when they are two rows of a grid. Nor when the upper one
    is a caption set in columns: what stands above it spans the page, or it would have been joined
    to that."""
    return (
        not _caption_in_columns(upper)
        and all(_set_in_columns(part) for part in (upper, lower, [*upper, *lower]))
        and not _starts_anew(upper, lower)
        and not _rows_of_a_grid(upper, lower)
    )


def _has_sidebar(found: Sequence[Sequence[LayoutBox]]) -> bool:
    """Whether the first of a page's columns is a sidebar."""
    widths = [max(b[2] for b in column) - min(b[0] for b in column) for column in found]
    return len(found[0]) >= SIDEBAR_BOXES and widths[0] < SIDEBAR_SHARE * max(widths)


def _with_sidebar(text: list[LayoutBox], sidebar: list[LayoutBox]) -> list[LayoutBox]:
    """The page's text with its sidebar put before the last heading, so that it cuts no paragraph:
    the one at the foot of the page often runs on to the next. The first heading is the title, and
    stays first; with no other, the sidebar comes last."""
    headings = [i for i, b in enumerate(text) if b[4] in (HEADING_CLASS, TITLE_CLASS)]
    at = headings[-1] if len(headings) > 1 else len(text)
    return [*text[:at], *sidebar, *text[at:]]


def read_columns(
    boxes: Sequence[LayoutBox],
    cut: Callable[[list[LayoutBox]], list[list[LayoutBox]]],
    within: Callable[[list[LayoutBox]], list[list[LayoutBox]]],
    *,
    whole_page: bool = True,
) -> list[LayoutBox]:
    """The boxes in reading order. ``cut`` is the library's cutting of a page into parts, top to
    bottom; ``within`` its reading of one part that cannot be cut further."""
    if len(boxes) < 2:
        return list(boxes)
    if _set_in_columns(boxes):
        if (new := _new_part(boxes)) is not None:
            return [
                box
                for part in new
                for box in read_columns(part, cut, within, whole_page=whole_page)
            ]
        found = columns(boxes)
        read = [
            read_columns(sorted(column, key=lambda b: b[1]), cut, within, whole_page=False)
            for column in found
        ]
        if whole_page and _has_sidebar(found):
            return _with_sidebar([box for column in read[1:] for box in column], read[0])
        return [box for column in read for box in column]
    parts: list[list[LayoutBox]] = []
    for part in cut(list(boxes)):
        if parts and _share_a_gutter(parts[-1], part):
            parts[-1] = [*parts[-1], *part]
        else:
            parts.append(list(part))
    if len(parts) == 1:
        return [box for group in within(parts[0]) for box in group]
    return [box for part in parts for box in read_columns(part, cut, within, whole_page=False)]


def order_page(
    utils: Any, boxes: Sequence[LayoutBox], vectors: Any, vertical_gap: float
) -> list[LayoutBox]:
    """A page's boxes in reading order, cut into parts by the library's own functions."""
    import pymupdf

    mu: Any = pymupdf  # its type stubs leave `Rect` untyped

    def cut(part: list[LayoutBox]) -> list[list[LayoutBox]]:
        around = mu.Rect(
            min(b[0] for b in part),
            min(b[1] for b in part),
            max(b[2] for b in part),
            max(b[3] for b in part),
        )
        return list(utils.cluster_stripes(part, around, vectors, vertical_gap=vertical_gap))

    return read_columns(boxes, cut, utils.cluster_columns_in_stripe)


class _ReadingOrder:
    """``pymupdf4llm.helpers.utils.compute_reading_order``, ordering with :func:`order_page`."""

    def __init__(self, utils: Any) -> None:
        self.utils = utils

    def __call__(
        self, boxes: Any, joined_boxes: Any, vectors: Any, vertical_gap: float = 12
    ) -> list[Any]:
        return order_page(self.utils, boxes, vectors, vertical_gap)


def read_pages_column_by_column() -> None:
    """Have pymupdf4llm order its boxes with :func:`read_columns`. Idempotent.

    The library's code is neither copied nor edited, as for the table cells (KI-64). If an upgrade
    moves one of its three functions, nothing is wrapped and the miss is logged rather than
    raised; ``test_the_library_functions_keep_their_shape`` fails first."""
    from pymupdf4llm.helpers import utils

    needed = ("compute_reading_order", "cluster_stripes", "cluster_columns_in_stripe")
    if not all(callable(getattr(utils, name, None)) for name in needed):
        log.warning("reading_order_not_wrapped", module=utils.__name__)
        return
    if not isinstance(utils.compute_reading_order, _ReadingOrder):
        utils.compute_reading_order = _ReadingOrder(utils)
