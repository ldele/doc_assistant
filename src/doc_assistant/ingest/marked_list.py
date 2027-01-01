"""A reference list read from the place a person marked on the PDF's pages (ADR-077).

The usual reader (`ingest.citations`) works on the stored text, and a list it gets wrong is most
often wrong there already: columns mixed, a list stored as a table, two entries on one line. Here a
person has shown the first and the last entry, so the words printed between them are read from the
page itself, column by column, and cut into entries.

**Where an entry starts** is told by, in this order:

1. its number, when the numbers count up (``12.``, ``[12]``, ``12``);
2. how its first line is set: at the column's edge with the rest indented, or the reverse, or
   under a wider space. The list itself says which: each way is tried, and the one that gives the
   most entries opening on a name and holding a year is kept.

Nothing is stored here and nothing is written: :func:`read_marked` gives entries, and the caller
keeps or drops them (`library.reference_marks`). Positions are shares of the page's width and
height (0 to 1), so they hold at any zoom.

Every number below is structural (a line's height, a share of a page), none fitted to a paper.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import groupby, pairwise
from pathlib import Path
from statistics import median
from typing import Any

import structlog

from doc_assistant.ingest.citations import (
    _AUTHOR_OPENING,
    _ENTRY_END,
    ParsedCitation,
    _entry_number,
    _fill_number_gaps,
    _parse_one,
)
from doc_assistant.ingest.reading import _LIGATURES, fold
from doc_assistant.ingest.record import letters

log = structlog.get_logger(__name__)

#: x0, y0, x1, y1. Points inside this module, shares of the page once returned.
Box = tuple[float, float, float, float]

#: A piece of text or a printed line: its box, its text, its type size.
Piece = tuple[Box, str, float]

#: The most columns a page is read in. More are rare, and the person sees the count.
MAX_COLUMNS = 3
#: Two pieces of text are one printed line when they share this much of the smaller one's height.
SAME_LINE = 0.5
#: Two lines start level when their left edges differ by no more than this (points).
LEVEL = 2.5
#: Lines crossing a column's edge, as a share of the page's lines, before it is no edge.
EDGE_CROSSED = 0.12
#: The fewest lines, as a share of an even split, for a strip of the page to count as a column.
COLUMN_LINES = 0.35
#: A space between two lines this many times the usual one parts two entries...
WIDER_SPACE = 1.25
#: ...and one this many times parts the list from what comes after it.
LIST_ENDS = 1.9
#: Type sizes this many points apart are two sizes.
SIZE_APART = 0.6
#: Lines looked at after the last entry's first one, for its end.
TAIL_LINES = 20
#: Entries that count up before the numbers are believed.
COUNTED_MIN = 3
#: Numbers that may be missing between two entries that count up.
NUMBERS_SKIPPED = 3
#: Letters of an entry's opening compared to tell that it is still at its place, and the fewest
#: that say anything.
OPENING_LETTERS = 40
OPENING_MIN = 8
#: The opening words kept with a mark, to show and to compare.
OPENING_CHARS = 90
#: Lines at a page's head and foot looked at for a running line, and how far to look for its like.
EDGE_LINES = 3
#: ...which a blank strip this many times its height parts from the text.
BLANK_STRIP = 0.6
PAGES_AROUND = 2

_NUMBERED = {
    "bracket": re.compile(r"^\[(\d{1,3})\]"),
    "stop": re.compile(r"^(\d{1,3})\.(?!\d)"),
    "bare": re.compile(r"^(\d{1,3})\s+(?=[^\W\d_a-z])"),
}
# The key some lists print before an entry: `[VWB16]`, `[GJS+19]`.
_LABEL = re.compile(r"^\[(?=[^\]]*[A-Za-z])[A-Za-z][A-Za-z+\[\]_ ]{0,14}\d{2}[a-z]?\]")
_YEAR = re.compile(r"(?<!\d)(?:1[89]|20)\d{2}(?!\d)")
_NAME_LIKE = re.compile(
    r"^[\"\u201c\u2018'(]?(?:[A-Z\u00c0-\u00de\u0100-\u017f]|(?:van|von|der|den|de|di|da|du|del|la|le|el|al|t')\s)"
)
_PAGE_NUMBER = re.compile(r"^\W*(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\W*$", re.IGNORECASE)
_LINK_CUT = re.compile(r"(?:https?://|www\.|doi\.org|\b10\.\d{4})\S*$", re.IGNORECASE)


# The rest of a link on the next line, and a page range cut after its dash.
_LINK_REST = re.compile(r"[\w./()-]*[\d/][\w./()-]*")
_RANGE_CUT = re.compile(r"\d[-\u2013]$")


class MarkError(ValueError):
    """The place cannot be read, in a sentence meant for a person."""


@dataclass(frozen=True)
class Press:
    """A point on a page: its number from 1, and how far across and down it is (0 to 1)."""

    page: int
    x: float
    y: float


@dataclass(frozen=True)
class Row:
    """One printed line of one column. ``text`` marks italics as the stored text does; ``size``
    is the type size most of it is set in."""

    page: int
    column: int
    box: Box
    text: str
    size: float = 0.0


@dataclass(frozen=True)
class Spot:
    """One entry on one page: where to press it, what it opens with, and its lines' boxes, one
    for each column it is printed in."""

    press: Press
    boxes: list[Box]
    text: str


@dataclass
class MarkedList:
    """What was read between two entries. ``areas`` are the read strips, ``(page, box)``."""

    first: Press
    last: Press
    columns: int
    first_words: str
    last_words: str
    citations: list[ParsedCitation] = field(default_factory=list)
    areas: list[tuple[int, Box]] = field(default_factory=list)
    numbered: bool = False


# --- the page as lines ------------------------------------------------------------------------ #


class Pages:
    """An open PDF's pages as pieces of text, each page read once."""

    def __init__(self, doc: Any) -> None:
        self.doc = doc
        self.count = int(doc.page_count)
        self._pieces: dict[int, list[Piece]] = {}
        self._lines: dict[int, list[Piece]] = {}

    def pieces(self, number: int) -> list[Piece]:
        if number not in self._pieces:
            self._pieces[number] = _pieces(self.doc[number - 1])
        return self._pieces[number]

    def any_words(self) -> bool:
        """Whether any page has words of its own. A scan's pages are pictures, known at once by
        having no font: a page's words are only read when it names one."""
        pages = range(self.count)
        return any(self.doc.get_page_fonts(n) and self.doc[n].get_text().strip() for n in pages)

    def lines(self, number: int) -> list[Piece]:
        """The page's lines across its whole width."""
        if number not in self._lines:
            self._lines[number] = _lines(self.pieces(number))
        return self._lines[number]

    def size(self, number: int) -> tuple[float, float]:
        rect = self.doc[number - 1].rect
        return float(rect.width), float(rect.height)


def _pieces(page: Any) -> list[Piece]:
    """The page's pieces of text, each with its box as the page is shown. Text set on its side
    (a stamp in the margin) is left out."""
    import pymupdf

    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    turn = page.rotation_matrix if page.rotation else None
    out: list[Piece] = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            if turn is None and abs(line["dir"][1]) > 0.1:
                continue
            for span in line["spans"]:
                text = str(span["text"]).translate(_LIGATURES)
                if not text.strip():
                    if out and text:
                        out[-1] = (out[-1][0], out[-1][1] + " ", out[-1][2])
                    continue
                box = pymupdf.Rect(span["bbox"])  # type: ignore[no-untyped-call]
                if turn is not None:
                    box = box * turn
                    box.normalize()
                if span["flags"] & 2:
                    body = text.strip()
                    lead = text[: len(text) - len(text.lstrip())]
                    text = f"{lead}_{body}_{text[len(text.rstrip()) :]}"
                out.append(((box.x0, box.y0, box.x1, box.y1), text, float(span["size"])))
    return out


def _edges(boxes: Sequence[Box], columns: int) -> list[tuple[float, float]]:
    """The ``columns - 1`` edges between columns as ``(x, share of lines crossing it)``: near each
    even split, the place the fewest lines cross, in the middle of the widest such gap."""
    if columns < 2 or not boxes:
        return []
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    width = right - left
    out = []
    for i in range(1, columns):
        even = left + i * width / columns
        reach = width / (4 * columns)
        xs = [even - reach + 2 * reach * n / 60 for n in range(61)]
        crossed = [sum(b[0] < x < b[2] for b in boxes) for x in xs]
        low = min(crossed)
        runs = [
            [xs[k] for k, _ in run]
            for hit, run in groupby(enumerate(crossed), key=lambda kc: kc[1] == low)
            if hit
        ]
        gap = max(runs, key=lambda run: (run[-1] - run[0], -abs(sum(run) / len(run) - even)))
        out.append(((gap[0] + gap[-1]) / 2, low / len(boxes)))
    return out


def _fold(text: str) -> str:
    return fold(text.replace("_", " "))


def _lines(pieces: Sequence[Piece]) -> list[Piece]:
    """Pieces of one column as printed lines, top to bottom."""
    rows: list[list[Piece]] = []
    for piece in sorted(pieces, key=lambda p: ((p[0][1] + p[0][3]) / 2, p[0][0])):
        box = piece[0]
        if rows:
            tall = max(rows[-1], key=lambda p: p[0][3] - p[0][1])[0]
            shared = min(tall[3], box[3]) - max(tall[1], box[1])
            if shared >= SAME_LINE * min(tall[3] - tall[1], box[3] - box[1]):
                rows[-1].append(piece)
                continue
        rows.append([piece])
    out = []
    for row in rows:
        row.sort(key=lambda p: p[0][0])
        text = row[0][1]
        for (a, _, _), (b, more, _) in pairwise(row):
            text += (" " if b[0] - a[2] > 0.12 * (b[3] - b[1]) else "") + more
        size: Counter[float] = Counter()
        for _, more, points in row:
            size[round(points, 1)] += len(more)
        text = re.sub(r"_(\s*)_", r"\1", re.sub(r"\s+", " ", text)).strip()
        out.append((_union([p[0] for p in row]), text, size.most_common(1)[0][0]))
    return out


def _apart(lines: Sequence[Piece]) -> set[int]:
    """The lines at a page's head and foot that a blank strip parts from the rest."""
    order = sorted(range(len(lines)), key=lambda i: lines[i][0][1])
    out: set[int] = set()
    for edge in (order, order[::-1]):
        for k in range(1, min(EDGE_LINES, len(edge) - 1) + 1):
            near, far = lines[edge[k - 1]][0], lines[edge[k]][0]
            if max(far[1] - near[3], near[1] - far[3]) > BLANK_STRIP * (near[3] - near[1]):
                out.update(edge[:k])
    return out


def _running(pages: Pages, number: int) -> set[int]:
    """Which of a page's lines are its running head or foot: apart from the text, and printed the
    same (numbers aside) at the edge of a page near it; or a page number alone."""
    lines = pages.lines(number)
    near = {
        _fold(pages.lines(other)[i][1])
        for other in range(
            max(1, number - PAGES_AROUND), min(pages.count, number + PAGES_AROUND) + 1
        )
        if other != number
        for i in _apart(pages.lines(other))
    }
    return {
        i
        for i in _apart(lines)
        if _PAGE_NUMBER.match(lines[i][1])
        or (len(_fold(lines[i][1])) > 3 and _fold(lines[i][1]) in near)
    }


def page_rows(pages: Pages, number: int, columns: int) -> list[Row]:
    """A page's lines in reading order when it is set in ``columns`` columns, its running head
    and foot left out."""
    pieces = pages.pieces(number)
    furniture = [pages.lines(number)[i][0] for i in _running(pages, number)]
    pieces = [
        p
        for p in pieces
        if not any(f[1] - 1 <= (p[0][1] + p[0][3]) / 2 <= f[3] + 1 for f in furniture)
    ]
    cuts = [x for x, _ in _edges([p[0] for p in pieces], columns)]
    strips: list[list[Piece]] = [[] for _ in range(columns)]
    for piece in pieces:
        x0, _, x1, _ = piece[0]
        strips[sum(x0 + min(x1 - x0, 20) / 2 > x for x in cuts)].append(piece)
    return [Row(number, c, *line) for c, strip in enumerate(strips) for line in _lines(strip)]


def guess_columns(pages: Pages, number: int) -> int:
    """How many columns a page is set in, 1 to :data:`MAX_COLUMNS`: the most whose edges next to
    no line crosses, each column holding its share of the lines."""
    boxes = _lines_by_block(pages.doc[number - 1])
    for columns in range(MAX_COLUMNS, 1, -1):
        edges = _edges(boxes, columns)
        if not edges or any(share > EDGE_CROSSED for _, share in edges):
            continue
        cuts = [x for x, _ in edges]
        held = Counter(sum((b[0] + b[2]) / 2 > x for x in cuts) for b in boxes)
        if all(held[c] >= COLUMN_LINES * len(boxes) / columns for c in range(columns)):
            return columns
    return 1


def _lines_by_block(page: Any) -> list[Box]:
    """Lines as the file groups them, for finding the columns."""
    out: list[Box] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", ()):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if len(text) > 3 and abs(line["dir"][1]) <= 0.1:
                out.append(tuple(line["bbox"]))
    return out


# --- where entries start ---------------------------------------------------------------------- #


def _counted(rows: Sequence[Row]) -> list[int]:
    """The rows whose numbers count up, the longest such run of one style; empty under
    :data:`COUNTED_MIN`."""
    labels = [i for i, r in enumerate(rows) if _LABEL.match(_plain(r))]
    best: list[int] = labels if len(labels) >= COUNTED_MIN else []
    for pattern in _NUMBERED.values():
        found = [
            (i, int(m.group(1))) for i, r in enumerate(rows) if (m := pattern.match(_plain(r)))
        ]
        if len(found) <= len(best):
            continue
        # The longest chain ending at each candidate, numbers rising by at most NUMBERS_SKIPPED.
        length, before = [1] * len(found), [-1] * len(found)
        for j, (_, n) in enumerate(found):
            for k in range(max(0, j - 60), j):
                step = n - found[k][1]
                if 1 <= step <= NUMBERS_SKIPPED and length[k] + 1 > length[j]:
                    length[j], before[j] = length[k] + 1, k
        end = max(range(len(found)), key=length.__getitem__, default=-1)
        chain: list[int] = []
        while end >= 0:
            chain.append(found[end][0])
            end = before[end]
        if len(chain) > len(best):
            best = chain[::-1]
    return best if len(best) >= COUNTED_MIN else []


def _plain(row: Row) -> str:
    return row.text.lstrip("_ ")


def _columns_of(rows: Sequence[Row]) -> list[list[int]]:
    """Row numbers grouped by the column they are printed in."""
    return [
        [i for i, _ in group]
        for _, group in groupby(enumerate(rows), key=lambda ir: (ir[1].page, ir[1].column))
    ]


def _by_edge(rows: Sequence[Row], *, indented: bool) -> list[int]:
    """Rows at their column's left edge, or with ``indented`` the ones set in from it."""
    out = []
    for column in _columns_of(rows):
        lefts = sorted(rows[i].box[0] for i in column)
        # The leftmost edge two lines share: one line alone can be a stray mark.
        left = next((a for a, b in pairwise(lefts) if b - a <= LEVEL), lefts[0])
        out += [i for i in column if (rows[i].box[0] - left > LEVEL) == indented]
    return out


def _by_space(rows: Sequence[Row]) -> list[int]:
    """Rows under a wider space than most, and a column's first row when it opens like an entry
    and the row before it ends like one."""
    gaps = {j: rows[j].box[3] - rows[i].box[3] for c in _columns_of(rows) for i, j in pairwise(c)}
    if not gaps:
        return [0] if rows else []
    usual = median(sorted(gaps.values())[: max(1, len(gaps) * 2 // 3)])
    wide = [j for j, gap in gaps.items() if gap > WIDER_SPACE * usual]
    tops = [c[0] for c in _columns_of(rows) if c[0] not in gaps and _opens(rows, c[0])]
    return sorted({*wide, *tops})


def _opens(rows: Sequence[Row], i: int) -> bool:
    if not _AUTHOR_OPENING.match(_plain(rows[i])):
        return False
    return i == 0 or _ENTRY_END.search(rows[i - 1].text.rstrip("_ ")) is not None


def _by_words(rows: Sequence[Row]) -> list[int]:
    """Rows that open like an author list, after a row that ends like an entry."""
    return [i for i in range(len(rows)) if _opens(rows, i)]


def _looks_right(rows: Sequence[Row], starts: Sequence[int]) -> int:
    """Entries that open on a capital or a name's particle and hold a year, less those that do
    not: a line carried over opens in lower case or on a number more often than not."""
    score = 0
    for a, b in pairwise([*starts, len(rows)]):
        text = " ".join(r.text for r in rows[a:b])
        fine = _NAME_LIKE.match(_plain(rows[a])) and _YEAR.search(text)
        score += 1 if fine else -1
    return score


def entry_starts(rows: Sequence[Row]) -> tuple[list[int], bool]:
    """The rows an entry starts on, and whether the list is numbered (or keyed, ``[VWB16]``)."""
    counted = _counted(rows)
    best: list[int] = []
    score = 0
    # In the order they are trusted: a later way must do better, not as well.
    for starts in (
        _by_edge(rows, indented=False),
        _by_edge(rows, indented=True),
        _by_space(rows),
        _by_words(rows),
    ):
        if starts and (s := _looks_right(rows, starts)) > score:
            best, score = starts, s
    if counted and len(counted) >= score:
        return counted, True
    return best, False


# --- entries ---------------------------------------------------------------------------------- #


def _spelled(texts: Sequence[str]) -> set[str]:
    return {
        m.group(0).lower()
        for t in texts
        for m in re.finditer(r"(?<![A-Za-z-])[A-Za-z]+-[A-Za-z]+(?![A-Za-z-])", t)
    }


def join_rows(rows: Sequence[Row], spelled: Collection[str] = ()) -> str:
    """An entry's lines as one: a word cut at a line's end is joined, its hyphen kept when the
    list writes the word with one or a capital or a number follows; a link cut there is joined."""
    out = ""
    for row in rows:
        text = row.text
        if not out:
            out = text
            continue
        end = re.sub("\u00ad$", "-", out.rstrip("_"))
        cut = re.search(r"([A-Za-z]+)-$", end)
        nxt = re.match(r"_?([A-Za-z]+)", text)
        if cut and nxt and _LINK_CUT.search(end) is None:
            whole = f"{cut.group(1)}-{nxt.group(1)}".lower()
            keep = whole in spelled or not nxt.group(1)[0].islower()
            both = out.endswith("_") and text.startswith("_")
            head = end if keep else end[:-1]
            out = head + (text[1:] if both else text)
        elif (_LINK_CUT.search(end) and _LINK_REST.match(text)) or (
            _RANGE_CUT.search(end) and text[:1].isdigit()
        ):
            out = end + text
        else:
            out += " " + text
    return re.sub(r"_(\s*)_", r"\1", out).strip()


def _numbered_as_stored(text: str) -> str:
    """A bare number given the stop the entry reader expects."""
    return _NUMBERED["bare"].sub(lambda m: f"{m.group(1)}. ", text.lstrip("_ "), count=1)


def _tail(rows: Sequence[Row], start: int, usual: float) -> int:
    """Where the last entry ends: before a space that parts it from what follows, or at the foot
    of its column when it reads as finished there."""
    for i in range(start + 1, len(rows)):
        a, b = rows[i - 1], rows[i]
        if (a.page, a.column) != (b.page, b.column):
            if _ENTRY_END.search(a.text.rstrip("_ ")):
                return i
        elif b.box[3] - a.box[3] > LIST_ENDS * usual:
            return i
    return len(rows)


def _row_at(rows: Sequence[Row], press: Press, size: tuple[float, float]) -> int | None:
    """The row under a press, or the nearest one of its column within two line heights."""
    x, y = press.x * size[0], press.y * size[1]
    on = [i for i, r in enumerate(rows) if r.page == press.page]
    if not on:
        return None

    def away(i: int) -> tuple[float, float]:
        x0, y0, x1, y1 = rows[i].box
        return max(y0 - y, y - y1, 0.0), max(x0 - x, x - x1, 0.0)

    inside = [i for i in on if away(i)[1] <= 12] or on
    best = min(inside, key=away)
    height = rows[best].box[3] - rows[best].box[1]
    return best if away(best)[0] <= 2 * height else None


def _share(box: Box, size: tuple[float, float]) -> Box:
    w, h = size
    return (
        max(0.0, box[0] / w),
        max(0.0, box[1] / h),
        min(1.0, box[2] / w),
        min(1.0, box[3] / h),
    )


def _in_one_size(rows: Sequence[Row], a: int, z: int) -> tuple[list[Row], int]:
    """``rows`` from the first entry on, without the text set in another size than the list, and
    where the last entry now is. A paper's closing statements can stand over a column of the list.
    One odd line alone is kept: it is inside an entry."""
    size = Counter(r.size for r in [*rows[a : a + 3], *rows[z : z + 3]]).most_common(1)[0][0]
    out: list[Row] = []
    last = 0
    for odd, group in groupby(
        range(a, len(rows)), lambda i: abs(rows[i].size - size) > SIZE_APART
    ):
        run = list(group)
        if odd and len(run) > 1 and not {a, z} & set(run):
            continue
        if z in run:
            last = len(out) + run.index(z)
        out += [rows[i] for i in run]
    return out[: last + 1 + TAIL_LINES], last


def _union(boxes: Sequence[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _press_on(row: Row, size: tuple[float, float]) -> Press:
    x0, y0, x1, y1 = row.box
    return Press(
        row.page,
        round((x0 + min(x1, x0 + 40)) / 2 / size[0], 5),
        round((y0 + y1) / 2 / size[1], 5),
    )


def _check(pages: Pages, *presses: Press) -> None:
    for p in presses:
        if not 1 <= p.page <= pages.count:
            raise MarkError(f"Page {p.page} is outside this document (1 to {pages.count}).")


def spots(pages: Pages, number: int, columns: int) -> list[Spot]:
    """What can be pressed on a page: each entry, and each paragraph before the first one."""
    _check(pages, Press(number, 0, 0))
    rows = page_rows(pages, number, columns)
    if not rows:
        return []
    size = pages.size(number)
    starts, _ = entry_starts(rows)
    lead = [i for i in _by_space(rows) if not starts or i < starts[0]]
    out = []
    for a, b in pairwise([*sorted({0, *lead, *starts}), len(rows)]):
        parts = [[rows[a + i].box for i in c] for c in _columns_of(rows[a:b])]
        out.append(
            Spot(
                _press_on(rows[a], size),
                [_share(_union(p), size) for p in parts],
                _show(join_rows(rows[a:b])),
            )
        )
    return out


def _show(text: str) -> str:
    plain = re.sub(r"(?<!\w)_|_(?!\w)", "", text)
    return plain if len(plain) <= OPENING_CHARS else plain[:OPENING_CHARS].rstrip() + "\u2026"


def read_marked(pages: Pages, first: Press, last: Press, columns: int) -> MarkedList:
    """The entries printed from ``first`` to ``last``, both included. Raises :class:`MarkError`
    when a press is on no text or the two are in the wrong order."""
    _check(pages, first, last)
    if first.page > last.page:
        raise MarkError("The last entry comes before the first.")
    rows = [r for n in range(first.page, last.page + 1) for r in page_rows(pages, n, columns)]
    a = _row_at(rows, first, pages.size(first.page))
    z = _row_at(rows, last, pages.size(last.page))
    if a is None or z is None:
        raise MarkError("There are no words to read there.")
    if z < a:
        raise MarkError("The last entry comes before the first.")
    rows, z = _in_one_size(rows, a, z)
    starts, numbered = entry_starts(rows)
    if starts and z not in starts:  # a press on an entry's second line, or on its next column
        z = max((s for s in starts if s < z), default=z)
    after = next((s for s in starts if s > z), len(rows))  # the last one can have others below it
    starts = sorted({0, z, *(s for s in starts if s < z)})
    inside = [
        rows[j].box[3] - rows[i].box[3]
        for c in _columns_of(rows[: z + 1])
        for i, j in pairwise(c)
        if j not in starts
    ]
    usual = median(inside) if inside else 1.5 * (rows[z].box[3] - rows[z].box[1])
    rows = rows[: min(after, _tail(rows, z, usual))]
    spelled = _spelled([r.text for r in rows])
    chunks = [
        _numbered_as_stored(join_rows(rows[i:j], spelled))
        if numbered
        else join_rows(rows[i:j], spelled)
        for i, j in pairwise([*starts, len(rows)])
    ]
    first_words, last_words = _show(chunks[0]), _show(chunks[-1])
    numbers = [_entry_number(c) for c in chunks]
    if numbered and all(n is not None for n in numbers):  # a list of keys has none to count
        chunks = _fill_number_gaps(chunks, numbers)
    return MarkedList(
        first=_press_on(rows[0], pages.size(first.page)),
        last=_press_on(rows[z], pages.size(last.page)),
        columns=columns,
        first_words=first_words,
        last_words=last_words,
        citations=[
            replace(p, extraction_method="marked")
            for c in chunks
            if (p := _parse_one(c)) is not None
        ],
        areas=[
            (
                rows[c[0]].page,
                _share(_union([rows[i].box for i in c]), pages.size(rows[c[0]].page)),
            )
            for c in _columns_of(rows)
        ],
        numbered=numbered,
    )


def same_opening(now: str, kept: str) -> bool:
    """Whether an entry still opens with the words kept with the mark."""
    a, b = letters(now)[:OPENING_LETTERS], letters(kept)[:OPENING_LETTERS]
    n = min(len(a), len(b))
    return n >= OPENING_MIN and a[:n] == b[:n]


@contextmanager
def open_pages(path: Path) -> Iterator[Pages]:
    """The PDF, its joined letters readable as they are when it is indexed."""
    from doc_assistant.ingest.pdf_fonts import open_pdf

    with open_pdf(path) as doc:
        yield Pages(doc)
