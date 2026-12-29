"""Find tables on a PDF page as the stretch between horizontal rules (ADR-071).

Most tables in papers are ruled across only (a rule above the heads, one under them, one at the
foot), so a detector that wants ruled lines both ways misses them. This one reads the page's own
geometry: horizontal strokes of the same width, with no caption and no running text between them,
bound one table. A stretch holding curves, slanted strokes or a picture is a chart. Lines just
above the top rule that look like column heads are taken in, and a table whose last rule is not
its foot is carried down over the rows that follow. Each line is cut into cells at wide
gaps, at drawn verticals and between two neighbouring numbers (a list such as *(1, 2, 3)* stays one
cell), and the cells are put in columns.

**Pure and deterministic:** :func:`find_on_page` takes an open ``pymupdf`` page and returns plain
data; nothing here writes or logs. ``tables.py`` turns the result into markdown and splices it.

**Checked, never silently wrong** (ADR-071 point 7): a table holding a line of running text, or a
caption inside it (two tables joined), is returned as *uncertain* and kept out of the passages;
the extraction record says so. **Tied to its caption** (point 8): a caption that owns no table is
returned too, for the record.

Every number below is structural (a share of a line's height, a page's height or a box's width)
or a geometry tolerance in PDF points, never a count tuned to a library. They were set on the 18
public demo papers and the first unseen set, and measured on a second unseen set (ADR-071).

The whole module is hashed into the PDF fingerprint (`cache._table_fingerprint`), so a change here
re-reads every PDF. Patterns are kept as strings (``*_PATTERN``) for that reason: the fingerprint
hashes string constants, not compiled patterns.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median
from typing import Any

#: A word as ``page.get_text("words")`` gives it: x0, y0, x1, y1, text, block, line, word.
Word = tuple[Any, ...]
#: (y, x0, x1) of a horizontal rule; (x, y0, y1) of a vertical one.
Rule = tuple[float, float, float]
Box = tuple[float, float, float, float]

_DASHES = "".join(chr(c) for c in range(0x2010, 0x2016)) + "-"
_MINUS = chr(0x2212)
#: What may stand before the word: *Appendix 1—table 2*, *Supplementary Table 6*, *Extended Data
#: Table 1*.
_BEFORE = (
    r"(?:appendix\s+[A-Z0-9]+\s*[" + _DASHES + r"]\s*|supplement(?:ary|al)\s+|extended\s+data\s+)?"
)
#: *TABLE I* in capitals with nothing after it on its line, its title set below (IEEE).
_ALONE = r"(?-i:TABLE\s+(?:[IVXL]+|[A-Z]?\.?\d+))\s*$"
#: After the number: punctuation, or a space and a capital or a bracket. *Table 2 Sociodemographic*
#: and *Table 1 | Overview* are captions; *Table 13 reports…* is a sentence.
_AFTER_NUMBER = r"(?:\s*[.:|]|\s+(?-i:[A-Z(\[]))"
#: A table caption: *Table 3.*, *TABLE S1:*, *Table C.1*, *TABLE I.* (Roman only before
#: punctuation, or alone on its line in capitals), *Appendix 1—table 2.*, *Supplementary Table 6.*,
#: *Key resources table*.
TABLE_CAPTION_PATTERN = (
    r"(?i)^\s*\**\s*"
    + _BEFORE
    + r"(?:table\s*(?:(?-i:[IVXL]+)(?=\s*[.:|])|[A-Z]?\.?\d+)"
    + _AFTER_NUMBER
    + r"|"
    + _ALONE
    + r"|key\s+resources\s+table\b)"
)
#: Any caption, figure or table: a caption between two rules means two things, not one table.
CAPTION_PATTERN = (
    r"(?i)^\s*\**\s*"
    + _BEFORE
    + r"(?:(?:table|figure|fig\.)\s*[A-Z]?\.?\d+"
    + _AFTER_NUMBER
    + r"|"
    + _ALONE
    + r"|key\s+resources\s+table\b)"
)
#: A cell that is a number: 12, 3.5, 1,024, <0.001, 42%.
NUMERIC_PATTERN = r"^[<>~]?\d[\d.,]*%?$"
#: A page is read when one of its text lines starts with a table caption (and see
#: :func:`_needs_no_caption`).
PAGE_GATE_PATTERN = "(?im)^" + TABLE_CAPTION_PATTERN[len("(?i)^") :]

_TABLE_CAPTION = re.compile(TABLE_CAPTION_PATTERN)
_CAPTION = re.compile(CAPTION_PATTERN)
_NUMERIC = re.compile(NUMERIC_PATTERN)
_PAGE_GATE = re.compile(PAGE_GATE_PATTERN)
# A cell that opens with a figure: a number, signed or bounded (`< 0.001`, `-0.25`, `12.3 (4.1)`).
_FIGURE = re.compile(r"^[<>~±" + _MINUS + _DASHES + r"]?\s?\d")

#: A stroke thinner than this (points) is a rule, not a frame or a fill.
RULE_THICKNESS = 3.0
#: Shorter horizontal rules are underlines or marks, not a table's rules (points).
RULE_MIN_LENGTH = 60.0
#: Two rules belong to one table when their ends line up within this (points).
RULE_ALIGN = 8.0
#: One table never runs over more than this share of the page's height.
MAX_TABLE_SHARE = 0.6
#: A slanted stroke longer than this either way counts as a chart's line (points).
SLANT_MIN = 0.1
#: This many curves or slanted strokes inside a box make it a chart.
CHART_STROKES = 3
#: An image wider and taller than this inside a box makes it a figure (points).
PICTURE_MIN = 15.0
#: A gap between two words wider than this share of the line's height starts a new cell (and
#: never less than :data:`CELL_GAP_MIN` points).
CELL_GAP_SHARE = 0.6
CELL_GAP_MIN = 4.5
#: A gap wider than this share of the line's height is a column gutter (running text).
GUTTER_SHARE = 1.5
#: Running text: a line of at least this many words in one cell over this share of the box…
PROSE_WORDS = 8
PROSE_WIDTH = 0.6
#: …or two or three cells of at least this many words, each over this share (two columns).
PROSE_COLUMN_WORDS = 6
PROSE_COLUMN_WIDTH = 0.3
#: A cell longer than this, alone on its row, is a line of running text.
PROSE_CELL_CHARS = 80
#: A box this much inside another box is the same table seen twice.
NESTED_SHARE = 0.9
#: A table carried over from the page before opens its page: above it sit at most a running head
#: and a *Continued* line, each shorter than a line of running text (:data:`PROSE_WORDS`).
CONTINUED_LINES_ABOVE = 2
#: Two rules holding no more lines than this are a table's heads: a table may stop there with no
#: rule at its foot, its rows following below (a head set on two or three lines).
HEAD_LINES = 3
#: Below an open foot, a gap wider than this share of a line's height ends the rows (the same
#: share :func:`_header_above` reads between heads).
OPEN_FOOT_GAP = 1.1
#: A caption's next line sits within this share of a line's height under the one before; a wider
#: gap ends the caption (a paragraph break), as does a rule between the two (the table below).
CAPTION_LEADING = 0.6
#: A cell's second line sits closer to its first than rows sit to each other, by more than this
#: share of a line's height: the cell's own leading against the padding between rows. Above
#: layout jitter (hundredths of a point), well under any row padding.
WRAP_MARGIN = 0.05


@dataclass
class FoundTable:
    """One table on one page: its box in PDF points and its rows of cells."""

    box: Box
    rows: list[list[str]]


@dataclass
class UncertainTable:
    """A table found but failing a check; kept out of the passages."""

    box: Box
    reasons: list[str]


@dataclass
class PageTables:
    """What the finder made of one page."""

    read: bool = False
    tables: list[FoundTable] = field(default_factory=list)
    uncertain: list[UncertainTable] = field(default_factory=list)
    captions_without_table: list[str] = field(default_factory=list)


# --- lines, rules and cells ------------------------------------------------------------------- #


def _visual_lines(words: Iterable[Word]) -> list[tuple[float, float, list[Word]]]:
    """Words grouped into lines: two words share a line when their heights mostly overlap."""
    rows: list[list[Any]] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        if rows:
            top, bottom, ws = rows[-1]
            if min(bottom, w[3]) - max(top, w[1]) > 0.55 * min(bottom - top, w[3] - w[1]):
                ws.append(w)
                continue
        rows.append([w[1], w[3], [w]])
    return [(t, b, sorted(ws, key=lambda w: w[0])) for t, b, ws in rows]


def _runs(ws: Sequence[Word]) -> list[list[Word]]:
    """A line cut at column gutters."""
    out: list[list[Word]] = [[ws[0]]]
    for a, b in pairwise(ws):
        if b[0] - a[2] > GUTTER_SHARE * (a[3] - a[1]):
            out.append([])
        out[-1].append(b)
    return out


@dataclass
class _Ink:
    """What a page draws, sorted for the finder: its rules, the start of each curve or slanted
    stroke (a chart's lines) and its pictures."""

    across: list[Rule]
    down: list[Rule]
    odd: list[Any]
    pictures: list[Box]


@dataclass
class _Page:
    """One page as the finder reads it. The gate, the boxes, each box's chart check, the captions
    and the next page's continuation check all want the same words and drawings; reading them
    from the PDF once is most of the pass's time on a page full of plots."""

    page: Any
    words: list[Word]
    lines: list[tuple[float, float, list[Word]]]
    ink: _Ink | None = None


def _read(page: Any) -> _Page:
    words = page.get_text("words")
    return _Page(page, words, _visual_lines(words))


def _ink(p: _Page) -> _Ink:
    """The page's drawings, read on first use: most pages the gate turns away never need them."""
    if p.ink is None:
        p.ink = _read_ink(p.page)
    return p.ink


def _read_ink(page: Any) -> _Ink:
    """Horizontal and vertical rules, whether drawn as paths or as thin images; and what makes a
    stretch a chart (:func:`_is_chart`)."""
    import pymupdf

    drawings = page.get_drawings()
    images = [i["bbox"] for i in page.get_image_info()]
    odd = [
        (it[1].x, it[1].y)
        for d in drawings
        for it in d["items"]
        if it[0] == "c"
        or (it[0] == "l" and min(abs(it[1].x - it[2].x), abs(it[1].y - it[2].y)) > SLANT_MIN)
    ]
    pictures = [b for b in images if min(b[2] - b[0], b[3] - b[1]) > PICTURE_MIN]
    rects = [d["rect"] for d in drawings if min(d["rect"].width, d["rect"].height) < 2]
    for d in drawings:
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 1 or abs(a.x - b.x) < 1:
                    rects.append(
                        pymupdf.Rect(  # type: ignore[no-untyped-call]
                            min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y)
                        )
                    )
    rects += [
        r
        for r in (pymupdf.Rect(b) for b in images)  # type: ignore[no-untyped-call]
        if min(r.width, r.height) < RULE_THICKNESS
    ]
    across: list[list[float]] = []
    down: list[Rule] = []
    for r in rects:
        if r.height < RULE_THICKNESS and r.width > 8:
            across.append([(r.y0 + r.y1) / 2, r.x0, r.x1])
        elif r.width < RULE_THICKNESS and r.height > 5:
            down.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
    across.sort(key=lambda s: (round(s[0]), s[1]))
    joined: list[list[float]] = []
    for y, x0, x1 in across:  # pieces of one rule at one height, touching, are one rule
        last = joined[-1] if joined else None
        if last and abs(last[0] - y) < 1.5 and x0 - last[2] < 3:
            last[2] = max(last[2], x1)
        else:
            joined.append([y, x0, x1])
    across_rules = [(s[0], s[1], s[2]) for s in joined if s[2] - s[1] > RULE_MIN_LENGTH]
    return _Ink(across_rules, down, odd, pictures)


def _is_chart(ink: _Ink, box: Box) -> bool:
    """Curves, slanted strokes or a picture inside the box: a plot or a diagram, not a table.

    A stroke is inside when it starts in the box, its top and left edges included, its bottom and
    right edges not, compared in single precision: the rule MuPDF's own point-in-rectangle test
    applies, written out because calling it once per stroke was the pass's slowest step. The
    strokes' starts are MuPDF's own and so already single precision; only the box is rounded."""
    left, top, right, bottom = (struct.unpack("f", struct.pack("f", v))[0] for v in box)
    odd = sum(left <= x < right and top <= y < bottom for x, y in ink.odd)
    picture = any(
        x0 < box[2] and x1 > box[0] and y0 < box[3] and y1 > box[1]
        for x0, y0, x1, y1 in ink.pictures
    )
    return odd >= CHART_STROKES or picture


def _split_cells(ws: Sequence[Word], down: Sequence[Rule]) -> list[list[Any]]:
    """One line cut into cells ``[x0, x1, text]``: at wide gaps, at a drawn vertical between two
    words, and between two neighbouring numbers unless they are a list inside one cell."""
    y = (ws[0][1] + ws[0][3]) / 2
    cells: list[list[Any]] = [[ws[0][0], ws[0][2], ws[0][4]]]
    for a, b in pairwise(ws):
        gap = b[0] - a[2]
        ruled = any(a[2] - 1 <= x <= b[0] + 1 and y0 - 1 <= y <= y1 + 1 for x, y0, y1 in down)
        numbers = bool(_NUMERIC.match(a[4]) and _NUMERIC.match(b[4]))
        if numbers:
            held = cells[-1][2]
            numbers = not (
                a[4].endswith((",", ";"))
                or held.count("(") > held.count(")")
                or held.count("[") > held.count("]")
            )
        if gap > max(CELL_GAP_MIN, CELL_GAP_SHARE * (a[3] - a[1])) or ruled or numbers:
            cells.append([b[0], b[2], b[4]])
        else:
            cells[-1][1] = b[2]
            cells[-1][2] += " " + b[4]
    return cells


# --- what lies between two rules --------------------------------------------------------------- #


def _caption_between(between: Iterable[list[Word]], x0: float, x1: float) -> bool:
    """A caption between two rules: read each run of text that reaches into the rules' width
    whole, so a caption wider than the table is still seen."""
    for ws in between:
        texts = [" ".join(w[4] for w in r) for r in _runs(ws) if r[0][0] < x1 and r[-1][2] > x0]
        if any(_CAPTION.match(t) for t in texts):
            return True
    return False


def _prose_between(
    between: Iterable[list[Word]], x0: float, x1: float, down: Sequence[Rule]
) -> bool:
    """Running text between two rules (a page's header or footer rule pairing with a table's):
    one wide cell of many words, or two or three columns of them."""
    for ws in between:
        inside = [w for w in ws if x0 - 3 <= w[0] and w[2] <= x1 + 3]
        if not inside:
            continue
        cells = _split_cells(inside, down)
        wide = len(inside) >= PROSE_WORDS and inside[-1][2] - inside[0][0] >= PROSE_WIDTH * (
            x1 - x0
        )
        if wide and len(cells) == 1:
            return True
        if 2 <= len(cells) <= 3 and all(
            len(c[2].split()) >= PROSE_COLUMN_WORDS
            and c[1] - c[0] >= PROSE_COLUMN_WIDTH * (x1 - x0)
            for c in cells
        ):
            return True
    return False


def _prose_ends_stretch(
    between: Sequence[list[Word]],
    x0: float,
    x1: float,
    down: Sequence[Rule],
    cuts: Sequence[float] = (),
) -> bool:
    """Running text between two rules, so they are not one table's: as :func:`_prose_between`,
    except that a single wide line whose neighbours are rows is a table's own long label
    (`Alcohol consumption (standard drinks with 10 g ...)` among its body rows), not a page's
    text. Without that, a table whose body holds such a label ended at its header rule and lost
    every row below it. A row is a line of two cells or more
    that is not itself running text. The neighbours are the nearest lines above and below that
    are not a short one-cell fragment (`M(SD)`, a label's second line), and they lie between the
    same two rules (``cuts`` are the page's rules inside the stretch): a paragraph's line has
    another line of running text beside it, and a note under one table and the next table's rows
    do not make a label."""
    lines = [
        inside
        for ws in between
        if (inside := [w for w in ws if x0 - 3 <= w[0] and w[2] <= x1 + 3])
    ]
    row = [
        len(_split_cells(ws, down)) >= 2 and not _prose_between([ws], x0, x1, down) for ws in lines
    ]
    prose = [_prose_between([ws], x0, x1, down) for ws in lines]
    part = [sum(c < (ws[0][1] + ws[0][3]) / 2 for c in cuts) for ws in lines]

    def neighbour_is_row(i: int, step: int) -> bool:
        j = i + step
        while 0 <= j < len(lines) and part[j] == part[i]:
            if row[j] or prose[j]:
                return row[j]
            j += step  # a one-cell fragment
        return False

    for i, ws in enumerate(lines):
        if not prose[i]:
            continue
        label = (
            len(_split_cells(ws, down)) == 1 and neighbour_is_row(i, -1) and neighbour_is_row(i, 1)
        )
        if not label:
            return True
    return False


def _header_above(words: Sequence[Word], box: Box, down: Sequence[Rule]) -> list[Word]:
    """Lines just above the top rule that look like column heads: two cells or more, inside the
    table's width, close to what is below, and not a caption."""
    x0, top, x1 = box[0], box[1], box[2]
    taken: list[Word] = []
    edge = top
    for t, b, ws in reversed(_visual_lines([w for w in words if w[3] <= top + 2])):
        if edge - b > 1.1 * (b - t):
            break
        inside = [w for w in ws if x0 - 4 <= w[0] and w[2] <= x1 + 4]
        straddling = [w for w in ws if (w[0] < x0 - 4 < w[2]) or (w[0] < x1 + 4 < w[2])]
        if not inside or straddling or len(_split_cells(inside, down)) < 2:
            break
        if _CAPTION.match(" ".join(w[4] for w in inside)):
            break
        taken += inside
        edge = t
    return taken


def _open_foot(
    lines: Sequence[tuple[float, float, list[Word]]],
    box: Box,
    rules: Sequence[Rule],
    down: Sequence[Rule],
    across: Sequence[Rule] = (),
) -> Box:
    """A box whose last rule is not its foot, carried down over the rows below it: the lines
    inside the box's width that follow at the table's own line spacing, up to a wider gap, a
    caption or the page's end. The last two rules hold at most :data:`HEAD_LINES` lines (the
    heads, or a short last group under a separator rule). Below a box of three rules or more,
    each row fills two cells or more, so a note under a closed table is not taken in.

    Returned unchanged when fewer than two rows follow, or when the rows run straight into
    running text with no gap: a table stands off the text after it, a passage set in columns
    does not. Except when every row so far splits into as many cells as the line just above the
    last rule (two or more) and holds a figure after its first cell (`1.39 (1.18-1.63)`): rows of
    figures lined up with the table's heads are the table's, and the running text straight under
    them is its note (`Detailed results: ...`), so the box ends at the last row, unless a rule
    of ``across`` crosses the box's width among those rows, as an outer table's foot under an
    inner box does. Rows of words are left out: a table of example passages starts the same way
    and runs on as text. A line that starts under a head after the first is that column's cell
    running on (*CNS | stands for central nervous / system*), however long it is."""
    x0, top, x1, bottom = box
    last = [
        ws
        for t, b, ws in lines
        if rules[-2][0] < (t + b) / 2 < bottom
        and any(x0 - 4 <= w[0] and w[2] <= x1 + 4 for w in ws)
    ]
    if not last or len(last) > HEAD_LINES:
        return box
    head_cells = _split_cells([w for w in last[-1] if x0 - 4 <= w[0] and w[2] <= x1 + 4], down)
    heads = len(head_cells)
    edge, rows, aligned = bottom, 0, heads >= 2
    for t, b, ws in lines:
        if (t + b) / 2 <= bottom:
            continue
        inside = [w for w in ws if x0 - 4 <= w[0] and w[2] <= x1 + 4]
        if any((w[0] < x0 - 4 < w[2]) or (w[0] < x1 + 4 < w[2]) for w in ws):
            break
        if not inside:
            continue
        t, b = min(w[1] for w in inside), max(w[3] for w in inside)
        if t - edge > OPEN_FOOT_GAP * (b - t) or _CAPTION.match(" ".join(w[4] for w in inside)):
            break
        cells = _split_cells(inside, down)
        if len(cells) == 1 and any(abs(cells[0][0] - c[0]) < RULE_ALIGN for c in head_cells[1:]):
            # A long cell's next line, under its own head: running text starts at the left.
            edge = b
            continue
        if _prose_between([inside], x0, x1, down):
            crossed = any(
                bottom < y < edge and a <= x0 + RULE_ALIGN and x1 - RULE_ALIGN <= b
                for y, a, b in across
            )
            if rows >= 2 and aligned and not crossed:
                break
            return box
        if len(rules) > 2 and len(cells) < 2:
            break
        figure = any(_FIGURE.match(c[2]) for c in cells[1:])
        edge, rows, aligned = b, rows + 1, aligned and len(cells) == heads and figure
    return (x0, top, x1, edge) if rows >= 2 else box


# --- boxes and grids --------------------------------------------------------------------------- #


def _foot_holds_no_row(
    lines: Sequence[tuple[float, float, list[Word]]], g: Sequence[Rule], down: Sequence[Rule]
) -> bool:
    """The stretch between a table's last two rules holds text, none of it a row, and its rule
    lies far under it: every line is a single cell, and the space left below the last of them is
    taller than the table's other stretches (their median). A table's own link or note set under
    its foot rule, with the page's footer rule further down, is not part of the table; the box
    stops at the rule above. A ruled one-cell row (a group's label) fills its stretch and stays."""
    above, foot = g[-2], g[-1]
    x0, x1 = min(above[1], foot[1]), max(above[2], foot[2])
    held = [
        (b, [w for w in ws if x0 - 3 <= w[0] and w[2] <= x1 + 3])
        for t, b, ws in lines
        if above[0] < (t + b) / 2 < foot[0]
    ]
    held = [(b, ws) for b, ws in held if ws]
    if not held or any(len(_split_cells(ws, down)) != 1 for _, ws in held):
        return False
    usual = median(lo[0] - hi[0] for hi, lo in pairwise(g[:-1]))
    return foot[0] - max(b for b, _ in held) > usual


def _boxes(p: _Page) -> list[tuple[Box, list[Word], list[Rule]]]:
    """Each table's box, its words (heads above the top rule included) and the page's verticals.
    A page drawing fewer than two horizontal rules has none, and its words are not grouped."""
    ink = _ink(p)
    across, down = ink.across, ink.down
    if len(across) < 2:
        return []
    words = [
        w for w in p.words if not (w[3] - w[1] > 2.5 * (w[2] - w[0]) and len(w[4]) > 2)
    ]  # rotated column heads are left out
    lines = _visual_lines(words)
    groups: list[list[Rule]] = []
    for y, x0, x1 in sorted(across):
        for g in groups:
            gy, gx0, gx1 = g[-1]
            if abs(gx0 - x0) < RULE_ALIGN and abs(gx1 - x1) < RULE_ALIGN:
                between = [ws for t, b, ws in lines if gy < (t + b) / 2 < y]
                cuts = [c for c, _, _ in across if gy < c < y]
                if (
                    not _caption_between(between, x0, x1)
                    and not _prose_ends_stretch(between, x0, x1, down, cuts)
                    and y - gy < MAX_TABLE_SHARE * p.page.rect.height
                ):
                    g.append((y, x0, x1))
                    break
        else:
            groups.append([(y, x0, x1)])
    out = []
    for g in groups:
        while len(g) > 2 and _foot_holds_no_row(lines, g, down):
            g.pop()
        if len(g) < 2:
            continue
        box: Box = (min(s[1] for s in g), g[0][0], max(s[2] for s in g), g[-1][0])
        box = _open_foot(lines, box, g, down, across)
        if _is_chart(ink, box):
            continue
        inside = [
            w
            for w in words
            if box[0] - 3 <= w[0]
            and w[2] <= box[2] + 3
            and box[1] - 1 <= (w[1] + w[3]) / 2 <= box[3] + 1
        ]
        if not inside:
            continue
        inside = _header_above(words, box, down) + inside
        if len(_visual_lines(inside)) >= 2 and len(grid(inside, down)[0]) >= 2:
            out.append((box, inside, down))
    return out


def _columns_grid(words: Sequence[Word], down: Sequence[Rule]) -> list[list[str]]:
    """Rows of cells placed in columns: the columns are the stretches of x the fullest rows use,
    and a cell goes to the first column it overlaps well."""
    rows = [_split_cells(ws, down) for _, _, ws in _visual_lines(words)]
    if not rows:
        return []
    most = max(len(r) for r in rows)
    full = sorted((c[0], c[1]) for r in rows if len(r) >= max(2, 0.75 * most) for c in r)
    if not full:
        full = sorted((c[0], c[1]) for r in rows for c in r)
    columns: list[list[float]] = []
    for a, b in full:
        if columns and a <= columns[-1][1]:
            columns[-1][1] = max(columns[-1][1], b)
        else:
            columns.append([a, b])
    out = []
    for r in rows:
        line = [""] * len(columns)
        for x0, x1, text in r:
            overlap = [min(x1, b) - max(x0, a) for a, b in columns]
            if max(overlap) > 0:
                best = next(i for i, v in enumerate(overlap) if v > 0.3 * max(overlap))
            else:
                best = min(
                    range(len(columns)),
                    key=lambda i: abs((columns[i][0] + columns[i][1]) / 2 - (x0 + x1) / 2),
                )
            line[best] = (line[best] + " " + text).strip()
        out.append(line)
    return out


def _number_under_number(upper: Sequence[str], lower: Sequence[str]) -> bool:
    """A cell that is a number with a cell under it that starts with one: two values, not one
    cell set on two lines (a value's interval below it opens with a bracket)."""
    return any(
        a and b and _NUMERIC.match(a.strip()) and b.lstrip("+-" + _MINUS)[:1].isdigit()
        for a, b in zip(upper, lower, strict=False)
    )


def _tight_gap(gaps: Sequence[float]) -> float | None:
    """The tighter of two clearly different line gaps, or None when the gaps do not split."""
    s = sorted(gaps)
    jump = max(range(len(s) - 1), key=lambda j: s[j + 1] - s[j])
    if s[jump + 1] - s[jump] < 1.0 or s[jump + 1] < 1.8 * max(s[jump], 0.5):
        return None
    return s[jump]


def grid(words: Sequence[Word], down: Sequence[Rule]) -> list[list[str]]:
    """The table's rows. A line folds into the row above when it fills fewer columns than that
    row, all filled there, and is set closer to it than rows are set: a cell set on two lines.

    Closer, either way: the line sits in the tighter of two clearly different line gaps (a table
    whose rows are packed in groups), or its distance from the line above, centre to centre, is
    shorter than the table's row pitch by more than :data:`WRAP_MARGIN` of a line. The row pitch
    is the median distance at which a line starts a row (fills a column the line above leaves
    empty, or every column), so a table whose lines are all evenly set folds nothing. Either
    way the line fills no column the line just above leaves empty: a short line between two
    rows, such as a formula's exponent, would otherwise bring the next row up to it. And no
    line folds that sets a number under a number (:func:`_number_under_number`)."""
    rows = _columns_grid(words, down)
    if len(rows) < 3:
        return rows
    lines = _visual_lines(words)
    gaps = [lines[i + 1][0] - lines[i][1] for i in range(len(lines) - 1)]
    mids = [(t + b) / 2 for t, b, _ in lines]
    pitch = [mids[i] - mids[i - 1] if i else 0.0 for i in range(len(lines))]
    filled = [{j for j, c in enumerate(r) if c} for r in rows]
    width = len(rows[0])
    starts = [
        pitch[i]
        for i in range(1, len(rows))
        if not filled[i] <= filled[i - 1] or len(filled[i]) == width
    ]
    tight = _tight_gap(gaps)
    row_pitch = median(starts) if starts else None
    out, out_filled = [rows[0]], [filled[0]]
    for i in range(1, len(rows)):
        cur, cols = rows[i], filled[i]
        grouped = tight is not None and gaps[i - 1] <= tight
        margin = WRAP_MARGIN * (lines[i][1] - lines[i][0])
        tighter = row_pitch is not None and row_pitch - pitch[i] > margin
        stacked = _number_under_number(rows[i - 1], cur)
        subset = bool(cols) and cols < out_filled[-1] and cols <= filled[i - 1]
        if (grouped or tighter) and subset and not stacked:
            prev = out[-1]
            out[-1] = [(p + " " + c).strip() if c else p for p, c in zip(prev, cur, strict=False)]
        else:
            out.append(cur)
            out_filled.append(cols)
    return out


# --- checks and captions ----------------------------------------------------------------------- #


def checks(rows: Sequence[Sequence[str]]) -> list[str]:
    """Why a found table is uncertain, or nothing: a line of running text inside it (a long cell
    alone on its row), or a caption inside it (two tables joined)."""
    reasons: list[str] = []
    if any(
        sum(1 for c in r if c.strip()) == 1 and any(len(c) > PROSE_CELL_CHARS for c in r)
        for r in rows
    ):
        reasons.append("running text inside")
    if any(_TABLE_CAPTION.match(" ".join(r).strip()) for r in rows[1:]):
        reasons.append("a caption inside")
    return reasons


#: A caption as :func:`_captions` gives it: its first line's x0, top, x1 and bottom, the bottom
#: of each line it runs on (the first included), and its first line's text.
Caption = tuple[float, float, float, float, list[float], str]


def _captions(p: _Page) -> list[Caption]:
    lines = p.lines
    out: list[Caption] = []
    for i, (t, b, ws) in enumerate(lines):
        for run in _runs(ws):
            text = " ".join(w[4] for w in run)
            if not _TABLE_CAPTION.match(text):
                continue
            x0, x1 = run[0][0], run[-1][2]
            bottoms, top, foot, h = [b], t, b, b - t
            for t2, b2, ws2 in lines[i + 1 :]:
                if t2 - foot > CAPTION_LEADING * h:
                    break
                across = _ink(p).across  # read only when a caption runs on
                mid, mid2 = (top + foot) / 2, (t2 + b2) / 2  # word boxes overlap a rule set tight
                if any(mid < y < mid2 and min(x1, r1) - max(x0, r0) > 0 for y, r0, r1 in across):
                    break
                more = [r for r in _runs(ws2) if min(x1, r[-1][2]) - max(x0, r[0][0]) > 0]
                if not more or _CAPTION.match(" ".join(w[4] for w in more[0])):
                    break
                bottoms.append(b2)
                top, foot = t2, b2
            out.append((x0, t, x1, b, bottoms, text))
    return out


def _captions_owning_none(captions: Sequence[Caption], boxes: Sequence[Box]) -> list[str]:
    """Each caption owns at most one box sharing its columns, within three lines above or below;
    the closest pairs on the page are tied first, so a far line cannot take a near caption's box.
    A box below is measured from the caption's last line above it, so a caption set on several
    lines over its table owns it."""
    pairs: list[tuple[float, int, int]] = []
    for c, (x0, t, x1, b, bottoms, _text) in enumerate(captions):
        h = b - t
        for i, box in enumerate(boxes):
            if min(x1, box[2]) - max(x0, box[0]) <= 0:
                continue
            if box[1] >= t:
                gap: float | None = box[1] - max(y for y in bottoms if y <= box[1] + h)
            else:
                gap = t - box[3] if t >= box[3] else None
            if gap is not None and -h <= gap <= 3 * h + 12:
                pairs.append((gap, c, i))
    tied: set[int] = set()
    owned: set[int] = set()
    for _gap, c, i in sorted(pairs):
        if c not in tied and i not in owned:
            tied.add(c)
            owned.add(i)
    return [cap[5] for c, cap in enumerate(captions) if c not in tied]


def _inside(a: Box, b: Box) -> bool:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6) >= NESTED_SHARE


def page_names_a_table(page: Any) -> bool:
    """Whether the page sets a table caption: at the start of a text line, or of a column run."""
    return _names_a_table(_read(page))


def _names_a_table(p: _Page) -> bool:
    return bool(_PAGE_GATE.search(p.page.get_text()) or _captions(p))


def _continues_from(
    p: _Page, boxes: Sequence[tuple[Box, list[Word], list[Rule]]], previous: Any
) -> bool:
    """Whether the page's first table carries on a table from ``previous``: it opens the page
    (nothing above it but a running head and a *Continued* line) and the page before draws two
    rules or more with the same left and right edges. A table's header rules count there even
    when its foot runs off that page."""
    if not boxes:
        return False
    box, inside, _down = min(boxes, key=lambda b: b[0][1])
    top = min(min(w[1] for w in inside), box[1])
    above = [ws for t, b, ws in p.lines if b <= top + 1]
    if len(above) > CONTINUED_LINES_ABOVE or any(len(ws) >= PROSE_WORDS for ws in above):
        return False
    across = _read_ink(previous).across
    aligned = [
        r for r in across if abs(r[1] - box[0]) < RULE_ALIGN and abs(r[2] - box[2]) < RULE_ALIGN
    ]
    return len(aligned) >= 2


def _needs_no_caption(p: _Page, box: Box, rows: Sequence[Sequence[str]]) -> bool:
    """Whether a box on a page that names no table is one all the same: heads between its first two
    rules, every column headed and no head a figure, rows below them that mostly fill two cells or
    more, and no more rules than one a row. Strict, because nothing on the page says there is a
    table: a plot's grid, a code listing between two rules and a contents box all fail it."""
    rules = sorted(
        y
        for y, x0, x1 in _ink(p).across
        if abs(x0 - box[0]) < RULE_ALIGN
        and abs(x1 - box[2]) < RULE_ALIGN
        and box[1] - 1 <= y <= box[3] + 1
    )
    if not 2 <= len(rules) <= len(rows) + 1:
        return False
    middles = [
        (t + b) / 2 for t, b, ws in p.lines if any(box[0] - 4 <= w[0] <= box[2] for w in ws)
    ]
    heads = sum(rules[0] < y < rules[1] for y in middles)
    if not 1 <= heads <= HEAD_LINES or not any(rules[1] < y <= box[3] + 1 for y in middles):
        return False
    if not all(c.strip() for c in rows[0]):
        return False
    if any(_FIGURE.match(c.strip()) for c in rows[0]):
        return False
    filled = [sum(bool(c.strip()) for c in r) >= 2 for r in rows[1:]]
    return sum(filled) * 2 > len(filled)


def find_on_page(page: Any, *, gated: bool = True, previous: Any = None) -> PageTables:
    """Every table on ``page``. With ``gated``, a page that sets no table caption is not read,
    unless its first table carries on one from ``previous`` (the page before, when given); of such
    a page only the tables that need no caption are kept (:func:`_needs_no_caption`).

    A box inside another box is the same table seen twice and is dropped."""
    result = PageTables()
    p = _read(page)
    boxes = None
    if gated and not _names_a_table(p):
        boxes = _boxes(p)
        if previous is None or not _continues_from(p, boxes, previous):
            boxes = [x for x in boxes if _needs_no_caption(p, x[0], grid(x[1], x[2]))]
            if not boxes:
                return result
    result.read = True
    boxes = _boxes(p) if boxes is None else boxes
    boxes = [
        x
        for i, x in enumerate(boxes)
        if not any(
            j != i and _inside(x[0], y[0]) and not _inside(y[0], x[0]) for j, y in enumerate(boxes)
        )
    ]
    for box, words, down in boxes:
        rows = grid(words, down)
        reasons = checks(rows)
        if reasons:
            result.uncertain.append(UncertainTable(box, reasons))
        else:
            result.tables.append(FoundTable(box, rows))
    result.captions_without_table = _captions_owning_none(_captions(p), [b for b, _w, _d in boxes])
    return result
