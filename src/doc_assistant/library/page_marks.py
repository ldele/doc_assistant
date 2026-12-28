"""Where a cited passage is printed on its page (ROADMAP 24, ADR-050 D5 and its addendum).

A passage is text cut from the stored markdown; a page picture has only positions. This module
finds the page's own printed words that are the passage and returns the areas they cover, so the
viewer can mark them on the picture.

**It never guesses.** Letters are matched, not looks: a stretch of the passage counts only where
the same run of letters is printed once on the page, and when too little of the passage is found
the page is declined (``not_found``) rather than marked somewhere likely. What is marked but
incomplete says so (``part``).

Computed when asked, stored nowhere: the page is read from the file, the passage from the cache.
The matching (`match_words`) and the shapes (`areas_of`) are pure; `mark_page` reads one open
page, `passage_place` finds a cited passage's text and opens the file.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import structlog

from doc_assistant.ingest.chunking import PAGE_MARKER

log = structlog.get_logger(__name__)

#: ``x0, y0, x1, y1``. Points while matching, shares of the page (0 to 1) once returned.
Box = tuple[float, float, float, float]
PageState = Literal["marked", "part", "not_found"]

#: Letters in a row that make a match worth believing, when they are printed once on the page.
#: Structural: two or three words, long enough that common phrases rarely repeat by chance and
#: short enough to survive a formula in the middle of a sentence.
SEED_LETTERS = 14
#: A match this long stands on its own. A shorter one counts only in the passage's own order
#: beside a longer one: a paper repeats its short phrases.
LONE_LETTERS = 40
#: Below this share of the passage's letters found, the page is declined; from the second one up,
#: the mark is called whole. Between them it is called a part.
FOUND_MIN = 0.6
WHOLE_MIN = 0.9
#: Words between two matches are taken as the passage's own (a formula, read in another order)
#: only when the passage has this share of their letters between the same two matches.
FILL_SHARE = 0.6
#: A passage of fewer letters than a seed (a heading at the foot of a page) is placed only whole,
#: as whole words, printed once. Under this many it is not looked for.
SHORT_LETTERS = 6
#: Two boxes are drawn as one across at most this many line heights: further apart there is a
#: picture or a blank between them, and that is not the passage.
JOIN_LINES = 2.5
#: Added above and below each box, in line heights: a word's measured box stops short of its tall
#: letters.
PAD_LINES = 0.15
#: A table's column names may be printed above its first rule, this many lines at most.
TABLE_HEAD_LINES = 4
#: A column's edge: the most lines, as a share, that may cross a gutter (a title, a wide table)...
GUTTER_CROSSED = 0.2
#: ...and the fewest that must sit on each side of it.
COLUMN_SHARE = 0.15

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG = re.compile(r"</?(?:br|sup|sub|u|b|i|mark)\s*/?>", re.IGNORECASE)
#: The address half of a markdown link: written by the reader, printed nowhere.
_LINK_TARGET = re.compile(r"\]\((?:[a-z][a-z0-9+.-]*:|#|www\.)[^)\s]*\)", re.IGNORECASE)

#: A line that holds only a number, at the end of a page's text: the page's own number.
_PAGE_NUMBER = re.compile(r"(?:\A|\n)[ \t]*\d{1,4}\s*\Z")


@dataclass(frozen=True)
class PageWord:
    """One printed word: its box in points as the page is shown, and the line it belongs to."""

    box: Box
    text: str
    line: tuple[int, int]


@dataclass(frozen=True)
class PageMark:
    """The passage's place on one page.

    ``areas`` are shares of the page's width and height, so a picture of any size can carry them.
    ``column`` is named only when the page is printed in two columns and the mark starts inside
    one; ``top`` is how far down the page it starts.
    """

    page: int
    state: PageState
    areas: list[Box] = field(default_factory=list)
    column: Literal["left", "right"] | None = None
    top: float | None = None


@dataclass(frozen=True)
class PassagePlace:
    """A passage's place in its document: one entry per page it is printed on, in order.

    Empty ``pages`` means the app cannot say which pages hold it, or cannot open the file.
    """

    document_id: str
    pages: list[PageMark] = field(default_factory=list)


# --- letters ---------------------------------------------------------------------------------- #


def letters(text: str) -> str:
    """Only the letters and digits of ``text``, lower-cased, ligatures and accents undone.

    Spaces and punctuation go, so a word cut at a line's end, a letter-spaced title and a
    markdown star all compare equal to what the page prints.
    """
    flat = unicodedata.normalize("NFKD", text)
    return "".join(c for c in flat if c.isalnum()).casefold()


def _printed_text(markdown: str) -> str:
    """``markdown`` without what the reader added: comments, tags, link addresses."""
    text = _COMMENT.sub(" ", markdown)
    text = _LINK_TARGET.sub("]", text)
    return _TAG.sub(" ", text)


# --- matching --------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Match:
    """``size`` letters equal from ``p`` in the passage and from ``g`` on the page."""

    p: int
    g: int
    size: int


def _once(text: str, k: int) -> dict[str, int]:
    """Every run of ``k`` letters that occurs exactly once in ``text``, with its place."""
    seen: dict[str, int] = {}
    for i in range(len(text) - k + 1):
        run = text[i : i + k]
        seen[run] = -1 if run in seen else i
    return {run: i for run, i in seen.items() if i >= 0}


def _matches(passage: str, page: str) -> list[_Match]:
    """Stretches of the passage printed on the page, longest first, none overlapping another."""
    k = SEED_LETTERS
    on_page = _once(page, k)
    found: set[_Match] = set()
    until: dict[int, int] = {}  # shift between the two texts -> where its last match ended
    for run, p in sorted(_once(passage, k).items(), key=lambda x: x[1]):
        g = on_page.get(run)
        if g is None or p < until.get(g - p, 0):
            continue  # not there once, or inside the match an earlier seed grew into
        a, end, shift = p, p + k, g - p
        while a > 0 and a + shift > 0 and passage[a - 1] == page[a + shift - 1]:
            a -= 1
        while end < len(passage) and end + shift < len(page) and passage[end] == page[end + shift]:
            end += 1
        found.add(_Match(a, a + shift, end - a))
        until[shift] = end

    kept: list[_Match] = []
    for m in sorted(found, key=lambda m: (-m.size, m.p)):
        start, stop, shift = m.p, m.p + m.size, m.g - m.p
        for other in kept:  # the longer match keeps what both claim, on either side
            for lo, hi in (
                (other.p, other.p + other.size),
                (other.g - shift, other.g - shift + other.size),
            ):
                if lo <= start < hi:
                    start = hi
                if lo < stop <= hi:
                    stop = lo
        if stop - start >= SEED_LETTERS:
            kept.append(_Match(start, start + shift, stop - start))
    return kept


def _in_order(matches: Sequence[_Match]) -> list[_Match]:
    """The heaviest set of matches that follow each other on the page as in the passage."""
    ms = sorted(matches, key=lambda m: m.p)
    best = [m.size for m in ms]
    back = [-1] * len(ms)
    for i, m in enumerate(ms):
        for j in range(i):
            if ms[j].g + ms[j].size <= m.g and best[j] + m.size > best[i]:
                best[i], back[i] = best[j] + m.size, j
    if not ms:
        return []
    at = max(range(len(ms)), key=lambda i: best[i])
    chain: list[_Match] = []
    while at >= 0:
        chain.append(ms[at])
        at = back[at]
    return chain[::-1]


def match_words(passage: str, words: Sequence[str]) -> tuple[set[int], float]:
    """Which of the page's ``words`` are the passage, and how much of the passage they hold.

    ``passage`` is markdown; ``words`` are the page's, in the order the file prints them. Pure.
    """
    want = letters(_printed_text(passage))
    page_letters: list[str] = []
    owner: list[int] = []
    for i, word in enumerate(words):
        flat = letters(word)
        page_letters.append(flat)
        owner.extend([i] * len(flat))
    page = "".join(page_letters)
    if len(want) < SEED_LETTERS:
        return _match_short(want, page_letters, owner)

    everything = _matches(want, page)
    chain = _in_order(everything)
    if not chain:
        return set(), 0.0
    kept = chain + [m for m in everything if m not in chain and m.size >= LONE_LETTERS]
    kept.sort(key=lambda m: m.p)

    # A word counts when most of its letters are in a match: a match runs on by chance into the
    # first letter or two of whatever comes next.
    held = [0] * len(words)
    for m in kept:
        for at in range(m.g, m.g + m.size):
            held[owner[at]] += 1
    marked = {i for i, n in enumerate(held) if n and n * 2 > len(page_letters[i])}
    found = sum(m.size for m in kept)

    for a, b in pairwise(kept):
        ours = Counter(want[a.p + a.size : b.p])
        printed = Counter(page[a.g + a.size : b.g]) if b.g > a.g else Counter()
        shared = sum((ours & printed).values())
        if printed and shared >= FILL_SHARE * sum(printed.values()):
            marked.update(range(owner[a.g + a.size - 1] + 1, owner[b.g]))
            found += shared
    return marked, min(1.0, found / len(want))


def _match_short(
    want: str, page_letters: Sequence[str], owner: Sequence[int]
) -> tuple[set[int], float]:
    """A passage shorter than a seed: whole words that spell all of it, printed once."""
    page = "".join(page_letters)
    at = page.find(want) if len(want) >= SHORT_LETTERS else -1
    if at < 0 or page.find(want, at + 1) >= 0:
        return set(), 0.0
    first, last = owner[at], owner[at + len(want) - 1]
    if "".join(page_letters[first : last + 1]) != want:
        return set(), 0.0
    return set(range(first, last + 1)), 1.0


# --- shapes ----------------------------------------------------------------------------------- #


def _union(boxes: Iterable[Box]) -> Box:
    bs = list(boxes)
    return (
        min(b[0] for b in bs),
        min(b[1] for b in bs),
        max(b[2] for b in bs),
        max(b[3] for b in bs),
    )


def _line_height(boxes: Sequence[Box]) -> float:
    """The middle height of ``boxes``: a line of the text, whatever its formulas do."""
    return sorted(b[3] - b[1] for b in boxes)[len(boxes) // 2]


def areas_of(words: Sequence[PageWord], marked: set[int]) -> list[Box]:
    """The boxes to draw for the ``marked`` words, none holding a word that is not marked. Pure.

    Boxes are joined while the joined one still holds only the passage, so a paragraph is one
    box, and a first or last line the passage shares with other text is its own. A mark with no
    letter in it (a minus, a rule) belongs to whatever surrounds it. In reading order.
    """
    others = sorted(
        (
            ((w.box[1] + w.box[3]) / 2, (w.box[0] + w.box[2]) / 2)
            for i, w in enumerate(words)
            if i not in marked and letters(w.text)
        ),
    )
    heights = [y for y, _x in others]
    ours = [words[i].box for i in sorted(marked) if letters(words[i].text)]
    if not ours:
        return []
    reach = JOIN_LINES * _line_height(ours)

    def join(a: Box, b: Box) -> Box | None:
        if b[1] - a[3] > reach or a[1] - b[3] > reach:
            return None
        x0, y0, x1, y1 = both = _union((a, b))
        inside = others[bisect_left(heights, y0) : bisect_right(heights, y1)]
        return None if any(x0 <= x <= x1 for _y, x in inside) else both

    boxes: list[Box] = []
    for box in ours:
        both = join(boxes[-1], box) if boxes else None
        if both is None:
            boxes.append(box)
        else:
            boxes[-1] = both
    # A row that starts or ends the passage, or a formula's small letters, can leave pieces that
    # join only once their neighbours have grown.
    settled = False
    while not settled:
        settled = True
        for i in range(len(boxes)):
            for j in range(len(boxes) - 1, i, -1):
                both = join(boxes[i], boxes[j])
                if both is not None:
                    boxes[i] = both
                    del boxes[j]
                    settled = False
    return boxes


def column_edge(words: Sequence[PageWord]) -> float | None:
    """Where the gutter is on a page printed in two columns, or None for any other page. Pure.

    Read from the page's own lines: the place in its middle half that the fewest lines cross,
    when nearly none do and both sides hold their share.
    """
    lines: dict[tuple[int, int], list[Box]] = {}
    for w in words:
        lines.setdefault(w.line, []).append(w.box)
    spans = [(u[0], u[2]) for u in (_union(bs) for bs in lines.values()) if u[2] - u[0] > 0]
    if len(spans) < 8:
        return None
    left, right = min(s[0] for s in spans), max(s[1] for s in spans)
    width = right - left
    best: tuple[int, float] | None = None
    edges = sorted({e for s in spans for e in s if left + width / 4 < e < right - width / 4})
    for a, b in pairwise(edges):
        x = (a + b) / 2
        crossed = sum(1 for s in spans if s[0] < x < s[1])
        if best is None or (crossed, -(b - a)) < best:
            best = (crossed, -(b - a))
            at = x
    if best is None or best[0] > GUTTER_CROSSED * len(spans):
        return None
    on_left = sum(1 for s in spans if s[1] <= at)
    on_right = sum(1 for s in spans if s[0] >= at)
    if min(on_left, on_right) < COLUMN_SHARE * len(spans):
        return None
    return at


# --- one page --------------------------------------------------------------------------------- #


def _page_words(page: Any) -> list[PageWord]:
    """The page's words in the file's order, their boxes as the page is shown (rotation undone)."""
    import pymupdf

    turn = page.rotation_matrix if page.rotation else None
    out: list[PageWord] = []
    for x0, y0, x1, y1, text, block, line, _n in page.get_text("words"):
        box: Box = (x0, y0, x1, y1)
        if turn is not None:
            r = pymupdf.Rect(box) * turn  # type: ignore[no-untyped-call]
            r.normalize()
            box = (r.x0, r.y0, r.x1, r.y1)
        out.append(PageWord(box, text, (block, line)))
    return out


def _table_words(
    boxes: Sequence[Box], words: Sequence[PageWord], rows: str
) -> tuple[set[int], float]:
    """Which printed words are the table ``rows`` (markdown), and how much of it they hold.

    ``boxes`` are the page's tables, as the finder that read them at indexing draws them
    (`ingest.table_rules`). The rows are looked for only inside one: a cell's text is short and
    repeats, so it says nothing about a place on its own. Whole printed lines are taken, from the
    first that matches to the last.
    """
    want = Counter(filter(None, map(letters, _printed_text(rows).replace("|", " ").split())))
    total = sum(len(w) * n for w, n in want.items())
    best: tuple[set[int], float] = (set(), 0.0)
    if not total:
        return best
    above = TABLE_HEAD_LINES * _line_height([w.box for w in words]) if words else 0.0
    for x0, top, x1, foot in boxes:
        near = [
            i
            for i, w in enumerate(words)
            if x0 - 3 <= (w.box[0] + w.box[2]) / 2 <= x1 + 3
            and top - above <= (w.box[1] + w.box[3]) / 2 <= foot + 1
        ]
        lines = _rows_of(words, near)
        order = [i for line in lines for i in line]
        hits, _share = match_words(rows, [words[i].text for i in order])
        hit = {order[n] for n in hits}
        ours = [
            n for n, line in enumerate(lines) if 2 * sum(1 for i in line if i in hit) >= len(line)
        ]
        if not ours:
            continue
        taken = [i for line in lines[ours[0] : ours[-1] + 1] for i in line]
        printed = Counter(filter(None, (letters(words[i].text) for i in taken)))
        shared = sum(len(w) * n for w, n in (printed & want).items())
        if shared < WHOLE_MIN * sum(len(w) * n for w, n in printed.items()):
            continue  # the box holds text the passage does not have: another table
        if shared / total > best[1]:
            best = (set(taken), shared / total)
    return best


def _rows_of(words: Sequence[PageWord], chosen: Iterable[int]) -> list[list[int]]:
    """The ``chosen`` words as printed lines, top to bottom, each left to right."""
    lines: list[list[int]] = []
    for i in sorted(chosen, key=lambda i: (words[i].box[1] + words[i].box[3], words[i].box[0])):
        middle = (words[i].box[1] + words[i].box[3]) / 2
        if lines:
            head = words[lines[-1][0]].box
            if head[1] <= middle <= head[3]:
                lines[-1].append(i)
                continue
        lines.append([i])
    return [sorted(line, key=lambda i: words[i].box[0]) for line in lines]


def _table_boxes(page: Any) -> list[Box]:
    """Where the page's tables are. None on a turned page: the finder reads it unturned."""
    from doc_assistant.ingest.table_rules import find_on_page

    return [] if page.rotation else [t.box for t in find_on_page(page, gated=False).tables]


def _split_tables(passage: str) -> list[tuple[bool, str]]:
    """``passage`` cut into running text and tables (runs of two ``|`` lines or more), in order;
    the flag says which is a table."""
    parts: list[tuple[bool, list[str]]] = []
    for line in passage.split("\n"):
        table = line.lstrip().startswith("|")
        if not parts or parts[-1][0] != table:
            parts.append((table, []))
        parts[-1][1].append(line)
    return [(table and len(lines) > 1, "\n".join(lines)) for table, lines in parts]


def mark_page(page: Any, number: int, passage: str) -> PageMark:
    """The passage's place on one open PDF page. ``passage`` is its markdown on that page."""
    words = _page_words(page)
    parts = _split_tables(passage)
    boxes = _table_boxes(page) if any(is_table for is_table, _text in parts) else []
    marked: set[int] = set()
    size = found = 0.0
    prose: list[str] = []
    for is_table, text in parts:
        cells, share = _table_words(boxes, words, text) if is_table else (set[int](), 0.0)
        if share < FOUND_MIN:
            prose.append(text)  # running text, or a table the finder does not draw: read as text
            continue
        weight = len(letters(_printed_text(text)))
        size, found, marked = size + weight, found + share * weight, marked | cells
    rest = "\n".join(prose)
    weight = len(letters(_printed_text(rest)))
    if weight >= SHORT_LETTERS or not marked:
        in_prose, share = match_words(rest, [w.text for w in words])
        size, found, marked = size + weight, found + share * weight, marked | in_prose
    share = found / size if size else 0.0
    areas = areas_of(words, marked)
    if share < FOUND_MIN or not areas:
        return PageMark(number, "not_found")

    width, height = page.rect.width, page.rect.height
    pad = PAD_LINES * _line_height([words[i].box for i in marked])
    first = words[min(marked)].box
    edge = column_edge(words)
    column: Literal["left", "right"] | None = None
    if edge is not None and not any(a[0] < edge < a[2] for a in areas[:1]):
        column = "left" if first[2] <= edge else "right"
    return PageMark(
        page=number,
        state="marked" if share >= WHOLE_MIN else "part",
        areas=[
            (
                max(0.0, a[0] / width),
                max(0.0, (a[1] - pad) / height),
                min(1.0, a[2] / width),
                min(1.0, (a[3] + pad) / height),
            )
            for a in areas
        ],
        column=column,
        top=max(0.0, min(1.0, first[1] / height)),
    )


def page_slices(text: str, start: int, end: int) -> list[tuple[int, str]]:
    """The passage ``text[start:end]`` cut at the page breaks inside it, each with its page.

    Pure. A page number read as text is left out, and so is a page that holds only a letter or two
    of the passage, unless it has no other. Empty when the text carries no page markers.
    """
    from doc_assistant.library.source_view import page_for_offset

    page = page_for_offset(text, start)
    pieces: list[tuple[int | None, str]] = []
    at = start
    for m in PAGE_MARKER.finditer(text, start, end):
        pieces.append((page, text[at : m.start()]))
        page, at = int(m.group(1)), m.end()
    pieces.append((page, text[at:end]))

    sized = [
        (number, kept, len(letters(_printed_text(kept))))
        for number, piece in pieces
        if number is not None
        for kept in [_PAGE_NUMBER.sub("", piece)]
    ]
    enough = [(number, kept) for number, kept, n in sized if n >= SHORT_LETTERS]
    return enough or [(number, kept) for number, kept, n in sized if n]


def mark_file(path: Path, slices: Sequence[tuple[int, str]]) -> list[PageMark]:
    """Each slice's place on its page of the PDF at ``path``. A page that raises is declined."""
    from doc_assistant.ingest.pdf_fonts import open_pdf

    out: list[PageMark] = []
    with open_pdf(path, pages=[number - 1 for number, _ in slices]) as doc:
        for number, passage in slices:
            if not 1 <= number <= doc.page_count:
                continue
            try:
                out.append(mark_page(doc[number - 1], number, passage))
            except Exception as e:  # one odd page must not cost the reader the picture
                log.warning("page_mark_failed", page=number, file=path.name, error=str(e))
                out.append(PageMark(number, "not_found"))
    return out


# --- a cited passage -------------------------------------------------------------------------- #


def _span_in_cache(meta: dict[str, Any]) -> tuple[str, int, int] | None:
    """The document's stored text and the passage's span in it: the parent's when it has one, as
    in `library.chunks.get_chunk_context`. None when either is missing or no longer fits."""
    from doc_assistant.library.chunks import text_holding

    lead = "parent_" if "parent_char_start" in meta else ""
    try:
        start, end = int(meta[f"{lead}char_start"]), int(meta[f"{lead}char_end"])
    except (KeyError, TypeError, ValueError):
        return None
    text = text_holding(meta, start, end)  # this library's own copy, also after a move
    return None if text is None else (text, start, end)


def _mark_figure(path: Path, figure_id: str) -> list[PageMark]:
    """A figure's own place: the box its detection recorded. Empty for a figure without one."""
    import pymupdf

    from doc_assistant.db.models import Figure
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        figure = session.get(Figure, figure_id)
        if figure is None or figure.page is None:
            return []
        number = figure.page
        box = (figure.bbox_x0, figure.bbox_y0, figure.bbox_x1, figure.bbox_y1)
    with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]
        if not 1 <= number <= doc.page_count:
            return []
        page = doc[number - 1]
        x0, y0, x1, y1 = box
        if x0 is None or y0 is None or x1 is None or y1 is None or page.rotation:
            return [PageMark(number, "not_found")]
        width, height = page.rect.width, page.rect.height
        edge = column_edge(_page_words(page))
        column: Literal["left", "right"] | None = None
        if edge is not None:
            column = "left" if x1 <= edge else "right" if x0 >= edge else None
        area = (
            max(0.0, x0 / width),
            max(0.0, y0 / height),
            min(1.0, x1 / width),
            min(1.0, y1 / height),
        )
        return [PageMark(number, "marked", [area], column, area[1])]


def passage_place(chunk_key: str, chroma: Any) -> PassagePlace | None:
    """Where a cited passage is printed, page by page, or None for a key nothing knows.

    No pages when it cannot be said: a file that is not there, a format without pages, a passage
    whose place in the text was never found. A page of it that could not be marked is in the list
    as ``not_found``.
    """
    from doc_assistant.library.chunks import _chunk_metadata
    from doc_assistant.library.source_view import get_source_view

    found = _chunk_metadata(chunk_key, chroma)
    if found is None:
        return None
    document_id, meta = found
    view = get_source_view(document_id)
    if view is None or not view.pageable or not view.available or view.path is None:
        return PassagePlace(document_id)
    path = Path(view.path)
    try:
        if meta.get("chunk_type") == "figure" and meta.get("figure_id"):
            return PassagePlace(document_id, _mark_figure(path, str(meta["figure_id"])))
        span = _span_in_cache(meta)
        if span is None:
            return PassagePlace(document_id)
        return PassagePlace(document_id, mark_file(path, page_slices(*span)))
    except (OSError, RuntimeError) as e:  # a file PyMuPDF cannot open: no place, never an error
        log.warning("passage_place_failed", file=path.name, error=str(e))
        return PassagePlace(document_id)
