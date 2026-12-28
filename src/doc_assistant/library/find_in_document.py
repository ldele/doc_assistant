"""The places of some words in one document (ROADMAP 127): the sidebar's search with a paper open.

Exact words, from the document's extracted text: the same text the chat reads, so a word the
extraction lost is not found here either, and :class:`DocumentFind` says how many pages gave no
text. Accents, capitals, line breaks and markdown marks do not matter; a match starts at the start
of a word, so *graph* finds *graphs* and not *paragraph*.

**One line per page where the document's pages can be shown.** A common word is on a page dozens of
times: "attention" is 97 places on 14 pages of its own paper. Where no page can be shown (an EPUB,
a file that has gone), there is one line per place, with the text around it.

A place on a page's picture is found in the page's own printed words (:func:`words_on_page`), as
for a cited passage (`page_marks`), and is said not to be found rather than guessed. Nothing is
stored: the text is read from the cache, prepared once and kept for the few documents last asked.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import structlog

from doc_assistant.library.page_marks import PAD_LINES, Box, PageMark, PageWord, _page_words

log = structlog.get_logger(__name__)

#: Fewer letters than this match nearly every word, so nothing is looked for.
MIN_LETTERS = 2
#: Characters shown on each side of a match in a line of the list.
LINE_CONTEXT = 60
#: Characters given on each side where the text stands in for the page's picture.
WIDE_CONTEXT = 700
#: Lines given for a document whose pages cannot be shown, where each place is a line. The total is
#: always said. Bounded so a common word in a book does not send the whole book.
PLACES_KEPT = 200
#: Documents whose prepared text is kept between two key presses.
_KEPT_TEXTS = 4

FindState = Literal["found", "none", "too_short", "no_text"]

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
#: Lines the reader adds around words it read inside a figure; the page does not print them.
_FIGURE_TEXT = re.compile(r"-{3,} ?(?:Start|End) of picture text ?-{3,}")
_TAG = re.compile(r"</?(?:br|sup|sub|u|b|i|mark)\s*/?>", re.IGNORECASE)
_LINK_TARGET = re.compile(r"\]\((?:[a-z][a-z0-9+.-]*:|#|www\.)[^)\s]*\)", re.IGNORECASE)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
#: What markdown writes and a page does not print.
_MARKS = re.compile(r"\*+|`+|~~|^\s*#+\s|^\s*\|?[\s:|-]*-{3,}[\s:|-]*$|(?<!\w)_+|_+(?!\w)", re.M)
_SPACE = re.compile(r"[\s|]+")
#: The dots between a title and its page number in a list of contents.
_LEADERS = re.compile(r"(?:\s?[.\u2026\u00b7]){4,}")


@dataclass(frozen=True)
class FoundLine:
    """One line of the list. ``count`` is the matches it stands for: a page's, or one place's.

    ``wide_before`` and ``wide_after`` are the longer text around the match, given only when no
    page can be shown."""

    page: int | None
    count: int
    before: str
    match: str
    after: str
    wide_before: str | None = None
    wide_after: str | None = None


@dataclass(frozen=True)
class DocumentFind:
    """Where the words are. ``pages`` says the lines are pages that can be shown; ``total`` counts
    every match, the ones past :data:`PLACES_KEPT` included."""

    document_id: str
    state: FindState
    pages: bool = False
    total: int = 0
    lines: list[FoundLine] = field(default_factory=list)
    pages_without_text: int = 0


# --- the text --------------------------------------------------------------------------------- #


def fold(text: str) -> str:
    """``text`` lower-cased without accents, **one character for one**, so a place in it is the
    same place in ``text``."""
    table: dict[int, str] = {}
    for ch in set(text):
        if ch.isascii():
            continue
        base = unicodedata.normalize("NFKD", ch)[0]
        table[ord(ch)] = base.lower()[0] if base.isalnum() else base
    return text.lower() if not table else text.translate(table).translate(_ASCII_LOWER)


_ASCII_LOWER = {c: chr(c + 32) for c in range(ord("A"), ord("Z") + 1)}


def plain(markdown: str) -> str:
    """The text as a page prints it: without the reader's comments, tags, marks and link
    addresses, on one line."""
    text = _COMMENT.sub(" ", markdown)
    text = _FIGURE_TEXT.sub(" ", text)
    text = _IMAGE.sub(" ", text)
    text = _LINK_TARGET.sub("]", text)
    text = _MARKS.sub(" " if "|" in text else "", _TAG.sub(" ", text))
    text = _LEADERS.sub(" \u2026 ", _SPACE.sub(" ", unicodedata.normalize("NFKC", text)))
    return _SPACE.sub(" ", text).strip()


@dataclass(frozen=True)
class _Prepared:
    """A document's text cut at its pages: ``(page or None, text, folded text)``."""

    parts: tuple[tuple[int | None, str, str], ...]
    pages_without_text: int


@lru_cache(maxsize=_KEPT_TEXTS)
def _prepared(path: Path, stamp: int) -> _Prepared:
    from doc_assistant.ingest.reading import page_segments
    from doc_assistant.ingest.tables import strip_spliced_tables

    # A table read apart is a second copy of words the page's own text already has.
    segments = page_segments(strip_spliced_tables(path.read_text(encoding="utf-8")))
    parts = [(number if number > 0 else None, plain(text)) for number, text in segments]
    return _Prepared(
        tuple((page, text, fold(text)) for page, text in parts if text),
        sum(1 for page, text in parts if page is not None and not text),
    )


def _matcher(query: str) -> re.Pattern[str] | None:
    """The query as a pattern over folded text, or None when it is too short to look for."""
    words = fold(unicodedata.normalize("NFKC", query)).split()
    if sum(c.isalnum() for w in words for c in w) < MIN_LETTERS:
        return None
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(rf"(?<!\w){body}" if words[0][0].isalnum() else body)


def _side(text: str, start: int, end: int, width: int) -> tuple[str, str]:
    """The text on each side of ``text[start:end]``, cut at a word, with the cut marked."""
    before, after = text[max(0, start - width) : start], text[end : end + width]
    if start > width:
        before = "…" + before.partition(" ")[2]
    if end + width < len(text):
        after = after.rpartition(" ")[0] + "…"
    return before, after


# --- the search ------------------------------------------------------------------------------- #


def find_in_document(document_id: str, query: str) -> DocumentFind | None:
    """Every place of ``query`` in a document, or None when it is not in the library."""
    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest.cache import cache_candidates
    from doc_assistant.library.source_view import get_source_view

    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return None
        files = list(cache_candidates(doc.source_cache, doc.source_original))
    prepared: _Prepared | None = None
    for path in files:
        try:
            prepared = _prepared(path, path.stat().st_mtime_ns)
            break
        except OSError as e:
            log.warning("find_text_unreadable", file=path.name, error=str(e))
    if prepared is None:
        return DocumentFind(document_id, "no_text")
    view = get_source_view(document_id)
    shown = view is not None and view.available and view.pageable
    return search(document_id, prepared, query, pages=shown)


def search(document_id: str, prepared: _Prepared, query: str, *, pages: bool) -> DocumentFind:
    """The pure half of :func:`find_in_document`."""
    pattern = _matcher(query)
    if pattern is None:
        return DocumentFind(
            document_id, "too_short", pages, pages_without_text=prepared.pages_without_text
        )
    pages = pages and all(page is not None for page, _, _ in prepared.parts)
    lines: list[FoundLine] = []
    total = 0
    for page, text, folded in prepared.parts:
        hits = [m.span() for m in pattern.finditer(folded)]
        total += len(hits)
        for start, end in hits[:1] if pages else hits[: PLACES_KEPT - len(lines)]:
            before, after = _side(text, start, end, LINE_CONTEXT)
            wide = (None, None) if pages else _side(text, start, end, WIDE_CONTEXT)
            count = len(hits) if pages else 1
            lines.append(FoundLine(page, count, before, text[start:end], after, *wide))
    return DocumentFind(
        document_id,
        "found" if total else "none",
        pages,
        total,
        lines,
        prepared.pages_without_text,
    )


# --- on the page's picture -------------------------------------------------------------------- #


def match_printed(words: Sequence[PageWord], query: str) -> list[list[int]]:
    """The printed words of each match of ``query``, by index.

    The words are joined as they are printed, a word cut at a line's end put back together."""
    pattern = _matcher(query)
    if pattern is None:
        return []
    joined, owners = "", list[int]()
    for i, word in enumerate(words):
        if joined:
            before = words[i - 1]
            cut = before.line != word.line and re.search(r"\w[-\u00ad\u2010]$", joined)
            if cut:
                joined, owners = joined[:-1], owners[:-1]
            else:
                joined, owners = joined + " ", [*owners, i - 1]
        text = fold(unicodedata.normalize("NFKC", word.text))
        joined += text
        owners.extend([i] * len(text))
    return [
        sorted({owners[at] for at in range(*m.span()) if joined[at] != " "})
        for m in pattern.finditer(joined)
    ]


def words_on_page(document_id: str, page: int, query: str) -> PageMark | None:
    """Every match of ``query`` on one page's picture, or None when there is no such page to show.

    ``not_found`` when the words cannot be placed among the printed ones: a scanned page has none.
    """
    from doc_assistant.ingest.pdf_fonts import open_pdf
    from doc_assistant.library.source_view import get_source_view

    view = get_source_view(document_id)
    if view is None or not view.available or not view.pageable or view.path is None:
        return None
    try:
        with open_pdf(view.path, pages=[page - 1]) as pdf:
            if not 1 <= page <= pdf.page_count:
                return None
            opened = pdf[page - 1]
            words = _page_words(opened)
            width, height = opened.rect.width, opened.rect.height
    except (OSError, RuntimeError) as e:  # a file that does not open: no place, never an error
        log.warning("find_on_page_failed", file=Path(view.path).name, error=str(e))
        return PageMark(page, "not_found")
    areas = [
        _share(box, width, height)
        for match in match_printed(words, query)
        for box in _line_boxes(words, match)
    ]
    if not areas:
        return PageMark(page, "not_found")
    return PageMark(page, "marked", areas, None, min(a[1] for a in areas))


def _line_boxes(words: Sequence[PageWord], match: Sequence[int]) -> list[Box]:
    """One box for each line a match is printed on."""
    lines: dict[tuple[int, int], list[Box]] = {}
    for i in match:
        lines.setdefault(words[i].line, []).append(words[i].box)
    return [
        (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
        for boxes in lines.values()
    ]


def _share(box: Box, width: float, height: float) -> Box:
    pad = PAD_LINES * (box[3] - box[1])
    return (
        max(0.0, box[0] / width),
        max(0.0, (box[1] - pad) / height),
        min(1.0, box[2] / width),
        min(1.0, (box[3] + pad) / height),
    )
