"""Where a document's reference list is, so the readers of its prose can leave it out (KI-59).

A bibliography repeats fifty surnames several times each and quotes fifty titles, so it would fill
a keyword list with names and pass for the first mention of a concept. What follows it is often the
document's own text: an appendix, methods, or a conclusion a two-column page put late. So the list
is cut and the rest is kept, section by section:

* a **references** section goes, up to a figure or table caption printed after the list, and the
  list may carry on under a later heading;
* **back matter** after it (funding, author contributions, an index) goes with it;
* any other section stays, less any run of entries inside it: a page read out of order can leave
  most of a list under the heading of the section before;
* a heading with no word in it (a page number, a logo read as ``ll``) starts nothing.

Pure: text in, character spans out. It does not import ``ingest.citations``, whose rules for an
entry these follow: the ingest package loads the embedding stack, and this runs when a panel
opens. A unit test holds the two together.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

#: A character range of a text, end exclusive.
Span = tuple[int, int]

#: **Structural, not corpus-tuned.** A list this far into a document is taken at its heading's
#: word. Before it, the section must also read as a list: a paper with a long appendix has its list
#: in the first half, and a paper may also discuss references there.
REFERENCE_SECTION_MIN_POSITION = 0.5

#: Fewest entries that make a list. ``ingest.citations`` asks the same of one with no heading.
ENTRIES_MIN = 3

#: The longest paragraph read as one entry, as ``ingest.citations.ENTRY_MAX_CHARS``.
ENTRY_MAX_CHARS = 1500

#: The longest stray paragraph between two entries still read as part of the list: the end of an
#: entry broken over a page or a column. About three lines.
ENTRY_GAP_MAX_CHARS = 300

#: A heading that is *only* the word, once numbering and markdown emphasis are discounted.
#: "References  |  109" is a page footer, not a section. ``## **References**`` is what the PDF
#: reader usually writes; a first rule without the emphasis fired on 25 of 97 documents.
_REFERENCE_HEADING = re.compile(
    r"^[ \t]*#{0,6}[ \t]*(?:\d+\.?[ \t]*)?[*_]{0,2}[ \t]*"
    r"(?:references(?:[ \t]+cited)?|reference[ \t]+list|list[ \t]+of[ \t]+references|bibliography|"
    r"works[ \t]+cited|literature[ \t]+cited)"
    r"[ \t]*[.:]?[ \t]*[*_]{0,2}[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)

#: A later list's own heading: *Methods References*, *Highlighted References:*.
_REFERENCE_TITLE = re.compile(
    r"^(?:\w+\s+){0,3}(?:references(?:\s+cited)?|bibliography|works\s+cited|literature\s+cited)"
    r"\s*[.:]?$",
    re.IGNORECASE,
)
#: Sections about the paper rather than its subject.
_BACK_MATTER = re.compile(
    r"^(?:\d+\.?\s*)?(?:acknowledge?ments?|author(?:s|'s|s')?\s+(?:contributions?|information|"
    r"details|statement)|authorship|(?:conflicts?|declarations?|competing)\b.*\binterests?|"
    r"declarations?|funding|financial\s+support|ethic(?:s|al)\b.*|consent\s+(?:to|for)\b.*|"
    r"(?:data|code)\b.*\bavailability(?:\s+statement)?|additional\s+information|"
    r"publisher\W?s\s+note|pre-?publication\s+history|publish\s+with\b.*|open\s+access|"
    r"rights\s+and\s+permissions|reprints?\b.*|correspondence\b.*|(?:subject\s+)?index)\s*[.:]?$",
    re.IGNORECASE,
)

#: A caption: its label, a number, then punctuation or emphasis ("Figure 9. Two models"), which a
#: sentence naming a figure does not have.
_CAPTION = re.compile(
    r"^[ \t]*[*_]{0,3}(?:extended[ \t]+data[ \t]+|supplementary[ \t]+)?(?:fig(?:ure)?|table)\.?"
    r"[ \t]*s?\d+[a-z]?[*_ \t]*[.:|\u2223]",
    re.IGNORECASE | re.MULTILINE,
)

_MARKER = r"(?:[-*]\s+)?(?:\*\*)?(?:\[\d{1,3}\]|\d{1,3}\.)(?:\*\*)?\s+"
_NUMBERED = re.compile(rf"^{_MARKER}")
_BULLET = re.compile(r"^[-*]\s+")
_CAP = r"[A-Z\u00c0-\u00d6\u00d8-\u00de]"
_NAME = rf"{_CAP}[\w'\u2019\-]+"
_PARTICLES = r"(?:(?:van|von|der|den|de|di|da|du|dos|del|la|le)\s+)*"
#: How an author list opens: `Smith, J.` · `Smith J,` · `J. Smith` · `Jacob Devlin, Ming-Wei` ·
#: `Stephen Robertson and`. Emphasis is taken off first.
_AUTHORS = re.compile(
    rf"^{_PARTICLES}(?:{_NAME}(?:\s{_NAME})?,?\s+(?:{_CAP}\.?[\s\-]?){{1,4}}(?=[\s,.;:&(]|$)|"
    rf"(?:{_CAP}\.[\s\-]*){{1,4}}\s*{_PARTICLES}{_NAME}|"
    rf"{_NAME}(?:\s+(?:{_CAP}\.?|{_NAME})){{0,3}}(?:,\s+{_CAP}|\s+(?:and|&)\s+{_CAP}|\s+et\s+al))"
)
_YEAR = re.compile(r"(?<!\d)(?:1[89]|20)\d{2}[a-z]?(?!\d)")

_PAGE_MARKER = re.compile(r"<!--\s*page:\d+\s*-->")
#: A paragraph break, or a line that opens as an entry: lists are often set one entry a line.
_BREAK = re.compile(rf"\n[ \t]*\n\s*|\n(?=[ \t]*(?:[-*]\s|{_MARKER}))")


def _plain(heading: str) -> str:
    return " ".join(re.sub(r"[*_#]", "", heading).split())


def _paragraphs(text: str, start: int, end: int) -> list[Span]:
    out: list[Span] = []
    at = start
    for cut in _BREAK.finditer(text, start, end):
        out.append((at, cut.start()))
        at = cut.end()
    out.append((at, end))
    return [(a, b) for a, b in out if text[a:b].strip()]


def is_entry(paragraph: str) -> bool:
    """Whether a paragraph reads as one reference: it opens on authors, after its number if it
    has one, and holds a year."""
    p = _PAGE_MARKER.sub("", paragraph).strip()
    if not p or len(p) >= ENTRY_MAX_CHARS or not _YEAR.search(p):
        return False
    p = _BULLET.sub("", _NUMBERED.sub("", p))
    return bool(_AUTHORS.match(re.sub(r"[*_]", "", p)))


def _is_furniture(paragraph: str) -> bool:
    return not re.search(r"[^\W\d_]{3}", _PAGE_MARKER.sub("", paragraph))


def _entry_runs(text: str, start: int, end: int) -> list[Span]:
    """The runs of at least ``ENTRIES_MIN`` entries in one section. Page numbers and one short
    stray paragraph between two entries do not end a run."""
    runs: list[Span] = []
    first = last = -1
    count = strays = 0

    def close() -> None:
        if count >= ENTRIES_MIN:
            runs.append((first, last))

    for a, b in _paragraphs(text, start, end):
        body = text[a:b]
        if is_entry(body):
            first = a if count == 0 else first
            last, count, strays = b, count + 1, 0
        elif count and not _is_furniture(body):
            strays += 1
            if strays > 1 or len(body.strip()) > ENTRY_GAP_MAX_CHARS:
                close()
                count = strays = 0
    close()
    return runs


def _reads_as_list(text: str, start: int, end: int) -> bool:
    spans = [(a, b) for a, b in _paragraphs(text, start, end) if not _is_furniture(text[a:b])]
    entries = sum(is_entry(text[a:b]) for a, b in spans)
    return entries >= ENTRIES_MIN and 2 * entries >= len(spans)


def reference_spans(
    text: str, *, min_position: float = REFERENCE_SECTION_MIN_POSITION
) -> list[Span]:
    """The character ranges of ``text`` that are its reference list and the back matter after it,
    in order and apart from each other. Empty when no references heading qualifies."""
    headings = [m for m in _HEADING.finditer(text) if not _is_furniture(m.group(1))]

    def section_end(at: int) -> int:
        return next((h.start() for h in headings if h.start() >= at), len(text))

    opening = next(
        (
            m
            for m in _REFERENCE_HEADING.finditer(text)
            if m.start() >= int(min_position * len(text))
            or _reads_as_list(text, m.end(), section_end(m.end()))
        ),
        None,
    )
    if opening is None:
        return []
    cuts: list[Span] = []

    def cut_list(start: int, after: int, end: int) -> None:
        caption = _CAPTION.search(text, after, end)
        if caption is None:
            cuts.append((start, end))
        else:
            cuts.append((start, caption.start()))
            cuts.extend(_entry_runs(text, caption.start(), end))

    cut_list(opening.start(), opening.end(), section_end(opening.end()))
    later = [h for h in headings if h.start() >= opening.end()]
    for i, heading in enumerate(later):
        end = later[i + 1].start() if i + 1 < len(later) else len(text)
        title = _plain(heading.group(1))
        if _REFERENCE_TITLE.match(title) or _BACK_MATTER.match(title):
            cut_list(heading.start(), heading.end(), end)
        else:
            cuts.extend(_entry_runs(text, heading.end(), end))
    merged: list[Span] = []
    for a, b in cuts:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _complement(cuts: Sequence[Span], length: int) -> list[Span]:
    out: list[Span] = []
    at = 0
    for a, b in cuts:
        if a > at:
            out.append((at, a))
        at = b
    if at < length:
        out.append((at, length))
    return out


def body_spans(text: str, *, min_position: float = REFERENCE_SECTION_MIN_POSITION) -> list[Span]:
    """What :func:`reference_spans` leaves: the document's own text, in order."""
    return _complement(reference_spans(text, min_position=min_position), len(text))


#: ``(passage, start, end)``: a part of one of a document's stored passages.
Piece = tuple[int, int, int]


def passage_pieces(passages: Sequence[str]) -> tuple[list[Piece], list[Piece]]:
    """One document's passages in reading order, taken apart: ``(its own text, its reference
    list)``.

    The list is found in the joined text, since neither the heading nor the entries keep to one
    passage, and mapped back. **A passage that holds both is split where the list starts or ends**:
    its body part is among the first, the rest among the second. Every character of every passage
    is in exactly one piece.
    """
    text = "\n".join(passages)
    cuts = reference_spans(text)
    marked = [(a, b, False) for a, b in _complement(cuts, len(text))]
    marked += [(a, b, True) for a, b in cuts]
    marked.sort()
    body: list[Piece] = []
    lists: list[Piece] = []
    position = at = 0
    for i, passage in enumerate(passages):
        end = position + len(passage)
        while at < len(marked) and marked[at][1] <= position:
            at += 1
        for start, stop, is_list in marked[at:]:
            if start >= end:
                break
            piece = (i, max(start - position, 0), min(stop, end) - position)
            if piece[1] < piece[2]:
                (lists if is_list else body).append(piece)
        position = end + 1
    return body, lists
