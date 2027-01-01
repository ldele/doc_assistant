"""Citation extraction and internal library matching (Phase 4, tier 1).

Pure stdlib regex extraction. UI-agnostic. The pipeline is:

    raw markdown
        -> find References section
        -> split into refs
        -> parse each ref (`ingest.reference_entry`)
        -> match to library Document (DOI / author+year / fuzzy title)
        -> Citation rows persisted by the caller

Design notes
------------
* No new dependencies. SequenceMatcher (stdlib) is used for fuzzy title match.
* Extractor returns dataclasses (`ParsedCitation`). Persistence is the caller's
  job — keeps this module testable without a DB.
* `extraction_method` is recorded on each ParsedCitation so we can later
  distinguish tier-1 (regex) from tier-2 (LLM) and from manual entries.
* Confidence is a float in [0.0, 1.0] computed from which fields were parsed.
  This lets the UI sort/triage low-confidence refs.

This module is the data layer for Phase 4 — UI surfaces are built on top in
`commands.py` and consume these dataclasses unchanged.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np
import structlog
from sqlalchemy import select

from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope
from doc_assistant.db.shown import shown
from doc_assistant.ingest import reading
from doc_assistant.ingest.reference_entry import read_entry, read_year
from doc_assistant.ingest.tables import strip_spliced_tables

log = structlog.get_logger(__name__)


# ============================================================
# Patterns
# ============================================================

# A heading line holding only the word, emphasis and a full stop or colon allowed; and one stray
# mark before or after it, as OCR leaves around a scan's heading (`## \ **References** )`).
_SECTION_HEADING = re.compile(
    r"^#{1,6}\s*(?:[^\w\s#*]\s+)?\*{0,2}\s*"
    r"(references?(?:\s+(?:cited|list))?|list\s+of\s+references|bibliography|works\s+cited|"
    r"literature\s+cited)"
    r"\s*[.:]?\s*\*{0,2}\s*(?:[^\w\s]\s*)?$",
    re.IGNORECASE | re.MULTILINE,
)

_TERMINATING_HEADING = re.compile(
    r"^#{1,6}\s*\*{0,2}\s*"
    r"(acknowledg(e)?ments?|appendix|supplementary|supplemental|"
    r"author\s+contributions?|competing\s+interests?|funding|"
    r"data\s+availability|further\s+information|notes?)"
    r"\s*\*{0,2}\s*\b",
    re.IGNORECASE | re.MULTILINE,
)

_HEADING_LINE = re.compile(r"^#{1,6}\s+(\S.*)$", re.MULTILINE)

# An entry's opening at a line start: a bullet, a number (`12.`, `[12]`, `**12.**`), or both
# (`- [12]`). The reader indents some entries (`   - [25]`) and bolds some numbers.
_REF_START = re.compile(
    r"^[ \t]*(?:[-*]\s+(?:\*\*)?(?:\d{1,3}\.|\[\d{1,3}\])?(?:\*\*)?|"
    r"(?:\*\*)?(?:\d{1,3}\.|\[\d{1,3}\])(?:\*\*)?\s+)",
    re.MULTILINE,
)
# The number an entry opens with, and its style (`[n]` or `n.`).
_ENTRY_NUMBER = re.compile(r"^(?:[-*]\s+)?(?:\*\*)?(?:\[(\d{1,3})\]|(\d{1,3})\.)")
# A paragraph opening like an author list (`Cho, Kyunghyun,` · `Stephen Robertson and` ·
# `Jacob Devlin, Ming-Wei`): in a bulleted list, the reader leaves an entry after a page or column
# break unbulleted, so such a paragraph starts an entry of its own. Some journals set the first
# author in bold (`**Berlew EE** , Kuznetsov IA`).
# A PDF text layer often sets an accent as its own spacing character beside the letter
# (`Koutn`, U+00B4, `ik` for Koutník): it is part of the name.
_SPACING_ACCENTS = "\u0060\u00a8\u00b4\u00b8\u02c6\u02c7\u02d8\u02d9\u02da\u02dc\u02dd"
_NAME = r"[A-Z\u00c0-\u00d6\u00d8-\u00de][\w'\u2019\-" + _SPACING_ACCENTS + r"]+"
# The lowercase words that open or sit inside a surname (`van den Bosch F. C.`, `Gil de Paz A.`).
_PARTICLES = "van|von|der|den|de|di|da|du|dos|del|la|le"
_AUTHOR_OPENING_BASE = (
    rf"^(?:\*\*)?(?:(?:{_PARTICLES})\s)*(?:{_NAME},\s|{_NAME}\s(?:[A-Z]\.\s?)+[A-Z]?|"
    rf"[A-Z][a-z]+\s(?:[A-Z]\.\s)?{_NAME}(?:,|\sand\s)|"
    # `Berlew EE` · `Tepass U.` · `Fitzsimmons- Craft EE` · `Gil de Paz A.`: surname, then initials
    rf"{_NAME}(?:[\s-]+(?:(?:{_PARTICLES})\s)*{_NAME})*\s[A-Z]{{1,4}}(?:\*\*)?\s?[,.])"
)
# A first author set in bold, a group's name too (`**World Health Organization** . 2022`).
_BOLD_AUTHOR = rf"\*\*{_NAME}(?:[\s-]+{_NAME})*(?:\s[A-Z]{{1,4}})?\*\*\s?[,.]"
_AUTHOR_OPENING = re.compile(rf"{_AUTHOR_OPENING_BASE}|^{_BOLD_AUTHOR}")
# The last characters of an entry cut off mid-sentence (`Survive and Resist: The`): an entry
# itself ends on a full stop, a bracket or a number.
_MID_SENTENCE_END = tuple("abcdefghijklmnopqrstuvwxyz,;:-\u2013&")
# How an entry itself ends: a full stop, a bracket (`[PubMed: 8856656]`), a number, or a link or
# DOI as its last word (`https://doi.org/10.1016/s1046-2023(03)00029-x`,
# `cran.r-project.org/web/x`).
_ENTRY_END = re.compile(
    r"(?:[.)\]\d]|(?:https?://|doi:\s*|\b10\.)\S+|[\w.-]+\.[a-z]{2,}/\S*)$", re.IGNORECASE
)
# A bold first author inside a line (`PMID: 30287514 **Nässel DR** , Enell LE`): the reader ran two
# entries of a bold-author list together. The split before it is then judged as any other; a
# bullet before it (`- **Eta H**`) is the entry's own opening.
_INLINE_BOLD_AUTHOR = re.compile(rf"(?<=[^\s*-])[ \t]+(?={_BOLD_AUTHOR})")
# A first author written surname then initials, right after a number, with a year soon after
# (`MNRAS, 441, 3359 Finkelman I., Brosch N., 2011, ...`): two entries of an author-year list
# the reader ran onto one line.
_INLINE_AUTHOR_YEAR = re.compile(
    rf"(?<=\d)[ \t]+(?=(?:(?:{_PARTICLES})\s)*{_NAME}(?:\s(?:(?:{_PARTICLES})\s)*{_NAME})*"
    rf"\s(?:[A-Z]\.(?:-?[A-Za-z]\.)*\s?)+,[^\n]{{0,250}}?\b(?:19|20)\d{{2}}[a-z]?\b)"
)
# Page furniture between two paragraphs of a list: a page marker, a lone page number or `17 of 20`.
_PAGE_MARKER = re.compile(r"<!--\s*page:\d+\s*-->")
_PAGE_NUMBER_LINE = re.compile(r"^[ \t]*\d{1,4}(?:\s+of\s+\d{1,4})?[ \t]*$", re.MULTILINE)
# A lowercase word that opens a surname (`van Merrienboer, Bart`), not a sentence carried over.
_SURNAME_PARTICLE = re.compile(rf"^(?:{_PARTICLES})\s")
# A bracket-numbered list with no heading over it opens `[1]` at a line start.
_FIRST_BRACKET = re.compile(r"^[ \t]*(?:[-*]\s+)?\[1\]\s+\S", re.MULTILINE)

_YEAR_LOOSE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_INLINE_REF_BREAK = re.compile(r"(?<!\S)(\d{1,3})\.\s+(?=[A-ZÀ-Ÿ])")


# ============================================================
# Dataclasses
# ============================================================


#: The methods whose rows keep their entry's text, so their parts are read from it again when the
#: entry reader changes.
READ_FROM_TEXT = ("regex", "marked")


@dataclass
class ParsedCitation:
    """A single citation extracted from a source document's references section.

    Confidence is set by `score_confidence` based on which fields parsed.
    `extraction_method` distinguishes tier-1 ("regex"), a list read where a person marked it
    ("marked"), tier-2 ("llm"), etc. ``number`` is the one the paper prints (`12`, `AS17`), None
    for a list it does not number.
    """

    raw_text: str
    number: str | None = None
    doi: str | None = None
    title: str | None = None
    authors: str | None = None
    year: int | None = None
    extraction_method: str = "regex"
    confidence: float = 0.0


@dataclass
class ExtractionResult:
    """Result of running the tier-1 extractor on one document."""

    doc_id: str
    citations: list[ParsedCitation] = field(default_factory=list)
    references_section_found: bool = False
    section_char_offset: int | None = None
    notes: list[str] = field(default_factory=list)
    #: Most entries open with their number (``[12]``, ``12.``): a numbered list, so the body's
    #: bracketed numbers cite it (:func:`cited_up_to`).
    numbered: bool = False

    @property
    def count(self) -> int:
        return len(self.citations)

    @property
    def needs_tier2(self) -> bool:
        """Heuristic: refs section detected but parsed <5 refs -> messy format."""
        return self.references_section_found and self.count < 5


# ============================================================
# Section detection
# ============================================================


def _is_furniture_heading(title: str) -> bool:
    """Whether a heading holds no word: a journal's logo read as ``ll``, a page number. It is set
    at the head of a page, inside whatever the page carries on (`knowledge.reference_section` has
    the same rule)."""
    return re.search(r"[^\W\d_]{3}", title) is None


def _next_heading(markdown: str, pos: int) -> int | None:
    """Where the next heading that holds a word starts, or None."""
    return next(
        (
            m.start()
            for m in _HEADING_LINE.finditer(markdown, pos)
            if not _is_furniture_heading(m.group(1))
        ),
        None,
    )


def detect_references_section(markdown: str) -> tuple[int, int] | None:
    """Return (start, end) character offsets of the References section body.

    Returns None if no References-like heading is found. End offset is exclusive
    and points to the next terminating heading or end-of-document.
    """
    match = _SECTION_HEADING.search(markdown)
    if match is None:
        return _headless_numbered_list(markdown)

    body_start = match.end()
    terminator = _TERMINATING_HEADING.search(markdown, pos=body_start)
    next_heading = _next_heading(markdown, body_start)

    candidate_ends: list[int] = []
    if terminator is not None:
        candidate_ends.append(terminator.start())
    if next_heading is not None:
        candidate_ends.append(next_heading)

    body_end = min(candidate_ends) if candidate_ends else len(markdown)
    return (body_start, body_end)


#: A references heading as a table cell's whole text, emphasis allowed (KI-101).
_HEADING_CELL = re.compile(
    r"^\*{0,2}\s*(references?(?:\s+cited)?|bibliography|works\s+cited|literature\s+cited)"
    r"\s*[.:]?\s*\*{0,2}\s*[.:]?$",
    re.IGNORECASE,
)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _unroll_reference_table(markdown: str) -> str:
    """A references heading the markdown reader set inside a table, read back as a list (KI-101).

    A page that prints a narrow list (abbreviations) beside the reference list can come out as
    one table: ``|MI|Myocardial infarction|**References**|**References**|``, then rows whose
    right-hand cells hold ``1.`` and the entry's lines. The columns from the heading's onward are
    the list, so each row's cells there, joined, is a line of it, under a heading at a line
    start. Only for parsing: the stored text is not changed. Unchanged when a line-start heading
    exists or no table carries one.
    """
    if _SECTION_HEADING.search(markdown):
        return markdown
    lines = markdown.split("\n")
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        col = next((k for k, c in enumerate(_cells(line)) if _HEADING_CELL.match(c)), None)
        if col is None:
            continue
        start = i
        while start > 0 and lines[start - 1].lstrip().startswith("|"):
            start -= 1
        end = i
        while end + 1 < len(lines) and lines[end + 1].lstrip().startswith("|"):
            end += 1
        rows = []
        for row in lines[i + 1 : end + 1]:
            cells = _cells(row)[col:]
            if all(re.fullmatch(r":?-+:?", c) or not c for c in cells):
                continue
            rows.append(" ".join(c for c in cells if c and not _HEADING_CELL.match(c)))
        unrolled = ["## References", ""] + [r for r in rows if r]
        return "\n".join(lines[:start] + unrolled + lines[end + 1 :])
    return markdown


def _entries_after(markdown: str, pos: int, expect: int, *, bracket: bool) -> list[str]:
    """The entries of a numbered list that go on past the heading that ended its section.

    Two columns read as one can set another section's heading and text between a list's entries
    (KI-101: entry 3, *Supplementary Information*, entry 4, *Acknowledgements*, entry 5...). Each
    next number is looked for as a paragraph opening, in order, and taken to the paragraph's end;
    the search stops at the first number the text does not print, so nothing is invented and a
    later list that starts again from 1 is never read into this one. A number the reader printed
    twice (``16. 16. World Health...``) is one opening, kept once.
    """
    out: list[str] = []
    while (found := _entry_at(markdown, pos, expect, bracket=bracket)) is not None:
        entry, pos = found
        out.append(entry)
        expect += 1
    return out


def _entry_at(markdown: str, pos: int, n: int, *, bracket: bool) -> tuple[str, int] | None:
    """Entry ``n`` of a numbered list as the first paragraph after ``pos`` that opens with its
    number, and where that paragraph ends; None when the text prints no such paragraph."""
    mark = rf"\[{n}\]" if bracket else rf"{n}\."
    hit = re.compile(
        rf"^[ \t]*(?:[-*]\s+)?(?:\*\*)?{mark}(?P<again>\s+{mark})?(?:\*\*)?\s+"
        rf"(?=[A-Z\u00c0-\u024f\"\u201c'_])",
        re.MULTILINE,
    ).search(markdown, pos)
    if hit is None:
        return None
    stop = re.compile(r"\n[ \t]*\n|\n#{1,6}\s").search(markdown, hit.end())
    end = stop.start() if stop else len(markdown)
    entry = markdown[hit.start() : end]
    if hit.group("again"):
        entry = markdown[hit.start() : hit.start("again")] + markdown[hit.end("again") : end]
    return entry.strip(), end


def _list_set_after(markdown: str, pos: int, chunks: list[str]) -> list[str] | None:
    """The numbered list that starts after the section's end, when the section holds none.

    Reading order can set a figure, a table and the next section between a references heading
    and its list, so the section ends before entry 1. The section holds no list when fewer than
    half its paragraphs carry a year and they are not numbered; then entries 1, 2, 3, ... are
    looked for after it, in either marker style, and taken when at least three are found
    (`_split_refs`'s floor) and most of them carry a year. None when the section holds a list or
    nothing after it reads as one."""
    if 2 * sum(_entry_number(c) is not None for c in chunks) > len(chunks):
        return None
    if 2 * sum(read_year(c) is not None for c in chunks) > len(chunks):
        return None
    for bracket in (True, False):
        found = _entries_after(markdown, pos, 1, bracket=bracket)
        if len(found) >= 3 and 2 * sum(read_year(e) is not None for e in found) > len(found):
            return found
    return None


#: The longest text read as one entry: a reference is a few lines, and a longer stretch is body
#: text that happens to open like one. Structural, not fitted: about a page column.
ENTRY_MAX_CHARS = 1500


def _entry_paragraph(paragraph: str) -> str | None:
    """A paragraph as an author-year entry would read (its bullet and page furniture taken off), or
    None when it does not open like an author list with a year near its start."""
    p = _PAGE_NUMBER_LINE.sub("", _PAGE_MARKER.sub("", paragraph)).strip()
    p = re.sub(r"^[-*>]\s+", "", p)
    if p and len(p) < ENTRY_MAX_CHARS and _AUTHOR_OPENING.match(p) and _YEAR_LOOSE.search(p[:300]):
        return p
    return None


def _surname_key(entry: str) -> str:
    """The first letter an alphabetical list sorts an entry by (surname particles skipped)."""
    text = re.sub(r"^[-*>]\s+", "", entry.strip())
    text = re.sub(rf"^(?:\*\*)?(?:(?:{_PARTICLES})\s)*", "", text)
    return unicodedata.normalize("NFKD", text[:1])[:1].upper()


#: A paragraph break, or a line that opens with a bullet: outside the section, a bulleted entry can
#: follow the one before it with no blank line.
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n|\n(?=[ \t]*[-*]\s)")

#: Entries of an author-year list a rule reads outside the section: at least this many in a row,
#: so a stray paragraph that happens to open with a name and a year is never taken for a list.
OUTSIDE_RUN_MIN = 3


def _outside_paragraphs(text: str) -> list[str]:
    """The paragraphs of text outside the section, page furniture dropped, bullets taken off, and a
    paragraph cut mid-sentence (`... Tuccillo D.,`) joined to the one after it."""
    out: list[str] = []
    for raw in _PARAGRAPH_BREAK.split(text):
        p = re.sub(r"^[-*]\s+", "", _PAGE_NUMBER_LINE.sub("", _PAGE_MARKER.sub("", raw)).strip())
        if not p:
            continue
        # A comma (an author list cut short) always carries on; a cut word only into a paragraph
        # that is not an entry itself (`... Argentina` then `Shen S., ..., 2003` are two).
        cut = out[-1].endswith(_MID_SENTENCE_END) if out else False
        if cut and (out[-1].endswith((",", ";", "&")) or _entry_paragraph(p) is None):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def _entries_before(markdown: str, heading_start: int) -> list[str]:
    """The author-year entries set just before the references heading: reading order can put part
    of a two-column list above its own heading (`Kelvin L. S., ..., 2023` then `## REFERENCES`).
    Paragraphs are taken back from the heading while each reads as an entry."""
    run: list[str] = []
    for paragraph in reversed(_outside_paragraphs(markdown[:heading_start])):
        if _entry_paragraph(paragraph) is None:
            break
        run.append(paragraph)
    if len(run) < OUTSIDE_RUN_MIN:
        return []
    return [e for p in reversed(run) for e in _split_unbulleted(p)]


def _in_order(run: Sequence[str]) -> bool:
    """Whether a run's entries are in alphabetical order, one pair in ten allowed out of it (a name
    read wrong). By chance half the pairs are. A paragraph that does not open like an entry has no
    name to sort by."""
    entries = [e for e in run if _entry_paragraph(e) is not None]
    keys = [k for e in entries if (k := _surname_key(e)).isalpha()]
    return 10 * sum(a > b for a, b in pairwise(keys)) <= len(keys)


def _entries_past_heading(markdown: str, end: int, chunks: list[str]) -> list[str]:
    """The author-year entries set after a heading that ended the section, when they carry the
    list on: reading order can put an appendix's opening, or the paper's last sections whole,
    between a list's first entries and the rest.

    Taken in runs, each inside one section: at least `OUTSIDE_RUN_MIN` entries, in alphabetical
    order, whose first sorts at or after the last entry so far, so a second list is left alone. One
    paragraph that does not open like an entry is allowed between two that do (an organisation's
    name, a dash for a repeated author), and is kept when it holds a year.
    """
    key = next((k for c in reversed(chunks) if (k := _surname_key(c)).isalpha()), None)
    if key is None or end >= len(markdown):
        return []
    out: list[str] = []
    run: list[str] = []
    odd: str | None = None
    opened = 0  # the run's paragraphs that open like an entry
    # The section's own terminator first, then every paragraph; a last heading closes the last run.
    for paragraph in [*_outside_paragraphs(markdown[end:]), "# End"]:
        heading = _HEADING_LINE.match(paragraph)
        if heading is not None and _is_furniture_heading(heading.group(1)):
            continue
        if heading is None and _entry_paragraph(paragraph) is not None:
            if odd is not None and _YEAR_LOOSE.search(odd):
                run.append(odd)
            run.append(paragraph)
            odd, opened = None, opened + 1
        elif heading is None and run and odd is None and len(paragraph) < ENTRY_MAX_CHARS:
            odd = paragraph
        else:
            if opened >= OUTSIDE_RUN_MIN and _surname_key(run[0]) >= key and _in_order(run):
                out += run
                key = _surname_key(run[-1])
            run, odd, opened = [], None, 0
    return [e for p in out for e in _split_unbulleted(p)]


def _skipped_entries(
    markdown: str, pos: int, chunks: list[str], numbers: list[int], *, bracket: bool
) -> list[str]:
    """``chunks`` with the numbers the list skipped, found after its section's end, each put
    after the entry before it. Two columns read as one can set an entry past the heading that
    ended the section (U09: entry 57 behind a publisher's note). Only a number the list skips
    is looked for, as a paragraph opening with it, so nothing is invented."""
    have = set(numbers)
    out = list(chunks)
    for gap in sorted(set(range(1, max(have) + 1)) - have):
        found = _entry_at(markdown, pos, gap, bracket=bracket)
        if found is None:
            continue
        before = [i for i, c in enumerate(out) if (k := _entry_number(c)) is not None and k < gap]
        out.insert(before[-1] + 1 if before else 0, found[0])
    return out


def _headless_numbered_list(markdown: str) -> tuple[int, int] | None:
    """The reference list of a paper that prints no heading over it (a letters journal's style).

    The longest run counting up `[1]`, `[2]`, `[3]`... with each entry at a line start; at least
    three entries, as `_split_refs` asks of a numbered list. It ends at the next heading after its
    last entry, or the document's end. None when there is no such run.
    """
    best: tuple[int, int, int] | None = None  # (entries, start, last entry's offset)
    for first in _FIRST_BRACKET.finditer(markdown):
        n, pos = 1, first.start()
        while True:
            nxt = re.compile(rf"^[ \t]*(?:[-*]\s+)?\[{n + 1}\]\s+\S", re.MULTILINE).search(
                markdown, pos + 1
            )
            if nxt is None:
                break
            n, pos = n + 1, nxt.start()
        if n >= 3 and (best is None or n > best[0]):
            best = (n, first.start(), pos)
    if best is None:
        return None
    _, start, last = best
    heading = re.search(r"^#{1,6}\s+\S", markdown[last:], re.MULTILINE)
    return (start, last + heading.start() if heading else len(markdown))


#: The capital a name opens with (`_NAME`'s first character class).
_CAPITAL = _NAME[: _NAME.index("]") + 1]


def _bare_entry(n: int) -> re.Pattern[str]:
    """Entry ``n`` of a list numbered with bare numbers (`7 A. Author, ...`) at a line start; the
    reader may set a quote mark or a bullet before the number (`> 1 A. B. ...`, `- 7 C. ...`)."""
    return re.compile(rf"^[ \t]*(?:>[ \t]*)?(?:[-*][ \t]+)?{n}[ \t]+(?={_CAPITAL})", re.MULTILINE)


def _bare_entry_text(text: str) -> str:
    """One entry of a bare-numbered list: its first paragraph, carried into the next only while it
    stops mid-sentence (an entry broken across a page). What follows a whole entry before the next
    one is page furniture (`JOURNAL 3 of 4 https://doi.org/...`, a page marker)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
    out = paragraphs[0]
    for p in paragraphs[1:]:
        p = _PAGE_NUMBER_LINE.sub("", _PAGE_MARKER.sub("", p)).strip()
        if not p:
            continue
        if not out.endswith(_MID_SENTENCE_END):
            break
        out = out + " " + p
    return out


def _headless_bare_list(markdown: str) -> tuple[int, list[str]] | None:
    """The reference list of a paper that prints no heading and numbers its entries bare (a style
    some journals use: `1 A. B. Author, A book (Press, City, 1994).`).

    The longest run counting up `1`, `2`, `3`... from a line start, each entry under
    `ENTRY_MAX_CHARS`; at least three entries, as `_split_refs` asks of a numbered list, and more
    than half of them with a year, so a numbered list in the body is not read as references. An
    entry runs to the next one, the last to its paragraph's end. Returns the first entry's offset
    and the entries without their marker (as `_parse_one` stores an entry); None when no run
    qualifies.
    """
    best: list[int] = []
    for first in _bare_entry(1).finditer(markdown):
        starts = [first.start()]
        while (nxt := _bare_entry(len(starts) + 1).search(markdown, starts[-1] + 1)) is not None:
            if nxt.start() - starts[-1] > ENTRY_MAX_CHARS:
                break
            starts.append(nxt.start())
        if len(starts) > len(best):
            best = starts
    if len(best) < 3:
        return None
    stop = re.compile(r"\n[ \t]*\n|\n#{1,6}\s").search(markdown, best[-1])
    bounds = [*best, stop.start() if stop else len(markdown)]
    entries = [
        _bare_entry_text(_bare_entry(i + 1).sub("", markdown[bounds[i] : bounds[i + 1]], count=1))
        for i in range(len(best))
    ]
    if 2 * sum(read_year(e) is not None for e in entries) <= len(entries):
        return None
    return best[0], entries


# ============================================================
# Splitting refs section into individual entries
# ============================================================


def _counted_breaks(block: str) -> list[int]:
    """Where the entries of a numbered list run onto one line start: the longest run of numbers
    that count up, one number at most missing between two, each within an entry's length of the
    one before. Empty under three.

    The counting is what tells an entry's number from the page number that ends the entry before
    it (`Sensors 18, 873. Cao, Z.`), which reads the same.
    """
    marks = [(m.start(), int(m.group(1))) for m in _INLINE_REF_BREAK.finditer(block)]
    best: list[int] = []
    for i, (start, number) in enumerate(marks):
        run, at, n = [start], start, number
        for pos, value in marks[i + 1 :]:
            if pos - at > ENTRY_MAX_CHARS:
                break
            if 0 < value - n <= 2:
                run.append(pos)
                at, n = pos, value
        if len(run) > len(best):
            best = run
    return best if len(best) >= 3 else []


def _split_refs(refs_block: str) -> list[str]:
    """Split a references-section block into individual reference strings."""
    starts = [m.start() for m in _REF_START.finditer(refs_block)]
    if len(starts) >= 3:
        starts.append(len(refs_block))
        raw = [refs_block[starts[i] : starts[i + 1]] for i in range(len(starts) - 1)]
        chunks = [c.strip() for c in raw if c.strip()]
        numbers = [_entry_number(c) for c in chunks]
        if sum(n is not None for n in numbers) * 2 > len(chunks):
            return _fill_number_gaps(chunks, numbers)
        # The reader bullets some entries of an author-year list and not others: the entries
        # before the first bullet are the list's own (`Bayer, Justin, ...` then `- Cheng, ...`).
        head = refs_block[: starts[0]]
        if head.strip():
            raw.insert(0, head.strip())
        return [p for c in _join_indented_continuations(raw) for p in _split_unbulleted(c)]

    breaks = _counted_breaks(refs_block)
    if breaks:
        bounds = [*breaks, len(refs_block)]
        out = [refs_block[a:b].strip() for a, b in pairwise(bounds)]
        head = refs_block[: breaks[0]].strip()
        return [head, *out] if head else out

    # Entries the reader ran together on a line are split first, as in a bulleted list.
    block = _INLINE_AUTHOR_YEAR.sub("\n\n", _INLINE_BOLD_AUTHOR.sub("\n\n", refs_block))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", block) if p.strip()]
    return paragraphs


def _entry_number(chunk: str) -> int | None:
    m = _ENTRY_NUMBER.match(chunk)
    if m is None:
        return None
    return int(m.group(1) or m.group(2))


def _fill_number_gaps(chunks: list[str], numbers: list[int | None]) -> list[str]:
    """Split off the entries a numbered list's line starts miss, guided by the numbering itself.

    Where entry `n` is followed by entry `n + k`, the `k - 1` entries between them were read into
    entry `n`'s text (two columns run together, a number set inside a line): each is looked for in
    order, as the marker of entry `n`'s style opening a capitalised word. After the last entry the
    search continues for as long as the next number is found. A number the list never prints is
    not invented: the search stops at the first one it cannot find. A chunk with no number is
    joined to the entry before it.
    """
    out: list[str] = []
    for i, chunk in enumerate(chunks):
        n = numbers[i]
        if n is None:
            # In a numbered list every entry has its number: a line the reader bulleted without
            # one (`- financial aid renewal. J. Econom.`) is the entry before it, continued.
            if out:
                out[-1] = out[-1] + " " + re.sub(r"^[-*]\s+", "", chunk)
            else:
                out.append(chunk)
            continue
        upto = next((m for m in numbers[i + 1 :] if m is not None), None)
        bracket = chunk.lstrip("-* ").lstrip("*").startswith("[")
        rest, expect = chunk, n + 1
        while upto is None or expect < upto:
            mark = rf"\[{expect}\]" if bracket else rf"(?<![\d.,;:/]){expect}\."
            hit = re.compile(
                rf"(?<=\s)(?:[-*]\s+)?(?:\*\*)?{mark}(?:\*\*)?\s+(?=[A-Z\u00c0-\u024f\"\u201c'_])"
            ).search(rest, 1)
            if hit is None:
                break
            out.append(rest[: hit.start()].strip())
            rest, expect = rest[hit.start() :].strip(), expect + 1
        out.append(rest)
    return [c for c in out if c]


def _join_indented_continuations(raw_chunks: list[str]) -> list[str]:
    """Bulleted entries, with a bullet joined to the entry before it when that entry stops
    mid-sentence and the bullet is indented (the reader nests the rest of an entry broken across a
    page that way) or opens on a lowercase word (`- database gdb-17. J. Chem. Inf.`)."""
    out: list[str] = []
    for raw in raw_chunks:
        chunk = raw.strip()
        if not chunk:
            continue
        indented = raw[:1] in (" ", "\t")
        text = re.sub(r"^[-*]\s+", "", chunk)
        carried = text[:1].islower() and not _SURNAME_PARTICLE.match(text)
        if out and (indented or carried) and out[-1].endswith(_MID_SENTENCE_END):
            out[-1] = out[-1] + " " + text
        else:
            out.append(chunk)
    return out


def _split_unbulleted(chunk: str) -> list[str]:
    """One bulleted entry, split where a paragraph after a break opens like a new author list and
    the text before it ends as an entry does (`_ENTRY_END`). Page furniture
    between the two (a page marker, a page number) is not the end of the text before; a page
    number is dropped. A first author run into the line before (in bold, or surname and initials
    after a number) starts a paragraph of its own first."""
    chunk = _INLINE_AUTHOR_YEAR.sub("\n\n", _INLINE_BOLD_AUTHOR.sub("\n\n", chunk))
    parts = re.split(r"\n\s*\n", chunk)
    out = [parts[0]]
    for part in parts[1:]:
        p = part.strip()
        before = _PAGE_MARKER.sub("", _PAGE_NUMBER_LINE.sub("", out[-1])).rstrip()
        if p and _AUTHOR_OPENING.match(p) and _ENTRY_END.search(before):
            out.append(p)
        else:
            out[-1] = out[-1] + "\n\n" + _PAGE_NUMBER_LINE.sub("", part)
    return [o.strip() for o in out if o.strip()]


# ============================================================
# Parsing one reference string
# ============================================================


def _strip_marker(s: str) -> str:
    return re.sub(r"^(?:[-*>]\s+|\d{1,3}\.\s+|\[\d{1,3}\]\s+|\*\*\d{1,3}\.\*\*\s+)", "", s).strip()


def score_confidence(c: ParsedCitation) -> float:
    """Confidence in [0, 1] from the fields we parsed."""
    score = 0.0
    if c.year is not None:
        score += 0.30
    if c.authors:
        score += 0.25
    if c.title and len(c.title) >= 10:
        score += 0.25
    if c.doi is not None:
        score += 0.20
    return min(score, 1.0)


def _parse_one(raw: str) -> ParsedCitation | None:
    """Parse a single reference string. Returns None if it's not ref-shaped."""
    body = _strip_marker(raw)
    body = re.sub(r"<!--\s*page:\d+\s*-->", " ", body)
    body = re.sub(r"\s+", " ", body).strip()
    if len(body) < 20:
        return None

    entry = read_entry(body)
    number = _entry_number(raw.strip())
    cite = ParsedCitation(
        raw_text=body,
        number=str(number) if number is not None else entry.number,
        doi=entry.doi,
        title=entry.title,
        authors=entry.authors,
        year=entry.year,
        extraction_method="regex",
    )
    cite.confidence = score_confidence(cite)
    # An entry that opens with its own number is an entry: one that is only a link (software, a
    # dataset: V12's `[80] https://github.com/...`) has no year to show for it.
    linked = number is not None and re.search(r"https?://|www\.", body, re.I)
    if cite.year is None and cite.doi is None and len(body) < 60 and not linked:
        return None
    return cite


# ============================================================
# Top-level extraction
# ============================================================


def extract_from_markdown(doc_id: str, markdown: str) -> ExtractionResult:
    """Run tier-1 extraction on already-extracted markdown for one document."""
    result = ExtractionResult(doc_id=doc_id)
    # A page's running header (`Gouveia, Germann et al. eLife 2023;12:e84566 ...`) reads as an
    # entry of its own, or splits one, when it falls inside the list: it goes first (ADR-068).
    markdown = _unroll_reference_table(reading.without_running_lines(markdown))
    # A table stands at the foot of its page when it has no caption, there between two entries.
    markdown = strip_spliced_tables(markdown)
    section = detect_references_section(markdown)
    if section is None:
        bare = _headless_bare_list(markdown)
        if bare is None:
            result.notes.append("no references heading detected")
            return result
        result.references_section_found = True
        result.section_char_offset, entries = bare
        result.numbered = True
        result.citations = [p for e in entries if (p := _parse_one(e)) is not None]
        return result

    start, end = section
    result.references_section_found = True
    result.section_char_offset = start
    refs_block = markdown[start:end]

    chunks = _split_refs(refs_block)
    if (deferred := _list_set_after(markdown, end, chunks)) is not None:
        chunks = deferred
    if not chunks:
        result.notes.append("references heading found but no entries parsed")
        return result
    result.numbered = 2 * sum(_entry_number(c) is not None for c in chunks) > len(chunks)
    heading = _SECTION_HEADING.search(markdown)
    if not result.numbered and heading is not None:
        before = _entries_before(markdown, heading.start())
        if before:
            chunks = before + chunks
        chunks += _entries_past_heading(markdown, end, chunks)
    numbers = [n for c in chunks if (n := _entry_number(c)) is not None]
    if result.numbered and numbers and end < len(markdown):
        bracket = chunks[-1].lstrip("-* ").lstrip("*").startswith("[")
        chunks = _skipped_entries(markdown, end, chunks, numbers, bracket=bracket)
        chunks += _entries_after(markdown, end, max(numbers) + 1, bracket=bracket)

    for chunk in chunks:
        parsed = _parse_one(chunk)
        if parsed is not None:
            result.citations.append(parsed)
    return result


# ============================================================
# What the body cites
# ============================================================

#: Bracketed numbers in the body cite a numbered list when they fill at least this share of 1..N.
#: Every entry of a numbered list is cited somewhere, so a real run of citations fills most of it;
#: a stray bracket (an interval, a footnote, an exponent) leaves it mostly empty. A share, so a
#: list of 10 and a list of 300 are judged alike.
CITED_SHARE = 0.5

_RANGE_DASH = "-" + chr(0x2013) + chr(0x2014)
# Not after a digit (with or without a space) or a closing bracket: ``92 [86-98]`` is an
# interval, ``10[-][6]`` an exponent.
_CITED_GROUP = re.compile(
    r"(?<![\d\]])(?<!\d\s)\[(\d{1,3}(?:\s*[" + _RANGE_DASH + r",]\s*\d{1,3})*)\]"
)
_CITED_RANGE = re.compile(r"\s*[" + _RANGE_DASH + r"]\s*")


def cited_up_to(markdown: str) -> int | None:
    """The highest reference number the body cites in brackets (``[12]``, ``[3-7]``, ``[1, 4]``),
    or None when its bracketed numbers do not fill :data:`CITED_SHARE` of 1..N.

    Read before the references section (the whole text when none is found, since a list the
    parser missed is what this is for) and outside table rows, where brackets hold intervals.
    """
    section = detect_references_section(markdown)
    body = markdown[: section[0]] if section else markdown
    cited: set[int] = set()
    for line in body.splitlines():
        if line.lstrip().startswith("|"):
            continue
        for group in _CITED_GROUP.findall(line):
            for part in group.split(","):
                ends = [int(x) for x in _CITED_RANGE.split(part.strip())]
                if len(ends) == 2 and 0 < ends[0] < ends[1]:
                    cited.update(range(ends[0], ends[1] + 1))
                elif len(ends) == 1 and ends[0] > 0:
                    cited.add(ends[0])
    if not cited:
        return None
    top = max(cited)
    return top if len(cited) >= CITED_SHARE * top else None


# ============================================================
# Internal matching: parsed citation -> library Document
# ============================================================


def _normalize_for_match(s: str) -> str:
    """Lowercase, strip diacritics, collapse non-alphanum to single spaces."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-zA-Z0-9]+", " ", s).strip().lower()
    return s


def _first_author_surname(authors: str | None) -> str | None:
    """Best-effort first-author surname extraction.

    Handles:
      "Hodgkin, A. L."                   -> hodgkin
      "A. L. Hodgkin"                    -> hodgkin
      "A. L. HODGKIN AND A. F. HUXLEY"   -> hodgkin
      "Suarez LE, Yovel Y, ..."          -> suarez
      "Eric Jonas, Konrad Kording"       -> jonas
    Ambiguous "Firstname Surname Firstname Initial. Surname" formats
    (no separator) will resolve to the LAST surname seen — accepted limitation.
    """
    if not authors:
        return None
    text = authors.replace("\\", "")
    text = re.split(r"\s+(?:and|AND|&)\s+", text, maxsplit=1)[0]

    parts = text.split(",")
    if len(parts) > 1:
        after_comma = parts[1].strip()
        if re.match(r"^[A-Z]\.?\s*[A-Z]?\.?\s*[A-Z]?\.?$", after_comma) or len(after_comma) <= 6:
            text = ",".join(parts[:2])
        else:
            text = parts[0]
    text = text.strip().rstrip(",.")

    m = re.match(r"^([A-Z][a-zA-ZÀ-ÿ\-']+)\s*,\s*[A-Z]", text)
    if m:
        return _normalize_for_match(m.group(1)) or None

    tokens = text.split()
    cands = [t.rstrip(",.") for t in tokens]
    non_init = [
        t for t in cands if not re.match(r"^[A-Z]\.?[A-Z]?\.?[A-Z]?\.?$", t) and len(t) >= 3
    ]
    if non_init:
        return _normalize_for_match(non_init[-1]) or None
    return None


def _title_similarity(a: str, b: str) -> float:
    """Ratio in [0,1] using normalized strings."""
    na, nb = _normalize_for_match(a), _normalize_for_match(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


# Ratio at or above which two normalised titles are taken to name the same paper. Shared with
# `library.citations`, which re-checks a stored resolution before presenting it as a link —
# both sides must agree on what "the same paper" means.
FUZZY_TITLE_THRESHOLD = 0.80


#: Fraction of the SHORTER title's words that must also appear in the longer one before two
#: titles count as the same paper. **Derived from a measured gap, not tuned to a target:** over
#: the 40 links the corrected matcher proposes on this library, every false one scores exactly
#: 0.75 ("Bidirectional recurrent neural networks" vs "Relational recurrent neural networks";
#: "Recurrent neural network grammars" vs "…regularization") and every true one scores 0.88 or
#: above. The floor sits in the empty band between them.
#:
#: It exists because `SequenceMatcher` cannot see that one word carries the meaning: two long
#: titles differing only in their first word score 0.91, comfortably over
#: ``FUZZY_TITLE_THRESHOLD``. Comparing the *sets* of words is what notices a substitution.
MIN_TITLE_WORD_COVERAGE = 0.80

_TITLE_WORD = re.compile(r"[a-z0-9]+")


def _title_words(title: str | None) -> set[str]:
    return set(_TITLE_WORD.findall((title or "").lower()))


def _title_word_coverage(a: str | None, b: str | None) -> float:
    """How much of the shorter title's vocabulary the longer one contains, 0-1.

    Deliberately asymmetric. A reference is often a *prefix* of the real title, or carries an
    author-list tail the regex could not strip, so the longer string is expected to hold extra
    words. What must not happen is a word going *missing* from the shorter one — that is a
    substitution, and a substitution means a different paper.
    """
    wa, wb = _title_words(a), _title_words(b)
    if not wa or not wb:
        return 0.0
    shorter, longer = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    return len(shorter & longer) / len(shorter)


# A title fragment shorter than this can be contained by coincidence ("a survey" sits inside
# hundreds of titles). Structural, not corpus-tuned: it bounds what "one title contains the
# other" is allowed to mean, and no value of it can admit a title that is merely similar.
MIN_CONTAINED_TITLE_CHARS = 20


def resolution_is_credible(
    *,
    parsed_title: str | None,
    parsed_doi: str | None,
    library_title: str | None,
    library_doi: str | None,
) -> bool:
    """Does a stored ``target_document_id`` actually agree with the document it names?

    **Checked on BOTH sides since 2026-08-26.** It began as a read-side guard, because
    ``match_to_library`` resolved a reference at *extraction* time and one of its three rules —
    first-author surname + publication year — required no title agreement whatsoever. That rule
    now calls this function before accepting a match, so the wrong rows stop being written at
    all; the read-side call remains because the database still holds rows written before that
    (KI-45). On a corpus with many same-year papers by common
    surnames it fires constantly and wrongly: measured on this library 2026-08-10, **13 of the
    16 stored resolutions were false**, e.g. "A review of graph neural networks and pretrained
    language models" resolved to a paper on axonal projections in mouse whisker cortex. A
    reference list that renders those as links would assert, in a research-integrity app, that
    the user owns a paper they do not.

    Two signals, both about the title (the DOI is decisive when both sides carry one):

    * ratio ≥ ``FUZZY_TITLE_THRESHOLD`` **and** word coverage ≥ ``MIN_TITLE_WORD_COVERAGE``.
      The ratio alone is not enough: it reads two long titles differing in one decisive word as
      0.91, so "Bidirectional recurrent neural networks" resolved to "Relational recurrent neural
      networks". The coverage test is what notices the substitution;
    * **containment** — the shorter normalised title appears whole inside the longer. This is
      what a strict ratio misses: the regex often prefixes a title with the tail of the author
      list ("A., Lopes, G., … Real-time, low-latency closed-loop feedback …"), which drags a
      true match to 0.78. On the real corpus containment recovered that one true link and
      admitted **none** of the 12 false ones (they score 0.11-0.37 and contain nothing).

    A rejected resolution does not remove the reference — the paper still cites it. It only
    stops being a link.
    """
    if parsed_doi and library_doi and parsed_doi.strip().lower() == library_doi.strip().lower():
        return True
    if not parsed_title or not library_title:
        # No title on either side leaves nothing to check against. The resolution came from a
        # rule that never compared titles, so "unverifiable" is treated as "not credible".
        return False
    if (
        _title_similarity(parsed_title, library_title) >= FUZZY_TITLE_THRESHOLD
        and _title_word_coverage(parsed_title, library_title) >= MIN_TITLE_WORD_COVERAGE
    ):
        return True
    a, b = _normalize_for_match(parsed_title), _normalize_for_match(library_title)
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return len(shorter) >= MIN_CONTAINED_TITLE_CHARS and shorter in longer


@dataclass(frozen=True)
class LibraryCandidate:
    """One non-archived library document, in exactly the fields the matcher compares.

    A snapshot rather than a live row so the whole library can be read **once** and matched against
    many references. `reresolve_stored_citations` walks every stored citation, and each call to
    `match_to_library` used to open its own session and scan the document table twice — O(citations
    x documents) with a fresh session per row, against the ~10,000-document robustness contract.
    """

    id: str
    title: str | None
    authors: str | None
    year: int | None
    doi: str | None


def load_library_candidates() -> list[LibraryCandidate]:
    """Every non-archived document in one query, with its details as shown: a title the person
    corrected replaces the one that was read. Pass to `match_to_library` to reuse it."""
    with session_scope() as session:
        rows = session.execute(
            select(
                Document.id, shown("title"), shown("authors"), shown("year"), Document.doi
            ).where(Document.is_archived.is_(False))
        ).all()
    return [
        LibraryCandidate(id=str(r[0]), title=r[1], authors=r[2], year=r[3], doi=r[4]) for r in rows
    ]


_LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789 "


def _letter_counts(normalized: str) -> list[int]:
    return [normalized.count(c) for c in _LETTERS]


def _rarest(words: Iterable[str], held: Counter[str]) -> list[str]:
    """The words, the one the fewest library titles hold first."""
    return sorted(words, key=lambda w: (held[w], w))


class LibraryIndex:
    """The library's titles and DOIs, set up so one reference is compared with a few documents.

    Rules 2 and 3 of :func:`match_to_library` accept only a title that passes
    :func:`resolution_is_credible`: most of the shorter title's words are in the longer one, or it
    sits whole inside it. Either way the two share a word, and all but the
    ``MIN_TITLE_WORD_COVERAGE`` part of the shorter title's words can be missing, so one of its few
    **rarest** words must be shared. Looking those up finds every document that could pass and
    almost none that could not. The answer is the one a comparison with every document gives,
    which took 0.2 s a reference at 1,500 documents (docs/performance.md).
    """

    def __init__(self, candidates: Sequence[LibraryCandidate]) -> None:
        self.candidates = list(candidates)
        self._normalized = [_normalize_for_match(c.title or "") for c in self.candidates]
        self._words = [_title_words(c.title) for c in self.candidates]
        self._by_doi: dict[str, int] = {}
        self._holding: defaultdict[str, list[int]] = defaultdict(list)
        self._by_rare_word: defaultdict[str, list[int]] = defaultdict(list)
        self._by_inner_word: defaultdict[str, list[int]] = defaultdict(list)
        self._long_words: list[int] = []
        self._letters: np.ndarray | None = None

        for i, c in enumerate(self.candidates):
            if c.doi:
                self._by_doi.setdefault(c.doi.strip().lower(), i)
            for w in self._words[i] | set(self._normalized[i].split()):
                self._holding[w].append(i)
        #: The fewest words a title here has, 0 when none has a title.
        self._shortest = min(
            (
                min(len(w), len(set(n.split())) or len(w))
                for w, n in zip(self._words, self._normalized, strict=True)
                if w
            ),
            default=0,
        )
        self._held: Counter[str] = Counter({w: len(at) for w, at in self._holding.items()})
        for i, words in enumerate(self._words):
            for w in self._must_share(words):
                self._by_rare_word[w].append(i)
            if len(self._normalized[i]) >= MIN_CONTAINED_TITLE_CHARS:
                inner = self._normalized[i].split()[1:-1]
                if inner:
                    self._by_inner_word[_rarest(inner, self._held)[0]].append(i)
                else:  # one or two very long words, which can sit inside longer ones
                    self._long_words.append(i)

    def _must_share(self, words: set[str]) -> list[str]:
        """The rarest words of a title, one of which a longer title must hold to cover it."""
        needed = math.ceil(MIN_TITLE_WORD_COVERAGE * len(words) - 1e-9)
        return _rarest(words, self._held)[: len(words) - needed + 1] if words else []

    def can_name(self, title: str | None, doi: str | None) -> bool:
        """False when a reference with this title and DOI cannot match any document here: a quick
        no for a walk over every stored reference, when only a few documents are asked about.

        A credible title shares at least the `MIN_TITLE_WORD_COVERAGE` part of the shorter title's
        words, or all of them but its first and last, which a contained title can cut short."""
        if doi and doi.strip().lower() in self._by_doi:
            return True
        if not title or not self._shortest:
            return False
        words = _title_words(title)
        fewer = min(len(words), self._shortest)
        needed = min(math.ceil(MIN_TITLE_WORD_COVERAGE * fewer - 1e-9), fewer - 2)
        # An accented letter splits a word here and not in the normalised text: no quick answer.
        return not title.isascii() or len(words & self._holding.keys()) >= needed

    def _credible(self, parsed: ParsedCitation) -> list[int]:
        """Every document whose title the reference's title agrees with, in library order."""
        words, normalized = _title_words(parsed.title), _normalize_for_match(parsed.title or "")
        tokens = normalized.split()
        found: set[int] = set()
        for w in words:
            found.update(self._by_rare_word.get(w, ()))
        for w in self._must_share(words):
            found.update(self._holding.get(w, ()))
        for w in tokens:
            found.update(self._by_inner_word.get(w, ()))
        found.update(self._long_words)
        if len(normalized) >= MIN_CONTAINED_TITLE_CHARS:
            inner = tokens[1:-1]
            if inner:
                found.update(self._holding.get(_rarest(inner, self._held)[0], ()))
            else:
                found.update(i for i, n in enumerate(self._normalized) if normalized in n)
        return [
            i
            for i in sorted(found)
            if self._could_agree(i, words, normalized)
            and resolution_is_credible(
                parsed_title=parsed.title,
                parsed_doi=parsed.doi,
                library_title=self.candidates[i].title,
                library_doi=self.candidates[i].doi,
            )
        ]

    def _could_agree(self, i: int, words: set[str], normalized: str) -> bool:
        """The cheap half of `resolution_is_credible`, before it compares letter by letter."""
        own, title = self._words[i], self._normalized[i]
        fewer = min(len(words), len(own))
        if fewer and len(words & own) / fewer >= MIN_TITLE_WORD_COVERAGE:
            return True
        shorter, longer = sorted((normalized, title), key=len)
        return len(shorter) >= MIN_CONTAINED_TITLE_CHARS and shorter in longer

    def _is_closest(self, i: int, score: float, normalized: str) -> bool:
        """Whether no document's title is closer to ``normalized`` than document ``i``'s.

        Two texts can match in no more letters than they have in common, so only a title whose
        letter counts allow a better score is compared."""
        if self._letters is None:
            self._letters = np.array(
                [_letter_counts(n) for n in self._normalized], dtype=np.int32
            ).reshape(len(self._normalized), len(_LETTERS))
        common = np.minimum(self._letters, np.array(_letter_counts(normalized))).sum(axis=1)
        length = self._letters.sum(axis=1) + len(normalized)
        for j in np.nonzero(2.0 * common / length >= score - 1e-9)[0].tolist():
            if j == i or not self._normalized[j]:
                continue
            other = SequenceMatcher(None, normalized, self._normalized[j]).ratio()
            if other > score or (other == score and j < i):
                return False
        return True

    def match(self, parsed: ParsedCitation, *, fuzzy_title_threshold: float) -> str | None:
        """See :func:`match_to_library`, whose three rules these are."""
        if parsed.doi:
            by_doi = self._by_doi.get(parsed.doi.strip().lower())
            if by_doi is not None:
                return self.candidates[by_doi].id

        credible = self._credible(parsed)
        if not credible or not parsed.title:
            return None

        surname = _first_author_surname(parsed.authors)
        if surname and parsed.year is not None:
            for i in credible:
                c = self.candidates[i]
                # KI-45: surname + year alone is not evidence. On a library holding many same-year
                # papers by common surnames it fired constantly and wrongly (13 of 16 stored links
                # were false), so it only narrows documents whose title already agrees.
                if c.year == parsed.year and _first_author_surname(c.authors) == surname:
                    return c.id

        if len(parsed.title) < 10:
            return None
        normalized = _normalize_for_match(parsed.title)
        scores = {
            i: SequenceMatcher(None, normalized, self._normalized[i]).ratio()
            for i in credible
            if self._normalized[i]
        }
        best = max(scores, key=lambda i: (scores[i], -i), default=None)
        if best is None or not normalized or scores[best] < fuzzy_title_threshold:
            return None
        # The closest title of all has to be the credible one. When a different paper's title is
        # closer still, neither is accepted.
        return (
            self.candidates[best].id if self._is_closest(best, scores[best], normalized) else None
        )


def match_to_library(
    parsed: ParsedCitation,
    *,
    fuzzy_title_threshold: float = FUZZY_TITLE_THRESHOLD,
    candidates: Sequence[LibraryCandidate] | LibraryIndex | None = None,
) -> str | None:
    """Return Document.id if `parsed` matches a row in the library, else None.

    Strategy, in order:
      1. Exact DOI (case-insensitive)
      2. First-author surname + year **that also agree on the title** (KI-45)
      3. Fuzzy title (SequenceMatcher ratio >= threshold)

    Rule 2 narrows, it does not decide. Requiring `resolution_is_credible` before accepting it is
    what stops the false links: the pair picks the candidates, the title confirms them. It still
    earns its place above rule 3, because within same-surname/same-year candidates a *contained*
    title is safe to accept — which is how a true match the regex prefixed with an author-list
    tail (scoring 0.78, under the ratio threshold) is recovered.

    ``candidates`` is the library read once by `load_library_candidates`; omitted, this reads it
    itself, which is the right thing for a one-off match and the wrong thing in a loop. A loop
    passes a :class:`LibraryIndex`, so the library is also indexed once.

    **The DOI rule compares in Python, and that is a fix rather than a port.** It was
    ``Document.doi.ilike(parsed.doi)``, and ``ilike`` reads ``_`` and ``%`` in the *parsed* DOI as
    wildcards — so a reference to ``10.1234/abc_def`` could match ``10.1234/abcXdef``, a different
    paper. DOIs legitimately contain underscores.
    """
    if not isinstance(candidates, LibraryIndex):
        candidates = LibraryIndex(
            candidates if candidates is not None else load_library_candidates()
        )
    return candidates.match(parsed, fuzzy_title_threshold=fuzzy_title_threshold)
