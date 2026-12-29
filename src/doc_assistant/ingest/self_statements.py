"""What a document states about itself outside its title block: its own citation line, its
journal's running line and footer, and its version-of-record date.

Two readers use it. ``metadata_extractor`` fills a field from it when the title block gives none,
or gives one the statement overrules. ``ingest.record`` keeps the statements in the extraction
record and warns when the stored year, authors or DOI match none of them. Each reads one fixed
place, never the running text: past the head, a year or a DOI is usually a cited work's.

Pure: text in, values out.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
DOI_URL = re.compile(
    r"(?:https?://)?(?:dx\.)?doi\.org/(10\.\d{4,9}/[-._;()/:A-Z0-9]+)",
    re.IGNORECASE,
)
#: What the DOI pattern takes along from the sentence around it.
DOI_TAIL = ".,;)]"

MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?"
    r"|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_YEAR = r"(?:19|20)\d{2}"

#: The head of a document: the characters the title, authors, year and DOI are read from.
HEAD_CHARS = 3000

# The date of the *version of record*, the publisher's final version (NISO's term). A journal that
# reviews preprints prints it under the preprint's own dates ("Preprint posted 11 November 2024 …
# Version of Record 01 October 2026"). The whole date must follow at once, so a sentence about a
# version of record is never read.
_RECORD_DATE = re.compile(
    rf"version\s+of\s+record\W{{0,4}}(?:published\s+)?"
    rf"(?:\d{{1,2}}\s+{MONTH}|{MONTH}\s+\d{{1,2}},?)\s+({_YEAR})\b",
    re.IGNORECASE,
)

# A year the document states about itself anywhere in its text, read only when the head states
# none: a copyright line with its year ("© The Author(s) 2025", "© 2015 Macmillan") or a
# publication line with its full date ("Published online: 12 April 2022", "Published December 6,
# 2021"). Journals print both at the end or in a running line, past the head's 3,000 characters;
# `s41598-025-33686-0.pdf` was given a loose 2018 from its head while its last page says 2025.
# Strict on purpose: the year must follow the mark at once, or a whole date must follow
# *published*, so a sentence about other work ("published in 1998") is never read.
_STATED_DATE = re.compile(
    rf"(?:(?:©|\(c\)|copyright)\s*(?:the\s+authors?(?:\(s\))?\s*)?({_YEAR})\b"
    rf"|published(?:\s+online)?\s*:?\s+(?:\d{{1,2}}\s+{MONTH}|{MONTH}\s+\d{{1,2}},?)\s+"
    rf"({_YEAR})\b)",
    re.IGNORECASE,
)

# The publisher's citation line: "CITATION\n\nHan Z, Xie M and Ju H (2026)" (Frontiers),
# "**Citation:** Li L, Ma X, et al. (2026)" (PLOS). Each name is a family name and its initials.
_CITED_NAME = r"[^\W\d_][^\s,()]*(?:\s+[^\W\d_][^\s,()]*){0,3}\s+[A-Z][A-Z-]{0,4}"
_CITATION = re.compile(
    rf"\b(?i:citation)\W{{1,12}}(?P<names>{_CITED_NAME}(?:(?:\s*,\s*|\s+and\s+){_CITED_NAME})*)"
    rf"(?:\s*,?\s+et\s+al\.?)?\s*\((?P<year>{_YEAR})\)"
)
_INITIALS = re.compile(r"\s+[A-Z][A-Z-]{0,4}$")

# A journal's running line: "Amling et al. BMC Public Health (2026) 26:2758" or
# "Biswas and Rideout. eLife 2025;14:RP109426".
_ISSUE = re.compile(rf"\(({_YEAR})\)\s*\d{{1,4}}\s*[:(]|\b({_YEAR})\s*;\s*\d{{1,4}}\s*[:(]")
_FAMILY = r"[A-Z][^\W\d_]*(?:[-' \u2019][A-Z]?[^\W\d_]+){0,2}"
_RUNNING_AUTHOR = re.compile(
    rf"^\W*(?P<family>{_FAMILY})(?:,\s+{_FAMILY})?(?:\s+et\s+al\b|\s+and\s+{_FAMILY}\s*\.)"
)

_PAGE = re.compile(r"<!-- page:(\d+) -->")
#: The lines a running header or footer takes on a page, page numbers left out: the journal's line
#: and the DOI's, where the reader splits them (Scientific Reports, BMC).
_EDGE_LINES = 2
# "1", "1 of 20", "1 / 21": a page number on its own line.
_PAGE_NUMBER = re.compile(r"\W*\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\W*")
# A footnote opens with its mark; a journal's line never does.
_FOOTNOTE = re.compile(r"\W{0,3}\d{1,3}\W{0,2}\s*[A-Z]")
_LABELLED_DOI = re.compile(
    r"\b(?:doi|digital\s+object\s+identifier)\s*:?\s*(?:https?://(?:dx\.)?doi\.org/)?"
    r"(10\.\d{4,9}/[-._;()/:A-Z0-9]+)",
    re.IGNORECASE,
)


def _lines(page: str) -> list[str]:
    out = [ln.strip() for ln in page.split("\n") if ln.strip()]
    return [ln for ln in out if not ln.startswith("<!--") and not _PAGE_NUMBER.fullmatch(ln)]


def _pages(text: str) -> list[str]:
    """The text of each page, or an empty list for a document that has none (HTML, DOCX)."""
    marks = list(_PAGE.finditer(text))
    starts = [m.start() for m in marks] + [len(text)]
    return [text[m.end() : starts[i + 1]] for i, m in enumerate(marks)]


def _dois(text: str) -> set[str]:
    return {m.group(0).rstrip(DOI_TAIL) for m in DOI.finditer(text)}


def running_doi(text: str) -> str | None:
    """The DOI the journal prints as page furniture, or None: the one in the footer of the first
    page (PLOS, eLife, Scientific Reports), else the one printed on at least half of the pages.

    A place with two DOIs, or a footnote, says nothing about which is the document's own."""
    pages = _pages(text)
    if len(pages) < 2:
        return None
    foot = _lines(pages[0])[-_EDGE_LINES:]
    if not any(_FOOTNOTE.match(line) for line in foot):
        printed = {m.group(1).rstrip(DOI_TAIL) for m in DOI_URL.finditer("\n".join(foot))}
        if len(printed) == 1:
            return printed.pop()
    on_pages = Counter(doi for page in pages for doi in _dois(page))
    repeated = [doi for doi, n in on_pages.items() if n > 1 and n * 2 >= len(pages)]
    return repeated[0] if len(repeated) == 1 else None


def labelled_doi(text: str) -> str | None:
    """The DOI the first page prints after a label (``doi:``, *Digital Object Identifier*), or
    None: when the page prints another DOI too, or in a footnote, it may be a cited paper's. An
    author's numbered address opens like a footnote; its e-mail tells it apart."""
    page = first_page(text)
    if len(_dois(page)) != 1:
        return None
    for line in _lines(page):
        if (m := _LABELLED_DOI.search(line)) and ("@" in line or not _FOOTNOTE.match(line)):
            return m.group(1).rstrip(DOI_TAIL)
    return None


def first_page(text: str) -> str:
    """The first page's text, or the first :data:`HEAD_CHARS` characters when those run further or
    the document has no pages. A journal's sidebar of dates is read last on its page."""
    pages = _pages(text)
    return max(pages[0] if pages else "", text[:HEAD_CHARS], key=len)


def record_year(head: str) -> int | None:
    """The year of the version of record's date, or None."""
    m = _RECORD_DATE.search(head)
    return int(m.group(1)) if m else None


def stated_year(text: str) -> int | None:
    """The first year the whole text states about the document (:data:`_STATED_DATE`), or None."""
    m = _STATED_DATE.search(text)
    return int(m.group(1) or m.group(2)) if m else None


def cited_names(head: str) -> list[str]:
    """The names in the document's own citation line, as printed (family name and initials). An
    *et al.* leaves the list short: the line says no more."""
    m = _CITATION.search(head)
    if m is None:
        return []
    return [n.strip() for n in re.split(r"\s*,\s*|\s+and\s+", m.group("names")) if n.strip()]


def family(cited_name: str) -> str:
    """``Martínez-Yacelga AP`` → ``Martínez-Yacelga``."""
    return _INITIALS.sub("", cited_name)


@dataclass(frozen=True)
class SelfStatements:
    """``years`` maps where a year is stated (``record``, ``citation``, ``issue``,
    ``copyright``) to the year. They can differ and all be right: a paper posted in December
    carries the next year's issue, a preprint its venue's copyright line."""

    years: dict[str, int] = field(default_factory=dict)
    first_author: str | None = None
    doi: str | None = None


def self_statements(text: str) -> SelfStatements:
    """Everything a document states about itself in the places above."""
    head = first_page(text)
    pages = _pages(text)
    first = _lines(pages[0] if pages else head)
    years: dict[str, int] = {}
    author: str | None = None

    recorded = record_year(head)
    if recorded is not None:
        years["record"] = recorded
    cited = _CITATION.search(head)
    if cited is not None:
        years["citation"] = int(cited.group("year"))
        author = family(cited_names(head)[0])
    for line in (*first[:_EDGE_LINES], *(first[-_EDGE_LINES:] if pages else [])):
        plain = re.sub(r"[*_~]+", "", line)
        issue = _ISSUE.search(plain)
        if issue is None:
            continue
        years.setdefault("issue", int(issue.group(1) or issue.group(2)))
        named = _RUNNING_AUTHOR.match(plain)
        if author is None and named is not None:
            author = named.group("family")
    dated = stated_year(text)
    if dated is not None:
        years["copyright"] = dated
    return SelfStatements(years=years, first_author=author, doi=running_doi(text))
