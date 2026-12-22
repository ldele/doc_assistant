"""The abstract a document prints, read from its extracted text when asked.

The document page opens on what a paper is about. Nothing is stored: the extracted text already
holds the abstract, and reading its first pages takes a millisecond, so there is no sidecar to
keep current.

**It answers "none" rather than guess.** Only text under a printed *Abstract* label counts. Some
journals print the abstract with no label; those get none, and the page shows the first page of
the document instead. Publishers also set boxes (citation, licence, correspondence) in the middle
of it, and a page break often falls inside it: boxes are skipped, and a sentence whose
continuation cannot be told from a box's is reported as cut, never completed with the wrong text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import structlog
from sqlalchemy import select

from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope

log = structlog.get_logger(__name__)

AbstractState = Literal["found", "none", "no_text"]

# How much of the extracted text is read: the first pages, front matter included. Structural: an
# abstract is printed before the body.
READ_CHARS = 40_000
# Longer than this and the end was missed, so the text is the body, not the abstract. Structural:
# journals cap a structured abstract near 500 words.
MAX_CHARS = 5_000
# Shorter than this is a stray label, such as a table of contents line.
MIN_CHARS = 150
# A last line shorter than this that is no sentence is a stamp, such as a report number.
MIN_STAMP = 60

_LABEL = re.compile(
    r"^[\s#>*_|]*(?:abstract|a\s?b\s?s\s?t\s?r\s?a\s?c\s?t)(?![^\W_])(?P<after>[\s*_:.\u2014\u2013|-]*)(?P<rest>.*)$",
    re.I,
)
# The label and the abstract on one bold line: the closing marks are its end, whatever follows.
# Mathematics can switch the bold off and on inside it.
_ALL_BOLD = re.compile(r"^\s*\*\*\s*abstract\s*[:.]\s*(?!\s*\*\*)(?P<text>.+)\*\*\s*$", re.I)
# "Abstract concepts are ..." is a sentence, not the label: a label is set apart by its own line,
# by emphasis or by punctuation.
_SET_APART = re.compile(r"[*_:.\u2014\u2013|-]")
_PAGE = re.compile(r"^\s*<!--\s*page:\d+\s*-->\s*$")
_COMMENT = re.compile(r"<!--.*?-->")
_HEADING = re.compile(r"^\s*#{1,6}\s")

# The labelled parts of a structured abstract.
_PART_NAMES = (
    r"background(?: and (?:aims?|objectives?|purpose))?|context|importance|introduction|rationale"
    r"|objectives?|aims?|purpose|goals?|motivation|hypothesis"
    r"|(?:(?:materials?|patients|subjects) and )?methods?(?: and (?:findings|results|materials))?"
    r"|methodology|(?:study )?design(?:,? setting,? and participants)?|setting|participants"
    r"|patients"
    r"|interventions?|exposures?|main outcomes?(?: and measures)?|measurements?"
    r"|(?:principal |main )?(?:results?|findings)(?: and discussion)?|discussion"
    r"|(?:conclusions?|interpretation|significance|implications)"
    r"(?: and (?:relevance|significance))?"
    r"|limitations?|(?:clinical )?trial registration"
)
_PART = re.compile(
    rf"^\s*(?:#{{1,6}}\s*)?(?:\*\*|__|_)(?P<name>{_PART_NAMES})\s*[:.]?\s*(?:\*\*|__|_)\s*[:.]?\s*(?P<rest>.*)$",
    re.I,
)
# What follows an abstract.
_STOP = re.compile(
    r"^[\s#*_|>]*(?:(?:\d+|I)[\s.*_]+)?(?:introduction|key\s?-?words?|index terms|contents"
    r"|table of contents|ccs concepts|acm reference|categories and subject|general terms|jel|msc"
    r"|pacs|subject areas|elife (?:assessment|digest)|author summary|plain language"
    r"|graphical abstract|highlights|abbreviations)(?![^\W_])",
    re.I,
)
# A numbered section, whatever it is called: "1 Problem setting", "**1. Overview**".
_NUMBERED = re.compile(r"^[\s#*_]*(?:1|I)[\s.)*_]+[A-Z][^.]{2,80}$")
# The boxes and footnotes a publisher prints beside or under an abstract.
_BOX = re.compile(
    r"^(?:\s*>|\W*(?:citation|editors?|edited by|reviewed by|received|revised|accepted|published"
    r"|copyright|\u00a9|open access|peer review|data availability|funding|competing interests"
    r"|conflicts? of interest|correspond(?:ence|ing author)|e-?mail|full list of author"
    r"|(?:these authors |authors? )?(?:equal contribution|contributed equally)|preprint"
    r"|work (?:done|performed)|https?://|doi\b|\d+(?:st|nd|rd|th) (?:\w+ )?conference)"
    r"|\s*(?:\[?\s*[\u2217*\u2020\u2021\u00a7\u00b6]\s*\]?)\s*(?!\*)\S"
    r"|\s*[#\s]*g\s*$|\s*\d+\s*(?:/|of)\s*\d+\s*$|\s*\d+\s*$|\s*page \d+)",
    re.I,
)
# A running footer: "PLOS One | https://doi.org/..." or "... October 1, 2026".
_FOOTER = re.compile(
    r"\|\s*https?://|\bet al\b.{0,60}\bdoi\b.{0,60}$|\bdoi\.org/\S+\s+\w+ \d{1,2}, \d{4}\s*$", re.I
)
# A finished sentence, or a web address closing one.
_ENDED = re.compile(
    r"https?://\S+(?:\s\S+)?$|[.!?\u2026][\"'\u201d\u2019)\]*_`\s]*(?:\[\d+\])*[\"'\u201d\u2019)\]*_`\s]*$"
)


@dataclass(frozen=True)
class AbstractPart:
    """One paragraph, with the label a structured abstract prints before it."""

    label: str | None
    text: str
    #: It goes on in the document, where the rest could not be told from a publisher's box.
    cut: bool = False


@dataclass(frozen=True)
class DocumentAbstract:
    """``found``; ``none`` (no labelled abstract); ``no_text`` (no extracted text on disk)."""

    state: AbstractState
    parts: tuple[AbstractPart, ...] = ()


NONE = DocumentAbstract("none")


def _plain(text: str) -> str:
    """Markdown marks off, for a line shown as plain text. The words are untouched."""
    text = _COMMENT.sub("", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\*\*|__|~~|`", "", text)
    text = re.sub(r"(?<![\w])_\s?([^_]+?)\s?_(?![\w])", r"\1", text)
    # A footnote mark after the last full stop.
    text = re.sub(r"(?<=[.!?])\s*(?:\[\d+\])+\s*$", "", text)
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def find_abstract(markdown: str) -> DocumentAbstract:
    """The abstract printed under an *Abstract* label in ``markdown``, or ``none``."""
    lines = markdown[:READ_CHARS].splitlines()
    for i, line in enumerate(lines):
        bold = _ALL_BOLD.match(line)
        if bold and MIN_CHARS <= len(bold.group("text")) <= MAX_CHARS:
            return DocumentAbstract("found", (AbstractPart(None, _plain(bold.group("text"))),))
        m = _LABEL.match(line)
        if m is None:
            continue
        rest = m.group("rest").strip()
        if rest and not _SET_APART.search(m.group("after")):
            continue
        found = _read_from(lines[i + 1 :], rest)
        if found is not None:
            return found
    return NONE


def _read_from(lines: list[str], first: str) -> DocumentAbstract | None:
    """The parts from the label to what follows the abstract; None when this is not one."""
    parts: list[tuple[str | None, str]] = []
    stopped = turned = box_open = False

    def is_open() -> bool:
        return bool(parts) and not _ENDED.search(parts[-1][1])

    for raw in ([first] if first else []) + lines:
        if _PAGE.match(raw):
            turned = turned or bool(parts)
            continue
        line = _COMMENT.sub("", raw).strip()
        if not line:
            continue
        part = _PART.match(line)
        # "**Introduction**" alone on its line opens the body once there is text above it.
        if part and not (part.group("name").lower() in ("introduction", "background") and parts):
            parts.append((part.group("name"), part.group("rest").strip()))
            continue
        if _STOP.match(line) or (parts and _NUMBERED.match(line)):
            stopped = True
            break
        if _BOX.match(line) or _FOOTER.search(line):
            box_open = box_open or not _ENDED.search(line)
            continue
        if _HEADING.match(line):
            # A heading that is no part of an abstract ends it; before any text, it is a box's.
            if parts:
                stopped = True
                break
            continue
        if parts and not parts[-1][1]:
            parts[-1] = (parts[-1][0], line)
        elif turned:
            # Over the page only the open sentence goes on, and only when no box is open too.
            if not is_open() or not (line[0].islower() or line[0] in "(["):
                continue
            if box_open:
                continue
            parts[-1] = (parts[-1][0], f"{parts[-1][1]} {line}")
        else:
            parts.append((None, line))
        if sum(len(t) for _, t in parts) > MAX_CHARS:
            return None

    # A report number or a stamp under a finished abstract is not part of it.
    if (
        len(parts) > 1
        and is_open()
        and parts[-1][0] is None
        and len(parts[-1][1]) < MIN_STAMP
        and _ENDED.search(parts[-2][1])
    ):
        parts.pop()
    out = tuple(
        AbstractPart(label, _plain(text), cut=not _ENDED.search(text))
        for label, text in parts
        if _plain(text)
    )
    if sum(len(p.text) for p in out) < MIN_CHARS or not stopped:
        return None
    # The same opening twice is a line the extraction garbled and then read again.
    openings = [p.text[:30] for p in out if len(p.text) >= 30]
    if len(set(openings)) < len(openings):
        return None
    return DocumentAbstract("found", out)


def document_abstract(document_id: str) -> DocumentAbstract | None:
    """The abstract of one document; ``None`` when there is no such document. Read-only."""
    with session_scope() as session:
        row = session.execute(
            select(Document.source_cache, Document.source_original).where(
                Document.id == document_id
            )
        ).first()
    if row is None:
        return None
    head = _cached_head(row[0], row[1])
    return DocumentAbstract("no_text") if head is None else find_abstract(head)


def _cached_head(source_cache: str | None, source_original: str) -> str | None:
    """The start of the extracted text, never the whole of a long book, and never an extraction."""
    from doc_assistant.ingest.cache import get_cache_path

    for path in (
        Path(source_cache) if source_cache else None,
        get_cache_path(Path(source_original)),
    ):
        if path is None:
            continue
        try:
            with path.open(encoding="utf-8") as f:
                return f.read(READ_CHARS)
        except FileNotFoundError:
            continue
        except (OSError, UnicodeDecodeError) as e:
            log.warning("abstract_text_unreadable", file=str(path), error=str(e))
    return None
