"""Document-level metadata extraction (title / authors / year / DOI).

Reads the first ~3k characters of a doc's extracted markdown and tries to pull
out the four fields that internal citation matching uses.

Heuristics tuned for academic papers (the corpus is neuroscience PDFs).
Books / lectures / slide decks may yield partial or no metadata — the matcher
tolerates NULLs gracefully.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from doc_assistant.ingest.self_statements import (
    DOI,
    DOI_TAIL,
    DOI_URL,
    HEAD_CHARS,
    MONTH,
    cited_names,
    family,
    first_page,
    labelled_doi,
    record_year,
    running_doi,
    stated_year,
)

# Two keyword tiers, because they are not equally authoritative (KI-26): *published* and
# *copyright* date the publication, while *received* and *accepted* date the submission — often the
# year before. `41304_2021_Article_335.pdf` says "Accepted: 14 December 2020 / Published online:
# 10 June 2021" and was being recorded as 2020.
#
# The gap may cross a line break: PMC author manuscripts wrap as "Published in final edited form
# as:\nCurr Opin Neurobiol. 2012 February", and a `[^\n]` gap stopped at the newline — so the
# authoritative tier missed and the year fell through to a weaker one (2013, the PMC *availability*
# date). 60 chars with DOTALL keeps the window tight enough that only the keyword's own year is in
# reach.
# `©` is included because it is *the* canonical copyright mark and the word "copyright" often does
# not accompany it — IEEE prints "0018-9294/04$20.00 © 2004 IEEE", which is why
# `chazal_2004-ecg.pdf` was falling through to its 2003 submission date (KI-26).
#
# `(c)` is also how a figure's third panel is labelled, so it counts only with the year straight
# after it, or after "copyright" or "the authors" (2026-12-24).
_YEAR_PUBLISHED = re.compile(
    r"(?:(?:published|copyright|©)[\s\S]{0,60}?"
    r"|\(c\)\s*(?:copyright\s+)?(?:the\s+authors?(?:\(s\))?,?\s*)?)(19\d{2}|20\d{2})",
    re.IGNORECASE,
)
_YEAR_SUBMITTED = re.compile(
    r"(?:received|accepted|submitted)[\s\S]{0,60}?(19\d{2}|20\d{2})",
    re.IGNORECASE,
)
_YEAR_PARENS = re.compile(r"\((19\d{2}|20\d{2})\)")
_YEAR_LOOSE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Another paper's year, named with its authors in a sentence: "published by Smith et al. (1998)",
# "first described by Hoag (1950), is the …". A cover's own "Prepared by J. Quinn (2019)" ends
# there, so without *et al.* the sentence has to go on in a small letter.
_CITED_BY = re.compile(
    r"\bby\s+[^\n;:()]{1,60}?(?:\bet\s+al\.?,?\s*\((?:19|20)\d{2}[a-z]?\)"
    r"|\((?:19|20)\d{2}[a-z]?\)(?=,?\s+(?-i:[a-z])))",
    re.IGNORECASE,
)

# A month adjacent to a year — the shape a journal running header uses for the issue date
# ("IEEE TRANSACTIONS ON BIOMEDICAL ENGINEERING, VOL. 51, NO. 7, JULY 2004"). Without it,
# `chazal_2004-ecg.pdf` fell through to its *submission* year, 2003 (KI-26). Both orders occur
# ("JULY 2004", "2009 September"). Front-matter only, and below the tiers where the document
# states its date explicitly.
_YEAR_MONTH = re.compile(
    rf"(?:{MONTH}\s+((?:19|20)\d{{2}})|((?:19|20)\d{{2}})\s+{MONTH})",
    re.IGNORECASE,
)

# arxiv identifier "1707.01836" -> year 2017. The edges are digits' and letters', not `\b`: an
# underscore is a word character, so `\b` missed the id in "arxiv_2610.40685.pdf".
# The second pair is a month, which a grant number's need not be ("9912.4455" is one by luck: see
# `_arxiv_year`).
_ARXIV_ID = re.compile(r"(?<![A-Za-z0-9.])(\d{2})(0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?(?![A-Za-z0-9])")

# The stamp arXiv prints on a paper: number, version, subject ("arXiv:1706.03762v7 [cs.CL]"). A
# citation gives the number without the version and the subject together, so the stamp dates this
# paper and a bare number may be another's.
_ARXIV_STAMP = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})v\d+\s*\[[A-Za-z.\-]+\]", re.IGNORECASE)

# Journal-header patterns ("J. Physiol. (1952) 117, 500-544").
# IGNORECASE is load-bearing, not cosmetic: `_is_skippable_heading` lowercases before testing, so
# an anchored `^[A-Z]` never matched and this rule was **dead code**. It went unnoticed because the
# old title picker preferred H1 over H2 and the journal line is usually the H2 — remove that
# preference (KI-26) and the dead rule surfaces immediately as a regression.
# The year is four digits and no more: "Learning from 10000 images" is a title (2026-12-24).
_JOURNAL_HEADER = re.compile(
    r"^[A-Z][A-Za-z .&]+\s*\(?\d{4}(?!\d)\)?[,;:\s]*\d+",
    re.IGNORECASE,
)

_SKIP_HEADINGS = {
    "research article",
    "review",
    "reviews",
    "report",
    "letter",
    "letters",
    "perspective",
    "commentary",
    "abstract",
    "introduction",
    "summary",
    "editor's evaluation",
    "competing interests",
    "competing interest",
    "main",
    "results",
    "methods",
    "tools and resources",
    # Journal front matter and page furniture (KI-26). These are *headings* in the extracted
    # markdown — a Frontiers PDF leads with "## OPEN ACCESS" above the editorial block — so the
    # length filter does not catch them and they were being stored as the document's title on
    # 9 of 97 documents. Add a term here only if it can never be a real title.
    "open access",
    "edited by",
    "reviewed by",
    "correspondence",
    "citation",
    "copyright",
    "disclaimer",
    "graphical abstract",
    "highlights",
    "keywords",
    "key words",
    "funding",
    "acknowledgments",
    "acknowledgements",
    "data availability statement",
    "conflict of interest",
    "publisher's note",
    "special issue article",
    "original research",
    "original article",
    "review article",
    "research paper",
    "brief communication",
    "short communication",
    "letter to the editor",
    "case report",
    "editorial",
    "erratum",
    "correction",
    "systematic review",
    "specialty section",
    "author contributions",
    "supplementary material",
}

_SKIP_LINE_PATTERNS = [
    re.compile(r"^\s*<!--"),
    re.compile(r"^\s*\d+\s+of\s+\d+\s*$"),
    re.compile(r"^\s*\*\*=*=>"),
    re.compile(r"^\s*$"),
    re.compile(r"^\s*-----"),
]

_AFFILIATION_KEYWORDS = re.compile(
    r"\b(university|institute|department|laboratory|college|school|hospital|abstract|figure)\b",
    re.IGNORECASE,
)

# Discourse / section leads that a permissive author scan can mistake for a name list
# (e.g. "However, ideas from…", "Additional Key Words and Phrases:"). An author line is a
# list of proper names, never a sentence — so a candidate opening with one of these is not it.
_NON_AUTHOR_LEAD = re.compile(
    r"^(however|moreover|therefore|furthermore|additional(?:ly)?|although|whereas|here\b"
    r"|we\b|our\b|in this|this (?:paper|work|article|study)|index terms|key ?words?"
    r"|abstract|introduction|copyright)",
    re.IGNORECASE,
)

# The author block (the lines between the title and the abstract). Organisation words name a
# place, never a person: where one appears, the names on that stretch of line have ended. The
# list is the vocabulary of institution names, not a corpus measurement.
_ORG_WORD = re.compile(
    r"universit\S*|institut\S*|department\S*|dept|laborator\S*|labs?|college|school|hospital"
    r"|cent(?:er|re)|centrum|research|academy|museums?|foundation|council|faculty|clinics?"
    r"|corporation|inc|ltd|gmbh|division|group",
    re.IGNORECASE,
)
# A word of a printed name: letters, with inner hyphens, apostrophes and the spacing accents a PDF
# leaves beside a letter (an acute or a diaeresis set apart, as in a broken "Grunwald"). An
# initial is a capital with a dot.
_NAME_WORD = re.compile(
    r"[^\W\d_](?:[^\W\d_]|['\u2019\u2010-\u2015\-\u00b4\u00a8\u02d8\u02c6\u02dc\u00b8\u02c7`])*"
)
_INITIALS = re.compile(r"(?:-?[A-Z\u00c0-\u00de][a-z]{0,2}\.)+")
# The lowercase words a name list holds: connectives and name particles, in the languages the
# readers meet. Any other lowercase word means the line is not a name.
_NAME_PARTICLES = frozenset(
    {
        "and",
        "und",
        "et",
        "y",
        "e",
        "i",
        "dan",
        "och",
        "og",
        "en",
        "de",
        "da",
        "di",
        "du",
        "des",
        "del",
        "della",
        "der",
        "den",
        "van",
        "von",
        "ter",
        "ten",
        "la",
        "le",
        "dos",
        "das",
        "do",
        "bin",
        "ibn",
        "al",
        "el",
        "zu",
        "af",
        "av",
    }
)
# A date stamp some publishers print in front of the names ("Received: 18 December 2025 Simon
# Schlehuber…"), and the later stamps that end them on the same line.
_DATE_STAMP = re.compile(
    rf"^(?:\*\*)?(?:received|accepted|published(?:\s+online)?)\s*:?\s*\d{{1,2}}\s+{MONTH}\s+"
    rf"(?:19|20)\d{{2}}\s*",
    re.IGNORECASE,
)
_LATER_STAMP = re.compile(r"\b(?:received|revised|accepted|published)\b\s*:", re.IGNORECASE)
# An e-mail address, a code span or a braced group of user names: where one author's entry ends.
_ADDRESS = re.compile(r"\S+@\S+|`[^`]*`|\{[^}]*\}")
_YEAR_IN_LINE = re.compile(r"\b(?:19|20)\d{2}\b")
# What ends the author block: the abstract and what can stand in for it, or a publisher's editorial
# and citation block.
_BLOCK_END = re.compile(
    r"^(?:abstract|introduction|summary|key\s*words?|index terms|citation|edited by|reviewed by"
    r"|correspondence|corresponding author|ccs concepts|acm reference format"
    r"|\d+\.?\s+introduction)\b",
    re.IGNORECASE,
)
# How many non-blank lines after the title the block may run before it is given up: the old
# single-line scan read 15 raw lines; author blocks with many rows (eight authors a row,
# affiliations between) stay well inside it.
_AUTHOR_BLOCK_LINES = 15

# A word for the prose test below: a run of letters, which may carry an inner apostrophe or hyphen
# ("O'Dwyer", "Multi-animal") so a name does not split into a capitalised half and a lowercase one.
# Digits and punctuation are not words; a caseless script (CJK) is neither upper nor lower.
_WORD = re.compile(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*")

# The longest stretch of lowercase words an author list makes: a connective plus a two-word name
# particle — "Smith and van der Berg", "Ortega and de la Cruz". Structural, not measured on a
# corpus: it is how names are built. A longer run is running text (KI-89).
_NAME_LOWERCASE_RUN_MAX = 3

# Publisher boilerplate that a heading scan can mistake for a title, e.g. Springer's
# "The Author(s), under exclusive licence to Springer Nature…". Never a real title.
_COPYRIGHT_HEADING = re.compile(
    r"(the author\(s\)|under (?:exclusive )?licen[cs]e|all rights reserved"
    r"|©|\(c\)\s|copyright|springer nature|creative commons)",
    re.IGNORECASE,
)

# The banner a funder's repository prints above an accepted manuscript: PubMed Central's "NIH
# Public Access" / "HHS Public Access" and "Author Manuscript", Europe PMC's "Funders Group".
# Found 2026-12-02: three such manuscripts re-extracted to "HHS Public Access" or "NIH Public
# Access Author Manuscript" where the stored title was right. Never a real title.
_MANUSCRIPT_BANNER = re.compile(
    r"^(?:(?:nih|hhs|europe pmc funders group)\s+)?(?:public access)?\s*(?:author manuscripts?)?$"
)
# A link or a bare DOI is where a document lives, never what it is called: a Nature Methods
# article prints `https://doi.org/…` in bold above its title.
_LOCATOR = re.compile(r"^(?:https?://\S+|doi:\s*\S+|10\.\d{4,9}/\S+)$")


@dataclass
class DocMetadata:
    """Best-effort metadata extracted from a document's header region."""

    title: str | None = None
    authors: str | None = None
    year: int | None = None
    doi: str | None = None

    @property
    def confidence(self) -> float:
        score = 0.0
        if self.title and len(self.title) >= 10:
            score += 0.35
        if self.authors:
            score += 0.25
        if self.year is not None:
            score += 0.15
        if self.doi is not None:
            score += 0.25
        return min(score, 1.0)


#: Bullet / dash glyphs that can open an extracted heading. A title never legitimately starts with
#: one, so a leading run of them is always an extraction artifact. Written as codepoints because
#: ruff's RUF001 rejects ambiguous dash literals in source, and because a reader cannot tell a
#: HYPHEN from a HYPHEN-MINUS by eye: U+002D hyphen-minus, U+2010..U+2015 (hyphen, non-breaking
#: hyphen, figure dash, en dash, em dash, horizontal bar), and the bullet glyphs U+2022 bullet,
#: U+00B7 middle dot, U+2023 triangular bullet, U+25AA small square, U+25CF black circle.
_LEADING_BULLET = re.compile(r"^[-\u2010-\u2015\u2022\u00b7\u2023\u25aa\u25cf]+\s*")


def _clean_markdown(text: str) -> str:
    """Strip markdown markers and affiliation brackets, collapse whitespace."""
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"_+", "", text)
    # Strikethrough, the sibling marker the other two always had and this one did not. Found
    # 2026-08-30 by driving the per-part re-run (ADR-048) over a real document: it stored
    # `~~Neuroscience and Biobehavioral Reviews~~` as a title, markers and all, and that string
    # went straight to the library grid.
    text = re.sub(r"~+", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = text.replace("\\", "")  # markdown escape / hard-break artifacts (e.g. "WIESEL\")
    text = re.sub(r"\s+", " ", text).strip()
    # A leading bullet or dash is never part of a title — it is a list glyph, or a hyphen the PDF
    # wrapped into the heading. `reranking_bert_nogueira_2019.pdf` extracts as
    # `## - PASSAGE RE RANKING WITH BERT` (the hyphen of "RE-RANKING" landing at the front), and
    # the stored title rode into the library grid, the taxonomy prompt, and every layer keyed on
    # the title. Strip it here, where every candidate path already passes through.
    text = _LEADING_BULLET.sub("", text).strip()
    return text


def _is_skippable_heading(text: str) -> bool:
    cleaned = _clean_markdown(text)
    normalized = cleaned.lower().strip(": ")
    if not normalized:
        return True
    # A candidate that ENDS in a colon is a lead-in to something else, never the thing itself:
    # "Preprint of the paper:", "Cite this article as:". Real titles carry a colon in the MIDDLE
    # ("ColBERT: Efficient and Effective Passage Search…"), which this leaves alone. Found
    # 2026-08-30 by re-running metadata over 16 untitled documents: `ai_usage_cards_2023.pdf`
    # stored "Preprint of the paper:" as its title, and `docLabel` put that in the library grid.
    if cleaned.rstrip().endswith(":"):
        return True
    if normalized in _SKIP_HEADINGS:
        return True
    if _MANUSCRIPT_BANNER.match(normalized) or _LOCATOR.match(normalized):
        return True
    if _COPYRIGHT_HEADING.search(normalized):
        return True
    if re.match(
        r"^\d+(\.\d+)*\.?\s+(introduction|methods?|results?|discussion|abstract)\b",
        normalized,
    ):
        return True
    return bool(_JOURNAL_HEADER.match(normalized))


def is_boilerplate_title(title: str) -> bool:
    """Whether a stored title is page text the extractor would never take as one (a section
    heading, a banner, a lead-in ending in a colon, a link), so the record can name a title an
    older extractor or a catalogue left in place. The extractor's own test, defined once."""
    return _is_skippable_heading(title)


def _citation_block_title(head: str) -> str | None:
    """Recover a title from a publisher CITATION block (Frontiers and friends).

    Frontiers front matter puts the access banner and editorial block *above* the title, but it
    also prints a full self-citation:

        CITATION
        Pedrão LFAT, … and Falquetto B (2024) Parkinson's disease models and death
        signaling: what do we know until now? _Front. Neuroanat._ 18:1419108. doi: …

    The title is what sits between the year and the italicised journal name, so it can be read
    back exactly rather than guessed. Deliberately narrow: it needs the ``(YYYY)`` … ``_`` shape,
    so a document without it yields ``None`` rather than a wrong answer (KI-26).
    """
    # The boundary is the italicised journal name, not a particular punctuation mark: titles end in
    # "?", ".", or nothing at all, so requiring a specific terminator only fits one publisher's
    # sample. Match up to the `_Journal_` marker and trim whatever trailing punctuation is there.
    m = re.search(
        r"\((?:19|20)\d{2}\)\s*(?P<title>[^\n]{10,300}?)\s*(?=_[A-Z])",
        head,
    )
    if m is None:
        return None
    title = _clean_markdown(m.group("title")).strip().rstrip(".,;:")
    return title or None


def _title_candidates(head: str) -> list[str]:
    """Ordered title candidates: headings and standalone bold lines, in document order.

    **Position beats markup level** (KI-26). The old rule preferred H1 → H2 → H3 and only fell
    back to bold lines if no heading survived, which loses whenever a publisher marks the title
    bold and the *author list* as a heading — the real shape of `2606.31856v1.pdf`
    (``**Low-dimensional topology…**`` then ``## **Junyu Ren** **Lek-Heng Lim**``) and
    `41304_2021_Article_335.pdf`. That mis-picked the authors as the title on both, and no
    capitalisation heuristic can separate "Junyu Ren Lek-Heng Lim" from "Attention Is All You
    Need" — but *order* separates them cleanly. The level-preference this replaces existed to skip
    a journal-citation H2 before the real H1, which :func:`_is_skippable_heading` already rejects.
    """
    candidates: list[str] = []
    for line in head.split("\n"):
        if any(p.search(line) for p in _SKIP_LINE_PATTERNS):
            continue
        heading = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if heading is not None:
            text = _clean_markdown(heading.group(2))
        else:
            bold = re.match(r"^\s*\*\*([^*]{10,})\*\*\s*$", line)
            if bold is None:
                continue
            text = _clean_markdown(bold.group(1))
        if len(text) < 10 or _is_skippable_heading(text):
            continue
        candidates.append(text)
    return candidates


#: A heading that opens with a dash: the hyphen of a word pair, moved to the front by the PDF.
_LEADING_DASH = re.compile(r"^[#\s*_~]*[-\u2010-\u2015]\s*\S")


def _restore_displaced_hyphen(title: str, head: str, text: str) -> str:
    """``title`` with its hyphen back between the two words the document itself hyphenates.

    A PDF can draw a title's hyphen apart from its words, and the heading then reads
    ``## - PASSAGE RE RANKING WITH BERT``: :func:`_clean_markdown` drops the dash, and the stored
    title lost it (KI-110; 1 of the 52 public papers, 2 documents of the owner's library). The
    document says where it goes: the body spells the pair hyphenated (*re-ranking*). Restored only
    when the title's own heading opened with a dash, the title holds no hyphen, and exactly one
    pair of neighbouring words is hyphenated in the text; anything less certain is left as read.
    """
    if "-" in title:
        return title
    opened_with_dash = any(
        _LEADING_DASH.match(line) and _clean_markdown(line.lstrip("# ")) == title
        for line in head.split("\n")
    )
    if not opened_with_dash:
        return title
    words = title.split(" ")
    lowered = text.lower()
    joins = [
        i
        for i in range(len(words) - 1)
        if words[i].isalpha()
        and words[i + 1].isalpha()
        and re.search(
            rf"(?<![\w-]){re.escape(words[i].lower())}-{re.escape(words[i + 1].lower())}(?![\w-])",
            lowered,
        )
    ]
    if len(joins) != 1:
        return title
    i = joins[0]
    return " ".join([*words[:i], f"{words[i]}-{words[i + 1]}", *words[i + 2 :]])


def _extract_title(head: str) -> str | None:
    """The first non-skippable title candidate, else a publisher CITATION block."""
    candidates = _title_candidates(head)
    if candidates:
        return candidates[0]
    return _citation_block_title(head)


def _extract_doi(head: str, text: str = "") -> str | None:
    """The document's own DOI: the head's, else the one the journal prints as page furniture, else
    the one the first page labels (a sidebar of addresses is read after the text beside it).

    A head DOI that is the furniture's with a suffix names a part of the paper (eLife gives its
    abstract ``10.7554/eLife.04250.001``), so the furniture's stands."""
    in_head, running = _head_doi(head, text), running_doi(text)
    if in_head and running and in_head.lower().startswith(running.lower() + "."):
        return running
    return in_head or running or labelled_doi(text)


def _head_doi(head: str, text: str) -> str | None:
    m = DOI_URL.search(head)
    if m is not None:
        return _rejoin_broken_doi(m.group(1).rstrip(DOI_TAIL), head, m.end(1), text)
    m = DOI.search(head)
    if m is not None:
        return _rejoin_broken_doi(m.group(0).rstrip(DOI_TAIL), head, m.end(0), text)
    return None


# What follows a DOI cut at a line break: the dot, the break read as a space, then the rest.
_DOI_CONTINUATION = re.compile(r"\.\s+([-._;()/:A-Z0-9]+)", re.IGNORECASE)


def _rejoin_broken_doi(doi: str, head: str, end: int, text: str) -> str:
    """The DOI whole when a line break cut it after a dot, else as found.

    A PDF that wraps ``10.1371/journal.`` / ``pone.0359542`` reads as ``journal. pone.0359542``,
    and the pattern stops at the space (U01, the 0.9.0 plan). Joining whatever follows would take
    the next sentence's first word, so the joined form is kept only when the document prints it
    unbroken somewhere (PLOS repeats it in each page's footer); otherwise the cut DOI stands.
    """
    start = end - 1 if head[end - 1 : end] == "." else end  # the pattern takes the dot along
    m = _DOI_CONTINUATION.match(head, start)
    if not text or m is None:
        return doi
    whole = f"{doi}.{m.group(1).rstrip(DOI_TAIL)}"
    return whole if re.search(re.escape(whole) + r"(?![-._;()/:A-Z0-9])", text, re.I) else doi


def _front_matter(head: str) -> str:
    """The head up to the abstract/introduction — where publication years live.

    Everything after it is prose, and prose is full of *other papers'* years. Scanning the whole
    head for a loose year is how `dpr_karpukhin_2020.pdf` came to be recorded as **2012**: no
    publication keyword in its header, so the loose scan fell through to a citation year in the
    abstract (KI-26). Cutting at the abstract makes the loose tier structurally unable to read a
    reference as a publication date.
    """
    cut = re.search(r"^\s*#{0,3}\s*\**\s*(abstract|introduction|summary)\b", head, re.I | re.M)
    return head[: cut.start()] if cut else head


def _doi_year(doi: str | None) -> int | None:
    """A 4-digit year embedded in a DOI suffix (Frontiers: ``10.3389/fnana.2024.1419108``).

    Only accepts a year delimited by dots/slashes, so a 4-digit article number cannot pose as one.
    """
    if not doi:
        return None
    m = re.search(r"[./]((?:19|20)\d{2})[./]", doi)
    return int(m.group(1)) if m else None


def _has_authoritative_year(head: str, doi: str | None, text: str = "") -> bool:
    """Did the document *state* its year (publication keyword, DOI, or arXiv's stamp above the
    abstract), rather than us infer it?

    The dividing line for whether a filename year may override the head (KI-26).
    """
    head = _CITED_BY.sub(" ", head)
    return (
        record_year(f"{head}\n{first_page(text)}") is not None
        or _first_year(_YEAR_PUBLISHED, head) is not None
        or _first_year(_YEAR_SUBMITTED, head) is not None
        or _doi_year(doi) is not None
        or _stamped_year(_front_matter(head)) is not None
        or stated_year(text) is not None
    )


def _plausible(year: int) -> bool:
    """Not after next year: an issue is dated ahead by months, "Towards 2050" by decades."""
    return year <= date.today().year + 1


def _first_year(pattern: re.Pattern[str], text: str) -> int | None:
    """The first year ``pattern`` finds that a document can have today."""
    for m in pattern.finditer(text):
        year = int(next(g for g in m.groups() if g))
        if _plausible(year):
            return year
    return None


def _arxiv_year(text: str) -> int | None:
    """The year of the first arXiv number in ``text``. Numbers of this shape began in April 2007
    (0704.0001), so one that reads as an earlier or a future month is some other number."""
    for m in _ARXIV_ID.finditer(text):
        if int(m.group(1) + m.group(2)) >= 704 and int(m.group(1)) <= date.today().year % 100:
            return 2000 + int(m.group(1))
    return None


def _stamped_year(text: str) -> int | None:
    m = _ARXIV_STAMP.search(text)
    return _arxiv_year(m.group(1)) if m is not None else None


def _extract_year(head: str, *, doi: str | None = None, text: str = "") -> int | None:
    """Publication year, most-trustworthy signal first.

    Order (KI-26): the version of record's date → an explicit publication keyword → arXiv's own
    stamp, or an arXiv number above the abstract → a year embedded in the DOI → a copyright or
    publication line anywhere in ``text`` (the whole document) → a parenthesised or loose year
    **restricted to the front matter**. Each tier is a *statement about this document*; the loose
    tier is last and bounded because it is the only one that can confuse another paper's year for
    this one's.

    An arXiv number in the abstract is a paper it cites, so only arXiv's stamp counts there.
    """
    recorded = record_year(f"{head}\n{first_page(text)}")
    if recorded is not None:
        return recorded

    head = _CITED_BY.sub(" ", head)
    front = _front_matter(head)
    # `is not None`, never truthiness, all the way down: a tier either has an answer or not.
    tiers: tuple[Callable[[], int | None], ...] = (
        lambda: _first_year(_YEAR_PUBLISHED, head),
        lambda: _stamped_year(head),
        lambda: _arxiv_year(front),
        lambda: _doi_year(doi),
        lambda: stated_year(text),
        lambda: _first_year(_YEAR_MONTH, front),
        lambda: _first_year(_YEAR_SUBMITTED, head),
        lambda: _first_year(_YEAR_PARENS, front),
        lambda: _first_year(_YEAR_LOOSE, front),
    )
    return next((year for tier in tiers if (year := tier()) is not None), None)


#: A colon a sentence goes on from (``Garcia: the cafe``), and a sentence's closing stop after a
#: lowercase word of four letters or more (``failed.``). A label's colon is followed by a capital
#: (``Authors: Ada Quinn``); a name list's stops follow initials or ``et al.`` (KI-115).
_COLON_THEN_WORD = re.compile(r":\s+(\w+)")
_WORD_THEN_STOP = re.compile(r"(\w{4,})\.(?=\s|$)")


def _has_sentence_mark(text: str) -> bool:
    """A colon followed by a lowercase word, or a stop closing a lowercase word (KI-115)."""
    if any(m.group(1)[0].islower() for m in _COLON_THEN_WORD.finditer(text)):
        return True
    return any(
        m.group(1).isalpha() and m.group(1).islower() for m in _WORD_THEN_STOP.finditer(text)
    )


def _reads_as_prose(text: str) -> bool:
    """Does this line read as running text rather than a list of names (KI-89)?

    In an author list every lowercase word belongs to a name (a particle: *de*, *van der*) or joins
    two names (*and*), and every name carries a capitalised word — so its lowercase words come in
    runs of at most :data:`_NAME_LOWERCASE_RUN_MAX`. A line with a longer run is prose when it
    also either has more lowercase words than capitalised ones, or opens like a sentence: one
    capitalised word and then the run, where a name list opens with a whole name.

    The second condition is what keeps a name-heavy line with a role phrase in it
    ("Jane Doe, John Smith, on behalf of the X Consortium"): its run is long, but its names
    outnumber it and it opens with one. No word list, so no language or corpus is assumed; a
    journal name ("Proceedings of the National Academy of Sciences") has runs of two and is left
    to KI-54.

    A line with a sentence mark (:func:`_has_sentence_mark`) is prose whatever its runs: "Quorvane
    notes by Miller and Garcia: the cafe at Orleans measured 37 C, and estimates failed." has no
    run longer than three and passed (KI-115). Measured 2026-12-20: no stored author changes on
    the 52 public papers, the 32 public format files or the demo set.
    """
    if _has_sentence_mark(text):
        return True
    words = _WORD.findall(text)
    lowercase = [w[0].islower() for w in words]
    longest = run = 0
    for is_lower in lowercase:
        run = run + 1 if is_lower else 0
        longest = max(longest, run)
    if longest <= _NAME_LOWERCASE_RUN_MAX:
        return False
    n_lower = sum(lowercase)
    n_upper = sum(1 for w in words if w[0].isupper())
    opening = _NAME_LOWERCASE_RUN_MAX + 2  # one capitalised word, then a run longer than a name's
    opens_as_sentence = (
        len(words) >= opening and words[0][0].isupper() and all(lowercase[1:opening])
    )
    return n_lower > n_upper or opens_as_sentence


def _looks_like_author_line(line: str) -> tuple[bool, str]:
    """Permissive: is this a list of authors? Returns (verdict, cleaned)."""
    cleaned = re.sub(r"^#{1,6}\s+", "", line)
    cleaned = _clean_markdown(cleaned)

    has_by_prefix = bool(re.match(r"^\s*(?:by|By|BY)\s+", cleaned))
    if has_by_prefix:
        cleaned = re.sub(r"^\s*(?:by|By|BY)\s+", "", cleaned)

    if not cleaned or len(cleaned) > 400:
        return False, cleaned
    if "@" in cleaned:
        return False, cleaned
    if _AFFILIATION_KEYWORDS.search(cleaned):
        return False, cleaned
    if _NON_AUTHOR_LEAD.match(cleaned):
        return False, cleaned
    if not re.match(r"^[A-Z]", cleaned):
        return False, cleaned
    # A sentence has commas and an "and" too, so the tests below cannot tell it from a name list.
    # `pointer_networks_vinyals_2015.pdf` stored "Nonetheless, these methods still require the size
    # of the output dictionary…": the head's 3,000-character cut left an Introduction fragment
    # short enough to pass the length test (KI-89).
    if _reads_as_prose(cleaned):
        return False, cleaned

    has_commas = cleaned.count(",") >= 1
    has_and = bool(re.search(r"\b(and|&|AND)\b", cleaned))
    has_initials = bool(re.search(r"\b[A-Z]\.\s*[A-Z]", cleaned))
    if not (has_commas or has_and or has_by_prefix or has_initials):
        return False, cleaned
    return True, cleaned


def _org_start(words: list[str]) -> int | None:
    """Index where an organisation name starts in a run of words, or None.

    An organisation word ("University", "Institute", "Research", "Labs") names a place, never a
    person. "University of X" starts at the word itself; "Stanford University" or "Microsoft
    Research" one capitalised word earlier, since the name in front of it belongs to the place.
    That loses a person's name only when it sits right before an "X University" with no
    separator, which the block's other separators (marks, e-mails, commas) usually supply.
    """
    for i, word in enumerate(words):
        if _ORG_WORD.fullmatch(word.strip(".,;:()")):
            followed_by_of = i + 1 < len(words) and words[i + 1].lower() in ("of", "for", "de")
            if followed_by_of or i == 0 or not words[i - 1][:1].isupper():
                return i
            return i - 1
    return None


def _is_name_word(word: str) -> bool:
    """A word a printed name is made of: capitalised, an initial, or an all-capitals word."""
    if _INITIALS.fullmatch(word):
        return True
    return word[:1].isupper() and _NAME_WORD.fullmatch(word) is not None


def _name_chunk(chunk: str, *, caps_line: bool, min_words: int = 2) -> str | None:
    """A chunk of an author line (between marks, commas, e-mails) as a name, or None.

    A name is two or more name words; a lowercase word is only a particle or a connective
    (:data:`_NAME_PARTICLES`) and never opens or closes it. An all-capitals chunk ("ABHIRAM
    BELLUR") counts only on a line that also has mixed-case words, the shape where capitals
    mark the names and the affiliation is set in normal case; alone it is a heading or a
    subtitle ("A NEUROPSYCHOLOGICAL THEORY"). A bold span may hold a one-word name
    (``min_words=1``: "Muhammad Syaifuddin, Suswanta, Misran…"), since the bold marks it a name.
    """
    words = chunk.split()
    if not words or chunk.lower() in _SKIP_HEADINGS:
        return None  # "Open Access", "Research Article": page furniture set like a name
    names = [w for w in words if _is_name_word(w)]
    others = [w for w in words if not _is_name_word(w)]
    if any(w.lower() not in _NAME_PARTICLES for w in others):
        return None
    if words[0] in others or words[-1] in others or len(names) < min_words:
        return None
    caps_only = all(w.isupper() or _INITIALS.fullmatch(w) for w in names)
    has_initial = any(_INITIALS.fullmatch(w) for w in names)
    if caps_only and not has_initial and not caps_line:
        return None
    return " ".join(words)


def _names_on_line(line: str) -> list[str]:
    """The names an author-block line carries, in order; [] when it carries none.

    Reads only the bold spans when the line has any (a template sets names in bold and the
    affiliation in roman). Footnote marks, ORCID marks, e-mails and code spans separate names;
    an organisation word ends the line's names, except that an e-mail starts the next author's
    (the shape "Name Affiliation e-mail Name Affiliation e-mail"), and what follows the last
    e-mail is an affiliation ("Name e-mail Affiliation"). One chunk that is not a name
    rejects the whole line, which keeps "Google DeepMind, London, UK" out.
    """
    text = _DATE_STAMP.sub("", line.strip())
    stop = _LATER_STAMP.search(text)
    if stop is not None:
        text = text[: stop.start()]
    if _YEAR_IN_LINE.search(text) or "http" in text.lower():
        return []
    text = re.sub(r"~~.*?~~", " ", text)
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r"^(?:\*\*)?(?:by|BY|By)\s+", "", text)
    bold = re.findall(r"\*\*(.+?)\*\*", text)
    if bold:
        text = " | ".join(bold)
    text = _ADDRESS.sub(" @@ ", text)
    marks = r"\[[^\]]*\]|\(iD\)|\biD\b|[\u00a9\u2020\u2021\u2217\u2605\u00a7\u00b6\u00b7*|;]"
    # An ORCID mark read as letters ("fc)"): a bracket that nothing opens.
    marks += r"|(?<!\S)\w{1,3}\)(?!\S)"
    text = re.sub(marks, " | ", text)
    text = re.sub(r"[_\\]", " ", text)
    text = re.sub(r"(?<!\w)\d+(?:[,.]\d+)*(?!\w)", " ", text)  # affiliation numbers: "1", "1,3"
    text = re.sub(r"(?<!\w)\d+(?=[^\W\d_])", " ", text)  # glued to a word: "1Rutgers"
    caps_line = any(w[:1].isupper() and not w.isupper() for w in text.split())
    names: list[str] = []
    parts = text.split(" @@ ")
    if len(parts) > 1:
        parts = parts[:-1]  # what follows the last address is that author's affiliation
    for part in parts:
        words = part.split()
        cut = _org_start(words)
        if cut is not None:
            words = words[:cut]
        for chunk in re.split(r",|\|| and | & ", f" {' '.join(words)} "):
            chunk = re.sub(r"^\s*and\s+", "", chunk).strip()
            if not chunk:
                continue
            name = _name_chunk(chunk, caps_line=caps_line, min_words=1 if bold else 2)
            if name is None:
                return []
            names.append(name)
    if not any(" " in n for n in names):
        return []  # a single word per chunk is a list of places or a heading, not names
    return names


def _heading_level(line: str) -> int:
    """The markdown heading level of a line (1 to 6), 0 when it is not a heading."""
    m = re.match(r"^\s*(#{1,6})\s", line)
    return len(m.group(1)) if m else 0


def _author_block(head: str, title_idx: int) -> str | None:
    """Every name printed between the title and the abstract, joined with commas, or None.

    The author block of a paper is the lines after its title, up to the abstract (or the
    introduction, keywords, or a publisher's editorial block), and it spreads over several lines
    in most templates: one author per line with an affiliation, names in bold rows, a date stamp
    before them. It also ends at a line of running text, at a plain heading after the names at the
    title's level or above (names themselves may be set as a heading, often one level below), and
    at a one-word line before any name (a language menu, a banner). When any line sets its names
    in bold, the template marks names that way, so a roman line ("Google Brain") is read as an
    affiliation.
    """
    lines = head.split("\n")
    title_level = _heading_level(lines[title_idx])
    found: list[tuple[str, bool]] = []
    seen = 0
    for line in lines[title_idx + 1 :]:
        if not line.strip() or any(p.search(line) for p in _SKIP_LINE_PATTERNS):
            continue
        seen += 1
        if seen > _AUTHOR_BLOCK_LINES:
            break
        plain = _clean_markdown(re.sub(r"^#{1,6}\s+", "", line))
        if _BLOCK_END.match(plain):
            break
        stripped = line.lstrip()
        if stripped[:1] in (">", "|") or stripped[:1].isdigit() or stripped.startswith("```"):
            continue
        level = _heading_level(line)
        heading = level > 0
        if heading and found and "**" not in line and (not title_level or level <= title_level):
            break  # a section heading after the names ("# Executive Summary"), not a sub-heading
        if not found and not heading and len(plain.split()) == 1:
            break  # a menu or a banner before any name: the block is not here
        names = _names_on_line(line)
        if not names and _reads_as_prose(_ADDRESS.sub(" ", plain)):
            break
        bold = "**" in line
        found.extend((n, bold) for n in names)
    if any(bold for _, bold in found):
        found = [(n, bold) for n, bold in found if bold]
    unique = list(dict.fromkeys(n for n, _ in found))
    return ", ".join(unique) or None


def _extract_authors(head: str, title: str | None, first: str = "") -> str | None:
    """The author block under the title, else the first author-like line near it. Where
    the publisher's own citation line disagrees with that line, the citation stands: on a Frontiers
    page the first line that reads as names can be the editor's. The citation is looked for in
    ``first``, the whole first page, whose sidebar can come after the text."""
    lines = head.split("\n")
    title_idx = -1
    if title is not None:
        marker = title[:30]
        for i, line in enumerate(lines):
            # The title is stored cleaned; its line may still carry bold marks mid-way.
            if marker in line or marker in _clean_markdown(line):
                title_idx = i
                break
    if title_idx >= 0:
        block = _author_block(head, title_idx)
        if block is not None:
            return block

    cited = cited_names(_clean_markdown(first or head))
    lead = family(cited[0]).lower() if cited else ""
    start = title_idx + 1 if title_idx >= 0 else 0
    for line in lines[start : start + 15]:
        if any(p.search(line) for p in _SKIP_LINE_PATTERNS):
            continue
        ok, cleaned = _looks_like_author_line(line)
        # The citation line itself reads as names too, with the year and title after them.
        if ok and lead in cleaned.lower() and not (cited and cited[0] in cleaned):
            return cleaned
    return ", ".join(cited) or None


def _arxiv_year_from_filename(filename: str | None) -> int | None:
    """Map filenames like '1707.01836v1.pdf' / '2403.01590v1.md' to a year.

    arXiv IDs use YYMM.NNNNN (post-2007). The two leading digits are the year.
    """
    return _arxiv_year(filename) if filename else None


def _year_from_filename(filename: str | None) -> int | None:
    """A delimited 4-digit year in the filename (``dpr_karpukhin_2020.pdf`` → 2020).

    A weaker claim than a publication keyword — it is whatever the *downloader* named the file —
    but far stronger than a loose year scraped out of prose, and this corpus names files
    ``author_year`` throughout. Requires a `_`/`-`/`.`/space delimiter so a 4-digit id inside a
    longer token (``41304_2021_Article_335`` is fine; ``PIIS0002929724003008`` is not) cannot pose
    as a year.
    """
    if not filename:
        return None
    if _ARXIV_ID.search(filename) is not None:
        return None  # "1904.01169v3" is an arXiv id, not the year 1904 — that tier owns it
    stem = filename.rsplit(".", 1)[0]
    years = [int(y) for y in re.findall(r"(?:^|[ _\-.])((?:19|20)\d{2})(?:$|[ _\-.])", stem)]
    return max(years) if years else None


def extract_metadata(markdown: str, *, filename: str | None = None) -> DocMetadata:
    """Pull title / authors / year / DOI from a doc's extracted markdown.

    `filename` is optional; used as a hint for arXiv-style year detection
    when the head text doesn't contain a clear publication year.
    """
    head = markdown[:HEAD_CHARS]
    title = _extract_title(head)
    doi = _extract_doi(head, markdown)
    year_from_head = _extract_year(head, doi=doi, text=markdown)
    arxiv_year = _arxiv_year_from_filename(filename)
    # Prefer arXiv year over loose head-year because head can pick up
    # spurious in-text citation years.
    year = arxiv_year if arxiv_year is not None else year_from_head
    # A filename year outranks a *loose* head year for the same reason (KI-26): the head tier that
    # can be wrong is the unkeyworded one, and the filename is at least a claim about this file.
    # It never overrides a keyword, a DOI or arXiv's own stamp: those are statements the document
    # makes about itself. A bare arXiv number is not one, it may be a cited paper's.
    if year is None or (arxiv_year is None and not _has_authoritative_year(head, doi, markdown)):
        from_filename = _year_from_filename(filename)
        if from_filename is not None:
            year = from_filename
    authors = _extract_authors(head, title, first_page(markdown))
    if title is not None:
        title = _restore_displaced_hyphen(title, head, markdown)
    return DocMetadata(title=title, authors=authors, year=year, doi=doi)
