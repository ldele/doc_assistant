"""One reference's text, read into its parts: number, authors, year, title, where, DOI or arXiv.

Pure: a string in, an :class:`Entry` out. Finding the list and cutting it into entries is
``ingest.citations``. The library keeps each entry's text, so a row stored by an older reader is
read again from that text alone, without its document (``library.reference_links``).

The order of the parts differs by style, so the end of the authors is looked for in order:

1. a year between authors and title: ``Smith, J. (2012). Title.`` · ``Jane Smith. 2023. Title.``
2. a quoted title after a comma: ``J. Smith, "Title," _Venue_``
3. a colon after an initial: ``Smith, J.: Title. In: Venue``
4. a year straight after ``Smith J.,`` with no title at all: ``Smith J., 2011, MNRAS, 441, 3359``
5. the first full stop that is not an initial's: ``J. Smith and A. Doe. Title. In _Venue_``

A part that cannot be told is None, never a guess: the screen then shows the entry's own text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import normalize

#: Raised when a rule here reads an entry differently: the next index run then reads the stored
#: entries again (`library.reference_links.refresh_references`).
READER_VERSION = 1

# Marks a PDF text layer leaves beside an accented letter (`Fern`, U+00B4, `andez`).
_ACCENTS = "\u0060\u00a8\u00b4\u00b8\u02c6\u02c7\u02d8\u02d9\u02da\u02dc\u02dd"

# The same marks as Unicode puts them on a letter, in the same order.
_COMBINING = "\u0300\u0308\u0301\u0327\u0302\u030c\u0306\u0307\u030a\u0303\u030b"
# One set before the letter it was printed over, inside a word; `Alzheimer's` is not one.
_LOOSE_ACCENT = re.compile(rf"(?<=[^\W\d_])([{_ACCENTS[1:]}])(?!s\b)([^\W\d_])")

# --- the entry's own number ------------------------------------------------------------------- #

# `[12]` · `[AS17]` · `[GJS[+] 19]` (the `+` was printed raised)
_BRACKET_LABEL = re.compile(
    r"^\[(\d{1,3}|(?=[^\]]*[A-Za-z])[A-Za-z+\[\] ]{1,12}\d{0,4}[a-z]?)\]\s+"
)

# --- links ------------------------------------------------------------------------------------ #

_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
# The rest of a DOI the page broke in two: after a stop, a number or a dotted piece
# (`journal.pgen. 1005683`, `annurev. arplant.59.0326`); inside a word, only a piece holding a
# year (`j.pla phy.2025.110603`). One or two digits are the citing pages some lists print.
_DOI_REST = re.compile(r"\s(\d+\.\d[\w.]*|\d{3,}|(?:[a-z]+\.|issn)\d[\w.-]*)")
_DOI_REST_IN_WORD = re.compile(r"\s([a-z]{0,6}\.\d{4}\.\d[\w.]*)")

#: A shorter part after the slash is a DOI cut off.
MIN_DOI_SUFFIX = 3

_URL = re.compile(r"`?\b(?:https?\s?:\s?//|www\.)\S+(?:\s\S*/\S*)*`?", re.IGNORECASE)
_ARXIV_WORD = re.compile(r"arxiv|\babs/|\bCoRR\b", re.IGNORECASE)
# yymm.nnnnn, the month a real one; and the older `cs/9901001`, `hep-th/9901001`.
_ARXIV_ID = re.compile(
    r"(?<![\d./])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?(?![\d/])", re.IGNORECASE
)
_ARXIV_OLD_ID = re.compile(
    r"(?:arxiv[:\s./]*(?:abs/|pdf/)?|abs/)([a-z-]+(?:\.[A-Z]{2})?/\d{7})", re.IGNORECASE
)

# --- years ------------------------------------------------------------------------------------ #

_YEAR = r"(?:19|20)\d{2}"
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_YEAR_IN_PARENS = re.compile(rf"\(({_YEAR})[a-z]?(?:,[^)]{{0,20}})?\)")
_YEAR_LOOSE = re.compile(rf"(?<![\w./:-])({_YEAR})[a-z]?(?![\w/-])")
# `2024;13(13):2083`: the year before a volume.
_YEAR_VOLUME = re.compile(rf"\b({_YEAR})(?:\s{_MONTH}(?:\s\d{{1,2}})?)?;")
# Numbers that look like years and are not: page ranges, and the day a page was looked at.
_PAGE_RANGE = re.compile(r"\b\d+\s?[-\u2013\u2014]+\s?\d+")
_ACCESSED = re.compile(r"\b(?:accessed|retrieved|visited)\b[^.\]]{0,30}", re.IGNORECASE)
# The year set between the authors and the title.
_YEAR_AFTER_AUTHORS = re.compile(
    rf"(?:\s\(({_YEAR})[a-z]?(?:,[^)]{{0,20}})?\)[.,:]?|"
    rf"[.\])`\u00b4]\s+({_YEAR})[a-z]?(?:,\s{_MONTH}(?:\s\d{{1,2}})?)?[.:][{_ACCENTS}]?)\s+(?=[^\s(])"
)

# --- names ------------------------------------------------------------------------------------ #

_PARTICLES = "van|von|der|den|de|di|da|du|dos|del|la|le|dan|tau|el|al|bin|ben|ten|ter"
_NAME = rf"[A-Z\u00c0-\u00d6\u00d8-\u00de\u0100-\u017f][\w'\u2019{_ACCENTS}-]+"
_INITIALS = r"(?:[A-Z]\.[\s-]?)+"
# Between names, a space only: a hyphen is already part of a name. Allowed in both, a chain of
# hyphenated capitals (a peptide) could be cut in every way, and one entry froze the engine.
#: `Smith, J.` · `Smith, Jane` · `van der Berg, J.` · `Gil de Paz, A.`: the surname comes first.
_SURNAME_FIRST = re.compile(
    rf"^(?:(?:{_PARTICLES})\s)*(?:{_NAME},\s+(?:[A-Z\u00c0-\u00de])|"
    rf"{_NAME}(?:\s(?:(?:{_PARTICLES})\s)*{_NAME})+,\s+{_INITIALS}(?=[\s,(:]|$))",
)
#: `Smith JA, Doe B.`: surname, then initials without stops.
_BARE_INITIALS = re.compile(
    rf"^(?:(?:{_PARTICLES})\s)*{_NAME}(?:\s+{_NAME})*\s"
    r"(?:[A-Z](?:-?[A-Z]){0,3}\s?,|[A-Z](?:-?[A-Z]){1,3}\s?\.)"
)
#: `Smith J. One title.`: one author with one initial, told from `Jane J. Smith.` by what follows.
_ONE_BARE_INITIAL = re.compile(rf"^(?:(?:{_PARTICLES})\s)*{_NAME}\s[A-Z]$")
_SURNAME_DOTTED = re.compile(
    rf"^(?:(?:{_PARTICLES})\s)*{_NAME}(?:\s(?:(?:{_PARTICLES})\s)*{_NAME})*\s{_INITIALS},"
)
_YEAR_COMMA = re.compile(rf",?\s({_YEAR})[a-z]?,\s")
_INITIAL_COLON = re.compile(r"(?:\b[A-Z]\.|\bal\.?|\bet al\.?):\s+(?=\S)")
_LINKING_WORDS = frozenset(
    f"and et al others jr sr ii iii of the for on in {_PARTICLES.replace('|', ' ')}".split()
)
#: More lowercase words than this, and a text is a phrase, not a list of names.
AUTHORS_MAX_PLAIN_WORDS = 2

# --- titles and where they were published ----------------------------------------------------- #

_QUOTED_AFTER_COMMA = re.compile(
    '[,.]\\s+(?:\u201c|"|``)(?P<title>[^\u201c\u201d"]{8,}?)(?P<stop>[,.])?(?:\u201d|"|\'\')(?P<after>[,.]?)\\s*'
)
_QUOTED = re.compile(
    '^[\u201c"]([^\u201c\u201d"]{8,}[.,?!]|[^\u201c\u201d"]{8,}(?=[\u201d"][.,]))[\u201d"]'
)
_STOP = re.compile(rf"([.?!])([\"\u201d'\u2019)\[\]{_ACCENTS}]*)\s+(?=(\S+))")
# What opens a new sentence after a title even in lower case.
_OPENS_WHERE = re.compile(
    r"^(?:_|\*|In\b|arxiv|https?|`|abs/|corr\b|biorxiv|medrxiv|doi\b|proc(?:eedings|\.)|advances\b|"
    r"journal\b|\(|\[|url\b|phd\b|ph\.d|technical\b|tech\b|to\s+appear|preprint\b|"
    r"pages?\b|pp\.)",
    re.IGNORECASE,
)
_ROMAN = re.compile(r"^[IVX]{1,5}[.:]$")
_ABBREVIATION = re.compile(r"(?:\bvs|\betc|\be\.g|\bi\.e|\bcf|\bNo|\bVol|\bSt|\bDr|\bMr|\bMrs)$")
_TRAILING_YEAR = re.compile(rf"\s*[,(]\s*(?:{_MONTH}\s*)?{_YEAR}[a-z]?\)?(?=$|[.,;](?:\s|$))")
_TRAILING_IN = re.compile(r"[\s.,;]+in:?$", re.IGNORECASE)
_ITALIC = re.compile(r"(?<![A-Za-z0-9])(?:_([^_]+)_|\*{1,2}([^*]+)\*{1,2})(?![A-Za-z0-9])")
_VENUE_NAME = re.compile(
    r"^(?:arxiv|corr\b|biorxiv|medrxiv|proc(?:eedings|\.)|advances\s+in|journal\b|transactions\b|"
    r"ieee\s+trans|in\s+proc)",
    re.IGNORECASE,
)
_WHERE_LEAD = re.compile(
    r"^(?:in\s*:?\s+(?!press\b)|to\s+appear\s+in\s+|published\s+in\s+|presented\s+at\s+)",
    re.IGNORECASE,
)
_LEADING_NUMBERS = re.compile(
    r"^(?:pages?|pp?\.|vol(?:ume|\.)?)\s*[\d\s\u2013\u2014-]+[.,]\s*", re.IGNORECASE
)
_EDITORS = re.compile(r"^.{0,400}?\(?\b[Ee]d(?:itor)?s?\.?\)?\s*[,.]\s+")
# A journal's shortened name, up to its volume: `Nucleic Acids Res. 53, D886`.
_SHORTENED = re.compile(rf"((?:[A-Z][\w&-]{{0,14}}\.?\s+){{1,8}})(?!{_YEAR}\b)\d+\s*[,(:;]")
# ... or up to its year and volume: `Circulation. 1991;83(1)`.
_BEFORE_YEAR_VOLUME = re.compile(rf"([A-Z][^.;]{{1,80}})\.\s*{_YEAR}\b[^.;]{{0,12}};")
_WHERE_END = re.compile(
    rf"\s*(?:[,;(]|(?<!\bProc)\.(?:\s|$)|\s\d+(?:\s*(?:$|[(:,])|\s+\d)|\bpp?\.|\bpages?\b|"
    rf"\bvol(?:ume)?\b|\bURL\b|`|https?:|www\.|\bdoi\b|\b10\.\d{{4}}|\babs/|(?<=\s){_YEAR}\b)",
    re.IGNORECASE,
)
# A link's label, or the second half of a name the page cut (`of The 32nd International ...`).
_NOT_A_TITLE = re.compile(r"(?i:available\b|accessed\b|https?:)|(?:of|and|in|for|on|to|with)\s")
_THESIS = re.compile(
    r"(?:Ph\.?\s?D\.?|Master(?:[\u2019']?s)?|Doctoral|Diploma)\s+(?:thesis|dissertation)[.,]?\s*",
    re.IGNORECASE,
)
_NOT_A_PLACE = re.compile(
    r"^(?:url|available|accessed|online|retrieved|https?|www|doi|abs|pp?|pages?|vol(?:ume)?|"
    r"[\W\d]*|and|with|see|note)$|^(?:available|accessed|retrieved|submitted|under)\b",
    re.IGNORECASE,
)
#: A shorter title or place is a scrap of something else.
MIN_TITLE_CHARS = 5
MIN_VENUE_CHARS = 2
#: A longer place is a paragraph that ran on.
MAX_VENUE_CHARS = 250


@dataclass(frozen=True)
class Entry:
    """What one reference's text says, part by part; None for a part it does not show."""

    number: str | None = None
    authors: str | None = None
    year: int | None = None
    title: str | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None


def read_entry(text: str) -> Entry:
    """The parts of one reference, from its text on one line."""
    # Bold marks a first author or a volume, never a part. Italics the reader broke at a line's
    # end (`_Advances in Neural_ _Information_`) are one run.
    flat = re.sub(r"\*\*([^*]+)\*\*", r"\1", re.sub(r"^\s*[-*]\s+", "", text))
    number, body = _number(re.sub(r"(?<=\w)_\s+_(?=\w)", " ", flat.strip()))
    doi, arxiv_id = read_doi(body), read_arxiv_id(body)
    # `Kahneman, D.The framing`: the space after an initial that the text layer lost.
    authors, title, venue = _split(re.sub(r"(?<=\b[A-Z]\.)(?=[A-Z][a-z]{2})", " ", body))
    if arxiv_id is not None and (venue is None or re.match(r"(?i)(?:arxiv|corr)\b", venue)):
        venue = "arXiv"
    return Entry(
        number=number,
        authors=authors,
        year=read_year(body),
        title=title,
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
    )


def _number(text: str) -> tuple[str | None, str]:
    """The number or key an entry prints in brackets, and the text without it."""
    m = _BRACKET_LABEL.match(text)
    if m is None:
        return None, text
    return re.sub(r"[\[\]\s]", "", m.group(1)), text[m.end() :]


# --- links ------------------------------------------------------------------------------------ #


def read_doi(text: str) -> str | None:
    """The first DOI in the text, put together again where the page broke it. None for one that
    stays cut (a stub, a bracket left open), since it opens nothing, and for the DOI of the citing
    paper itself in a page footer (`Journal | (2026) 16:36 | https://doi.org/...`)."""
    m = _DOI.search(text.split(" | ", 1)[0])
    if m is None:
        return None
    doi, rest = m.group(0), None
    while (
        rest := (_DOI_REST if doi.endswith(".") else _DOI_REST_IN_WORD).match(
            text, m.end() if rest is None else rest.end()
        )
    ) is not None:
        doi += rest.group(1)
        if not doi.endswith("."):
            break
    doi = doi.rstrip(".,;)]") if doi.count(")") > doi.count("(") else doi.rstrip(".,;]")
    if len(doi.split("/", 1)[1]) < MIN_DOI_SUFFIX or doi.count("(") != doi.count(")"):
        return None
    return doi


def read_arxiv_id(text: str) -> str | None:
    """The arXiv identifier, without its version, when the text names arXiv, CoRR or ``abs/``."""
    old = _ARXIV_OLD_ID.search(text)
    if old is not None:
        return old.group(1)
    if _ARXIV_WORD.search(text) is None:
        return None
    m = _ARXIV_ID.search(text) or re.search(
        r"(?i)(?:arxiv\.org/(?:abs|pdf)/|abs/|arxiv\.)(\d{4}\.\d{4,5})", text
    )
    return m.group(1) if m is not None else None


# --- year ------------------------------------------------------------------------------------- #


def read_year(text: str) -> int | None:
    """The year of publication: the one between authors and title, else the first in round
    brackets, else the last one printed. Links, arXiv numbers, page ranges and the day a page
    was looked at hold numbers that only look like years, and are left out."""
    early = _early_year(text)
    if early is not None:
        return int(early.group(1) or early.group(2))
    plain = _DOI.sub(" ", _URL.sub(" ", text))
    plain = _ARXIV_ID.sub(" ", _PAGE_RANGE.sub(" ", _ACCESSED.sub(" ", plain)))
    set_apart = _YEAR_VOLUME.search(plain) or _YEAR_IN_PARENS.search(plain)
    if set_apart is not None:
        return int(set_apart.group(1))
    loose = _YEAR_LOOSE.findall(plain)
    return int(loose[-1]) if loose else None


# --- authors, title, where -------------------------------------------------------------------- #


def _split(body: str) -> tuple[str | None, str | None, str | None]:
    """Authors, title and where it was published."""
    early = _early_year(body)
    if early is not None:
        title, venue = _title_and_where(body[early.end() :])
        return _authors(body[: early.start() + 1]), title, venue

    quoted = _QUOTED_AFTER_COMMA.search(body)
    if quoted is not None and (quoted.group("stop") or quoted.group("after")):
        before = body[: quoted.start()]
        if _is_author_side(before):
            return _authors(before), _clean(quoted.group("title")), _where(body[quoted.end() :])

    colon = _INITIAL_COLON.search(body)
    if colon is not None and _is_author_side(body[: colon.start() + 2]):
        title, venue = _title_and_where(body[colon.end() :])
        return _authors(body[: colon.end()].rstrip(" :")), title, venue

    if _SURNAME_DOTTED.match(body):
        year = _YEAR_COMMA.search(body)
        if year is not None and _is_author_side(body[: year.start()]):
            return _authors(body[: year.start()]), None, _where(body[year.end() :])

    end = _authors_end(body)
    if end is None:
        title, venue = _title_and_where(body)
        return None, title, venue
    title, venue = _title_and_where(body[end:])
    return _authors(body[:end]), title, venue


def _early_year(body: str) -> re.Match[str] | None:
    """The year set between the authors and the title, or None: what comes before it must be the
    authors and nothing else (`Lab Name. A Manual. 2015. Online` has its title before it)."""
    m = _YEAR_AFTER_AUTHORS.search(body)
    if m is None:
        return None
    before = body[: m.start() + 1]
    if not _is_author_side(before):
        return None
    return m if m.group(1) is not None or _authors_end(before) is None else None


def _plain_words(text: str) -> int:
    """Lowercase words that no name or list of names holds."""
    words = re.findall(rf"(?<![\w{_ACCENTS}'\u2019.-])[a-z][a-z-]{{2,}}\b", text)
    return sum(w not in _LINKING_WORDS for w in words)


def _is_author_side(text: str) -> bool:
    """Whether the text can be the authors alone: no link, nothing in italics, not a phrase."""
    t = text.strip()
    return (
        bool(t)
        and not _ITALIC.search(t)
        and not _URL.search(t)
        and _plain_words(t) <= (AUTHORS_MAX_PLAIN_WORDS)
    )


def _authors_end(body: str) -> int | None:
    """Where the authors end when only a full stop says so; None when the text opens otherwise."""
    surname_first = _SURNAME_FIRST.match(body) is not None
    bare = not surname_first and _BARE_INITIALS.match(body) is not None
    for m in _STOP.finditer(body):
        if m.group(1) != ".":
            continue
        before, nxt = body[: m.start()], m.group(3)
        word = re.split(r"[\s.]", before.strip())[-1].lstrip("(*")
        if re.fullmatch(r"Jr|Sr|St|Dr", word) and not _opens_title(nxt):
            continue
        if re.fullmatch(r"[A-Z]|-[A-Za-z]", word) and not _initial_ends_authors(
            before, body[m.end() :], surname_first, bare
        ):
            continue
        return m.end() if _is_author_side(before) else None
    # `Shen, J. _Title_ .`: a title in italics ends the authors by itself.
    em = _ITALIC.search(body)
    if em is not None and em.start() > 0 and _is_author_side(body[: em.start()]):
        return em.start()
    return None


def _opens_title(word: str) -> bool:
    return word[:1] in '_*"\u201c`'


def _initial_ends_authors(before: str, rest: str, surname_first: bool, bare: bool) -> bool:
    """Whether the authors end after an initial's stop, ``rest`` being what follows it.

    ``S. M. Carroll`` goes on. ``Cipolla, R. Semantic object`` ends: after a surname and its
    initials only another initial, a given name (one word and a stop) or another author can
    follow. A title in italics or quotes always starts after them."""
    if _opens_title(rest):
        return True
    if re.match(rf"(?:and|&|et)\s|[A-Z]\.(?:[\s,-]|$)|\([Ee]ds?\b|(?i:{_PARTICLES})[.,]\s", rest):
        return False
    if bare:
        return True
    if not surname_first:
        if re.search(r"\.-[A-Za-z]$", before):  # `C.-Y. Lee`
            return False
        phrase = re.split(r"[.,:]", rest, maxsplit=1)[0]
        titled = _plain_words(phrase) > 0 or rest[len(phrase) :].startswith(":")
        return _ONE_BARE_INITIAL.match(before) is not None and titled
    # `Allen, T. V., O. Madani`: an author after the first can put the initial first.
    if re.search(r"(?:\.,|\band|&)\s+(?:[A-Z]\.\s?)*[A-Z]$", before):
        return False
    given = re.match(r"[A-Z][\w-]+\.\s+(\S+)", rest)
    if given is not None and not _OPENS_WHERE.match(given.group(1)):
        return False
    return re.match(rf"{_NAME},\s+(?:and\s+)?[A-Z]\.", rest) is None


def _authors(text: str) -> str | None:
    out = _clean(text)
    if out is None:
        return None
    # The last initial keeps its stop (`Hinton, G. E.`); a word does not (`and Ping Li`).
    out = re.sub(r"[\s,;(]+$", "", out)
    if out.endswith(".") and not re.search(r"(?:\b[A-Z]|\bal|\bJr|\bSr|\bEds?)\.$", out):
        out = out[:-1]
    return out or None


def _title_and_where(rest: str) -> tuple[str | None, str | None]:
    """The title that opens ``rest`` and, after it, where the work was published."""
    rest = rest.lstrip(" .,;:")
    quoted = _QUOTED.match(rest)
    if quoted is not None:
        return _title(quoted.group(1)), _where(rest[quoted.end() :])
    em = _ITALIC.match(rest)
    if em is not None:
        inside = (em.group(1) or em.group(2)).strip()
        if _VENUE_NAME.match(inside):
            return None, _where(rest)
        after = rest[em.end() :]
        if re.match(r"\s*[.,;:(]|\s*$|\s*(?:URL\b|`)", after):
            # A work named by its title alone: a book, a thesis, a report.
            return _title(inside), _where(after.lstrip(" .,;:"), book=True)
    end = _title_end(rest)
    if end is None:
        em = _ITALIC.search(rest)
        if em is not None and em.start() > 0:
            return _title(rest[: em.start()]), _where(rest[em.start() :])
        return _title(rest), None
    title, where = rest[:end], rest[end:]
    if re.match(r"(?i)(?:arxiv|corr|proceedings)\b", title):
        return None, _where(rest)
    return _title(title), _where(where)


def _title_end(rest: str) -> int | None:
    """Where the title's sentence ends: a full stop before a new sentence, or a question or
    exclamation mark straight before where it was published."""
    for m in _STOP.finditer(rest):
        nxt = m.group(3)
        opens = _OPENS_WHERE.match(rest[m.end() :]) is not None
        before = rest[: m.start()]
        if m.group(1) in "?!":
            if opens or _SHORTENED.match(rest[m.end() :]):
                return m.start() + 1
            continue
        if opens:
            return m.start()
        if ")" in m.group(2):  # `(Thunb.) Vahl leaves`
            continue
        if _ABBREVIATION.search(before) or re.search(r"(?:^|[\s.(-])[A-Z]$", before):
            continue
        if _ROMAN.match(nxt) or not re.match(r"[A-Z\u00c0-\u00de\u0100-\u017f\d\"\u201c]", nxt):
            continue
        return m.start()
    return None


def _title(text: str) -> str | None:
    out = _clean(text)
    if out is None:
        return None
    out = _TRAILING_IN.sub("", out)
    cut = _TRAILING_YEAR.search(out)
    if cut is not None and cut.start() >= MIN_TITLE_CHARS:
        out = out[: cut.start()]
    link = _URL.search(out)
    if link is not None:
        out = out[: link.start()]
    out = re.sub(r"[\s,;:(]+$", "", out).rstrip(".")
    if len(out) < MIN_TITLE_CHARS or _NOT_A_TITLE.match(out) or not re.search(r"[^\W\d_]{3}", out):
        return None
    return out


def _where(text: str, *, book: bool = False) -> str | None:
    """The journal, conference or publisher a stretch of text names, or None.

    In italics when it is set so, else up to the first volume, page, year or link. ``book``: the
    title was the work itself, so what follows is its publisher and nothing needs italics."""
    rest = _LEADING_NUMBERS.sub("", _WHERE_LEAD.sub("", text.strip(" .,;:")))
    em = None if book else _ITALIC.search(rest)
    if em is not None:
        # `in _Drosophila_ . _Journal of Lipid Research_`: the first ended a second title sentence.
        again = re.match(r"\s*\.\s*", rest[em.end() :])
        if again is not None:
            em = _ITALIC.match(rest, em.end() + again.end()) or em
        return _venue(em.group(1) or em.group(2))
    # A journal with its volume names itself, also after the title's second sentence (`A review.`).
    for at in [0, *(m.end() for m in _STOP.finditer(rest))][:4]:
        journal = _SHORTENED.match(rest, at) or _BEFORE_YEAR_VOLUME.match(rest, at)
        if journal is not None:
            return _venue(journal.group(1))
    editors = _EDITORS.match(rest)
    if editors is not None:
        rest = rest[editors.end() :]
    thesis = _THESIS.match(rest)
    stop = _WHERE_END.search(rest, thesis.end() if thesis is not None else 0)
    return _venue(rest[: stop.start()] if stop is not None else rest)


def _venue(text: str) -> str | None:
    out = _clean(text)
    if out is None:
        return None
    if re.match(r"(?i)(?:arxiv|corr)\b", out):
        return "arXiv"
    out = re.sub(r"(?i)[\s,;(]+arxiv\b.*$", "", _WHERE_LEAD.sub("", out))
    out = re.sub(r"[\s,;:.(]+$", "", out)
    if _NOT_A_PLACE.match(out) or _URL.search(out):
        return None
    return out if MIN_VENUE_CHARS <= len(out) <= MAX_VENUE_CHARS else None


def _accented(m: re.Match[str]) -> str:
    """The letter the accent before it belongs to, when the two make a European letter."""
    whole = normalize("NFC", m.group(2) + _COMBINING[_ACCENTS.index(m.group(1))])
    return whole if len(whole) == 1 and ord(whole) < 0x180 else m.group(0)


def _clean(text: str) -> str | None:
    """The text on one line, without the markdown marks and with its accents on their letters;
    None when nothing is left."""
    text = _LOOSE_ACCENT.sub(_accented, text)
    out = _ITALIC.sub(lambda m: m.group(1) or m.group(2), text)
    out = re.sub(r"[`*]{2,}|(?<!\w)[_*]|[_*](?!\w)", "", out)
    out = re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"\s+", " ", out)).strip()
    return out or None
