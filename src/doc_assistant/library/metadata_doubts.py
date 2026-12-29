"""Does what is stored as a paper's authors read like names?

Indexing takes the authors from the lines near the title, so a sentence, the title itself, an
address or a whole citation is sometimes stored as the authors. Nothing on screen said so: a
paper's page showed it as the names. :func:`authors_doubt` names what is odd, in the words the
*Metadata* block shows beside the value; a person then corrects it, or says *It's fine*
(`library.needs_a_look`).

It only ever asks. Nothing is changed or left out because of it, so it may be wrong now and then,
but a mark on good names teaches people to ignore marks: each rule was kept only while it stayed
quiet on real lists. Measured 2026-12-29: none marked of 606 author lists in the publishers' own
XML of the public papers, nor of the 51 lists the app read from those papers.
"""

from __future__ import annotations

import re

from doc_assistant.ingest.metadata_extractor import _ORG_WORD, _reads_as_prose

#: Digits in a row that no author list holds, once affiliation marks (one or two digits) are
#: allowed: a year, a page, a DOI.
_NUMBER = re.compile(r"\d{3,}")
#: Words that join a sentence or a heading and never two names. English, like the headings the
#: reader knows; another language's sentence is still caught by its run of lowercase words.
_NOT_IN_NAMES = frozenset({"the", "of", "for", "with", "under", "from", "this", "these", "is"})
_WORD = re.compile(r"[^\W\d_]+")
#: Letters two texts must share for the authors to be the title again; under it, a one-name title
#: (a festschrift, a biography) would match.
_SAME_TEXT_MIN = 20


def _squash(text: str) -> str:
    return "".join(_WORD.findall(text)).casefold()


def authors_doubt(authors: str, title: str | None = None) -> str | None:
    """What is odd about ``authors``, as a short label, or None when it reads like names."""
    said = _squash(authors)
    named = _squash(title or "")
    if len(said) >= _SAME_TEXT_MIN and named and (said in named or named in said):
        return "the title, not names?"
    if _NUMBER.search(authors):
        return "more than names?"
    # `IS Kohane` gives initials, not the word "is"; in a line all in capitals they look the same.
    words = _WORD.findall(authors.lower() if authors.isupper() else authors)
    if _reads_as_prose(authors) or ":" in authors or not _NOT_IN_NAMES.isdisjoint(words):
        return "not names?"
    if any(_ORG_WORD.fullmatch(w) for w in _WORD.findall(authors)):
        return "more than names?"
    return None
