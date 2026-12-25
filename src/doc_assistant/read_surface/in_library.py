"""Is it in the library? One check behind the window's search, the chat and the MCP tool.

It answers with one of three outcomes and the passages that come nearest, and it calls no language
model. Two signals, because each one alone was measured wrong (`tests/eval/baselines/
in_library_2026-12-24.md`):

- **the score**: the reranker gives the best passage more than even odds of answering;
- **the words**: a word that names the subject occurs in no document, and the best passage holds
  less than half of the question's subject words.

=============  ==================  ====================================
Outcome        Best passage        Subject words
=============  ==================  ====================================
``found``      likely an answer    all known, or most in the passage
``not_found``  not likely          one is nowhere, few in the passage
``little``     the two signals disagree, or neither says anything
=============  ==================  ====================================

``little`` is therefore *cannot tell*, not *no*: a question put in other words than the paper's
often lands there. Only ``not_found`` is firm enough to say something beside an answer
(:func:`doc_assistant.chat_controller` shows its line for that outcome alone).

Nothing here is tuned to a library: the score is the reranker's own midpoint, the words are
counted in the question, and at 0 documents the outcome is ``not_found`` without a search.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.documents import Document as Chunk

from doc_assistant.config import TOP_K
from doc_assistant.knowledge.keyword_families import stem_candidates
from doc_assistant.knowledge.keywords import STOPWORDS, tokenize
from doc_assistant.library.documents import count_documents
from doc_assistant.read_surface.search import (
    EMPTY_SCOPE,
    NO_DOCUMENTS,
    NO_FOLDER,
    Retrieve,
    _folder_exists,
    _passage,
    _records,
    _scope,
)
from doc_assistant.read_surface.shapes import LibraryCheck, NearDocument

Outcome = Literal["found", "little", "not_found"]

#: Whether any of these spellings occurs in a searchable passage; ``None`` when nobody can say
#: (no keyword index). `RAGPipeline.library_holds` is the one the app passes.
Holds = Callable[..., bool | None]

#: The reranker's scores are a sigmoid's, so this is where it stops saying *more likely not*.
#: Its midpoint, not a measured cut; the chat's *weak* mark (0.3) is another question.
LIKELY = 0.5

#: Words of a question that never name its subject, beside `keywords.STOPWORDS` (which leaves these
#: out because a paper can use them as terms). A small library may well not hold them, and their
#: absence says nothing. A closed list of general English, never extended from a library.
ORDINARY_WORDS: frozenset[str] = frozenset(
    """
    me my mine myself your yours him himself herself itself themselves someone anyone everyone
    something anything everything nothing somebody anybody nobody whether either neither tell talk
    say says said speak ask asked answer explain describe discuss summarise summarize summary
    overview outline define list name give gives gave given please thanks hello hi know knows
    known think thinks believe understand mean means meant want wants need needs needed like likes
    find finds found look looks looking search get gets got getting take takes took taken make
    makes made making put puts keep keeps kept let lets go goes going gone come comes came become
    becomes became happen happens happened happening change changes changed changing help helps
    try tries tried start starts started stop stops cause causes caused affect affects matter
    matters exist exists called call having done doing seem seems good better best bad worse worst
    great nice right wrong big bigger biggest small smaller smallest large larger largest long
    longer longest short shorter high higher low lower much many little less least enough lot lots
    bit too very really quite just even still yet already always never often sometimes usually
    ever again now today soon later early ago once main important interesting possible certain
    sure real actual general common kind kinds type types sort sorts way ways thing things part
    parts point points people person place time times year years day days reason reasons idea
    ideas fact facts end ends well around along among against through though although since until
    upon instead maybe perhaps else away back every another whole half next last old documents
    document library article articles source sources book books study studies don doesn didn isn
    aren wasn weren won wouldn shouldn couldn ll ve re
    """.split()  # noqa: SIM905
)

#: British and American spellings of one ending, so *optimisation* finds *optimization*.
_ISE = re.compile(r"(?<=[a-z]{3})i([sz])(?=(?:e|ed|es|er|ers|ing|ation|ations)$)")

#: More subject words than this, and it is a pasted text, not a question about one missing word:
#: its words are not looked up, and the outcome is never ``not_found``. The look-up in a folder
#: reads passages, so 147 words took 4.8 s (2026-12-24).
MAX_SUBJECT_WORDS = 20

#: The longest question the check takes, from the window and over MCP.
MAX_QUESTION_CHARS = 2000

#: A question of more words than this is a sentence, and an English one has at least
#: :data:`_ENGLISH_WORDS` of the stop list's words in it.
_BARE_TERM_WORDS = 3
_ENGLISH_WORDS = 2


def word_forms(word: str) -> frozenset[str]:
    """The spellings that count as ``word``: its singular, its plural, and the other side's
    *-ise* or *-ize*. No further: *grades* is not *grading*."""
    stems = set(stem_candidates(word))
    stems |= {_ISE.sub(lambda m: "iz" if m.group(1) == "s" else "is", s) for s in stems}
    return frozenset(stems | {s + "s" for s in stems} | {s + "es" for s in stems})


def _parts(token: str) -> list[str]:
    return [p for p in token.split("-") if len(p) > 1]


def subject_words(question: str) -> list[str]:
    """The words of ``question`` that can name its subject, each once, in order.

    A hyphenated word gives its parts: a library that writes *two tower* answers *two-tower*."""
    words = [part for token in tokenize(question) for part in _parts(token)]
    return [w for w in dict.fromkeys(words) if w not in STOPWORDS and w not in ORDINARY_WORDS]


def _words_can_be_read(question: str) -> bool:
    """Whether a word missing from the library says anything about the question.

    The tokeniser reads unaccented letters only, and a question in another language is made of
    words an English library does not hold. Then the words are not used, and the outcome is never
    ``not_found``."""
    if any(ch.isalpha() and not ch.isascii() for ch in question):
        return False
    tokens = tokenize(question)
    english = sum(t in STOPWORDS or t in ORDINARY_WORDS for t in tokens)
    return len(tokens) <= _BARE_TERM_WORDS or english >= _ENGLISH_WORDS


def _as_typed(word: str, question: str) -> str:
    """``word`` as the person wrote it (*CRISPR*, not *crispr*)."""
    at = re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", question, re.IGNORECASE)
    return at.group(0) if at else word


@dataclass(frozen=True)
class Verdict:
    """The outcome, and the subject words no document holds (as typed) when they counted."""

    outcome: Outcome
    missing: list[str] = field(default_factory=list)


def judge(
    question: str,
    found: list[tuple[Chunk, float]],
    holds: Holds,
    *,
    scope: frozenset[str] | None = None,
) -> Verdict:
    """What the passages already found say about whether the library covers ``question``.

    ``found`` is best first, as retrieval gives it: no second search is made, only one look-up in
    the keyword index per subject word (module doc for the rule). ``scope`` is the documents
    searched, so a word the rest of the library holds is still missing from a folder without it."""
    likely = bool(found) and found[0][1] >= LIKELY
    words = subject_words(question) if _words_can_be_read(question) else []
    if len(words) > MAX_SUBJECT_WORDS:
        words = []
    # A library that writes only *cross-encoder* knows the *encoder* of a question that says so.
    whole = [t for t in tokenize(question) if "-" in t] if words else []
    missing = [
        w
        for w in words
        if holds(word_forms(w) | {t for t in whole if w in _parts(t)}, scope=scope) is False
    ]
    if missing and found:
        best = {p for token in tokenize(found[0][0].page_content) for p in (token, *_parts(token))}
        held = sum(1 for w in words if word_forms(w) & best)
        if 2 * held >= len(words):
            missing = []
    named = [_as_typed(w, question) for w in missing]
    if likely:
        return Verdict("little", named) if missing else Verdict("found")
    return Verdict("not_found", named) if missing or not found else Verdict("little")


def _shown(outcome: str, found: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """The passages worth showing: the likely ones when it is found, else all that came nearest."""
    return [f for f in found if f[1] >= LIKELY] if outcome == "found" else found


def _document_key(chunk: Chunk) -> str:
    return str(chunk.metadata.get("document_id") or chunk.metadata.get("filename") or "")


def by_document(found: list[tuple[Chunk, float]]) -> dict[str, list[tuple[Chunk, float]]]:
    """The passages by document, the document of the best passage first."""
    out: dict[str, list[tuple[Chunk, float]]] = {}
    for chunk, score in found:
        out.setdefault(_document_key(chunk), []).append((chunk, score))
    return out


@dataclass(frozen=True)
class Looked:
    """One look in the library: the verdict, the passages to show, and why there are none."""

    verdict: Verdict
    found: list[tuple[Chunk, float]]
    note: str | None = None


def look(
    retrieve: Retrieve, holds: Holds, question: str, *, folder_id: str | None = None
) -> Looked:
    """Search once and judge. Never widens an empty folder; an empty library is not searched."""
    asked = question.strip()[:MAX_QUESTION_CHARS]
    if count_documents() == 0:
        return Looked(Verdict("not_found"), [], NO_DOCUMENTS)
    if folder_id is not None and not _folder_exists(folder_id):
        return Looked(Verdict("not_found"), [], NO_FOLDER)
    if not asked:
        return Looked(Verdict("little"), [], NOTHING_ASKED)
    scope = _scope(folder_id, None)
    if scope is not None and not scope:
        return Looked(Verdict("not_found"), [], EMPTY_SCOPE)
    found = retrieve(asked, TOP_K, scope=scope)
    verdict = judge(asked, found, holds, scope=scope)
    return Looked(verdict, _shown(verdict.outcome, found))


NOTHING_ASKED = "No question was given."

#: What each outcome means, in a sentence a client's model can pass on.
MEANINGS: dict[str, str] = {
    "found": "Passages in the library answer this or are about it.",
    "little": (
        "No clear answer was found. The library may still cover it in other words, so read the "
        "nearest passages before saying that it does not."
    ),
    "not_found": (
        "The library does not seem to cover this. The passages are only the nearest there are."
    ),
}


def check_library(
    retrieve: Retrieve, holds: Holds, question: str, *, folder_id: str | None = None
) -> LibraryCheck:
    """Whether the library covers ``question``, a question or a bare term, with the nearest
    documents and their passages (the MCP tool)."""
    looked = look(retrieve, holds, question, folder_id=folder_id)
    groups = by_document(looked.found)
    records: dict[str, Any] = _records(
        {str(c.metadata["document_id"]) for c, _ in looked.found if c.metadata.get("document_id")}
    )
    documents: list[NearDocument] = []
    n = 0
    for passages in groups.values():
        shown = []
        for chunk, score in passages:
            n += 1
            shown.append(_passage(n, chunk, score, records))
        first = shown[0]
        documents.append(
            NearDocument(
                document_id=first.document_id,
                title=first.title,
                authors=first.authors,
                year=first.year,
                passages=shown,
            )
        )
    return LibraryCheck(
        question=question.strip(),
        outcome=looked.verdict.outcome,
        meaning=looked.note or MEANINGS[looked.verdict.outcome],
        missing_words=looked.verdict.missing,
        documents=documents,
        count=len(documents),
        folder_id=folder_id,
    )
