"""Concepts the library could take on, each with where it comes from (ADR-080).

The graph maps the concepts the user has chosen, so a library nobody has curated has an empty one.
This module reads what the papers themselves name and offers it, three ways, none with a model:

- ``shared`` — a phrase two or more papers use in their own text **and** that stands in two or
  more titles, the papers' own or the ones they cite. A title names its subject, so this is what
  separates *dense retrieval* from *experimental results*: every paper writes both, and nobody
  puts the second in a title;
- ``spelled_out`` — a phrase a paper gives a short form for ("maximum inner product search
  (MIPS)"): the author's own sign that it is a term;
- ``named_by_paper`` — the name a paper gives its own work, before the colon of its title
  ("ColBERT: Efficient and Effective Passage Search").

**Offered, never applied** (the owner's Q2f). A suggestion is derived: the list is deleted and
rebuilt, and a rebuild writes nothing to the vocabulary. What the user answers is kept apart, in
``concept_suggestion_answers``, so an answer outlives the rebuild and can be taken back.

**No cut-off.** Nothing is left out for ranking low; the order only says what to read first:
phrases, then single words, then what only one paper has, a paper at a time. Inside a group it is
the documents that use a phrase times the titles that name it. By documents alone *learning rate*
(20 documents, 4 titles) led *question answering* (7 and 35): every paper sets the first, and the
second is what some of them are about. Two is not a threshold read off a library: it is what
"shared" means. A single word is held to more, because most are everyday ones: it is offered when
at least as many titles name it as documents use it (*retrieval*, 45 titles and 19 documents; not
*limitation*, 2 and 31).

The pure half (:func:`suggest`) needs no database. At 0 documents it gives an empty list.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Literal

import structlog

from doc_assistant.knowledge.definitions import document_sentences
from doc_assistant.knowledge.keywords import (
    STOPWORDS,
    VENUE_STOPWORDS,
    majority,
    weirdness,
)
from doc_assistant.knowledge.library_text import Passage, by_document
from doc_assistant.knowledge.mentions import GENERAL_WORDS, stem
from doc_assistant.knowledge.term_signals import abbreviation_pairs

log = structlog.get_logger(__name__)

SHARED = "shared"
SPELLED_OUT = "spelled_out"
NAMED_BY_PAPER = "named_by_paper"

Answer = Literal["taken", "not_concept"]

#: A word on its own is offered only when general English uses it less than once in 100,000 words
#: (4 on wordfreq's Zipf scale): *dropout* and *neuron* are, *method* and *attention* are not. A
#: property of English, not of a library; a longer phrase is never held to it.
_EVERYDAY_ZIPF = 4.0
#: The longest phrase read as one term, in words.
_MAX_WORDS = 4
#: Sentences kept as evidence, each from another document.
_MAX_EVIDENCE = 3
#: Words that open a phrase without being part of a term's name: they compare, place or praise.
#: A closed list of the language, like the stop words; nothing in it is read off a library.
_WEAK_FRONTS = frozenset(
    [
        "additional",
        "among",
        "associated",
        "available",
        "better",
        "certain",
        "common",
        "comparable",
        "considerable",
        "corresponding",
        "current",
        "different",
        "difficult",
        "earlier",
        "entire",
        "existing",
        "few",
        "final",
        "first",
        "following",
        "full",
        "further",
        "future",
        "general",
        "given",
        "good",
        "great",
        "high",
        "higher",
        "important",
        "improved",
        "increased",
        "increasing",
        "initial",
        "interesting",
        "key",
        "large",
        "larger",
        "last",
        "later",
        "latter",
        "little",
        "low",
        "lower",
        "main",
        "major",
        "many",
        "more",
        "most",
        "much",
        "necessary",
        "new",
        "next",
        "novel",
        "original",
        "other",
        "overall",
        "particular",
        "possible",
        "potential",
        "present",
        "previous",
        "prior",
        "promising",
        "proposed",
        "provide",
        "provides",
        "providing",
        "recent",
        "related",
        "relevant",
        "remaining",
        "respective",
        "same",
        "second",
        "several",
        "significant",
        "similar",
        "simple",
        "single",
        "small",
        "smaller",
        "special",
        "specific",
        "standard",
        "strong",
        "subsequent",
        "such",
        "sufficient",
        "third",
        "total",
        "typical",
        "useful",
        "various",
        "whole",
        "wide",
        "widely",
    ]
)

_SEGMENT = re.compile(r"[.,;:()\[\]{}!?|/\"\u201c\u201d*_]|\s[-\u2013\u2014]\s|\n\s*\n")
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_TITLE_NAME = re.compile(r"^\s*([^:]{2,40}?)\s*:\s+\S")


@dataclass(frozen=True)
class Evidence:
    """One sentence a suggestion rests on, copied verbatim."""

    document_id: str
    chunk_key: str
    sentence: str


@dataclass(frozen=True)
class Suggestion:
    """One phrase offered as a concept."""

    key: str  # the phrase's stems: what an answer is filed under
    label: str  # as the library writes it
    sources: tuple[str, ...]
    document_ids: tuple[str, ...]  # documents whose own text uses it
    titles: int  # distinct titles that name it
    short_forms: tuple[str, ...] = ()  # short forms some paper spells out as it
    evidence: tuple[Evidence, ...] = ()
    term_id: str | None = None  # a term of the vocabulary this would promote


@dataclass
class _Phrase:
    """What one pass over the library gathers about one phrase."""

    uses: int = 0
    complete: int = 0  # uses with no content word right after: it is a whole phrase there
    longer: Counter[str] = field(default_factory=Counter)  # phrases one word longer around it
    written: Counter[str] = field(default_factory=Counter)
    documents: dict[str, int] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)


# ============================================================
# Phrases
# ============================================================


def phrase_key(text: str) -> str:
    """What two spellings of one phrase share: the stems of its words, hyphens read as spaces."""
    return " ".join(stem(part) for part in re.split(r"[\s\-]+", text.strip()) if part)


def _usable(word: str) -> bool:
    low = word.casefold()
    if low in STOPWORDS or low in VENUE_STOPWORDS or len(word) < 2 or not word[0].isalpha():
        return False
    # "state-of-the-art", "end-to-end": a set phrase, not a term.
    return not any(part in STOPWORDS for part in low.split("-")[1:])


@lru_cache(maxsize=2**16)
def _read_word(word: str) -> tuple[bool, str]:
    """``(usable, key)`` of one word. A library writes the same words over and over, and working
    each one out anew was most of a search's time; the bound only holds the memory."""
    return _usable(word), phrase_key(word)


def _phrases(
    text: str, wanted: Callable[[str], bool] | None = None
) -> Iterable[tuple[str, str, bool, str | None, str | None]]:
    """Every phrase of up to four usable words in ``text``: ``(key, as written, whether it ends
    there, the key one word longer to the left, the same to the right)``. With ``wanted``, only
    the phrases whose key it accepts."""
    for segment in _SEGMENT.split(text):
        words = _WORD.findall(segment)
        read = [_read_word(w) for w in words]
        good = [usable for usable, _ in read]
        stems = [key for _, key in read]
        for i in range(len(words)):
            for size in range(1, _MAX_WORDS + 1):
                end = i + size
                if end > len(words) or not good[end - 1]:
                    break
                key = " ".join(stems[i:end])
                if wanted is not None and not wanted(key):
                    continue
                ends = end == len(words) or not good[end]
                left = " ".join(stems[i - 1 : end]) if i > 0 and good[i - 1] else None
                right = None if ends else " ".join(stems[i : end + 1])
                yield key, " ".join(words[i:end]), ends, left, right


def _reads_as_term(key: str, label: str) -> bool:
    """Whether a phrase has the shape of a term's name."""
    words = [w for w in re.split(r"[\s\-]+", label.casefold()) if w]
    if not words or words[0] in _WEAK_FRONTS or words[-1].endswith(("ed", "ly")):
        return False
    if sum(len(w) < 3 for w in words) > 1:
        return False
    if all(w in GENERAL_WORDS or stem(w) in GENERAL_WORDS for w in words):
        return False
    if len(words) > 1:
        return True
    # One word alone: only one the general language hardly uses.
    return len(words[0]) > 3 and weirdness(words[0], ref_ceiling=_EVERYDAY_ZIPF) > 0


def _named_as_often(p: _Phrase, titles: int) -> bool:
    """A single word: titles name it at least as often as documents use it, or it is a name."""
    is_name = all(any(c.isupper() for c in spelling[1:]) for spelling in p.written)
    return is_name or titles >= len(p.documents)


def _label(written: Counter[str]) -> str:
    """How to show a phrase: in the singular when the library writes one, in lower case unless
    the spelling carries a capital inside a word or is always capitalised."""
    by_low: Counter[str] = Counter()
    for spelling, n in written.items():
        by_low[spelling.casefold()] += n
    lows = sorted(by_low, key=lambda s: (-by_low[s], s))
    best = lows[0]
    if best.endswith("s") and not best.endswith("ss"):
        singular = [s for s in lows if not s.endswith("s") and best.startswith(s[:-1])]
        best = singular[0] if singular else best
    spellings = Counter({s: n for s, n in written.items() if s.casefold() == best})
    top = sorted(spellings, key=lambda s: (-spellings[s], s))[0]
    inner_capital = any(c.isupper() for word in top.split() for c in word[1:])
    always_capital = all(s != s.casefold() for s in spellings)
    return top if inner_capital or always_capital else best


# ============================================================
# Suggesting — pure
# ============================================================


def paper_name(title: str) -> str | None:
    """The name a paper gives its work: what stands before its title's first colon, if that is a
    name (at most three words, written with a capital or a digit inside) and not a topic."""
    m = _TITLE_NAME.match(title)
    if m is None:
        return None
    name = m.group(1).strip()
    words = name.split()
    if name.isupper() and len(words) > 1:
        return None  # a title set in capitals says nothing about its first words
    if len(words) > 3 or not any(c.isupper() or c.isdigit() for w in words for c in w[1:]):
        return None
    return name


def _count_titles(titles: Iterable[str]) -> Counter[str]:
    """In how many distinct titles each phrase stands as a whole phrase."""
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for title in titles:
        same = re.sub(r"\W+", " ", title.casefold()).strip()
        if not same or same in seen:
            continue
        seen.add(same)
        counts.update({key for key, _w, ends, _l, _r in _phrases(title) if ends})
    return counts


def suggest(
    passages: Iterable[Passage],
    own_titles: Mapping[str, str],
    cited_titles: Iterable[str],
) -> list[Suggestion]:
    """Every phrase the library names, in the order to read them (module docstring). Pure.

    ``own_titles`` maps a document to its title; ``cited_titles`` are the titles in the reference
    lists, repeats allowed. The text is read a document at a time, its reference list left out."""
    titles = _count_titles([*own_titles.values(), *cited_titles])
    named = {d: name for d, t in own_titles.items() if (name := paper_name(t)) is not None}
    named_keys = {phrase_key(name): name for name in named.values()}

    phrases: dict[str, _Phrase] = defaultdict(_Phrase)
    shorts: dict[str, Counter[str]] = defaultdict(Counter)
    spelled: dict[str, Counter[str]] = defaultdict(Counter)

    def wanted(key: str) -> bool:
        # Read as the text goes: a phrase counts from where a paper first spells it out.
        return titles.get(key, 0) >= 2 or key in named_keys or key in shorts

    for rows in by_document(passages):
        document_id = rows[0][1]
        for chunk_key, span, _low in document_sentences(rows).get(document_id, []):
            pairs = [p for p in abbreviation_pairs(span) if p.initials] if "(" in span else []
            for pair in pairs:
                long = " ".join(pair.long.split())
                if 2 <= len(re.split(r"[\s\-]+", long)) <= _MAX_WORDS + 2:
                    shorts[phrase_key(long)][pair.short] += 1
                    spelled[phrase_key(long)][long] += 1
            spelled_here = {phrase_key(p.long) for p in pairs}
            for key, written, ends, left, right in _phrases(span, wanted):
                p = phrases[key]
                p.uses += 1
                p.complete += ends
                p.longer.update(x for x in (left, right) if x is not None)
                p.written[written] += 1
                first = document_id not in p.documents
                p.documents[document_id] = p.documents.get(document_id, 0) + 1
                if first and len(p.evidence) < _MAX_EVIDENCE:
                    p.evidence.append(Evidence(document_id, chunk_key, span))
                elif key in spelled_here and p.evidence:
                    # The sentence that spells it out says more than a first use.
                    p.evidence[:] = [
                        Evidence(document_id, chunk_key, span)
                        if e.document_id == document_id
                        else e
                        for e in p.evidence
                    ]

    abbreviated = {
        phrase_key(short)
        for key, forms in shorts.items()
        if key in phrases and len(phrases[key].documents) > 1
        for short in forms
    }
    out: list[Suggestion] = []
    for key, p in phrases.items():
        name = named_keys.get(key)
        is_spelled = key in spelled
        is_shared = (
            len(p.documents) > 1
            and titles.get(key, 0) > 1
            and majority(p.complete, p.uses)
            # Mostly seen inside one longer phrase: "mass index" is a piece of "body mass index".
            and not any(majority(n, p.uses) and x in phrases for x, n in p.longer.items())
            and (" " in key or _named_as_often(p, titles.get(key, 0)))
        )
        if not (name or is_spelled or is_shared):
            continue
        if key in abbreviated and not name:
            continue  # *LSTM*, where *long short-term memory* is offered with it
        label = name or _label(p.written or spelled[key])
        if name is None and not _reads_as_term(key, label):
            continue
        sources = tuple(
            s
            for s, on in ((SHARED, is_shared), (SPELLED_OUT, is_spelled), (NAMED_BY_PAPER, name))
            if on
        )
        out.append(
            Suggestion(
                key=key,
                label=label,
                sources=sources,
                document_ids=tuple(sorted(p.documents)),
                titles=titles.get(key, 0),
                short_forms=tuple(
                    s
                    for s, _n in sorted(
                        shorts.get(key, {}).items(), key=lambda kv: (-kv[1], kv[0])
                    )
                ),
                evidence=tuple(p.evidence),
            )
        )
    return sorted(out, key=_reading_order)


def _reading_order(s: Suggestion) -> tuple[int, int, int, str, str]:
    if len(s.document_ids) < 2:
        return (2, 0, 0, s.document_ids[0] if s.document_ids else "", s.label.casefold())
    group = 0 if " " in s.key or s.short_forms else 1
    return (group, -len(s.document_ids) * s.titles, -s.titles, "", s.label.casefold())


# ============================================================
# The library: build, read, answer
# ============================================================


@dataclass(frozen=True)
class SuggestionsResult:
    suggestions: list[Suggestion]
    n_documents: int
    applied: bool


def _load_titles() -> tuple[dict[str, str], list[str]]:
    from sqlalchemy import select

    from doc_assistant.db.models import Citation, Document
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        own = {
            str(i): str(t)
            for i, t in session.execute(
                select(Document.id, Document.title).where(Document.is_archived.is_(False))
            )
            if t
        }
        cited = [
            str(t)
            for (t,) in session.execute(
                select(Citation.target_title).where(Citation.target_title.is_not(None))
            )
        ]
    return own, cited


def build_concept_suggestions(*, apply: bool) -> SuggestionsResult:
    """Read the library and, with ``apply``, replace the stored list. Idempotent, no model.

    Writes ``concept_suggestions`` only: never the vocabulary, never an answer."""
    from sqlalchemy import delete

    from doc_assistant.db.models import ConceptSuggestion
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.concept_skeleton import load_presence_inputs

    own, cited = _load_titles()
    passages = load_presence_inputs()
    found = suggest(passages, own, cited)
    n_documents = sum(1 for _ in by_document(passages))
    if apply:
        with session_scope() as session:
            session.execute(delete(ConceptSuggestion))
            session.add_all(
                ConceptSuggestion(
                    key=s.key,
                    position=i,
                    label=s.label,
                    payload_json=json.dumps(asdict(s), ensure_ascii=False),
                )
                for i, s in enumerate(found)
            )
    log.info("concept_suggestions_built", found=len(found), documents=n_documents, applied=apply)
    return SuggestionsResult(found, n_documents, apply)


@dataclass(frozen=True)
class SuggestionList:
    """What the review list shows: what is left to answer, and what was answered."""

    built_at: datetime | None  # None: nobody has looked yet
    waiting: list[Suggestion]
    answered: list[tuple[str, str, Answer]]  # (key, label, answer), the latest first
    n_documents_added: int = 0  # since the list was made: it says nothing of them


def _from_payload(raw: str) -> Suggestion:
    data = json.loads(raw)
    data["evidence"] = tuple(Evidence(**e) for e in data.get("evidence", []))
    for name in ("sources", "document_ids", "short_forms"):
        data[name] = tuple(data.get(name, []))
    return Suggestion(**data)


def _vocabulary_keys() -> dict[str, tuple[str, bool]]:
    """Every name and form of the vocabulary by its phrase key: ``(concept id, on the graph)``."""
    from sqlalchemy import select

    from doc_assistant.db.models import Concept, ConceptAlias
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_query

    with session_scope() as session:
        rows = list(session.execute(presence_query()).scalars())
        known = {str(c.id): bool(c.graph_include) for c in rows}
        out = {phrase_key(c.label): (str(c.id), bool(c.graph_include)) for c in rows}
        for concept_id, alias in session.execute(
            select(ConceptAlias.concept_id, ConceptAlias.alias).join(
                Concept, Concept.id == ConceptAlias.concept_id
            )
        ):
            if str(concept_id) in known:
                out.setdefault(phrase_key(alias), (str(concept_id), known[str(concept_id)]))
    return out


def load_suggestions() -> SuggestionList:
    """The stored list less what is answered and what is a concept already.

    A document deleted since the build is dropped from a suggestion, and a suggestion no document
    is left for with it. A suggestion the vocabulary holds as a *term* names it in ``term_id``."""
    from dataclasses import replace

    from sqlalchemy import select

    from doc_assistant.db.models import ConceptSuggestion, ConceptSuggestionAnswer, Document
    from doc_assistant.db.session import session_scope

    vocabulary = _vocabulary_keys()
    with session_scope() as session:
        rows = [
            (r.payload_json, r.computed_at)
            for r in session.execute(
                select(ConceptSuggestion).order_by(ConceptSuggestion.position)
            ).scalars()
        ]
        answers: list[tuple[str, str, Answer]] = [
            (r.key, r.label, "taken" if r.answer == "taken" else "not_concept")
            for r in session.execute(
                select(ConceptSuggestionAnswer).order_by(
                    ConceptSuggestionAnswer.decided_at.desc(), ConceptSuggestionAnswer.key
                )
            ).scalars()
        ]
        added_at = {
            str(i): at
            for i, at in session.execute(
                select(Document.id, Document.added_at).where(Document.is_archived.is_(False))
            )
        }
    shown = added_at.keys()
    built_at = max((at for _raw, at in rows), default=None)
    answered = {key for key, _label, _answer in answers}
    waiting: list[Suggestion] = []
    for raw, _at in rows:
        s = _from_payload(raw)
        concept_id, on_graph = vocabulary.get(s.key, (None, False))
        documents = tuple(d for d in s.document_ids if d in shown)
        if s.key in answered or on_graph or not documents:
            continue
        evidence = tuple(e for e in s.evidence if e.document_id in shown)
        waiting.append(replace(s, document_ids=documents, evidence=evidence, term_id=concept_id))
    return SuggestionList(
        built_at=built_at,
        waiting=waiting,
        answered=answers,
        n_documents_added=sum(at > built_at for at in added_at.values()) if built_at else 0,
    )


class UnknownSuggestionError(KeyError):
    """No stored suggestion, and no answer, under this key (the API maps it to 404)."""


def answer_suggestion(key: str, answer: Answer, *, label: str | None = None) -> str | None:
    """Record the user's answer. ``taken`` makes the concept, or promotes the term already there,
    under ``label`` when the user changed the name; returns its id. Nothing else is written: a
    short form is shown with a suggestion and never added as a form, since it can mean something
    else in the next paper."""
    from doc_assistant.db.models import ConceptSuggestion, ConceptSuggestionAnswer
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.concept_skeleton import add_concept, set_graph_include

    with session_scope() as session:
        row = session.get(ConceptSuggestion, key)
        if row is None:
            raise UnknownSuggestionError(key)
        offered = row.label
    concept_id: str | None = None
    created = False
    name = (label or "").strip() or offered
    if answer == "taken":
        existing = _vocabulary_keys().get(phrase_key(name)) or _vocabulary_keys().get(key)
        if existing is not None:
            concept_id = existing[0]
            set_graph_include(concept_id, True)
        else:
            concept_id, created = add_concept(name), True
    with session_scope() as session:
        session.merge(
            ConceptSuggestionAnswer(
                key=key, label=name, answer=answer, concept_id=concept_id, created=created
            )
        )
    log.info("concept_suggestion_answered", answer=answer, created=created)
    return concept_id


def undo_answer(key: str) -> bool:
    """Take an answer back. A concept it made is deleted if nobody has added to it since, else it
    goes back to being a term, and so does one it promoted: what the user wrote is never lost."""
    from sqlalchemy import func, select

    from doc_assistant.db.models import (
        Concept,
        ConceptAlias,
        ConceptDefinition,
        ConceptHierarchy,
        ConceptSuggestionAnswer,
    )
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.concept_skeleton import delete_concept, set_graph_include

    with session_scope() as session:
        row = session.get(ConceptSuggestionAnswer, key)
        if row is None:
            return False
        concept_id, created = row.concept_id, row.created
        concept = session.get(Concept, concept_id) if concept_id else None
        untouched = False
        if concept is not None:

            def count(table: type, column: object) -> int:
                statement = select(func.count()).select_from(table).where(column == concept_id)  # type: ignore[arg-type]
                return int(session.execute(statement).scalar_one())

            untouched = (
                concept.label == row.label
                and count(ConceptAlias, ConceptAlias.concept_id) == 0
                and count(ConceptDefinition, ConceptDefinition.concept_id) == 0
                and count(ConceptHierarchy, ConceptHierarchy.source_id) == 0
                and count(ConceptHierarchy, ConceptHierarchy.target_id) == 0
            )
        gone = concept is None
        session.delete(row)
    if concept_id and not gone:
        if created and untouched:
            delete_concept(concept_id)
        else:
            set_graph_include(concept_id, False)
    return True


def suggestion_labels(suggestions: Sequence[Suggestion]) -> list[str]:
    """The names alone, for a runner's report."""
    return [s.label for s in suggestions]
