"""Every mention of a concept in one document, and how each was found (ADR-059).

Presence (``concept_skeleton.match_presence``) answers "is this concept in this document" by the
forms it is given. This module answers the reader's question, *where*, and it says of each place
why it is there. Each mention has one of three roles:

- ``counts`` — a mention of the concept: one of its forms, the plural or possessive of one, a form
  the extraction damaged, or a short form this document spells out as the concept;
- ``proposes`` — shown, never counted: a derived word (*neuronal*), the form's words in another
  order or apart in one sentence, a word that refers back (*the model*), the short form inside its
  own definition, a part of a longer concept's mention, a title in the reference list;
- ``apart`` — the form is written there and the rules read it as something else: a cited author,
  another concept's meaning, part of a longer term, a word too general to tell. It is returned with
  its reason, so a view can say how many were set aside instead of hiding them.

**No model, and nothing stored.** The rules are shapes of English and of citations; a document is
read when it is asked about. Nothing here changes presence, the graph or a count the app shows.

**What decides a meaning** (the owner's Q2e, 2026-12-08: one meaning per document by default).
A longer name is normally a *kind of* the shorter one it ends in (*language model*, *model*), and a
bare *model* is then never read as the longer. Two concepts compete for a bare word only on
evidence that they are different things (:func:`_rivals`): both have a definition, the longer one's
does not say it is a kind of the shorter, and no curated link joins them (*artificial neuron*, "a
unit of an artificial neural network", and *neuron*, "a nerve cell"). Then the word just before it
decides when it belongs to one of the two meanings; otherwise the document does, by which
meaning's own words it uses more. A tie leaves the word with the concept whose form it is.

Pure: no database, no Chroma. ``mention_lookup`` reads the library and calls this.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from typing import Literal

from doc_assistant.knowledge.concept_skeleton import (
    FormMatcher,
    concept_matchers,
    form_matcher,
    same_form,
    surface_forms,
)
from doc_assistant.knowledge.keywords import STOPWORDS
from doc_assistant.knowledge.reference_section import passage_pieces
from doc_assistant.knowledge.term_signals import spelled_out_spans

Role = Literal["counts", "proposes", "apart"]

#: How a mention was found. The words a view shows are its own; these are the stable names.
FORM = "form"  # one of the concept's forms, as given
INFLECTED = "inflected"  # its plural or possessive
REPAIRED = "repaired"  # the form as extraction damage left it
SHORT_FORM = "short_form"  # a short form this document spells out as the concept
MEANING = "meaning"  # a shorter word that means this concept in this document
DEFINITION = "definition"  # the short form inside its own definition
DERIVED = "derived"  # a derived word
WORDS_APART = "words_apart"  # the form's words, reordered or apart in one sentence
REFERS_BACK = "refers_back"  # "the model", after "language model"
PART_WORD = "part_word"  # the word the concept's definition says it is a part by
IN_LONGER = "in_longer"  # inside a longer concept's mention
IN_REFERENCES = "in_references"  # in the reference list
OTHER_MEANING = "other_meaning"  # another concept's meaning
OTHER_SHORT = "other_short"  # a short form this document spells out as something else
CITED_AUTHOR = "cited_author"  # a cited author's name, or something named after them
TOO_GENERAL = "too_general"  # a general word with nothing to say which use it is

#: The curated relations that say two concepts sharing a word belong together.
LINKED = frozenset({"is_a", "part_of", "related"})

#: Head words of scientific English that say little alone: almost every paper uses each of them for
#: several things. A concept that is one of these counts only where it refers back to a narrower
#: concept. A list of the language, closed on purpose, and not read off any library.
GENERAL_WORDS = frozenset(
    [
        "analysis",
        "approach",
        "architecture",
        "component",
        "data",
        "dataset",
        "effect",
        "experiment",
        "factor",
        "feature",
        "framework",
        "function",
        "group",
        "level",
        "mechanism",
        "method",
        "model",
        "network",
        "parameter",
        "procedure",
        "process",
        "result",
        "sample",
        "score",
        "set",
        "signal",
        "structure",
        "study",
        "system",
        "task",
        "technique",
        "test",
        "theory",
        "tool",
        "type",
        "unit",
        "value",
        "variable",
    ]
)

_DEFINITE = frozenset(["the", "this", "that", "these", "those", "our", "its", "their", "such"])
#: Words that may follow a noun without making it the front of a longer term. The stop words hold
#: most; these are the auxiliaries and the common irregular pasts they may lack.
_NOT_A_NOUN = STOPWORDS | frozenset(
    [
        "can",
        "could",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "will",
        "would",
        "cannot",
        "did",
        "does",
        "do",
        "had",
        "has",
        "have",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "and",
        "or",
        "but",
        "nor",
        "not",
        "if",
        "then",
        "than",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "off",
        "on",
        "onto",
        "over",
        "per",
        "to",
        "under",
        "until",
        "up",
        "upon",
        "via",
        "with",
        "within",
        "without",
        "that",
        "which",
        "who",
        "whose",
        "when",
        "where",
        "while",
        "because",
        "since",
        "so",
        "also",
        "only",
        "both",
        "either",
        "neither",
        "found",
        "gave",
        "made",
        "took",
        "ran",
        "led",
        "fell",
        "rose",
        "kept",
        "held",
        "left",
        "lost",
        "grew",
        "became",
        "began",
        "came",
        "went",
        "saw",
        "shows",
        "show",
    ]
)
#: Suffixes that make another word of a noun. Derived words are proposed, not counted (ADR-052).
_DERIVING = (
    "al|ally|ic|ical|ically|ar|ary|ous|ive|ist|ists|ism|ity|ise|ised|ize|ized|ization|isation"
    "|less|like|ian|ians"
)
#: The shortest word a derived word is read from: below it, chance prefixes outnumber real ones.
_MIN_DERIVED = 5

_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?")
_SENTENCE_END = re.compile(
    r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c(\[]?[A-Z0-9])|\n\s*\n"
)
_NEXT_WORD = re.compile(r"[ \t]*\n?[ \t]*([^\W\d_]+)")
_PREVIOUS_WORD = re.compile(r"([^\W\d_]+)[ \t]*\n?[ \t]*$")
_POSSESSIVE = re.compile(r"['\u2019]s?$")
#: What follows a name that is being cited: ", 1898", " (1898)", " et al.", " and Ramon, 1906".
_CITED_AFTER = re.compile(
    r"\s+et\s+al\b|,?\s*\(?(?:1[6-9]|20)\d\d[a-z]?\b"
    r"|,?\s+(?:and|&)\s+[A-Z][\w\u2019'-]+,?\s*\(?(?:1[6-9]|20)\d\d"
)


@dataclass(frozen=True)
class MentionConcept:
    """What the finder is told about one concept."""

    id: str
    label: str
    forms: tuple[str, ...] = ()
    #: casefolded form -> how the library writes it (``written_forms``), where case counts
    written: Mapping[str, str] = field(default_factory=dict)
    means: str = ""  # its chosen definition, when it has one
    #: ``(relation, concept id)`` as the owner curated them
    links: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DocumentMention:
    """One place in one document, for one concept."""

    concept_id: str
    passage: int  # index in the passages given
    start: int
    end: int
    role: Role
    how: str
    other_id: str | None = None  # the concept a part, a meaning or a short form belongs to
    detail: str = ""  # the word the reason rests on, as written

    def overlaps(self, other: DocumentMention) -> bool:
        return self.passage == other.passage and self.start < other.end and other.start < self.end

    def inside(self, other: DocumentMention) -> bool:
        """Whether this span is a proper part of ``other``'s."""
        return (
            self.passage == other.passage
            and other.start <= self.start
            and self.end <= other.end
            and (self.end - self.start) < (other.end - other.start)
        )


# ============================================================
# Words
# ============================================================


def stem(word: str) -> str:
    """A word with its inflection and its deriving suffix taken off, to compare two words of one
    family (*shadowing*, *shadowed*; *neuronal*, *neurons*). For proposals and for weighing a
    meaning only: it joins too much to count by."""
    low = _POSSESSIVE.sub("", word.casefold())
    if low.endswith("ies") and len(low) > 5:
        low = low[:-3] + "y"
    elif low.endswith("s") and not low.endswith("ss") and len(low) > 3:
        low = low[:-1]
    for suffix in ("ization", "isation", "ing", "ed", "ally", "al", "ic"):
        if low.endswith(suffix) and len(low) - len(suffix) >= 4:
            low = low[: -len(suffix)]
            break
    return low[:-1] if low.endswith("e") and len(low) > 4 else low


def content_stems(text: str) -> list[str]:
    """The stems of the words of ``text`` that carry meaning, in order."""
    return [stem(w) for w in _WORD.findall(text) if len(w) > 2 and w.casefold() not in STOPWORDS]


def _sentences(text: str) -> Iterator[tuple[int, int]]:
    """``(start, end)`` of each sentence-like stretch of ``text``. A wrapped line does not end one;
    a blank line does."""
    start = 0
    for m in _SENTENCE_END.finditer(text):
        if m.start() > start:
            yield start, m.start()
        start = m.end()
    if start < len(text):
        yield start, len(text)


def _word_before(text: str, start: int) -> str:
    m = _PREVIOUS_WORD.search(text, max(0, start - 48), start)
    return m.group(1) if m else ""


def _fronts_a_noun(text: str, mention: str, end: int) -> bool:
    """Whether the mention is the front of a longer term (*model organism*, *Golgi stain*).

    A singular noun followed directly by a plain word that is no verb form, adverb or function
    word. A plural does not front a noun in English, and a following word in ``-s``, ``-ed`` or
    ``-ing`` is read as the verb."""
    low = mention.casefold()
    if low.endswith("s") and not low.endswith("ss"):
        return False
    m = _NEXT_WORD.match(text, end)
    if m is None:
        return False
    word = m.group(1)
    if word.casefold() in _NOT_A_NOUN or len(word) < 3:
        return False
    return not word.casefold().endswith(("s", "ed", "ing", "ly"))


# ============================================================
# Forms, and the short forms a document spells out
# ============================================================


def _fold_owner(text: str) -> tuple[str, list[int] | None]:
    """``text.casefold()``, and where each of its characters came from when the length moved."""
    low = text.casefold()
    if len(low) == len(text):
        return low, None
    owner: list[int] = []
    for i, ch in enumerate(text):
        owner.extend([i] * len(ch.casefold()))
    return low, owner


def matched_spans(matcher: FormMatcher, text: str) -> list[tuple[int, int]]:
    """Every span ``matcher`` counts in ``text``, as offsets in ``text`` itself."""
    low, owner = _fold_owner(text)
    spans = [m.span() for m in matcher.finditer(text, low)]
    if matcher.cased is not None or owner is None:
        return spans
    return [(owner[a], owner[b - 1] + 1) for a, b in spans]


def _squeezed(text: str) -> str:
    """The letters and digits of ``text`` alone, folded: what every damaged reading of a form
    still holds in order, whatever it lost between two letters."""
    return re.sub(r"[\W_]+", "", text.casefold())


_LIGATURE_RUN = re.compile("ffi|ffl|ff|fi|fl")


def _sure_piece(form: str) -> str:
    """The longest run of ``form`` that is in :func:`_squeezed` text wherever the form is, whole,
    inflected or damaged: no ligature in it (one can be lost) and no final ``y`` (*queries*)."""
    bare = _squeezed(form)
    return max(_LIGATURE_RUN.split(bare[:-1] if bare.endswith("y") else bare), key=len)


def _how(written: str, forms: Sequence[str]) -> str:
    """Whether ``written`` is a form as given, its inflection, or a damaged one."""
    if any(same_form(written, form) for form in forms):
        return FORM
    plain = form_matcher_cache(tuple(forms))
    return INFLECTED if any(m.finds_whole(written) for m in plain) else REPAIRED


_PLAIN: dict[tuple[str, ...], list[FormMatcher]] = {}


def form_matcher_cache(forms: tuple[str, ...]) -> list[FormMatcher]:
    """The inflecting matchers of ``forms``, built once: they name how a mention was found."""
    if forms not in _PLAIN:
        if len(_PLAIN) > 512:
            _PLAIN.clear()
        _PLAIN[forms] = [form_matcher(f, inflect=True) for f in forms]
    return _PLAIN[forms]


def _singular_short(short: str) -> str:
    """*RNNs* as *RNN*: a short form's plural ``s`` is an inflection of it."""
    if len(short) > 2 and short.endswith("s") and short[-2].isupper():
        return short[:-1]
    return short


@dataclass(frozen=True)
class _ShortForm:
    """One short form as this document defines it."""

    short: str  # singular, as written
    concept_id: str | None  # the concept its long form names; None when the vocabulary has none
    long: str


def _short_forms(
    concepts: Sequence[MentionConcept], passages: Sequence[str]
) -> tuple[dict[str, _ShortForm], list[tuple[int, int, int, str]]]:
    """The short forms the document defines, and ``(passage, start, end, short)`` of each one
    inside a definition.

    The first definition stands: a document that gives one short form two long ones is rare, and
    its first is the one a reader carries on with."""
    named = [
        (c.id, form_matcher_cache(tuple(surface_forms(c.label, list(c.forms))))) for c in concepts
    ]
    found: dict[str, _ShortForm] = {}
    places: list[tuple[int, int, int, str]] = []
    for index, text in enumerate(passages):
        if "(" not in text:
            continue
        for short, (a, b), long in spelled_out_spans(text):
            single = _singular_short(short)
            places.append((index, a, b, single))
            if single in found:
                continue
            owner = next(
                (cid for cid, matchers in named if any(m.finds_whole(long) for m in matchers)),
                None,
            )
            found[single] = _ShortForm(single, owner, long)
    return found, places


def _says_something_else(own: _ShortForm, concept: MentionConcept) -> bool:
    """Whether this document's long form is another thing than ``concept``.

    It is when it names another concept. When it names none, the concept's own spelled-out names
    decide: *recombination activating gene* shares no word with *retrieval-augmented generation*,
    so that paper's RAG is not it. A concept known only by its short form has nothing to compare,
    and a long form that shares a word may be another wording of the same thing: both stand."""
    if own.concept_id is not None:
        return own.concept_id != concept.id
    names = [set(content_stems(n)) for n in (concept.label, *concept.forms) if " " in n.strip()]
    long = set(content_stems(own.long))
    return bool(names) and bool(long) and not any(long & name for name in names)


# ============================================================
# The finder
# ============================================================


class _Document:
    """One document's passages, its own text and its reference list told apart."""

    def __init__(self, passages: Sequence[str]) -> None:
        self.passages = passages
        body, listed = passage_pieces(passages)
        self._body = self._by_passage(body)
        self._listed = self._by_passage(listed)
        # The body alone, each passage blanked outside it, so offsets stay the passage's own.
        self.body = [self._only(text, self._body.get(i, [])) for i, text in enumerate(passages)]
        self.listed = [
            self._only(text, self._listed.get(i, [])) for i, text in enumerate(passages)
        ]
        self.body_letters = [_squeezed(text) for text in self.body]
        self.listed_letters = [_squeezed(text) for text in self.listed]
        #: The letters of the whole document, one passage apart from the next.
        self.letters = "\n".join([*self.body_letters, *self.listed_letters])

    @cached_property
    def stems(self) -> dict[str, int]:
        """How often the document's own text uses each word. Read only when two concepts compete
        for one, which few documents ask."""
        counts: dict[str, int] = defaultdict(int)
        for text in self.body:
            for word in content_stems(text):
                counts[word] += 1
        return counts

    @staticmethod
    def _by_passage(pieces: Sequence[tuple[int, int, int]]) -> dict[int, list[tuple[int, int]]]:
        out: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for index, a, b in pieces:
            out[index].append((a, b))
        return out

    @staticmethod
    def _only(text: str, spans: Sequence[tuple[int, int]]) -> str:
        """``text`` with everything outside ``spans`` blanked, its line breaks kept."""
        if spans == [(0, len(text))]:
            return text
        out: list[str] = []
        at = 0
        for a, b in sorted(spans):
            out.append(re.sub(r"[^\n]", " ", text[at:a]))
            out.append(text[a:b])
            at = b
        out.append(re.sub(r"[^\n]", " ", text[at:]))
        return "".join(out)


def _longest(mentions: list[DocumentMention]) -> list[DocumentMention]:
    """One mention per place: of overlapping ones of one concept the longest stays, then the
    first. ``Golgi`` and ``Golgi apparatus`` on the same words are one mention."""
    kept: list[DocumentMention] = []
    for m in sorted(mentions, key=lambda m: (m.passage, -(m.end - m.start), m.start)):
        if not any(m.overlaps(k) for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: (m.passage, m.start))


@lru_cache(maxsize=4096)
def _matchers_of(
    label: str, forms: tuple[str, ...], written: tuple[tuple[str, str], ...]
) -> tuple[tuple[FormMatcher, str], ...]:
    """A concept's matchers, each with the letters a text must hold for it (:func:`_sure_piece`).
    Kept between documents: a graph build asks for the same ones at every document."""
    spelled = {("", form.casefold()): spelling for form, spelling in written}
    matchers = concept_matchers(
        "", surface_forms(label, list(forms)), spelled, inflect=True, damage=True
    )
    return tuple((matcher, _sure_piece(matcher.form)) for matcher in matchers)


def _concept_matchers(concept: MentionConcept) -> tuple[tuple[FormMatcher, str], ...]:
    return _matchers_of(concept.label, concept.forms, tuple(sorted(concept.written.items())))


def _written_mentions(
    concept: MentionConcept,
    texts: Sequence[str],
    squeezed: Sequence[str],
    shorts: Mapping[str, _ShortForm],
) -> list[DocumentMention]:
    """Every place one of the concept's forms is written, and every place a short form this
    document spells out as the concept is."""
    forms = surface_forms(concept.label, list(concept.forms))
    matchers = _concept_matchers(concept)
    own = [s for s in shorts.values() if s.concept_id == concept.id]
    short_matchers = [form_matcher(s.short.casefold(), s.short, inflect=True) for s in own]
    out: list[DocumentMention] = []
    # Looking for damage reads every letter of a text, so a passage that cannot hold the form is
    # passed over first: it cannot if it lacks a run of letters no damage takes away.
    for index, text in enumerate(texts):
        for matcher, piece in matchers:
            if piece not in squeezed[index]:
                continue
            for a, b in matched_spans(matcher, text):
                how = _how(text[a:b], forms)
                out.append(DocumentMention(concept.id, index, a, b, "counts", how))
        for short, matcher in zip(own, short_matchers, strict=True):
            for a, b in matched_spans(matcher, text):
                out.append(
                    DocumentMention(
                        concept.id, index, a, b, "counts", SHORT_FORM, detail=short.long
                    )
                )
    return _longest(out)


def _judge_authors(text_of: Sequence[str], found: list[DocumentMention]) -> list[DocumentMention]:
    """Uses of a one-word name the document also cites as an author's, set apart.

    Once the document cites the name, its possessive (*Golgi's method*) and the things named after
    it (*the Golgi stain*) are the author's too. What is left counts."""

    def cited(m: DocumentMention) -> bool:
        text = text_of[m.passage]
        return text[m.start].isupper() and _CITED_AFTER.match(text, m.end) is not None

    names = {
        text_of[m.passage][m.start : m.end].casefold()
        for m in found
        if m.role == "counts" and m.how == FORM and cited(m)
    }
    if not names:
        return found
    out = []
    for m in found:
        text = text_of[m.passage]
        word = text[m.start : m.end]
        bare = _POSSESSIVE.sub("", word)
        is_name = m.role == "counts" and bare.casefold() in names
        if is_name and (cited(m) or bare != word or _fronts_a_noun(text, word, m.end)):
            m = replace(m, role="apart", how=CITED_AUTHOR, detail=word)
        out.append(m)
    return out


def _words_of(concept: MentionConcept) -> list[str]:
    return [w for w in re.split(r"[\s\-]+", concept.label.strip().casefold()) if w]


def _ends_in(longer: MentionConcept, shorter: MentionConcept) -> bool:
    """Whether ``longer``'s name is ``shorter``'s with words before it."""
    a, b = _words_of(longer), _words_of(shorter)
    return len(a) > len(b) and bool(b) and a[-len(b) :] == b


def _linked(a: MentionConcept, b: MentionConcept) -> bool:
    return any(rel in LINKED and to == b.id for rel, to in a.links) or any(
        rel in LINKED and to == a.id for rel, to in b.links
    )


def _rivals(longer: MentionConcept, shorter: MentionConcept) -> bool:
    """Whether a bare ``shorter`` may mean ``longer``: two meanings of one word, as defined.

    Strict, because the answer moves a count. Read without the definitions, 1,437 uses of *model*
    in 52 public papers went to *language model*, nearly all of them wrongly (2027-01-01)."""
    if not (longer.means and shorter.means) or not _ends_in(longer, shorter):
        return False
    kind_of = set(content_stems(shorter.label)) <= set(content_stems(longer.means))
    return not kind_of and not _linked(longer, shorter)


def _meaning_words(concept: MentionConcept, apart_from: MentionConcept) -> frozenset[str]:
    """The stems that speak for ``concept`` and not for ``apart_from``: its name's and its
    definition's."""
    mine = set(content_stems(f"{concept.label} {concept.means}"))
    theirs = set(content_stems(f"{apart_from.label} {apart_from.means}"))
    return frozenset(mine - theirs)


def _judge_meanings(
    document: _Document,
    concepts: Mapping[str, MentionConcept],
    found: dict[str, list[DocumentMention]],
) -> None:
    """Give a bare word to the longer concept it is short for here (module docstring)."""
    for shorter in concepts.values():
        rivals = [
            c
            for c in concepts.values()
            if c.id != shorter.id
            and _rivals(c, shorter)
            and any(m.role == "counts" for m in found[c.id])
        ]
        for longer in rivals:
            for_longer = _meaning_words(longer, shorter)
            for_shorter = _meaning_words(shorter, longer)
            weight_longer = sum(document.stems.get(w, 0) for w in for_longer)
            weight_shorter = sum(document.stems.get(w, 0) for w in for_shorter)
            kept: list[DocumentMention] = []
            for m in found[shorter.id]:
                if m.role != "counts" or any(m.inside(n) for n in found[longer.id]):
                    kept.append(m)
                    continue
                before = stem(_word_before(document.body[m.passage], m.start))
                if before in for_shorter:
                    means_longer = False
                elif before in for_longer:
                    means_longer = True
                else:
                    means_longer = weight_longer > weight_shorter
                if means_longer:
                    found[longer.id].append(replace(m, concept_id=longer.id, how=MEANING))
                    m = replace(m, role="apart", how=OTHER_MEANING, other_id=longer.id)
                kept.append(m)
            found[shorter.id] = kept


def _judge_parts(
    concepts: Mapping[str, MentionConcept], found: dict[str, list[DocumentMention]]
) -> None:
    """A mention inside a longer concept's is the longer one's: shown for the shorter, never
    counted, and set apart when the two are different meanings of the word (:func:`_rivals`)."""
    everything = [m for ms in found.values() for m in ms if m.role == "counts"]
    for concept_id, mentions in found.items():
        out = []
        for m in mentions:
            outer = next(
                (n for n in everything if n.concept_id != concept_id and m.inside(n)), None
            )
            if m.role == "counts" and outer is not None:
                other = _rivals(concepts[outer.concept_id], concepts[concept_id])
                m = replace(
                    m,
                    role="apart" if other else "proposes",
                    how=IN_LONGER,
                    other_id=outer.concept_id,
                )
            out.append(m)
        found[concept_id] = out


def _judge_general(
    document: _Document,
    concept: MentionConcept,
    concepts: Mapping[str, MentionConcept],
    found: dict[str, list[DocumentMention]],
) -> None:
    """A general word counts only where it refers back to a narrower concept of the owner's."""
    words = _words_of(concept)
    if len(words) != 1 or words[0] not in GENERAL_WORDS:
        return
    narrower = [
        c.id
        for c in concepts.values()
        if c.id != concept.id and any(r == "is_a" and to == concept.id for r, to in c.links)
    ]
    earlier = sorted(
        (m.passage, m.end) for cid in narrower for m in found[cid] if m.role == "counts"
    )
    out = []
    for m in found[concept.id]:
        if m.role == "counts" and m.how in (FORM, INFLECTED, REPAIRED):
            text = document.body[m.passage]
            refers = (
                _word_before(text, m.start).casefold() in _DEFINITE
                and not _fronts_a_noun(text, text[m.start : m.end], m.end)
                and any(at <= (m.passage, m.start) for at in earlier)
            )
            if not refers:
                m = replace(m, role="apart", how=TOO_GENERAL)
        out.append(m)
    found[concept.id] = out


def _propose_derived(document: _Document, concept: MentionConcept) -> Iterator[DocumentMention]:
    for form in surface_forms(concept.label, list(concept.forms)):
        if not form.isalpha() or len(form) < _MIN_DERIVED:
            continue
        pattern = re.compile(rf"(?<![^\W_]){re.escape(form)}(?:{_DERIVING})(?![^\W_])", re.I)
        for index, text in enumerate(document.body):
            for hit in pattern.finditer(text):
                yield DocumentMention(
                    concept.id, index, hit.start(), hit.end(), "proposes", DERIVED
                )


def _propose_words_apart(
    document: _Document, concept: MentionConcept, mine: Sequence[DocumentMention]
) -> Iterator[DocumentMention]:
    """The form's words in one sentence, in another order or apart: the shortest stretch that
    holds them all. Words already inside one of the concept's mentions are not used twice."""
    for form in surface_forms(concept.label, list(concept.forms)):
        wanted = set(content_stems(form))
        if len(wanted) < 2:
            continue
        for index, text in enumerate(document.body):
            taken = [(m.start, m.end) for m in mine if m.passage == index]
            low = text.casefold()
            if not all(w in low for w in wanted):
                continue
            for a, b in _sentences(text):
                words = [
                    (stem(w.group()), w.start(), w.end())
                    for w in _WORD.finditer(text, a, b)
                    if not any(s < w.end() and w.start() < e for s, e in taken)
                ]
                best: tuple[int, int] | None = None
                last: dict[str, tuple[int, int]] = {}
                for word, start, end in words:
                    if word not in wanted:
                        continue
                    last[word] = (start, end)
                    if len(last) == len(wanted):
                        first = min(s for s, _ in last.values())
                        if best is None or end - first < best[1] - best[0]:
                            best = (first, end)
                if best is not None:
                    yield DocumentMention(concept.id, index, *best, "proposes", WORDS_APART)


def _propose_back_references(
    document: _Document,
    concept: MentionConcept,
    concepts: Mapping[str, MentionConcept],
    found: Mapping[str, Sequence[DocumentMention]],
) -> Iterator[DocumentMention]:
    """*the system*, after *the retrieval system*: its head word alone, made definite, in the same
    passage. Where several concepts end in that word, it refers to the one named last."""
    words = _words_of(concept)
    if len(words) < 2 or not words[-1].isalpha():
        return
    alike = [
        c.id for c in concepts.values() if len(_words_of(c)) > 1 and _words_of(c)[-1] == words[-1]
    ]
    named: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for concept_id in alike:
        for m in found[concept_id]:
            if m.role == "counts":
                named[m.passage].append((m.end, concept_id))
    matcher = form_matcher(words[-1], inflect=True)
    for index, places in named.items():
        text = document.body[index]
        for a, b in matched_spans(matcher, text):
            before = [p for p in places if p[0] <= a]
            if not before or max(before)[1] != concept.id:
                continue
            if _word_before(text, a).casefold() not in _DEFINITE:
                continue
            if not _fronts_a_noun(text, text[a:b], b):
                yield DocumentMention(concept.id, index, a, b, "proposes", REFERS_BACK)


_PART_OF = re.compile(
    r"^\s*(?:an?|the|one)\s+([^\W\d_]+)\s+of\s+(?:an?\s+|the\s+)?((?:[^\W\d_]+[ -]?)+)", re.I
)


def _propose_part_word(
    document: _Document, concept: MentionConcept, mine: Sequence[DocumentMention]
) -> Iterator[DocumentMention]:
    """*units*, where the definition says "a unit of a … network" and the sentence names both."""
    m = _PART_OF.match(concept.means)
    if m is None or not any(n.role == "counts" for n in mine):
        return
    whole: list[str] = []
    for word in re.split(r"[\s-]+", m.group(2).strip()):
        if word.casefold() in _NOT_A_NOUN:
            break
        whole.append(word)
    if not whole:
        return
    matcher, whole_stem = form_matcher(m.group(1).casefold(), inflect=True), stem(whole[-1])
    for index, text in enumerate(document.body):
        for a, b in _sentences(text):
            sentence = text[a:b]
            if whole_stem in content_stems(sentence):
                for x, y in matched_spans(matcher, sentence):
                    yield DocumentMention(
                        concept.id, index, a + x, a + y, "proposes", PART_WORD, detail=whole[-1]
                    )


def find_mentions(
    concepts: Sequence[MentionConcept],
    passages: Sequence[str],
    *,
    only: str | None = None,
    proposals: bool = True,
) -> list[DocumentMention]:
    """Every mention of ``concepts`` in one document, in reading order.

    ``passages`` is the whole document in order, so its short forms, its reference list and its
    meaning can be read. ``concepts`` is the vocabulary: a mention is judged against the other
    concepts in it, so a caller asking about one concept still gives the concepts that share a
    word with it, and names the one it wants in ``only``. An empty document or vocabulary gives
    an empty list.

    With ``proposals=False`` the places that are only offered to a reader (a derived word, words
    apart, a word that refers back) are not looked for. What counts is the same: a graph build asks
    this way, since it counts and shows nothing."""
    if not concepts or not passages:
        return []
    by_id = {c.id: c for c in concepts}
    document = _Document(passages)
    # A concept none of whose forms can be in the document has no mention here, and no short form
    # either: the long form that would give it one is a form of it. So only the others are judged.
    here = [c for c in concepts if any(p in document.letters for _, p in _concept_matchers(c))]
    shorts, definitions = _short_forms(here, document.body)
    found: dict[str, list[DocumentMention]] = {c.id: [] for c in concepts}
    for c in here:
        found[c.id] = _written_mentions(c, document.body, document.body_letters, shorts)

    defined_at = {(p, a): short for p, a, _, short in definitions}
    for concept in here:
        judged = []
        for m in found[concept.id]:
            if m.how == SHORT_FORM and (m.passage, m.start) in defined_at:
                m = replace(m, role="proposes", how=DEFINITION)
            elif m.how in (FORM, INFLECTED):
                # The document's own definition beats a form the concept carries everywhere, when
                # it says something else (:func:`_says_something_else`): "LSTM" spelled out is
                # still LSTM.
                word = _singular_short(document.body[m.passage][m.start : m.end])
                own = shorts.get(word)
                if own is not None and _says_something_else(own, concept):
                    m = replace(
                        m, role="apart", how=OTHER_SHORT, other_id=own.concept_id, detail=own.long
                    )
            judged.append(m)
        found[concept.id] = _judge_authors(document.body, judged)

    _judge_meanings(document, {c.id: c for c in here}, found)
    _judge_parts(by_id, found)
    for concept in here:
        _judge_general(document, concept, by_id, found)

    wanted = [c for c in concepts if only is None or c.id == only]
    counted = [m for ms in found.values() for m in ms if m.role == "counts"]
    out: list[DocumentMention] = []
    for concept in wanted:
        mine = found[concept.id]
        offered = (
            [
                *_propose_derived(document, concept),
                *_propose_words_apart(document, concept, mine),
                *_propose_back_references(document, concept, by_id, found),
                *_propose_part_word(document, concept, mine),
            ]
            if proposals
            else []
        )
        # A place another concept's mention already explains proposes nothing for this one, and a
        # place this concept already has is not proposed again.
        free = [
            p
            for p in offered
            if not any(p.overlaps(m) for m in mine)
            and not any(p.inside(m) for m in counted if m.concept_id != concept.id)
        ]
        cited = [
            replace(m, role="proposes", how=IN_REFERENCES)
            for m in _written_mentions(concept, document.listed, document.listed_letters, shorts)
        ]
        out.extend([*mine, *_longest(free), *cited])
    out.sort(key=lambda m: (m.passage, m.start, m.end, m.concept_id))
    return out
