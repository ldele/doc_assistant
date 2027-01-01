"""Concept-graph redesign — the deterministic concept skeleton (Node A).

The curated-vocabulary + deterministic-skeleton redesign of Feature 7
(``docs/archive/concept-graph-redesign.md``; supersedes the open-vocabulary PR-16
``concept_graph.py``, ``docs/KNOWN_ISSUES.md`` KI-7). The node vocabulary is
**user-curated** (``Concept`` / ``ConceptAlias``); presence and the edge skeleton are
computed with **zero LLM** from that vocabulary plus the library's existing zero-LLM
graphs (``Citation``, ``DocSimilarity``) and chunk-level co-occurrence. Every edge is
auditable to a co-occurrence / citation / similarity fact via a *provenance set*; edges
are kept and ranked by provenance, never dropped for lacking an LLM stance.

Module shape (mirrors ``concept_graph.py`` / ``wiki.py`` / ``epistemics.py``): a pure,
deterministic core (no DB, no LLM, no network) behind a thin impure boundary
(SQLite + Chroma reads, sidecar writes) and an orchestrator. Node A makes **zero** LLM
calls; the confined LLM relation/stance pass (Node B) is a separate, deferred module
(``concept_skeleton_enrich.py``).

The graph is a regenerable sidecar — a ``skeleton.json`` artifact under
``CONCEPT_SKELETON_DIR`` plus the ``concept_edges`` / ``concept_presence`` tables, dropped
and rebuilt on each run (Enrichment-Layer Pattern); it never mutates the chunk store.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from doc_assistant.chroma_read import iter_pages
from doc_assistant.knowledge.form_index import FormIndex
from doc_assistant.knowledge.keyword_families import stem_candidates
from doc_assistant.knowledge.library_text import LibraryText, by_document

if TYPE_CHECKING:
    from doc_assistant.knowledge.mentions import MentionConcept

log = structlog.get_logger(__name__)


# ============================================================
# Vocabulary (re-homed verbatim out of the now-retired open-vocabulary module — Decision 7)
# ============================================================

POLARITIES: tuple[str, ...] = ("supports", "refines", "contradicts", "supersedes")
SUPPORTING_POLARITIES: frozenset[str] = frozenset({"supports", "refines"})
OPPOSING_POLARITIES: frozenset[str] = frozenset({"contradicts", "supersedes"})

#: The provenance tokens an edge can carry (Decision 5). Node A fills the first three;
#: ``"llm_relation"`` is appended by the deferred Node B.
PROVENANCE_SOURCES: tuple[str, ...] = ("cooccurrence", "citation", "similarity", "llm_relation")

#: Sidecar artifact filename under ``CONCEPT_SKELETON_DIR``.
SKELETON_NAME = "skeleton.json"


# ============================================================
# Data classes (frozen — the pure core is value-in/value-out)
# ============================================================


@dataclass(frozen=True)
class ConceptPresence:
    """Where one curated concept appears in one document (deterministic match)."""

    concept_id: str
    document_id: str
    chunk_keys: tuple[str, ...]  # "{document_id}:p{parent_index}" (ADR-4)
    n_mentions: int


@dataclass(frozen=True)
class SkeletonEdge:
    """An undirected concept-concept edge, typed by a provenance set (Decision 5).

    ``source_concept_id`` < ``target_concept_id`` by construction (canonical order).
    ``stance_by_doc`` / ``relation`` are the deferred Node-B LLM annotation — empty/None
    after the deterministic Node-A build.

    ``provenance_strength`` (R4) is a *graded* strength in ``[0, 1]`` per doc-pair provenance
    token (``citation`` / ``similarity``; ``cooccurrence`` is the base fact and carries none):
    the fraction of candidate endpoint-doc pairs the token's doc graph actually links. Stored
    as a sorted ``(token, strength)`` tuple so the frozen edge stays hashable + byte-stable.
    Presence of a token is unchanged (strength > 0 ⟺ the old boolean "any linked"); the
    strength only refines ``edge_weight``'s tiebreak on a partial doc graph.
    """

    source_concept_id: str
    target_concept_id: str
    provenance: frozenset[str]  # ⊆ PROVENANCE_SOURCES
    weight: float  # derived from provenance (Decision 5); deterministic
    n_cooccurrence_chunks: int  # chunk-level count (Decision 4)
    provenance_strength: tuple[tuple[str, float], ...] = ()  # sorted (token, ratio); R4
    stance_by_doc: tuple[tuple[str, str], ...] = ()  # (document_id, polarity) per asserting doc
    relation: str | None = None


@dataclass(frozen=True)
class ConceptNode:
    """A concept node in the analysed skeleton (degree + community filled by analysis).

    ``written`` is how the library writes the label (``dIN``, ``Cre``) when it writes it in a case
    — derived at build time (``knowledge.written_forms``, ADR-053 decision 3), never a rewrite of
    ``label``; ``None`` when the prose writes it in lower case or not at all.

    ``doc_ids`` is presence: the documents an **exact** form occurs in (ADR-054).
    ``broad_doc_ids`` are the documents only a *broad* form reaches — kept beside presence and
    never added to it, so edges, degree and gaps do not see them — and ``broad_forms`` names the
    broad forms that matched, as the library writes them. Both are empty until the user marks a
    form broad.

    ``reference_mentions`` is ``(document_id, mentions)`` for each document whose **reference
    list** names the concept through an exact form, whether or not its own text does (ROADMAP
    95). A cited title is not the document's text, so these are a count of their own: nothing here
    is in ``doc_ids``, the edges, the degree or the gaps."""

    id: str
    label: str
    doc_ids: tuple[str, ...]
    degree: int
    community: int
    written: str | None = None
    broad_doc_ids: tuple[str, ...] = ()
    broad_forms: tuple[str, ...] = ()
    reference_mentions: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Community:
    """A Louvain community: a cluster of related concepts (ADR-1)."""

    id: int
    label: str  # the community's highest-degree node label
    node_ids: tuple[str, ...]
    size: int


@dataclass(frozen=True)
class ConceptSkeleton:
    """The assembled skeleton — the regenerable structural payload."""

    nodes: tuple[ConceptNode, ...]
    edges: tuple[SkeletonEdge, ...]
    communities: tuple[Community, ...]
    meta: dict[str, Any]  # n_documents, n_concepts, n_edges, seed, resolution, graph_version


@dataclass(frozen=True)
class SkeletonResult:
    """What a ``build_concept_skeleton`` run produced (for the CLI report)."""

    skeleton: ConceptSkeleton
    n_documents: int
    n_concepts: int
    n_edges: int
    n_isolated: int
    provenance_counts: dict[str, int]  # token -> number of edges carrying it
    applied: bool
    n_written_forms: int = 0  # surface forms the prose uses mid-sentence (ADR-053 decision 3)
    n_cased_forms: int = 0  # of those, forms the library writes in a case — matched case-aware
    n_broad_concepts: int = 0  # concepts with a document only a broad form reaches (ADR-054)
    n_broad_documents: int = 0  # concept-document pairs kept beside presence, never in it
    n_reference_pairs: int = 0  # concept-document pairs a reference list names (ROADMAP 95)
    n_reference_only_pairs: int = 0  # of those, pairs the document's own text never names


# ============================================================
# Pure core — presence, edges, provenance, weight, communities
# ============================================================


def surface_forms(label: str, alias_list: list[str]) -> list[str]:
    """Case-folded, de-duplicated surface forms for a concept (label + aliases).

    The key every written form is stored under (``knowledge.written_forms``): a form's written
    spelling is found for, and looked up by, exactly this string."""
    seen: set[str] = set()
    forms: list[str] = []
    for raw in (label, *alias_list):
        form = raw.strip().casefold()
        if form and form not in seen:
            seen.add(form)
            forms.append(form)
    return forms


PRESENCE_BOUNDARY = "boundary"
PRESENCE_SUBSTRING = "substring"
PRESENCE_MODES = (PRESENCE_BOUNDARY, PRESENCE_SUBSTRING)
#: Presence by every form the finder counts (ADR-059: inflections, damage, a paper's own short
#: forms, meanings told apart). The default of a graph build, and only a graph build has it:
#: :func:`match_presence` matches loose texts, and this one needs a whole document.
PRESENCE_EVERY_FORM = "every_form"


def compile_boundary_pattern(form: str) -> re.Pattern[str]:
    """Word-boundary regex for one casefolded surface form (R2, shared with ``epistemics``).

    Alnum lookarounds — ``(?<![a-z0-9])form(?![a-z0-9])`` over casefolded text — instead of
    ``\\b`` on purpose: ``\\b`` mishandles forms whose edge characters are non-word (``gpt-4``,
    ``c++``), where a trailing ``\\b`` would demand a following word char. ``form`` must already
    be casefolded (the class is lowercase ``[a-z0-9]``). The single definition every
    boundary-matching caller in the codebase shares (:func:`form_matcher` here, which
    ``match_presence``, ``definitions`` and ``epistemics.concepts_in_text`` all build on — KI-15)
    so there is one boundary-matching behavior, not a second hand-rolled (and possibly diverging)
    one. Inside the edges the form is :func:`form_source`: literal, except where two of its words
    are joined (KI-63)."""
    return re.compile(rf"(?<![a-z0-9]){form_source(form)}(?![a-z0-9])")


# What joins two words of a term in running text: whitespace, or a hyphen or dash with optional
# whitespace around it. "state-space" and "state space" are one term, and so are "inter- species"
# broken across a line and "SSp-bfd" under the label `ssp bfd` (KI-63). By code point, so the
# source says which characters: U+00AD soft hyphen (a PDF's line-break hyphen), U+2010 hyphen,
# U+2011 non-breaking hyphen, U+2012 figure dash, U+2013 en dash.
_DASHES = "-" + "".join(chr(code) for code in (0x00AD, 0x2010, 0x2011, 0x2012, 0x2013))
_DASH = rf"[{re.escape(_DASHES)}]"
# Whitespace with at most one line break in it: a wrapped line joins two words, a paragraph break
# does not ("Tools and resources" over a blank line over "Neuroscience" is a page header, not the
# term `resources neuroscience`).
_GAP = r"[^\S\n]*(?:\n[^\S\n]*)?"
_JOINER = rf"(?:{_GAP}{_DASH}{_GAP}|(?=\s){_GAP})"
# Any joiner, for splitting a form into its words and for keys, where no text is being matched.
_ANY_JOINER_RE = re.compile(rf"\s*{_DASH}\s*|\s+")
_DASH_RUN_RE = re.compile(rf"\s*({_DASH})\s*")


def _form_words(form: str) -> list[str]:
    """The words of ``form`` where a space, hyphen or dash joins them; ``[form]`` when nothing
    does, or when a joiner sits at an edge (``-ol``) and the form is kept whole."""
    words = _ANY_JOINER_RE.split(form)
    return words if len(words) > 1 and all(words) else [form]


def form_source(form: str) -> str:
    """The regex source for the characters of ``form``, without the word edges.

    Literal, except that wherever a space, hyphen or dash joins two of its words, any of them
    matches, with whitespace around a hyphen allowed (KI-63): the keyword extractor writes
    "SSp-bfd" as `ssp bfd`, a hand-made row can carry a hyphen the text leaves out, and a line
    break splits "inter-species" into "inter- species". Nothing else loosens: no join without a
    joiner, none across a paragraph break, no underscore or dot, the case rule unchanged. Every
    pattern that matches a form builds on this, so they agree on what one form is."""
    return _JOINER.join(re.escape(word) for word in _form_words(form))


def form_probe(form: str) -> str:
    """A substring of every match of ``form`` in casefolded text: the form itself, or its longest
    word when its words may be joined more than one way. The cheap test before a pattern runs."""
    return max(_form_words(form), key=len)


def form_key(spelling: str) -> str:
    """``spelling`` casefolded, with every joiner read as one space: the key that two spellings of
    one form share (``SSp-bfd``, ``ssp bfd`` and ``ssp - bfd`` all give `ssp bfd`)."""
    return _ANY_JOINER_RE.sub(" ", spelling.casefold())


def same_form(spelling: str, form: str) -> bool:
    """Whether ``spelling`` writes ``form``: one :func:`form_key` (``SSp-bfd`` writes
    `ssp bfd`)."""
    return form_key(spelling) == form_key(form)


def spelling_key(spelling: str) -> str:
    """:func:`word_case_key` with every joiner read as one space, so ``SSp-bfd`` and ``SSp bfd``
    carry one case and ``SSP-BFD`` another. What a cased matcher compares."""
    return word_case_key(_ANY_JOINER_RE.sub(" ", spelling))


def tidy_spelling(spelling: str) -> str:
    """A matched spelling on one line, as a written form records it: the case and which joiner
    the text uses, not where its lines broke. Whitespace around a dash goes ("SSp- bfd" is
    ``SSp-bfd``), a soft hyphen shows as a hyphen, and any other whitespace run is one space."""
    joined = _DASH_RUN_RE.sub(lambda m: m.group(1), spelling.replace(chr(0x00AD), "-"))
    return " ".join(joined.split())


# ADR-059 layer (a): the plural and the possessive of a form's last word. An apostrophe is U+0027
# or U+2019, by code point as in _DASHES; neither needs escaping inside a character class.
_APOSTROPHES = "'" + chr(0x2019)
_POSSESSIVE = f"(?:[{_APOSTROPHES}]s|[{_APOSTROPHES}])?"


def _can_inflect(last: str) -> bool:
    """Whether a form's last word takes layer (a): two letters or more, ending in a letter
    (``bm25``, ``gpt-4`` and a one-letter word do not)."""
    return len(last) >= 2 and last[-1].isalpha()


# ADR-059 layer (b): the damage an extraction leaves inside a form, read back as shapes. Each
# ligature by code point; KI-64's tables dropped its second letter, other readers drop it whole.
_LIGATURES = {
    "ffi": chr(0xFB03),
    "ffl": chr(0xFB04),
    "ff": chr(0xFB00),
    "fi": chr(0xFB01),
    "fl": chr(0xFB02),
}
# A hyphen (a line-end one, or a soft hyphen) between two letters of one word, with at most one
# line break after it: "retrie-" over "val".
_IN_WORD_BREAK = f"(?:{_DASH}{_GAP})?"
# Structural guards, not tuned on a corpus. Damage inside a word is read only in words of six
# letters or more: a damaged reading of a shorter word is too likely another word (`fine` without
# its ligature is `ne`). Letter-spacing is read only for four letters or more: `a b c` is a list.
_MIN_DAMAGED_WORD = 6
_MIN_SPACED_LETTERS = 4
_DASH_GAP_RE = re.compile(f"{_DASH}{_GAP}")


def _damaged_word_source(word: str) -> str:
    """The regex source for one word of a form as extraction damage may leave it: a hyphen
    between any two of its letters, and each ligature written whole, as its one character, as
    its first letter or not at all."""
    if len(word) < _MIN_DAMAGED_WORD:
        return re.escape(word)
    tokens: list[str] = []
    i = 0
    while i < len(word):
        lig = next((lig for lig in _LIGATURES if word.startswith(lig, i)), None)
        tokens.append(lig or word[i])
        i += len(lig) if lig else 1
    parts: list[str] = []
    for n, token in enumerate(tokens):
        if n and token[0].isalpha() and tokens[n - 1][-1].isalpha():
            parts.append(_IN_WORD_BREAK)
        parts.append(
            f"(?:{token}|{_LIGATURES[token]}|f)?" if token in _LIGATURES else re.escape(token)
        )
    return "".join(parts)


def _damaged_source(words: list[str]) -> str:
    """The regex source for a form's ``words`` with layer (b)'s damage: each word as
    :func:`_damaged_word_source` reads it, the joiner between words allowed to be lost
    (``denseretrieval``, ``crossencoder``), or the whole form letter-spaced (``N E U R O N``,
    words two spaces or more apart)."""
    plain = f"(?:{_JOINER})?".join(_damaged_word_source(w) for w in words)
    if not all(w.isalpha() for w in words) or len("".join(words)) < _MIN_SPACED_LETTERS:
        return plain
    spaced = "  +".join(" ".join(re.escape(c) for c in w) for w in words)
    return f"(?:{plain}|{spaced})"


def _undamaged_keys(spelling: str) -> tuple[str, str]:
    """The two case keys of a spelling with layer (b)'s damage taken out, for a cased form:
    ligatures spelled out, word-initial capitals lowered (:func:`word_case_key`), then letters and
    digits only.

    Two, because a dash is read two ways. As the joiner of two words, the capital after it starts
    a word: ``Short-Term`` is ``short-term``. As a line-end break inside one word, it belongs to
    the word: ``Col-`` over ``BERT`` is ``ColBERT``. The first key is the joiner's, and a form is
    known by it; a text matches when either of its two is the form's."""
    plain = unicodedata.normalize("NFKC", spelling)
    joined, broken = (word_case_key(t) for t in (plain, _DASH_GAP_RE.sub("", plain)))
    return tuple("".join(ch for ch in t if ch.isalnum()) for t in (joined, broken))  # type: ignore[return-value]


def _form_parts(form: str, *, inflect: bool, damage: bool) -> tuple[str, str]:
    """The regex sources ``(base, tail)`` for ``form`` under layers (a) and (b).

    The tail (layer a) is wide on purpose (``querys``, ``classs``): it only proposes, and
    :func:`_inflects` decides by the keyword-family detector's stem rule. A last word in ``y``
    leaves the ``y`` to the tail, so ``queries`` and ``keys`` are reached. The tail is empty
    when the last word cannot inflect (:func:`_can_inflect`) or ``inflect`` is off."""
    words = _form_words(form)
    tail = ""
    if inflect and _can_inflect(words[-1]):
        if words[-1].endswith("y"):
            words = [*words[:-1], words[-1][:-1]]
            tail = f"(?:y(?:es|s)?|ies){_POSSESSIVE}"
        else:
            tail = f"(?:es|s)?{_POSSESSIVE}"
    base = _damaged_source(words) if damage else _JOINER.join(re.escape(w) for w in words)
    return base, tail


def _inflects(last: str, word: str) -> bool:
    """Whether the casefolded ``word`` is ``last`` itself, its plural or a possessive of either.

    The possessive mark goes first (``neuron's``, ``neurons'``); what is left must be ``last`` or
    carry it among :func:`keyword_families.stem_candidates`, the rule that groups keyword families,
    so the finder and the family detector agree on what a plural is. That rule keeps its limits:
    no irregular plural (``analyses``, ``corpora``), and a word of three letters or fewer is never
    stripped (``scs`` is not ``sc``)."""
    for mark in _APOSTROPHES:
        if word.endswith(mark + "s"):
            word = word[:-2]
            break
        if word.endswith(mark):
            word = word[:-1]
            break
    return word == last or last in stem_candidates(word)


_WORD_INITIAL = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]")


def word_case_key(spelling: str) -> str:
    """``spelling`` with every word-initial letter lower-cased: the case that belongs to the word.

    A capital that **starts** a word is the one systematic case change — a sentence start, a title,
    a heading — so ``Cre``/``cre`` and ``Natural Questions``/``natural questions`` share a key. A
    capital **inside** a word is identity: ``dIN``, ``BM25`` and ``ColBERT`` keep theirs, so
    ``Din``, ``bm25`` and the surname ``Colbert`` do not match them (ADR-053 decision 3)."""
    return _WORD_INITIAL.sub(lambda m: m.group(0).lower(), spelling)


def is_cased(written: str | None) -> bool:
    """Whether matching a form depends on case: the library writes it with a capital somewhere.

    A form written in lower case — or with no mid-sentence use, so no written form at all — matches
    in any case, exactly as before written forms existed."""
    return bool(written) and written != (written or "").lower()


@dataclass(frozen=True)
class FormMatcher:
    """Whole-word matching for one surface form: case-folded unless the library writes it cased.

    ``form`` is casefolded; ``probe`` (:func:`form_probe`) is the cheap substring prefilter on
    casefolded text. ``cased`` is ``None`` for case-folded matching. Otherwise it pairs an any-case
    whole-word pattern, run on the **original** text, with the written form's
    :func:`spelling_key`: a match counts only if its own key equals that one — ``CRE`` is not
    ``Cre``, ``Din`` is not ``dIN``. A structural rule about spellings, not a threshold tuned on a
    corpus. One optional pair rather than two optional fields, so the pattern and its key cannot be
    set apart.

    ``inflect_last`` is set (to the form's casefolded last word) when the matcher also finds that
    word's plural and possessive (ADR-059 layer (a), :func:`form_matcher`'s ``inflect``). Its
    patterns then carry the groups ``base`` and ``tail``; a match counts only if :func:`_inflects`
    accepts the inflected word, and the case key is compared on ``base`` alone.

    ``damage`` is set when the matcher also finds the form as extraction damage leaves it
    (ADR-059 layer (b), :func:`form_matcher`'s ``damage``). Its patterns carry ``base`` and
    ``tail`` too; a cased form's key is then the first of :func:`_undamaged_keys`, and there is
    no probe (a damaged mention need not hold any word of the form whole), so every text is
    scanned."""

    form: str
    folded: re.Pattern[str]
    cased: tuple[re.Pattern[str], str] | None = None
    inflect_last: str | None = None
    damage: bool = False
    probe: str = field(init=False)

    def __post_init__(self) -> None:
        form = self.form
        if self.inflect_last is not None and self.inflect_last.endswith("y"):
            form = form[:-1]  # `queries` does not hold `query`; it holds `quer`
        object.__setattr__(self, "probe", "" if self.damage else form_probe(form))

    def _accepts(self, match: re.Match[str]) -> bool:
        last = self.inflect_last
        if last is None:
            return True
        # The base matched the form, damaged or not; what is judged is its last word with the
        # tail the text gave it (the `y` of `query` lives in the tail).
        stem = last[:-1] if last.endswith("y") else last
        return _inflects(last, stem + match["tail"].casefold())

    def _case_keys(self, match: re.Match[str]) -> tuple[str, ...]:
        if self.damage:
            return _undamaged_keys(match["base"])
        return (spelling_key(match["base"] if self.inflect_last is not None else match[0]),)

    def finditer(self, text: str, low: str) -> Iterator[re.Match[str]]:
        """Every match counted, in ``low`` when the matcher is case-folded (``cased is None``),
        else in ``text``: the spans a caller that needs offsets reads."""
        if self.probe not in low:
            return
        if self.cased is None:
            yield from (m for m in self.folded.finditer(low) if self._accepts(m))
            return
        anycase, key = self.cased
        for m in anycase.finditer(text):
            if key in self._case_keys(m) and self._accepts(m):
                yield m

    def count(self, text: str, low: str) -> int:
        """Whole-word occurrences in ``text`` (``low`` is ``text.casefold()``, precomputed)."""
        return sum(1 for _ in self.finditer(text, low))

    def search(self, text: str, low: str) -> bool:
        """Whether ``text`` mentions the form at all."""
        return next(self.finditer(text, low), None) is not None

    def finds_whole(self, spelling: str) -> bool:
        """Whether the matcher finds all of ``spelling`` as one mention, case aside: how
        :func:`concept_matchers` tells that ``neurons`` is already found by ``neuron``."""
        low = spelling.casefold()
        m = self.folded.fullmatch(low)
        return m is not None and self._accepts(m)


def form_matcher(
    form: str, written: str | None = None, *, inflect: bool = False, damage: bool = False
) -> FormMatcher:
    """The matcher every caller builds for a casefolded ``form`` and its written spelling.

    A written spelling that is not a spelling of ``form`` (stale data: the label changed since the
    last build) is ignored, so the fallback is always the case-folded match. One that differs
    only in how its words are joined (``SSp-bfd`` for `ssp bfd`) is a spelling of it.

    ``inflect`` (ADR-059 layer (a), off by default until presence switches over on the owner's
    yes) also finds the plural and the possessive of the form's last word: ``neurons``,
    ``neuron's``, ``language models``, ``queries``, ``Cre's`` for a form written ``Cre``. A form
    whose last word cannot inflect (:func:`_can_inflect`) matches as without it.

    ``damage`` (ADR-059 layer (b), off by default on the same terms) also finds the form as an
    extraction leaves it (:func:`_damaged_source`): ``dense retrie-`` over ``val``,
    ``denseretrieval``, ``crossencoder``, ``classication`` and ``classifcation`` (a lost
    ligature), ``N E U R O N``. Damage inside a word is read only in words of six letters or more.
    A cased form found damaged must keep every letter: its key leaves no room for a lost one."""
    cased_ok = written is not None and same_form(written, form) and is_cased(written)
    last = _form_words(form)[-1]
    inflects = inflect and _can_inflect(last)
    if not inflects and not damage:
        folded = compile_boundary_pattern(form)
        if not cased_ok or written is None:
            return FormMatcher(form=form, folded=folded)
        anycase = re.compile(rf"(?<![A-Za-z0-9]){form_source(form)}(?![A-Za-z0-9])", re.IGNORECASE)
        return FormMatcher(form=form, folded=folded, cased=(anycase, spelling_key(written)))
    base, tail = _form_parts(form, inflect=inflect, damage=damage)
    inflect_last = last if inflects else None
    folded = re.compile(f"(?<![a-z0-9])(?P<base>{base})(?P<tail>{tail})(?![a-z0-9])")
    if not cased_ok or written is None:
        return FormMatcher(form=form, folded=folded, inflect_last=inflect_last, damage=damage)
    anycase = re.compile(
        f"(?<![A-Za-z0-9])(?P<base>{base})(?P<tail>{tail})(?![A-Za-z0-9])", re.IGNORECASE
    )
    written_base = written[:-1] if inflects and last.endswith("y") else written
    key = _undamaged_keys(written_base)[0] if damage else spelling_key(written_base)
    return FormMatcher(
        form=form,
        folded=folded,
        cased=(anycase, key),
        inflect_last=inflect_last,
        damage=damage,
    )


def concept_matchers(
    concept_id: str,
    forms: Sequence[str],
    written: Mapping[tuple[str, str], str],
    *,
    inflect: bool = False,
    damage: bool = False,
) -> list[FormMatcher]:
    """The matchers presence counts one concept with, for its ``forms`` (:func:`surface_forms`).

    Two forms that differ only in how their words are joined (`cross-encoder` and
    `cross encoder`) are one form since KI-63, and would count each mention twice: the first, the
    label's before an alias's, stands for both. With ``inflect`` or ``damage``, a form another
    form's matcher already finds whole (`neurons` beside `neuron`, `crossencoder` beside
    `cross-encoder`) goes the same way; when two find each other, the first stays."""
    matchers: list[FormMatcher] = []
    keys: set[str] = set()
    for form in forms:
        if form_key(form) not in keys:
            keys.add(form_key(form))
            spelling = written.get((concept_id, form))
            matchers.append(form_matcher(form, spelling, inflect=inflect, damage=damage))
    if not inflect and not damage:
        return matchers
    kept: list[FormMatcher] = []
    for i, m in enumerate(matchers):
        covered = any(
            j != i and other.finds_whole(m.form) and not (j > i and m.finds_whole(other.form))
            for j, other in enumerate(matchers)
        )
        if not covered:
            kept.append(m)
    return kept


def passage_index(chunk_key: str) -> int:
    """The ``N`` of an ADR-4 key ``"{document_id}:pN"``, the passage's place in its document; 0
    for a key of another shape. Keys sort as text, where ``p10`` comes before ``p2``."""
    try:
        return int(chunk_key.rsplit(":p", 1)[1])
    except (IndexError, ValueError):
        return 0


def split_reference_lists(
    chunk_texts: Iterable[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Passages taken apart into ``(the documents' own text, their reference lists)``. Pure.

    Both halves are ``(chunk_key, document_id, text)`` rows, what :func:`match_presence` reads, so
    a mention in a reference list is counted by the same rule and in a count of its own (ROADMAP
    95, KI-59). Back matter goes with the list, and an appendix after it is the document's text,
    as every reader of the prose has it (``reference_section``).

    **A passage where the body ends and the list begins is split there**, and each half keeps the
    passage's key: a mention belongs to the half it sits in, and two concepts share that passage
    only if its body half names both. A document with no list found comes back whole."""
    from doc_assistant.knowledge.reference_section import passage_pieces

    by_document: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for chunk_key, document_id, text in chunk_texts:
        by_document[document_id].append((passage_index(chunk_key), chunk_key, text))
    body: list[tuple[str, str, str]] = []
    lists: list[tuple[str, str, str]] = []
    for document_id, rows in by_document.items():
        rows.sort()
        kept, cut = passage_pieces([text for _, _, text in rows])
        for pieces, out in ((kept, body), (cut, lists)):
            out.extend((rows[i][1], document_id, rows[i][2][a:b]) for i, a, b in pieces)
    return body, lists


class PresenceFinder:
    """Finds curated concepts in passages by the rule :func:`match_presence` states.

    Built once for a vocabulary and asked as often as needed: a graph build asks it about one
    document at a time, so what a document's passages are read into is let go with it."""

    def __init__(
        self,
        concepts: Sequence[tuple[str, str]],
        aliases: Mapping[str, list[str]],
        *,
        mode: str = PRESENCE_BOUNDARY,
        written: Mapping[tuple[str, str], str] | None = None,
        inflect: bool = False,
        damage: bool = False,
    ) -> None:
        if mode not in PRESENCE_MODES:
            raise ValueError(f"unknown presence mode {mode!r} (expected one of {PRESENCE_MODES})")
        self._substrings: list[tuple[str, list[str]]] = []
        self._matchers: list[tuple[str, FormMatcher]] = []
        for concept_id, label in concepts:
            forms = surface_forms(label, aliases.get(concept_id, []))
            if mode == PRESENCE_SUBSTRING:
                self._substrings.append((concept_id, forms))
                continue
            self._matchers.extend(
                (concept_id, matcher)
                for matcher in concept_matchers(
                    concept_id, forms, written or {}, inflect=inflect, damage=damage
                )
            )
        self._index = FormIndex(
            [None if m.inflect_last is not None or m.damage else m.form for _, m in self._matchers]
        )

    def _counts(self, text: str) -> Iterator[tuple[str, int]]:
        low = text.casefold()
        for concept_id, forms in self._substrings:
            yield concept_id, sum(low.count(form) for form in forms)
        for position in self._index.candidates(text, low):
            concept_id, matcher = self._matchers[position]
            yield concept_id, matcher.count(text, low)

    def find(self, passages: Iterable[tuple[str, str, str]]) -> list[ConceptPresence]:
        """One :class:`ConceptPresence` per concept and document with a mention, sorted."""
        # (concept_id, document_id) -> {chunk_key: occurrence_count}
        hits: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for chunk_key, document_id, text in passages:
            for concept_id, count in self._counts(text):
                if count:
                    hits[(concept_id, document_id)][chunk_key] += count
        presences = [
            ConceptPresence(
                concept_id=concept_id,
                document_id=document_id,
                chunk_keys=tuple(sorted(per_chunk)),
                n_mentions=sum(per_chunk.values()),
            )
            for (concept_id, document_id), per_chunk in hits.items()
        ]
        presences.sort(key=presence_order)
        return presences


def presence_order(presence: ConceptPresence) -> tuple[str, str]:
    """The order presences are listed and stored in: by concept, then by document."""
    return presence.concept_id, presence.document_id


def match_presence(
    concepts: Sequence[tuple[str, str]],
    aliases: Mapping[str, list[str]],
    chunk_texts: Iterable[tuple[str, str, str]],
    *,
    mode: str = PRESENCE_BOUNDARY,
    written: Mapping[tuple[str, str], str] | None = None,
    inflect: bool = False,
    damage: bool = False,
) -> list[ConceptPresence]:
    """Deterministic presence — whole-word surface-form match of curated concepts.

    ``concepts`` = ``(concept_id, label)``; ``aliases`` maps ``concept_id`` → surface
    forms; ``chunk_texts`` = ``(chunk_key, document_id, text)`` where ``chunk_key`` is the
    ADR-4 composite ``"{document_id}:p{parent_index}"``. A concept is *present* in a chunk
    iff one of its surface forms occurs in the chunk text (Decision 2 — the LLM never decides
    presence). Returns one ``ConceptPresence`` per ``(concept, document)`` with ≥ 1 hit,
    ``chunk_keys`` sorted, ``n_mentions`` = total surface-form occurrences.

    ``written`` maps ``(concept_id, casefolded form)`` → how the library writes that form
    (``knowledge.written_forms``, ADR-053 decision 3). A form written in a case matches only the
    spellings that differ from it at most in word-initial letters (:func:`word_case_key`) — ``dIN``
    not ``Din``, ``Cre`` and ``cre`` but not ``CRE`` — and every other form matches case-folded, as
    before written forms existed. Without
    ``written`` (a test, or a library whose skeleton predates them) every form is case-folded.

    ``mode`` (R2 / RG-009): ``"boundary"`` (default) counts only whole-word (alnum-bounded)
    occurrences, so ``bert`` does **not** fire inside ``sbert`` / ``colbert`` / ``roberta``
    — the substring-inflation that fabricated co-occurrence edges. ``"substring"`` keeps the
    original raw case-folded ``str.count`` behaviour as the A/B lever for the RG-008 comparison
    run, and ignores ``written``. Recall is bounded by alias coverage (the curation burden,
    RG-009).

    ``inflect`` (ADR-059 layer (a)) also counts the plural and possessive of each form's last word
    (:func:`form_matcher`). Off by default: no caller passes it until the owner switches presence
    over with its before/after. ``damage`` (layer (b)) likewise finds the forms as extraction
    damage leaves them. Both are ignored in ``"substring"`` mode.

    Known accepted looseness (reporting-only today): overlapping alias spans double-count
    ``n_mentions`` — e.g. both ``passage retrieval`` and ``dense passage retrieval`` firing on
    one span. Longest-match span consumption is the upgrade if ``n_mentions`` ever gates.
    """
    finder = PresenceFinder(
        concepts, aliases, mode=mode, written=written, inflect=inflect, damage=damage
    )
    return finder.find(chunk_texts)


def match_broad_presence(
    broad: Mapping[str, list[str]],
    chunk_texts: Iterable[tuple[str, str, str]],
    *,
    written: Mapping[tuple[str, str], str] | None = None,
) -> dict[str, dict[str, set[str]]]:
    """Where each concept's **broad** forms occur: ``concept_id`` → ``{form: documents}``.

    ADR-054. ``broad`` maps ``concept_id`` → the forms the user marked broad: strings that also
    match other things (``distillation`` for knowledge distillation). Each is matched by the same
    whole-word, case-aware rule as presence (:func:`form_matcher`), but the result is kept apart
    from it: a caller shows it beside the exact count and never adds it in. Forms are keyed
    casefolded, as :func:`surface_forms` gives them; a form that occurs nowhere is absent, and a
    vocabulary nobody has classified returns ``{}``."""
    finder = _BroadFinder(broad, written=written)
    finder.read(chunk_texts)
    return finder.found()


class _BroadFinder:
    """:func:`match_broad_presence` a few passages at a time, as :class:`PresenceFinder` is."""

    def __init__(
        self,
        broad: Mapping[str, list[str]],
        *,
        written: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        spellings = written or {}
        self._matchers = [
            (concept_id, form, form_matcher(form, spellings.get((concept_id, form))))
            for concept_id, forms in sorted(broad.items())
            if forms
            for form in surface_forms(forms[0], list(forms[1:]))
        ]
        self._index = FormIndex([form for _, form, _ in self._matchers])
        self._documents: list[set[str]] = [set() for _ in self._matchers]

    def read(self, passages: Iterable[tuple[str, str, str]]) -> None:
        for _key, document_id, text in passages:
            low = text.casefold()
            for position in self._index.candidates(text, low):
                documents = self._documents[position]
                if document_id not in documents and self._matchers[position][2].search(text, low):
                    documents.add(document_id)

    def found(self) -> dict[str, dict[str, set[str]]]:
        found: dict[str, dict[str, set[str]]] = {}
        for (concept_id, form, _), documents in zip(self._matchers, self._documents, strict=True):
            if documents:
                found.setdefault(concept_id, {})[form] = documents
        return found


def _pair(a: str, b: str) -> tuple[str, str]:
    """Canonical (sorted) undirected concept pair."""
    return (a, b) if a <= b else (b, a)


def cooccurrence_edges(
    presences: list[ConceptPresence], *, min_cooccurrence: int
) -> list[SkeletonEdge]:
    """Chunk-level co-occurrence edges (Decision 4 — the primary precision lever).

    Two concepts get an edge when they are co-present in ≥ ``min_cooccurrence`` **chunks**
    (not documents — doc-level co-occurrence on a same-domain corpus saturates into a dense,
    meaningless graph). Each edge starts with ``provenance={"cooccurrence"}`` and its
    chunk-level count; the deterministic ``weight`` follows from ``edge_weight``.
    """
    # chunk_key -> set of concept_ids present in that chunk.
    chunk_concepts: dict[str, set[str]] = defaultdict(set)
    for p in presences:
        for key in p.chunk_keys:
            chunk_concepts[key].add(p.concept_id)
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    for concept_ids in chunk_concepts.values():
        ordered = sorted(concept_ids)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                pair_counts[_pair(a, b)] += 1
    edges: list[SkeletonEdge] = []
    for (a, b), count in pair_counts.items():
        if count < min_cooccurrence:
            continue
        provenance = frozenset({"cooccurrence"})
        edges.append(
            SkeletonEdge(
                source_concept_id=a,
                target_concept_id=b,
                provenance=provenance,
                weight=edge_weight(provenance, count),
                n_cooccurrence_chunks=count,
            )
        )
    edges.sort(key=lambda e: (e.source_concept_id, e.target_concept_id))
    return edges


def _with_strength(
    existing: tuple[tuple[str, float], ...], token: str, strength: float
) -> tuple[tuple[str, float], ...]:
    """Merge ``token`` → ``strength`` into an edge's sorted strength mapping (replace-or-add)."""
    merged = dict(existing)
    merged[token] = strength
    return tuple(sorted(merged.items()))


def _add_provenance(
    edges: list[SkeletonEdge],
    doc_pairs: list[tuple[str, str]],
    concept_doc_index: dict[str, set[str]],
    token: str,
) -> list[SkeletonEdge]:
    """Annotate existing edges with ``token`` + a graded strength (R4 — ratio, not boolean).

    The no-edge-creation invariant (Decision 5): an edge gains the provenance token only
    when some ``(doc_a, doc_b)`` pair connects a document containing one endpoint to a
    document containing the other (either direction). A pair over concepts that are **not**
    already a co-occurrence edge creates **nothing** — this is the density control that
    prevents "every concept in doc X linked to every concept in doc Y".

    R4 graded strength: over the *candidate* endpoint-doc pairs
    ``{(da, db) : da ∈ docs(A), db ∈ docs(B), da ≠ db}``, ``strength = |linked ∩ candidates| /
    |candidates|`` — the fraction actually connected by this token's doc graph. The token is
    kept iff ``strength > 0`` (identical membership to the old boolean "any linked"); the
    strength is recorded on ``provenance_strength`` and folded into the deterministic weight
    tiebreak. On a saturated graph every strength is ``1.0`` by construction; the signal only
    spreads on a partial graph (the multi-domain regime).
    """
    if not doc_pairs:
        return list(edges)
    # Each document's linked documents, both ways. A link from a document to itself joins no pair.
    linked: dict[str, set[str]] = defaultdict(set)
    for src, tgt in doc_pairs:
        if src != tgt:
            linked[src].add(tgt)
            linked[tgt].add(src)
    out: list[SkeletonEdge] = []
    for e in edges:
        src_docs = concept_doc_index.get(e.source_concept_id, set())
        tgt_docs = concept_doc_index.get(e.target_concept_id, set())
        # Counted, not walked: the pairs grow with the square of the library, a document's links
        # do not (KI-18).
        candidate = len(src_docs) * len(tgt_docs) - len(src_docs & tgt_docs)
        hit = sum(len(linked[doc] & tgt_docs) for doc in src_docs if doc in linked)
        if candidate and hit:
            strength = round(hit / candidate, 6)
            provenance = e.provenance | {token}
            strengths = _with_strength(e.provenance_strength, token, strength)
            out.append(
                replace(
                    e,
                    provenance=provenance,
                    provenance_strength=strengths,
                    weight=edge_weight(provenance, e.n_cooccurrence_chunks, strengths),
                )
            )
        else:
            out.append(e)
    return out


def add_citation_provenance(
    edges: list[SkeletonEdge],
    citation_pairs: list[tuple[str, str]],
    concept_doc_index: dict[str, set[str]],
) -> list[SkeletonEdge]:
    """Add ``"citation"`` to co-occurrence edges whose concepts span a cited doc pair.

    ``citation_pairs`` = ``(source_doc, target_doc)`` from ``Citation``. Never creates an
    edge (Decision 5 — citation annotates the co-occurrence skeleton)."""
    return _add_provenance(edges, citation_pairs, concept_doc_index, "citation")


def add_similarity_provenance(
    edges: list[SkeletonEdge],
    doc_sim_pairs: list[tuple[str, str]],
    concept_doc_index: dict[str, set[str]],
) -> list[SkeletonEdge]:
    """Add ``"similarity"`` to co-occurrence edges whose concepts span a similar doc pair.

    ``doc_sim_pairs`` = ``(source_doc, target_doc)`` from ``DocSimilarity``. Never creates
    an edge (Decision 5)."""
    return _add_provenance(edges, doc_sim_pairs, concept_doc_index, "similarity")


#: Per-source provenance weight; the count of provenance tokens dominates the score so a
#: multi-provenance edge always outranks a co-occurrence-only edge (Decision 5).
_PROVENANCE_WEIGHT: dict[str, float] = {
    "cooccurrence": 1.0,
    "citation": 1.0,
    "similarity": 1.0,
    "llm_relation": 1.0,
}


def edge_weight(
    provenance: frozenset[str],
    n_cooccurrence_chunks: int,
    provenance_strength: tuple[tuple[str, float], ...] = (),
) -> float:
    """Deterministic edge weight from the provenance set + co-occurrence count (Decision 5).

    The integer part is the number of corroborating provenance sources; a bounded fractional
    term in ``[0, 1)`` breaks ties between equal-provenance edges. So a multi-provenance edge
    (≥ 2) always ranks above a co-occurrence-only edge (< 2) — the **locked invariant**: more
    provenance tokens always outrank fewer.

    R4 splits that fractional tiebreak into two bounded halves: ``0.5*mean(strengths) +
    0.5*(1 - 1/(1 + cooc))``. ``mean(strengths)`` is the average graded provenance strength
    (the ``citation`` / ``similarity`` ratios; ``0.0`` when there are none — a co-occurrence-
    only edge), so on a partial doc graph a better-corroborated edge ranks above an equal-token
    edge with weaker links; ``cooc`` still breaks the remaining ties by co-occurring-chunk
    count. Both halves are in ``[0, 1)`` (the strength half tops out at ``0.5``), so the sum
    stays ``< 1`` and the integer part still dominates.
    """
    base = sum(_PROVENANCE_WEIGHT[p] for p in provenance if p in _PROVENANCE_WEIGHT)
    strengths = [s for _, s in provenance_strength]
    mean_strength = sum(strengths) / len(strengths) if strengths else 0.0
    cooc_term = 1.0 - 1.0 / (1.0 + max(n_cooccurrence_chunks, 0))
    tiebreak = 0.5 * mean_strength + 0.5 * cooc_term
    return round(base + tiebreak, 6)


def contested_edges(edges: list[SkeletonEdge]) -> list[SkeletonEdge]:
    """Edges with cross-source stance disagreement (the 7d ``contested`` signal, Decision 7).

    An edge is contested when ≥ 1 document asserts a supporting polarity and ≥ 1 *other*
    document asserts an opposing polarity. Empty after Node A (no stances yet)."""
    out: list[SkeletonEdge] = []
    for e in edges:
        sup = {doc for doc, pol in e.stance_by_doc if pol in SUPPORTING_POLARITIES}
        opp = {doc for doc, pol in e.stance_by_doc if pol in OPPOSING_POLARITIES}
        if sup and opp:
            out.append(e)
    return out


def detect_communities(
    graph: Any, *, algorithm: str = "louvain", seed: int = 42, resolution: float = 1.0
) -> list[set[str]]:
    """Community detection over the weighted concept graph (ADR-1 — Louvain, seeded).

    A seam (``algorithm=``) reserved for a future numpy-2 Leiden backend; ``"louvain"`` is
    the only implemented algorithm (``networkx.louvain_communities`` — deterministic for a
    fixed ``seed``; graspologic / ``leiden_communities`` are unusable, see ADR-1). Returns
    a list of node-id sets; an empty graph yields ``[]``."""
    if algorithm != "louvain":
        raise ValueError(f"Unsupported community algorithm {algorithm!r} (only 'louvain').")
    from networkx.algorithms.community import louvain_communities

    if graph.number_of_nodes() == 0:
        return []
    raw = louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
    return [set(c) for c in raw]


def _graph_version(
    nodes: list[ConceptNode],
    edges: list[SkeletonEdge],
    *,
    seed: int,
    resolution: float,
    doc_years: dict[str, int] | None = None,
) -> str:
    """A short, timestamp-free fingerprint of the skeleton's structure (byte-stable rebuild).

    Hashes the sorted node ids + canonical edge signatures (endpoints, sorted provenance,
    weight, co-occurrence count, stance) + the community params + (G3) the ``doc_years`` map,
    so a metadata backfill that changes a doc's year busts the cache even though no node/edge
    changed. Identical inputs → identical version → byte-identical ``skeleton.json``
    (Decision 3)."""
    payload = {
        "nodes": sorted(n.id for n in nodes),
        "edges": sorted(
            [
                e.source_concept_id,
                e.target_concept_id,
                sorted(e.provenance),
                e.weight,
                e.n_cooccurrence_chunks,
                [list(s) for s in e.provenance_strength],  # already sorted by token (R4)
                sorted([list(s) for s in e.stance_by_doc]),
                e.relation,
            ]
            for e in edges
        ),
        "seed": seed,
        "resolution": resolution,
        "doc_years": sorted((doc_years or {}).items()),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def forms_fingerprints(
    concepts: Sequence[tuple[str, str]],
    aliases: Mapping[str, Sequence[str]],
    broad: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """``{concept_id: fingerprint}`` of the name and forms each concept is counted through.

    ``graph_version`` fingerprints what a build *produced*. This fingerprints what the user
    *edits* (ADR-054): a concept's name, its exact forms and its broad forms. A form added,
    removed or marked the other way shows in no node or edge until the next build, so the graph
    view compares these with the live vocabulary to say which concepts it is behind on.

    Case and order are left out because matching ignores both (``surface_forms``); the name is
    kept apart from the other exact forms so a rename is seen even when the old name stays on as a
    form."""
    out: dict[str, str] = {}
    for concept_id, label in concepts:
        exact = sorted(surface_forms(label, list(aliases.get(concept_id, ()))))
        marked = list(broad.get(concept_id, ()))
        wide = sorted(surface_forms(marked[0], marked[1:])) if marked else []
        blob = json.dumps([label.strip().casefold(), exact, wide], ensure_ascii=False)
        out[concept_id] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
    return out


def forms_record(
    concepts: Sequence[tuple[str, str]],
    aliases: Mapping[str, Sequence[str]],
    broad: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    """``{concept_id: {name, exact, broad}}``: the forms each concept is counted through, as
    curated.

    :func:`forms_fingerprints` says that a concept's forms changed; this is what lets the graph
    view say which one, and how (KI-68). ``exact`` and ``broad`` hold the forms beside the name,
    and are left out when there are none."""
    out: dict[str, dict[str, Any]] = {}
    for concept_id, label in concepts:
        record: dict[str, Any] = {"name": label}
        for key, forms in (("exact", aliases), ("broad", broad)):
            if forms.get(concept_id):
                record[key] = sorted(forms[concept_id])
        out[concept_id] = record
    return out


def analyze_skeleton(
    nodes: list[ConceptNode],
    edges: list[SkeletonEdge],
    *,
    seed: int = 42,
    resolution: float = 1.0,
    meta_extra: dict[str, Any] | None = None,
) -> ConceptSkeleton:
    """Assemble the skeleton: degree, Louvain communities, meta + ``graph_version`` (pure).

    ``nodes`` carry id/label/doc_ids (degree/community are recomputed here). Degree comes
    from the weighted graph; communities from ``detect_communities`` (ordered by size desc
    then first member, enumerated to ids; label = highest-degree member). Deterministic for
    a fixed ``seed``."""
    import networkx as nx

    by_id = {n.id: n for n in nodes}
    graph = nx.Graph()
    for n in nodes:
        graph.add_node(n.id)
    for e in edges:
        graph.add_edge(e.source_concept_id, e.target_concept_id, weight=e.weight)

    degree: dict[str, int] = {nid: int(deg) for nid, deg in graph.degree()}

    raw = detect_communities(graph, seed=seed, resolution=resolution)
    ordered = sorted((sorted(c) for c in raw), key=lambda c: (-len(c), c[0] if c else ""))
    community_of: dict[str, int] = {}
    communities: list[Community] = []
    for cid, members in enumerate(ordered):
        for nid in members:
            community_of[nid] = cid
        label_node = max(members, key=lambda m: (degree.get(m, 0), m)) if members else ""
        label = by_id[label_node].label if label_node in by_id else label_node
        communities.append(
            Community(id=cid, label=label, node_ids=tuple(members), size=len(members))
        )

    analysed_nodes = tuple(
        replace(n, degree=degree.get(n.id, 0), community=community_of.get(n.id, -1))
        for n in sorted(nodes, key=lambda n: n.id)
    )
    sorted_edges = tuple(sorted(edges, key=lambda e: (e.source_concept_id, e.target_concept_id)))
    meta: dict[str, Any] = {
        "n_concepts": len(nodes),
        "n_edges": len(edges),
        "seed": seed,
        "resolution": resolution,
    }
    if meta_extra:
        meta.update(meta_extra)
    doc_years = meta.get("doc_years")
    meta["graph_version"] = _graph_version(
        nodes, edges, seed=seed, resolution=resolution, doc_years=doc_years
    )
    return ConceptSkeleton(
        nodes=analysed_nodes,
        edges=sorted_edges,
        communities=tuple(communities),
        meta=meta,
    )


# ============================================================
# Serialisation — provide BOTH directions (the missing-inverse bit Feature 6)
# ============================================================


def skeleton_to_dict(skeleton: ConceptSkeleton) -> dict[str, Any]:
    """Serialise the skeleton to a JSON-ready dict (deterministic / byte-stable)."""
    return {
        "meta": skeleton.meta,
        "nodes": [
            {
                "id": n.id,
                "label": n.label,
                "doc_ids": list(n.doc_ids),
                "degree": n.degree,
                "community": n.community,
                # Only when set, so a node without one serialises exactly as it did before.
                **({"written": n.written} if n.written else {}),
                **({"broad_doc_ids": list(n.broad_doc_ids)} if n.broad_doc_ids else {}),
                **({"broad_forms": list(n.broad_forms)} if n.broad_forms else {}),
                **(
                    {"reference_mentions": dict(n.reference_mentions)}
                    if n.reference_mentions
                    else {}
                ),
            }
            for n in skeleton.nodes
        ],
        "edges": [
            {
                "source": e.source_concept_id,
                "target": e.target_concept_id,
                "provenance": sorted(e.provenance),
                "provenance_strength": dict(e.provenance_strength),
                "weight": e.weight,
                "n_cooccurrence_chunks": e.n_cooccurrence_chunks,
                "stance": [list(s) for s in e.stance_by_doc],
                "relation": e.relation,
            }
            for e in skeleton.edges
        ],
        "communities": [
            {"id": c.id, "label": c.label, "node_ids": list(c.node_ids), "size": c.size}
            for c in skeleton.communities
        ],
    }


def skeleton_from_dict(data: dict[str, Any]) -> ConceptSkeleton:
    """Inverse of :func:`skeleton_to_dict` — round-trips the structural payload exactly."""
    nodes = tuple(
        ConceptNode(
            id=n["id"],
            label=n["label"],
            doc_ids=tuple(n.get("doc_ids", [])),
            degree=int(n.get("degree", 0)),
            community=int(n.get("community", -1)),
            written=n.get("written") or None,
            broad_doc_ids=tuple(n.get("broad_doc_ids", [])),
            broad_forms=tuple(n.get("broad_forms", [])),
            reference_mentions=tuple(
                sorted((doc, int(count)) for doc, count in n.get("reference_mentions", {}).items())
            ),
        )
        for n in data.get("nodes", [])
    )
    edges = tuple(
        SkeletonEdge(
            source_concept_id=e["source"],
            target_concept_id=e["target"],
            provenance=frozenset(e.get("provenance", [])),
            weight=float(e.get("weight", 0.0)),
            n_cooccurrence_chunks=int(e.get("n_cooccurrence_chunks", 0)),
            provenance_strength=tuple(
                sorted(
                    (token, float(strength))
                    for token, strength in e.get("provenance_strength", {}).items()
                )
            ),
            stance_by_doc=tuple((s[0], s[1]) for s in e.get("stance", [])),
            relation=e.get("relation"),
        )
        for e in data.get("edges", [])
    )
    communities = tuple(
        Community(
            id=int(c["id"]),
            label=c["label"],
            node_ids=tuple(c.get("node_ids", [])),
            size=int(c.get("size", 0)),
        )
        for c in data.get("communities", [])
    )
    return ConceptSkeleton(
        nodes=nodes, edges=edges, communities=communities, meta=dict(data.get("meta", {}))
    )


# ============================================================
# 7d seam — node weights (the retired concept_graph.NodeWeight contract shape)
# ============================================================


@dataclass(frozen=True)
class NodeWeight:
    """A concept node's structural epistemic weight (Feature 7d) — corroboration, not
    confidence. Derived from incident stated-claim stances (re-homed verbatim from the
    retired ``concept_graph.NodeWeight``, KI-7 retirement).

    * ``coverage`` — ``corroborated`` (>=2 independent supporting docs, no disputes),
      ``unique`` (<=1 supporting doc, no disputes — the *only source on its topic*,
      held NEUTRAL, never down-weighted; Decision 4), ``contested`` (>=1 disputing doc).
    * ``direction`` — ``stable`` (no disputes), ``superseded_trend`` (disputing docs are
      newer than the supporting ones — currency emerges from polarity over time, never
      from absolute age; Decision 1), ``contested`` (disputed but no clear time order).
    """

    node_id: str
    n_supporting_sources: int
    n_contradicting_sources: int
    agreement_ratio: float
    direction: str  # stable | contested | superseded_trend
    coverage: str  # corroborated | unique | contested


def node_weights_for_epistemics(skeleton: ConceptSkeleton) -> dict[str, NodeWeight]:
    """Per-node corroboration weights in the ``NodeWeight`` contract shape (Decision 7).

    The seam 7d re-founds on (``epistemics.project_chunk`` reads ``.coverage`` /
    ``.direction``). Aggregates incident edges' ``stance_by_doc`` into supporting / opposing
    *document* sets, then applies the unique-source = neutral rule **verbatim** from the
    retired ``concept_graph.compute_node_weights``: coverage is decided contested-FIRST, so a
    sole-source concept (no opposing doc) is ``unique``, never ``contested``. Returns a
    weight for **every** node (a stance-less node → ``unique`` / ``stable``).

    G3 (SPRINT-003): a contested node's ``direction`` is ``superseded_trend`` when its
    contradicting docs are, in aggregate, newer than its supporting docs — see
    :func:`_aggregate_direction`. Reads ``skeleton.meta["doc_years"]`` (absent/empty on a
    pre-G3 skeleton → every contested node stays ``contested``, byte-identical to before).
    """
    doc_years: dict[str, int] = skeleton.meta.get("doc_years") or {}
    incident: dict[str, tuple[set[str], set[str]]] = {n.id: (set(), set()) for n in skeleton.nodes}
    for e in skeleton.edges:
        for doc_id, polarity in e.stance_by_doc:
            for endpoint in (e.source_concept_id, e.target_concept_id):
                bucket = incident.get(endpoint)
                if bucket is None:
                    continue
                if polarity in SUPPORTING_POLARITIES:
                    bucket[0].add(doc_id)
                elif polarity in OPPOSING_POLARITIES:
                    bucket[1].add(doc_id)
    weights: dict[str, NodeWeight] = {}
    for n in skeleton.nodes:
        sup, opp = incident[n.id]
        ns, nc = len(sup), len(opp)
        if nc >= 1:
            coverage = "contested"
            direction = _aggregate_direction(sup, opp, doc_years)
        elif ns <= 1:
            coverage = "unique"
            direction = "stable"
        else:
            coverage = "corroborated"
            direction = "stable"
        agreement = round(ns / (ns + nc), 4) if (ns + nc) else 1.0
        weights[n.id] = NodeWeight(
            node_id=n.id,
            n_supporting_sources=ns,
            n_contradicting_sources=nc,
            agreement_ratio=agreement,
            direction=direction,
            coverage=coverage,
        )
    return weights


#: G6 (SPRINT-006): the definitional smallest per-side count for a median to mean "aggregate"
#: rather than a single opinion. A structural confidence floor, NOT an eval-harness tunable —
#: raising it (e.g. to 3, or adding a year-gap/window) would be a knob and is out of scope; see
#: docs/sprints/SPRINT-006-gate-superseded-confidence.md.
MIN_DATED_DOCS_PER_SIDE = 2


def _aggregate_direction(sup: set[str], opp: set[str], doc_years: dict[str, int]) -> str:
    """``contested`` vs ``superseded_trend`` for a node with >= 1 opposing doc (G3, gated G6).

    Relative polarity-over-time, never absolute age (Decision 1, feature-7d spec): compares
    the **median** publication year of the opposing (contradicting) doc set against the
    median of the supporting doc set. ``superseded_trend`` only when the opposing median is
    strictly newer. Fails safe to ``contested`` whenever the comparison isn't well-formed —
    no supporting docs to compare against, or any doc in either set missing a year (never
    guess a superseded call on incomplete year data).

    G6 (SPRINT-006): also requires >= :data:`MIN_DATED_DOCS_PER_SIDE` dated docs on **each**
    side before treating the comparison as a meaningful aggregate — a median of one document
    is not an aggregate, so the single-doc-per-side case (the thinnest possible evidence) stays
    `contested` instead of firing on what is effectively a coin-flip."""
    if (
        len(sup) < MIN_DATED_DOCS_PER_SIDE
        or len(opp) < MIN_DATED_DOCS_PER_SIDE
        or any(d not in doc_years for d in sup | opp)
    ):
        return "contested"
    sup_years = [doc_years[d] for d in sup]
    opp_years = [doc_years[d] for d in opp]
    sup_median = statistics.median(sup_years)
    opp_median = statistics.median(opp_years)
    return "superseded_trend" if opp_median > sup_median else "contested"


# ============================================================
# Feature 6 seam — document clusters from the skeleton's Louvain communities
# ============================================================


def doc_clusters_from_skeleton(
    skeleton: ConceptSkeleton, document_ids: list[str]
) -> list[list[str]]:
    """Group documents by the concept-community they most belong to (Decision 8).

    The wiki cluster seam (retired ``concept_graph.doc_clusters_from_graph``): every
    node's ``doc_ids`` casts a vote for its community; a document's dominant community
    (most-voted, ties broken by lowest community id) determines its cluster. A document
    with no community vote (no curated concept present, or only isolated/degree-0
    concepts) becomes its own singleton cluster — mirroring the old "solo" bucket.
    Deterministic; reads only the skeleton's own node membership, not a separate per-doc
    cache (the skeleton carries none — it is rebuilt fresh from current DB/Chroma state
    every run, unlike the retired per-doc-hash LLM extraction cache).
    """
    votes: dict[str, Counter[int]] = defaultdict(Counter)
    for n in skeleton.nodes:
        if n.community < 0:
            continue
        for doc_id in n.doc_ids:
            votes[doc_id][n.community] += 1
    by_community: dict[str, list[str]] = defaultdict(list)
    for doc_id in document_ids:
        doc_votes = votes.get(doc_id)
        if not doc_votes:
            by_community[f"solo:{doc_id}"].append(doc_id)
            continue
        dominant = min(doc_votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        by_community[f"c{dominant}"].append(doc_id)
    clusters = [sorted(docs) for docs in by_community.values()]
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters


# ============================================================
# Impure boundary — SQLite + Chroma reads, sidecar I/O
# ============================================================


def load_concepts() -> tuple[list[tuple[str, str]], dict[str, list[str]]]:
    """Read the **graph** vocabulary: ``[(concept_id, label)]`` + ``{concept_id: [alias]}``.

    Only concepts with ``graph_include`` true (**ADR-018**). Tag families (ADR-015) and graph
    nodes are the same ``Concept`` rows, but the two want opposite things from that table:
    families want breadth, the graph wants a small curated map. So the graph filters and
    ``library.list_keyword_families()`` deliberately does not — that asymmetry is the decision,
    not an oversight.

    The flag is **opt-in**: NULL (every row predating the migration) reads as excluded. Aliases
    are fetched only for the included ids, so an excluded concept contributes no surface form.

    **Exact forms only (ADR-054).** An alias the user marked *broad* is left out, so everything
    that counts through this loader — presence, edges, the gap list's claim attribution — counts
    forms that always mean the concept. An unclassified alias is exact. The broad ones come from
    :func:`load_broad_forms` and are counted beside presence, never in it.

    Reads through the taxonomy's kind guard (ADR-028 D4, ROADMAP 54): a ``kind="domain"`` field
    node flagged ``graph_include`` — legacy data, or a write that skipped the guard — never enters
    the graph, where it would read as an ``isolated`` concept with no presence.

    Materialised into plain tuples inside the session (no detached-ORM access downstream)
    so the pure core stays DB-free. Empty vocabulary → empty graph (the curation prereq)."""
    from sqlalchemy import select

    from doc_assistant.db.models import BREADTH_BROAD, Concept, ConceptAlias
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_query

    concepts: list[tuple[str, str]] = []
    aliases: dict[str, list[str]] = defaultdict(list)
    with session_scope() as session:
        rows = session.execute(presence_query().where(Concept.graph_include.is_(True))).scalars()
        for row in rows:
            concepts.append((str(row.id), row.label))
        included = {cid for cid, _ in concepts}
        for arow in session.execute(select(ConceptAlias)).scalars():
            if str(arow.concept_id) in included and arow.breadth != BREADTH_BROAD:
                aliases[str(arow.concept_id)].append(arow.alias)
    concepts.sort(key=lambda c: c[0])
    return concepts, dict(aliases)


def load_broad_forms() -> dict[str, list[str]]:
    """The graph vocabulary's **broad** forms: ``{concept_id: [alias]}`` (ADR-054).

    The counterpart of :func:`load_concepts`, which leaves these out. A broad form equal to the
    concept's own label is ignored: the name is always exact, so a stray flag on it cannot take
    the concept's own documents away. Empty until the user marks a form broad."""
    from sqlalchemy import select

    from doc_assistant.db.models import BREADTH_BROAD, Concept, ConceptAlias
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_query

    broad: dict[str, list[str]] = defaultdict(list)
    with session_scope() as session:
        rows = session.execute(presence_query().where(Concept.graph_include.is_(True))).scalars()
        names = {str(row.id): row.label.strip().casefold() for row in rows}
        stmt = select(ConceptAlias).where(ConceptAlias.breadth == BREADTH_BROAD)
        for arow in session.execute(stmt).scalars():
            concept_id = str(arow.concept_id)
            if concept_id in names and arow.alias.strip().casefold() != names[concept_id]:
                broad[concept_id].append(arow.alias)
    return {concept_id: sorted(forms) for concept_id, forms in broad.items()}


@dataclass(frozen=True)
class KeywordCandidate:
    """A vocabulary candidate mined from a ``Keyword`` row (Decision 1 — candidate only)."""

    name: str
    promoted: bool  # a Concept with this label already exists


def list_keyword_candidates() -> list[KeywordCandidate]:
    """Existing ``Keyword`` rows as vocabulary candidates + whether each is promoted.

    A Keyword is a *candidate only* — never auto-written as a Concept (Decision 1); the user
    promotes one with :func:`promote_keyword`. ``promoted`` reflects whether a Concept with
    the same label already exists. Free, no LLM (the LLM dedupe/label pass is deferred)."""
    from sqlalchemy import select

    from doc_assistant.db.models import Keyword
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_nodes

    with session_scope() as session:
        keywords = [k.name for k in session.execute(select(Keyword)).scalars()]
        # A keyword is "promoted" only when it matches a real concept, not a taxonomy field (D4).
        concept_labels = {c.label for c in presence_nodes(session)}
    return [
        KeywordCandidate(name=name, promoted=name in concept_labels)
        for name in sorted(set(keywords))
    ]


def promote_keyword(name: str) -> str | None:
    """Promote a ``Keyword`` to a curated ``Concept`` (+ a seed alias). Idempotent.

    Returns the Concept id, or ``None`` if no Keyword has that name. Get-or-create by label
    so promoting twice is a no-op (one Concept, one seed alias). The LLM is never involved
    (Decision 1).

    Promoted concepts are **excluded from the graph** (``graph_include=False``, ADR-018): a
    promotion is a *candidate* by this function's own contract, and this is the path
    ``--promote-all`` drives — the bulk run that flooded the graph with 344 nodes on
    2026-07-05. Opt one in with :func:`set_graph_include`."""
    from sqlalchemy import select

    from doc_assistant.db.models import Concept, ConceptAlias, Keyword
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_query

    with session_scope() as session:
        keyword = session.execute(select(Keyword).where(Keyword.name == name)).scalar_one_or_none()
        if keyword is None:
            return None
        # A taxonomy field sharing the name is not "already promoted" (ADR-028 D4, ROADMAP 54).
        existing = session.execute(
            presence_query().where(Concept.label == name)
        ).scalar_one_or_none()
        if existing is not None:
            return str(existing.id)
        concept = Concept(label=name, source="keyword", graph_include=False)
        session.add(concept)
        session.flush()
        session.add(ConceptAlias(concept_id=concept.id, alias=name))
        return str(concept.id)


def backfill_graph_include(apply: bool = False) -> tuple[int, int]:
    """Set ``graph_include`` on rows that have none, by source (**ADR-018**). Idempotent.

    The retroactive form of the same rule the creation paths follow: ``source == "manual"``
    (deliberate glossary curation) opts **in**, everything else opts **out**. Only rows where
    the flag ``IS NULL`` are touched, so a user's later override is never overwritten and a
    second run is a no-op.

    Returns ``(n_included, n_excluded)`` — the counts it would set, or did when ``apply``.
    Dry-run by default: this decides what the graph is built over, so it reports first."""
    from sqlalchemy import select

    from doc_assistant.db.models import Concept
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        rows = list(
            session.execute(select(Concept).where(Concept.graph_include.is_(None))).scalars()
        )
        included = [r for r in rows if r.source == "manual"]
        excluded = [r for r in rows if r.source != "manual"]
        if apply:
            for row in included:
                row.graph_include = True
            for row in excluded:
                row.graph_include = False
        log.info(
            "backfill_graph_include",
            n_included=len(included),
            n_excluded=len(excluded),
            applied=apply,
        )
        return len(included), len(excluded)


def set_graph_include(concept_id: str, include: bool) -> bool:
    """Opt one ``Concept`` into or out of the graph vocabulary (ADR-018). Idempotent.

    Returns True if a row was updated, False if no text-bearing concept has that id — a
    ``kind="domain"`` field node is refused here, at the write, not filtered later (ROADMAP 54).
    The change takes effect on the next ``build_concept_skeleton`` run, since the skeleton is a
    derived artifact."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_node

    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return False
        concept.graph_include = include
        return True


def add_concept(
    label: str,
    *,
    definition: str | None = None,
    aliases: list[str] | None = None,
    graph_include: bool = True,
) -> str:
    """Create or update a **curated** ``Concept`` (a glossary entry). Idempotent.

    The direct-curation counterpart to :func:`promote_keyword` (which requires a mined
    ``Keyword`` row). Get-or-create by ``label`` with ``source="manual"``; on re-add it
    records ``definition`` as the user's chosen candidate (ADR-053 — the previous one is kept, not
    overwritten) and adds any new ``aliases`` (never removes one). The
    label is always an implicit surface form for presence; ``aliases`` are extra synonyms.
    Returns the Concept id. Zero LLM.

    ``graph_include`` defaults **true** here (ADR-018): this is the deliberate glossary path,
    so naming a concept is taken as wanting it on the map. The candidate/organisational paths
    (:func:`promote_keyword`, ``library.create_keyword_family``) pass ``False`` instead.
    Only applied on **create** — it never silently re-includes a concept the user excluded.
    """

    from doc_assistant.db.models import Concept, ConceptAlias
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_query

    with session_scope() as session:
        # Get-or-create among concepts only: a taxonomy field with the same label must not
        # receive this concept's aliases and definition (ADR-028 D4, ROADMAP 54).
        concept = session.execute(
            presence_query().where(Concept.label == label)
        ).scalar_one_or_none()
        if concept is None:
            concept = Concept(label=label, source="manual", graph_include=graph_include)
            session.add(concept)
            session.flush()
        if definition is not None and definition.strip():
            # Through the candidates, never straight into the column (ADR-053): the text becomes
            # the user's own candidate and is chosen, and whatever was chosen before stays
            # beside it, one undo away.
            from doc_assistant.knowledge.definitions import add_user_definition

            add_user_definition(session, str(concept.id), definition)
        existing = {a.alias for a in concept.aliases}
        for alias in aliases or []:
            if alias and alias not in existing:
                session.add(ConceptAlias(concept_id=concept.id, alias=alias))
                existing.add(alias)
        return str(concept.id)


def remove_alias(concept_id: str, alias: str) -> bool:
    """Remove one ``ConceptAlias`` row from a ``Concept``. Returns True if a row was removed.

    Counterpart to :func:`add_concept`'s alias-adding (which never removes one). Case-sensitive
    exact match on ``alias``; a missing concept or a no-match alias both return False."""
    from sqlalchemy import select

    from doc_assistant.db.models import ConceptAlias
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        row = session.execute(
            select(ConceptAlias).where(
                ConceptAlias.concept_id == concept_id, ConceptAlias.alias == alias
            )
        ).scalar_one_or_none()
        if row is None:
            return False
        session.delete(row)
        return True


def delete_concept(concept_id: str) -> bool:
    """Delete a ``Concept`` and its aliases. Returns True if it existed.

    The FK (``ondelete="CASCADE"``) + ORM cascade both drop ``ConceptAlias`` rows; no manual
    cleanup needed. A ``kind="domain"`` id answers False and is left alone: deleting a taxonomy
    field would cascade its whole subtree of placements (ROADMAP 54)."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_node

    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return False
        session.delete(concept)
        return True


def rename_concept(concept_id: str, new_label: str) -> bool:
    """Rename a ``Concept``'s label in place. Returns True if it existed.

    No uniqueness check against other labels (matches :func:`add_concept`'s own get-or-create,
    which is also unenforced at the DB level) — callers that need "no two families share a
    canonical name" enforce it themselves. A ``kind="domain"`` id answers False (ROADMAP 54)."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_node

    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return False
        concept.label = new_label
        return True


@dataclass(frozen=True)
class GlossaryEntry:
    """A curated concept as a glossary row: label + definition + synonyms."""

    label: str
    definition: str | None
    aliases: list[str]
    source: str


def load_glossary() -> list[GlossaryEntry]:
    """All curated concepts as glossary entries (label, definition, aliases), by label."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_nodes

    with session_scope() as session:
        # kind="concept" only — taxonomy field nodes are not glossary entries (ADR-028 D4).
        concepts = presence_nodes(session)
        entries = [
            GlossaryEntry(
                label=c.label,
                definition=c.definition,
                aliases=sorted(a.alias for a in c.aliases if a.alias != c.label),
                source=c.source,
            )
            for c in concepts
        ]
    entries.sort(key=lambda e: e.label.casefold())
    return entries


#: Document ids per `$in` filter in :func:`load_presence_inputs`. Structural bound on SQL
#: parameters per statement, not a corpus-tuned threshold; row-level paging is the shared
#: helper's job (`chroma_read.iter_pages`, which documents the 2026-07-25 failure).
_PRESENCE_ID_BATCH = 50


#: ``chunk_type`` of the parent chunk ``ingest`` stores for a described figure. A literal, as in
#: the other readers of that field (``chat_controller``, ``eval.scorers``): importing it from
#: ``ingest`` would pull the whole ingest chain into a module that only reads.
_FIGURE_CHUNK = "figure"


def prose_parents(metadatas: Iterable[Any]) -> list[tuple[str, str, str]]:
    """Child-row metadata → one ``(chunk_key, document_id, text)`` per **prose** parent. Pure.

    The parent text is denormalised onto every child row, so rows are de-duplicated to one entry
    per ``(document_id, parent_index)``; the key is the ADR-4 composite
    ``"{document_id}:p{parent_index}"``. Sorted by key.

    **A figure's parent is left out.** A described figure is stored as a parent of its own, after
    the document's prose: its caption, the vision model's description, and a whole copy of the
    passage that cites it (``ingest.figures.figure_parent_text``). That is right for retrieval —
    an answer reads the figure inside its passage — and wrong for everything that reads a parent
    as the document's own text:

    * the copy is a passage counted twice, and an edge needs only two shared chunks
      (``CONCEPT_SKELETON_MIN_COOCCURRENCE``), so one passage a figure cites was enough for one;
    * the description is a model's wording, and presence is decided by the text, never by a model
      (:func:`match_presence`, Decision 2) — 24 of 1,103 concept-document pairs existed through a
      description alone;
    * appended after the prose, the figure text moves a References heading before the halfway
      mark the bibliography cut wants, so the cut missed 9 documents of 85.

    Measured 2026-10-09 (``tests/eval/baselines/prose_parents_2026-10-09.md``). The caption is not
    lost: it is in the prose parent it was extracted with. ``epistemics.load_pc_parent_chunks``
    keeps reading figure parents on purpose — a retrieved figure needs its markers.
    """
    return sorted(_collect_prose(metadatas), key=lambda passage: passage[0])


def _collect_prose(metadatas: Iterable[Any]) -> LibraryText:
    """The prose parents of ``metadatas``, by the rules :func:`prose_parents` states."""
    text = LibraryText()
    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        if meta.get("chunk_type") == _FIGURE_CHUNK:
            continue
        document_id = meta.get("document_id")
        parent_index = meta.get("parent_index")
        parent_text = meta.get("parent_text")
        if document_id is None or parent_index is None or not parent_text:
            continue
        text.add(str(document_id), int(parent_index), str(parent_text))
    return text


def load_presence_inputs(document_ids: list[str] | None = None) -> LibraryText:
    """The library's prose for presence matching: ``(chunk_key, document_id, text)`` per prose
    parent, all at once or one document at a time (:class:`LibraryText`).

    Reads the parent-child Chroma store (``PC_CHROMA_PATH``) and keeps what :func:`prose_parents`
    keeps, figure parents left out. Everything in the knowledge layer that reads the library's text
    reads it through here — presence and co-occurrence, the written-form vote, the library-wide
    definitions scan. A parent's text is stored on each of its children, so a page of rows is let
    go as soon as its parents are kept: all the rows together are many times the text (KI-18).
    Runs on the host, not the sandbox (KI-5). Empty if Chroma / the collection is absent."""
    from doc_assistant.config import PC_CHROMA_PATH
    from doc_assistant.providers.embeddings import get_collection_name

    try:
        import chromadb
    except ImportError:  # pragma: no cover - dep present in dev env
        return LibraryText()

    client = chromadb.PersistentClient(path=PC_CHROMA_PATH)
    try:
        coll = client.get_collection(get_collection_name())
    except Exception:
        log.warning("no_pc_collection", hint="run ingest first; skeleton presence will be empty")
        return LibraryText()

    wanted: list[dict[str, Any] | None] = [None]
    if document_ids:
        wanted = [
            {"document_id": {"$in": document_ids[start : start + _PRESENCE_ID_BATCH]}}
            for start in range(0, len(document_ids), _PRESENCE_ID_BATCH)
        ]
    return _collect_prose(
        meta
        for where in wanted
        for page in iter_pages(coll, where=where, include=["metadatas"])
        for meta in page.get("metadatas") or []
    )


def load_doc_graphs() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Read the existing zero-LLM doc graphs: ``(citation_pairs, doc_sim_pairs)``.

    ``citation_pairs`` = resolved ``Citation(source → target)`` whose link still agrees with the
    document it names (KI-45); ``doc_sim_pairs`` = ``DocSimilarity(source, target)`` edges. Both as
    ``(source_doc_id, target_doc_id)`` tuples for the provenance annotators."""
    from sqlalchemy import select

    from doc_assistant.db.models import DocSimilarity
    from doc_assistant.db.session import session_scope
    from doc_assistant.library.citations import credible_citation_pairs

    citation_pairs = credible_citation_pairs()
    doc_sim_pairs: list[tuple[str, str]] = []
    with session_scope() as session:
        sim_stmt = select(DocSimilarity.source_document_id, DocSimilarity.target_document_id)
        for src, tgt in session.execute(sim_stmt):
            if src and tgt:
                doc_sim_pairs.append((str(src), str(tgt)))
    return citation_pairs, doc_sim_pairs


def load_doc_years() -> dict[str, int]:
    """Read ``Document.year`` for every document that has one (zero-LLM, deterministic).

    G3 (SPRINT-003): threaded into the skeleton at the ``meta`` level (``doc_years``), not
    onto ``ConceptNode``, to keep the blast radius to serialisation. Docs with no year are
    simply absent from the map — ``node_weights_for_epistemics`` fails safe to ``contested``
    whenever a required year is missing."""
    from sqlalchemy import select

    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope

    years: dict[str, int] = {}
    with session_scope() as session:
        stmt = select(Document.id, Document.year).where(Document.year.is_not(None))
        for doc_id, year in session.execute(stmt):
            if doc_id is not None and year is not None:
                years[str(doc_id)] = int(year)
    return years


def load_document_marks() -> dict[str, str]:
    """Every document the library shows, with the first twelve characters of its fingerprint.

    What a build records and the view compares: a document missing from the record was added
    since, and one with another mark was read again. Twelve hexadecimal digits tell two readings
    of one document apart, and keep the record of 10,000 documents under a megabyte."""
    from sqlalchemy import select

    from doc_assistant.db.models import Document
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        rows = session.execute(
            select(Document.id, Document.doc_hash).where(Document.is_archived.is_(False))
        )
        return {str(doc_id): str(doc_hash or "")[:12] for doc_id, doc_hash in rows}


def _every_form_vocabulary(
    concepts: Sequence[tuple[str, str]],
    aliases: Mapping[str, list[str]],
    spellings: Mapping[tuple[str, str], str],
    meanings: Mapping[str, tuple[str, tuple[tuple[str, str], ...]]],
) -> list[MentionConcept]:
    """The concepts as the finder takes them. ``meanings`` is ``mention_lookup.load_meanings``:
    the definitions and ``is_a`` links the *Mentions* view judges by, so both count alike."""
    from doc_assistant.knowledge.mentions import MentionConcept

    return [
        MentionConcept(
            id=cid,
            label=label,
            forms=tuple(aliases.get(cid, ())),
            written={
                form: spellings[(cid, form)]
                for form in surface_forms(label, list(aliases.get(cid, ())))
                if (cid, form) in spellings
            },
            means=meanings.get(cid, ("", ()))[0],
            links=meanings.get(cid, ("", ()))[1],
        )
        for cid, label in concepts
    ]


def _every_form_presence(
    vocabulary: Sequence[MentionConcept], passages: Sequence[tuple[str, str, str]]
) -> tuple[list[ConceptPresence], dict[str, int]]:
    """One document's presence by the mentions ``mentions.find_mentions`` counts, and how often
    its reference list names each concept (``{concept_id: mentions}``)."""
    from doc_assistant.knowledge.mentions import IN_REFERENCES, find_mentions

    rows = sorted(passages, key=lambda p: passage_index(p[0]))
    keys: dict[str, Counter[str]] = defaultdict(Counter)
    listed: Counter[str] = Counter()
    for m in find_mentions(vocabulary, [text for _, _, text in rows], proposals=False):
        if m.role == "counts":
            keys[m.concept_id][rows[m.passage][0]] += 1
        elif m.how == IN_REFERENCES:
            listed[m.concept_id] += 1
    presences = [
        ConceptPresence(cid, rows[0][1], tuple(sorted(found)), sum(found.values()))
        for cid, found in sorted(keys.items())
    ]
    return presences, dict(listed)


def _concept_doc_index(presences: list[ConceptPresence]) -> dict[str, set[str]]:
    """``concept_id`` → set of documents it is present in (for provenance annotation)."""
    index: dict[str, set[str]] = defaultdict(set)
    for p in presences:
        index[p.concept_id].add(p.document_id)
    return index


def _write_skeleton_rows(
    skeleton: ConceptSkeleton, presences: list[ConceptPresence], version: str
) -> None:
    """Replace the derived sidecar tables with this run's rows (idempotent, two-lifecycle).

    Drops + rebuilds ``concept_edges`` / ``concept_presence`` only — the curated
    ``concepts`` / ``concept_aliases`` are never touched (Decision 8 persistence split)."""
    from sqlalchemy import delete

    from doc_assistant.db.models import ConceptEdge, ConceptPresenceRow
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        session.execute(delete(ConceptEdge))
        session.execute(delete(ConceptPresenceRow))
        session.add_all(
            ConceptEdge(
                source_concept_id=e.source_concept_id,
                target_concept_id=e.target_concept_id,
                provenance_json=json.dumps(sorted(e.provenance)),
                strength_json=(
                    json.dumps(dict(e.provenance_strength)) if e.provenance_strength else None
                ),
                weight=e.weight,
                n_cooccurrence_chunks=e.n_cooccurrence_chunks,
                relation=e.relation,
                stance_json=(
                    json.dumps([list(s) for s in e.stance_by_doc]) if e.stance_by_doc else None
                ),
                graph_version=version,
            )
            for e in skeleton.edges
        )
        session.add_all(
            ConceptPresenceRow(
                concept_id=p.concept_id,
                document_id=p.document_id,
                chunk_keys_json=json.dumps(list(p.chunk_keys)),
                n_mentions=p.n_mentions,
                graph_version=version,
            )
            for p in presences
        )


def _write_skeleton_json(skeleton: ConceptSkeleton, skeleton_dir: Path) -> None:
    """Write the ``skeleton.json`` sidecar artifact (deterministic / byte-stable)."""
    skeleton_dir.mkdir(parents=True, exist_ok=True)
    path = skeleton_dir / SKELETON_NAME
    path.write_text(
        json.dumps(skeleton_to_dict(skeleton), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def write_skeleton(
    skeleton: ConceptSkeleton,
    presences: list[ConceptPresence],
    *,
    skeleton_dir: Path | None = None,
) -> None:
    """Persist an (enriched) skeleton to the derived sidecar — the Node B write seam.

    Public wrapper over the two derived-table + ``skeleton.json`` writers so the deferred
    Node-B runner (``concept_skeleton_enrich``) re-writes the *same* sidecar Node A does,
    idempotently and via one code path (Enrichment-Layer Pattern). ``version`` comes from the
    skeleton's own ``graph_version`` so edges/presence rows and ``skeleton.json`` stay in sync.
    """
    from doc_assistant.config import CONCEPT_SKELETON_DIR

    root = skeleton_dir or CONCEPT_SKELETON_DIR
    version = str(skeleton.meta.get("graph_version", ""))
    _write_skeleton_rows(skeleton, presences, version)
    _write_skeleton_json(skeleton, root)


def load_skeleton(*, skeleton_dir: Path | None = None) -> ConceptSkeleton | None:
    """Read the ``skeleton.json`` sidecar back — the read half of :func:`write_skeleton`.

    Returns ``None`` when the artifact does not exist. **Absent is the normal first run, not an
    error**: ``skeleton.json`` is a regenerable sidecar and is gitignored, so a fresh clone has
    none until ``build_concept_skeleton --apply`` runs (Enrichment-Layer Pattern). Callers render
    an empty state and offer a rebuild; they must not treat ``None`` as a failure.

    A file that exists but cannot be read or parsed *is* an error — that means a corrupt or
    truncated artifact, which is not the same thing as "never built", and silently returning
    ``None`` would invite a rebuild that masks the real problem.
    """
    from doc_assistant.config import CONCEPT_SKELETON_DIR

    root = skeleton_dir or CONCEPT_SKELETON_DIR
    path = root / SKELETON_NAME
    if not path.is_file():
        log.info("skeleton_absent", path=str(path))
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"concept skeleton at {path} is unreadable") from e
    return skeleton_from_dict(data)


#: The provenance token Node B (the LLM relation/stance pass) stamps on an annotated edge. Named
#: here (not imported from ``concept_skeleton_enrich``, which imports *this* module) to keep the
#: stance-preservation seam free of a circular import.
_LLM_RELATION = "llm_relation"


def _load_existing_stance(
    skeleton_dir: Path | None,
) -> dict[tuple[str, str], tuple[tuple[tuple[str, str], ...], str | None]]:
    """Read the *prior* skeleton's Node-B stance, keyed by canonical concept-pair (E0.5b).

    Empty when there is no prior skeleton (first build) or it was never enriched (no edge carries
    a stance/relation). Read from the on-disk ``skeleton.json`` *before* this run overwrites it."""
    existing = load_skeleton(skeleton_dir=skeleton_dir)
    if existing is None:
        return {}
    return {
        (e.source_concept_id, e.target_concept_id): (e.stance_by_doc, e.relation)
        for e in existing.edges
        if e.stance_by_doc or e.relation
    }


def _reattach_stance(
    edges: list[SkeletonEdge],
    preserved: dict[tuple[str, str], tuple[tuple[tuple[str, str], ...], str | None]],
) -> list[SkeletonEdge]:
    """Restore preserved Node-B stance/relation onto freshly-recomputed structural edges (E0.5b).

    A plain (no-``--enrich``) rebuild recomputes structure only. Without this it would drop the
    expensive LLM stance/relation Node B produced — corpus-wide epistemics then goes dark (the
    G6-run footgun; ``scripts/CLAUDE.md``). Re-attach by canonical concept-pair: an edge whose pair
    still exists regains its stance, the ``llm_relation`` provenance token, and the weight that
    follows; a genuinely new edge (no prior stance) is unchanged; a vanished edge simply isn't in
    ``edges``. An ``--enrich`` pass re-derives every edge's annotation from scratch
    (``concept_skeleton_enrich.annotate_relations`` sets ``stance_by_doc=()`` on the ones it
    skips), so this preservation is transparent there and only protects the plain rebuild.

    Known bound: a stance entry for a document removed since the last enrich lingers until a real
    ``--enrich`` re-runs — preserving stale-but-mostly-right stance beats wiping all of it, and the
    refresh path (Ollama, RTX box, KI-4) is where the true correction happens."""
    if not preserved:
        return edges
    out: list[SkeletonEdge] = []
    for e in edges:
        saved = preserved.get((e.source_concept_id, e.target_concept_id))
        if saved is None:
            out.append(e)
            continue
        stance_by_doc, relation = saved
        prov = e.provenance | {_LLM_RELATION}
        out.append(
            replace(
                e,
                provenance=prov,
                relation=relation,
                stance_by_doc=stance_by_doc,
                weight=edge_weight(prov, e.n_cooccurrence_chunks, e.provenance_strength),
            )
        )
    return out


def build_concept_skeleton(
    *,
    apply: bool,
    force: bool = False,
    min_cooccurrence: int | None = None,
    seed: int | None = None,
    resolution: float = 1.0,
    presence_mode: str | None = None,
    document_ids: list[str] | None = None,
    concept_loader: Any = None,
    presence_loader: Any = None,
    doc_graph_loader: Any = None,
    doc_years_loader: Any = None,
    stance_loader: Any = None,
    written_loader: Any = None,
    broad_loader: Any = None,
    skeleton_dir: Path | None = None,
) -> SkeletonResult:
    """Build the deterministic concept skeleton (Node A) — **zero LLM calls**.

    Two-pass: load curated vocabulary → deterministic presence → chunk-level co-occurrence
    edges → citation / similarity provenance (annotate-never-create) → Louvain analysis →
    (if ``apply``) replace the derived sidecar tables + write ``skeleton.json``. A dry run
    (``apply=False``) computes + reports but writes nothing. Idempotent: same vocabulary +
    same corpus → byte-identical ``skeleton.json`` and identical rows. The curated
    ``concepts`` / ``concept_aliases`` are read-only here; only the derived tables are
    rebuilt. ``force`` is accepted for CLI/Node-B parity (Node A always rebuilds the derived
    tables on ``apply``). The ``*_loader`` seams are DI hooks for testing without a DB/Chroma.

    G3 (SPRINT-003): also loads ``Document.year`` and attaches it to ``skeleton.meta["doc_years"]``
    (once, at build time) so ``node_weights_for_epistemics`` can compare supporting- vs
    contradicting-document years for a contested node. A year-less corpus yields an empty map —
    ``direction`` stays ``contested``/``stable`` exactly as before this sprint (back-compat).

    E0.5b: a plain ``apply`` (Node A, no ``--enrich``) **preserves** any existing Node-B stance for
    edges that still exist (``_reattach_stance``) instead of wiping it — so an in-app rebuild
    (ADR-017 B1) does not silently darken corpus-wide epistemics. ``--enrich`` re-derives stance
    from scratch, so preservation is transparent there. ``stance_loader`` is the DI seam for tests.

    ADR-054: presence, and so every edge, degree and gap, counts a concept's **exact** forms
    (``concept_loader`` returns no others). The forms the user marked broad come from
    ``broad_loader`` (``{concept_id: [alias]}``) and are matched separately: the documents only a
    broad form reaches land on the node as ``broad_doc_ids``, beside ``doc_ids`` and never in them.
    With no form marked broad the result is identical to a build that knows nothing of breadth.

    ADR-059: by default (``presence_mode="every_form"``) an exact form also counts as its plural or
    possessive, as the extraction broke it, and as the short form a paper spells out for it. It is
    what the *Mentions* view counts. Broad forms are matched as written.

    ROADMAP 95: presence reads the documents' own text. What their reference lists name is matched
    by the same rule and kept apart, on the node, as ``reference_mentions``
    (:func:`split_reference_lists`); broad forms are looked for in the own text only.
    """
    from doc_assistant.config import (
        CONCEPT_SKELETON_DIR,
        CONCEPT_SKELETON_MIN_COOCCURRENCE,
        CONCEPT_SKELETON_PRESENCE_MODE,
        CONCEPT_SKELETON_SEED,
    )
    from doc_assistant.knowledge.written_forms import (
        cased_label,
        derive_written_forms,
        load_vocabulary,
        replace_written_forms,
        spelling_map,
    )

    min_cooc = CONCEPT_SKELETON_MIN_COOCCURRENCE if min_cooccurrence is None else min_cooccurrence
    seed_val = CONCEPT_SKELETON_SEED if seed is None else seed
    mode = CONCEPT_SKELETON_PRESENCE_MODE if presence_mode is None else presence_mode
    root = skeleton_dir or CONCEPT_SKELETON_DIR
    _ = force  # Node A always rebuilds the derived tables; force is reserved for Node B.

    load_c = concept_loader or load_concepts
    load_p = presence_loader or load_presence_inputs
    load_g = doc_graph_loader or load_doc_graphs
    load_y = doc_years_loader or load_doc_years

    concepts, aliases = load_c()
    # A test that injects its own vocabulary gets no broad forms unless it injects those too, so
    # it never reaches the database for them.
    if broad_loader is not None:
        broad = dict(broad_loader())
    elif concept_loader is None:
        broad = load_broad_forms()
    else:
        broad = {}
    chunk_texts = load_p(document_ids)
    read_marks = presence_loader is None  # a test that injects its text has no library to mark
    citation_pairs, doc_sim_pairs = load_g()
    doc_years = load_y()

    # ADR-053 decision 3: how the library writes each surface form, voted from these same chunks —
    # for the whole vocabulary, since definitions and the vocabulary search reach concepts off the
    # graph. A test that injects its own vocabulary derives over that, with no database.
    if written_loader is not None:
        written_forms = list(written_loader(chunk_texts))
    elif concept_loader is not None:
        written_forms = derive_written_forms(concepts, aliases, chunk_texts)
    else:
        vocabulary, vocabulary_aliases = load_vocabulary()
        written_forms = derive_written_forms(vocabulary, vocabulary_aliases, chunk_texts)
    spellings = spelling_map(written_forms)

    # One document at a time: its folded text, its split reference list and its matches are let go
    # before the next is read (KI-18).
    every_form = mode == PRESENCE_EVERY_FORM
    finder: PresenceFinder | None = None
    vocabulary_read: list[MentionConcept] = []
    if every_form:
        from doc_assistant.knowledge.mention_lookup import load_meanings

        # A test that injects its own vocabulary has no definitions in the database to read.
        meanings = load_meanings() if concept_loader is None else {}
        vocabulary_read = _every_form_vocabulary(concepts, aliases, spellings, meanings)
    else:
        finder = PresenceFinder(concepts, aliases, mode=mode, written=spellings)
    presences: list[ConceptPresence] = []
    cited: dict[str, list[tuple[str, int]]] = defaultdict(list)
    # ADR-054: the broad forms' documents, beside presence. Nothing below reads them except the
    # node fields, so edges, degree, communities and gaps rest on exact forms only.
    broad_finder = _BroadFinder(broad, written=spellings)
    for passages in by_document(chunk_texts):
        if finder is None:
            found_here, listed = _every_form_presence(vocabulary_read, passages)
            presences.extend(found_here)
            for cid, n in listed.items():
                cited[cid].append((passages[0][1], n))
            if not broad:
                continue
        # The finder above takes the list off by itself; the two below are given it apart.
        body_texts, list_texts = split_reference_lists(passages)
        if finder is not None:
            presences.extend(finder.find(body_texts))
            for p in finder.find(list_texts):
                cited[p.concept_id].append((p.document_id, p.n_mentions))
        if broad:
            broad_finder.read(body_texts)
    broad_found = broad_finder.found()
    presences.sort(key=presence_order)
    doc_index = _concept_doc_index(presences)

    edges = cooccurrence_edges(presences, min_cooccurrence=min_cooc)
    edges = add_citation_provenance(edges, citation_pairs, doc_index)
    edges = add_similarity_provenance(edges, doc_sim_pairs, doc_index)
    # E0.5b: this Node-A pass computes structure only and does NOT regenerate Node-B stance, so
    # preserve any existing stance for edges that still exist rather than silently wiping it (the
    # G6-run footgun). An --enrich pass overwrites it from scratch, so this is a no-op there.
    load_stance = stance_loader or _load_existing_stance
    edges = _reattach_stance(edges, load_stance(root))

    nodes = []
    for cid, label in concepts:
        exact_docs = doc_index.get(cid, set())
        per_form = broad_found.get(cid, {})
        # "Beside" means the documents presence does not already count: a broad form in a document
        # an exact form also occurs in adds nothing to say.
        beside = {form: docs - exact_docs for form, docs in per_form.items()}
        nodes.append(
            ConceptNode(
                id=cid,
                label=label,
                doc_ids=tuple(sorted(exact_docs)),
                degree=0,
                community=-1,
                written=cased_label(label, spellings.get((cid, label.strip().casefold()))),
                broad_doc_ids=tuple(sorted(set().union(*beside.values()))) if beside else (),
                broad_forms=tuple(
                    spellings.get((cid, form), form) for form in sorted(beside) if beside[form]
                ),
                reference_mentions=tuple(sorted(cited.get(cid, ()))),
            )
        )
    n_documents = len({p.document_id for p in presences})
    skeleton = analyze_skeleton(
        nodes,
        edges,
        seed=seed_val,
        resolution=resolution,
        meta_extra={
            "n_documents": n_documents,
            "min_cooccurrence": min_cooc,
            "doc_years": doc_years,
            # What each concept was counted through, so the view can tell when a form has been
            # added, removed or marked the other way since (not part of `graph_version`: that
            # fingerprints the result, and sidecars key their own staleness on it).
            "forms": forms_fingerprints(concepts, aliases, broad),
            "form_lists": forms_record(concepts, aliases, broad),
            # Which reading of the text this build counted. A graph without it counted what the
            # reference lists name as presence, and the view says so.
            "reference_lists_apart": True,
            # How presence was counted, and what was read: each document with the start of its
            # fingerprint, so the view can say which ones came or changed since.
            "presence": mode,
            "documents_read": load_document_marks()
            if document_ids is None and read_marks
            else None,
        },
    )

    provenance_counts: dict[str, int] = {token: 0 for token in PROVENANCE_SOURCES}
    for e in skeleton.edges:
        for token in e.provenance:
            provenance_counts[token] = provenance_counts.get(token, 0) + 1
    n_isolated = sum(1 for n in skeleton.nodes if n.degree == 0)

    if apply:
        version = str(skeleton.meta["graph_version"])
        _write_skeleton_rows(skeleton, presences, version)
        _write_skeleton_json(skeleton, root)
        # Only a full-corpus build may replace the library-wide written forms: a vote over some
        # documents would overwrite the vote over all of them.
        if document_ids is None:
            replace_written_forms(written_forms)

    return SkeletonResult(
        skeleton=skeleton,
        n_documents=n_documents,
        n_concepts=len(skeleton.nodes),
        n_edges=len(skeleton.edges),
        n_isolated=n_isolated,
        provenance_counts=provenance_counts,
        applied=apply,
        n_written_forms=len(written_forms),
        n_cased_forms=sum(1 for f in written_forms if f.cased),
        n_broad_concepts=sum(1 for n in skeleton.nodes if n.broad_doc_ids),
        n_broad_documents=sum(len(n.broad_doc_ids) for n in skeleton.nodes),
        n_reference_pairs=sum(len(n.reference_mentions) for n in skeleton.nodes),
        n_reference_only_pairs=sum(
            1 for n in skeleton.nodes for doc, _ in n.reference_mentions if doc not in n.doc_ids
        ),
    )
