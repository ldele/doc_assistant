"""The word index only saves work: it must never hide a mention (KI-18).

Each reader that asks it is compared here with the plain way of doing the same thing, every form on
every passage and every pair of documents, on passages made to be awkward: letters outside ASCII
that fold to ASCII, words joined by a dash or a line break, forms inside other words.
"""

from __future__ import annotations

import random
import re
import sys
from collections import Counter, defaultdict

import pytest

from doc_assistant.knowledge.concept_skeleton import (
    ConceptPresence,
    SkeletonEdge,
    add_citation_provenance,
    form_matcher,
    form_source,
    match_broad_presence,
    match_presence,
    surface_forms,
    tidy_spelling,
)
from doc_assistant.knowledge.definitions import document_sentences, find_passages, find_usages
from doc_assistant.knowledge.form_index import ODD_CHARACTERS, FormIndex
from doc_assistant.knowledge.written_forms import derive_written_forms

KELVIN = chr(0x212A)
LONG_S = chr(0x017F)
FI = chr(0xFB01)

CONCEPTS = [
    ("c1", "k-means"),
    ("c2", "dense passage retrieval"),
    ("c3", "retrieval"),
    ("c4", "Cre"),
    ("c5", "gpt-4"),
    ("c6", "C++"),
    ("c7", "first"),
    ("c8", "stra" + chr(0xDF) + "e"),
    ("c9", chr(0x3B1) + "-" + chr(0x3B2)),  # Greek only: no word to file it under
]
ALIASES = {"c2": ["DPR", "passage retrieval"], "c4": ["Cre recombinase"], "c7": ["signal"]}
WORDS = [
    *("K-means", "k means", f"{KELVIN}-means", "kmeans", "the", "The", "retrieval", "Retrieval"),
    *("dense passage", "dense\npassage", "dense-passage", "passage retrieval", "DPR", "dprs"),
    *("Cre", "CRE", "cre", "Cre recombinase", "concrete", "GPT-4", "GPT-4o", "C++", "C"),
    *(f"{LONG_S}ignal", "signal", f"{FI}rst", "first", "stra" + chr(0xDF) + "e", "strasse"),
    *(chr(0x3B1) + "-" + chr(0x3B2), "caf" + chr(0xE9), "is a", "we call", "shows", "of", "2015"),
]


def _library(seed: int, documents: int = 6) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    rows = []
    for d in range(documents):
        for p in range(rng.randint(1, 12)):
            sentences = [
                "We " + " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 14))) + "."
                for _ in range(rng.randint(1, 5))
            ]
            rows.append((f"d{d}:p{p}", f"d{d}", " ".join(sentences)))
    rng.shuffle(rows)
    return rows


def test_the_odd_characters_are_the_ones_python_folds_to_ascii() -> None:
    ascii_word = re.compile("[a-z0-9]", re.IGNORECASE)
    odd = {
        c
        for c in map(chr, range(128, sys.maxunicode + 1))
        if re.search("[a-z0-9]", c.casefold()) or ascii_word.match(c)
    }
    assert odd == ODD_CHARACTERS


@pytest.mark.parametrize("seed", range(5))
def test_every_form_that_matches_a_passage_is_a_candidate(seed: int) -> None:
    forms = [f for cid, label in CONCEPTS for f in surface_forms(label, ALIASES.get(cid, []))]
    index = FormIndex(forms)
    asked = 0
    for _key, _doc, text in _library(seed):
        low = text.casefold()
        candidates = index.candidates(text, low)
        asked += len(candidates)
        found = {i for i, form in enumerate(forms) if form_matcher(form).search(text, low)}
        assert found <= set(candidates)
        assert list(candidates) == sorted(set(candidates))


def test_a_passage_is_asked_only_about_the_words_it_holds() -> None:
    index = FormIndex(["dense passage retrieval", "retrieval", "neuron", None])
    text = "Retrieval of a passage"
    assert list(index.candidates(text, text.casefold())) == [1, 3]  # None is always a candidate
    assert list(index.candidates("", "")) == [3]


def test_a_mention_written_with_a_kelvin_sign_is_still_found() -> None:
    chunks = [("d:p0", "d", f"The {KELVIN}-means step comes {FI}rst.")]
    assert {p.concept_id for p in match_presence(CONCEPTS, {}, chunks)} == {"c1", "c7"}


def test_a_case_blind_match_on_a_dotless_i_is_still_found() -> None:
    """A case-blind pattern takes a dotless i for an i; case folding does not. So the one use of
    the form here is under no word of the folded text, which holds it only inside a longer word."""
    text = f"We saw the listers beside the l{chr(0x131)}ster."
    written = derive_written_forms([("c", "lister")], {}, [("d:p0", "d", text)])
    assert [(w.form, w.uses) for w in written] == [("lister", 1)]


# --------------------------------------------------------------------------- #
# The readers, against the plain way
# --------------------------------------------------------------------------- #


def _plain_presence(
    chunks: list[tuple[str, str, str]], written: dict[tuple[str, str], str]
) -> list[ConceptPresence]:
    hits: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for cid, label in CONCEPTS:
        for form in surface_forms(label, ALIASES.get(cid, [])):
            matcher = form_matcher(form, written.get((cid, form)))
            for key, doc, text in chunks:
                if n := matcher.count(text, text.casefold()):
                    hits[(cid, doc)][key] += n
    return [
        ConceptPresence(cid, doc, tuple(sorted(per_chunk)), sum(per_chunk.values()))
        for (cid, doc), per_chunk in sorted(hits.items())
    ]


@pytest.mark.parametrize("seed", range(5))
def test_presence_is_what_every_form_on_every_passage_gives(seed: int) -> None:
    chunks = _library(seed)
    written = {("c4", "cre"): "Cre", ("c2", "dpr"): "DPR"}
    expected = _plain_presence(chunks, written)
    assert expected
    assert match_presence(CONCEPTS, ALIASES, chunks, written=written) == expected

    broad = {"c3": ["retrieval", "passage"], "c4": ["cre"], "c1": ["never written"]}
    plain: dict[str, dict[str, set[str]]] = {}
    for cid, forms in broad.items():
        for form in forms:
            matcher = form_matcher(form, written.get((cid, form)))
            docs = {d for _k, d, text in chunks if matcher.search(text, text.casefold())}
            if docs:
                plain.setdefault(cid, {})[form] = docs
    assert match_broad_presence(broad, chunks, written=written) == plain


@pytest.mark.parametrize("seed", range(5))
def test_written_forms_are_what_every_form_on_every_sentence_gives(seed: int) -> None:
    chunks = _library(seed)
    got = {
        (f.concept_id, f.form): (list(f.variants.items()), list(f.votes.items()), f.documents)
        for f in derive_written_forms(CONCEPTS, ALIASES, chunks)
    }
    expected = {}
    for cid, label in CONCEPTS:
        for form in surface_forms(label, ALIASES.get(cid, [])):
            pattern = re.compile(
                rf"(?<![A-Za-z0-9]){form_source(form)}(?![A-Za-z0-9])", re.IGNORECASE
            )
            variants: Counter[str] = Counter()
            votes: Counter[str] = Counter()
            for spans in document_sentences(chunks).values():
                uses = Counter(
                    tidy_spelling(m[0])
                    for _key, span, _low in spans
                    for m in pattern.finditer(span)
                    if re.search(r"[A-Za-z0-9]", span[: m.start()])
                )
                if uses:
                    variants.update(uses)
                    top = max(uses.values())
                    votes[
                        min((s for s in uses if uses[s] == top), key=lambda s: (s != s.lower(), s))
                    ] += 1
            if votes:
                expected[(cid, form)] = (
                    variants.most_common(),
                    votes.most_common(),
                    votes.total(),
                )
    assert expected
    assert got == expected


@pytest.mark.parametrize("seed", range(5))
def test_the_definition_scan_is_the_same_with_one_concept_or_all(seed: int) -> None:
    """One concept alone reads the same passages as the whole vocabulary at once."""
    chunks = _library(seed)
    sentences = document_sentences(chunks)
    together, uses = find_passages(CONCEPTS, chunks), find_usages(CONCEPTS, chunks)
    assert uses
    for cid, label in CONCEPTS:
        assert find_passages([(cid, label)], chunks).get(cid) == together.get(cid)
        matcher = form_matcher(label.casefold())
        mentions = Counter(
            doc
            for doc, spans in sentences.items()
            for _k, s, low in spans
            if matcher.search(s, low)
        )
        for use in uses.get(cid, []):
            assert use.doc_mentions == mentions[use.document_id]


def test_provenance_counts_the_linked_pairs_a_double_loop_finds() -> None:
    rng = random.Random(4)
    docs = [f"d{i}" for i in range(30)]
    pairs = [(rng.choice(docs), rng.choice(docs)) for _ in range(60)]  # some twice, some to itself
    where = {c: set(rng.sample(docs, rng.randint(0, 20))) for c in "abcde"}
    edges = [
        SkeletonEdge(a, b, frozenset({"cooccurrence"}), 1.0, 2) for a in "abcde" for b in "abcde"
    ]
    linked = set(pairs) | {(b, a) for a, b in pairs}
    for edge in add_citation_provenance(edges, pairs, where):
        possible = [
            (x, y)
            for x in where[edge.source_concept_id]
            for y in where[edge.target_concept_id]
            if x != y
        ]
        hit = sum(pair in linked for pair in possible)
        strength = round(hit / len(possible), 6) if hit else None
        assert dict(edge.provenance_strength).get("citation") == strength
        assert ("citation" in edge.provenance) == bool(hit)
