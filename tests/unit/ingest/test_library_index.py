"""`LibraryIndex` finds what comparing a reference with every document finds, and no more."""

from __future__ import annotations

import random
from difflib import SequenceMatcher

from doc_assistant.ingest import citations as c


def _by_hand(p: c.ParsedCitation, rows: list[c.LibraryCandidate]) -> str | None:
    """The three rules as they were written before the index: every document, one by one."""
    if p.doi:
        for r in rows:
            if r.doi and r.doi.strip().lower() == p.doi.strip().lower():
                return r.id

    def credible(r: c.LibraryCandidate) -> bool:
        return c.resolution_is_credible(
            parsed_title=p.title, parsed_doi=p.doi, library_title=r.title, library_doi=r.doi
        )

    surname = c._first_author_surname(p.authors)
    if surname and p.year is not None:
        for r in rows:
            if r.year == p.year and c._first_author_surname(r.authors) == surname and credible(r):
                return r.id
    if not p.title or len(p.title) < 10:
        return None
    best, best_score = None, 0.0
    for r in rows:
        a, b = c._normalize_for_match(p.title), c._normalize_for_match(r.title or "")
        score = SequenceMatcher(None, a, b).ratio() if a and b else 0.0
        if score > best_score:
            best, best_score = r, score
    if best is not None and best_score >= c.FUZZY_TITLE_THRESHOLD and credible(best):
        return best.id
    return None


def test_the_index_answers_as_comparing_with_every_document_does() -> None:
    rng = random.Random(7)
    words = [
        "attention",
        "neural",
        "network",
        "networks",
        "learning",
        "deep",
        "recurrent",
        "of",
        "for",
        "the",
        "a",
        "with",
        "memory",
        "sequence",
        "models",
        "translation",
        "graph",
        "réseau",
        "optimisation",
        "bidirectional",
        "relational",
        "visual",
        "electroencephalography",
        "neurotransmission",
    ]

    def title() -> str:
        return " ".join(rng.choice(words) for _ in range(rng.choice((1, 2, 3, 5, 8, 12))))

    def near(t: str) -> str:
        parts = t.split()
        change = rng.randrange(5)
        if change == 0:
            parts[rng.randrange(len(parts))] = rng.choice(words)
        elif change == 1:
            parts = parts[: max(1, len(parts) - 2)]
        elif change == 2:
            parts += [rng.choice(words) for _ in range(6)]
        elif change == 3:
            return t[2:-1]  # cut inside its first and last words
        return " ".join(parts)

    rows = [
        c.LibraryCandidate(
            id=str(i),
            title=title() if rng.random() < 0.95 else None,
            authors=rng.choice(("Smith, J.", "Doe, A.", None)),
            year=rng.choice((2019, 2020, None)),
            doi=f"10.1/{i % 60}" if rng.random() < 0.3 else None,
        )
        for i in range(150)
    ]
    index = c.LibraryIndex(rows)
    found = 0
    for _ in range(600):
        p = c.ParsedCitation(
            raw_text="",
            title=near(rng.choice(rows).title or "x") if rng.random() < 0.9 else None,
            authors=rng.choice(("Smith, J.", None)),
            year=rng.choice((2019, None)),
            doi=f"10.1/{rng.randrange(400)}" if rng.random() < 0.2 else None,
        )
        want = _by_hand(p, rows)
        assert c.match_to_library(p, candidates=index) == want, p
        one = c.LibraryIndex([rng.choice(rows)] if want is None else [rows[int(want)]])
        if c.match_to_library(p, candidates=one) is not None:
            assert one.can_name(p.title, p.doi), p
        found += want is not None
    assert 100 < found < 600  # the cases do exercise both answers


def test_an_empty_library_matches_nothing() -> None:
    p = c.ParsedCitation(raw_text="", title="Attention is all you need", doi="10.1/x")
    assert c.match_to_library(p, candidates=[]) is None
