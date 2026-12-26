"""The *in my library?* measurement (scripts/measure_in_library.py): its questions and counts.

Pure helpers only: no pipeline, no model, no store.
"""

from __future__ import annotations

from collections import Counter

import pytest
from scripts import measure_in_library as mil


def test_the_questions_and_their_halves_are_the_registered_ones() -> None:
    questions = mil.load_questions()
    assert Counter(q["truth"] for q in questions) == {"present": 60, "partly": 40, "absent": 40}
    by_kind = Counter((q["group"], q["kind"], q["half"]) for q in questions)
    for (group, kind, half), n in by_kind.items():
        other = "test" if half == "choose" else "choose"
        assert by_kind[(group, kind, other)] == n, f"{group}, {kind}: the halves differ"


@pytest.mark.parametrize(
    ("truth", "outcome", "wrong"),
    [
        ("present", "not_found", True),
        ("partly", "not_found", True),
        ("absent", "found", True),
        ("present", "little", False),
        ("absent", "little", False),
    ],
)
def test_the_two_errors(truth: str, outcome: str, wrong: bool) -> None:
    assert mil.is_wrong(truth, outcome) is wrong


def test_no_error_seen_is_not_no_error_possible() -> None:
    low, high = mil.wilson(0, 30)
    assert low == 0.0 and high == pytest.approx(0.1135, abs=1e-3)
    assert mil.wilson(0, 0) == (0.0, 1.0)


def test_a_small_library_holds_the_paper_that_answers() -> None:
    papers = {f"p{i}": f"h{i}" for i in range(8)}
    questions = [
        {"id": "a", "truth": "present", "evidence": "p3, page 2"},
        {"id": "b", "truth": "absent", "evidence": ""},
        {"id": "c", "truth": "partly", "evidence": "p1"},
    ]
    got = mil.small_library(questions, papers, 5)
    assert set(got) == {"a", "b"}
    assert "h3" in got["a"] and all(len(set(v)) == 5 for v in got.values())
    assert got == mil.small_library(questions, papers, 5), "the draw is seeded"
