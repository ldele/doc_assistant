"""The rewrite measurement (scripts/measure_rewrite.py): its pairs, its counts and its rule.

Pure helpers only: no pipeline, no model, no store.
"""

from __future__ import annotations

from typing import Any

import pytest
from scripts import measure_rewrite as mr


def _row(
    pair_id: str, *, carried: list[str], completed: bool | None, first: bool
) -> dict[str, Any]:
    return {
        "id": pair_id,
        "arm": "current",
        "family": "unrelated" if completed is None else "followup",
        "carried": carried,
        "completed": completed,
        "first": first,
    }


def test_the_pairs_are_twelve_and_twelve_and_the_records_ones() -> None:
    families = [p["family"] for p in mr.load_pairs()]
    assert [families.count(f) for f in mr.FAMILIES] == [12, 12, 6]


def test_no_pair_scores_on_its_question_as_typed() -> None:
    """A term the typed question already holds would count nothing, or count for nothing."""
    for pair in mr.load_pairs():
        result = mr.score(pair, pair["q2"])
        assert (result["carried"], bool(result["completed"])) == ([], False), pair["id"]
        terms = pair.get("carried") or pair["completes"]
        assert mr.holds(pair["q2"], terms) != terms, pair["id"]


def test_the_last_subject_in_a_new_question_is_carried_over() -> None:
    pair = {"q2": "How does ColBERT score a passage?", "carried": ["transformer", "passage"]}
    mixed = mr.score(pair, "How does ColBERT score a passage in the Transformer?")
    assert mixed == {"carried": ["transformer"], "completed": None, "changed": True}
    assert mr.score(pair, "How does ColBERT rank a passage?")["carried"] == []


def test_a_term_is_matched_at_the_start_of_a_word() -> None:
    assert mr.holds("Two biases of judges", ["bias", "judge", "rag"]) == ["bias", "judge"]
    assert mr.holds("the storage of fragments", ["rag"]) == []


@pytest.mark.parametrize(
    ("question", "alone"),
    [
        ("How does ColBERT score a passage?", True),
        ("What is MT-Bench?", True),
        ("Does it need relevance labels?", False),
        ("And with BERT?", False),
        ("What about Mandarin?", False),
        ("How do the authors evaluate GPT-4?", False),
        ("What is the minimum description length principle?", False),  # names nothing it can see
    ],
)
def test_the_rule_keeps_only_a_question_that_names_its_subject(question: str, alone: bool) -> None:
    assert mr.stands_alone(question) is alone


def test_a_pair_counts_once_and_says_whether_every_run_agreed() -> None:
    rows = [
        _row("u1", carried=["x"], completed=None, first=False),
        _row("u1", carried=[], completed=None, first=True),
        _row("u2", carried=[], completed=None, first=True),
        _row("u2", carried=[], completed=None, first=True),
        _row("f1", carried=[], completed=True, first=True),
        _row("f1", carried=[], completed=False, first=True),
    ]
    counts = mr.tally(rows)
    new, leaning = counts[("current", "unrelated")], counts[("current", "followup")]
    assert (new["carried_any"], new["carried_runs"], new["first_every"]) == (1, 1, 1)
    assert (leaning["completed_every"], leaning["completed_runs"]) == (0, 1)
    assert "| unrelated | current | 1 of 2, 1 of 4 | - | 1 of 2, 3 of 4 |" in mr.report(rows)


def test_a_records_answers_text_is_left_out_but_its_question_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Found:
        text = "28 documents. No passage was read."

    monkeypatch.setattr(
        "doc_assistant.answer.record_lookups.answer_record_question", lambda _q: Found()
    )
    pair = {"id": "r", "q1": "How many documents?", "q2": "What is GPipe?"}
    kept = mr.history_of(pair, keep_records_text=True)
    assert [m["content"] for m in kept] == ["How many documents?", Found.text]
    assert mr.history_of(pair, keep_records_text=False) == [
        {"role": "user", "content": "How many documents?"}
    ]
