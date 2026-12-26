"""The written-citation measurement (scripts/measure_written_citations.py): what each rule reads,
what it leaves alone, and that the readings kept beside the answers are of sentences it moves.

Recorded text only: no pipeline, no model, no store.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from scripts import measure_written_citations as mw


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ('[source n="4"]\nWe use the same procedure.', [4]),
        ('[source n="2" file="bge.pdf"]: The task is presented with test queries.', [2]),
        ('described in <source n="7" file="pointer.pdf> is an LSTM', [7]),
        ('which is mentioned in source n="7" file="resnet.pdf":', [7]),
        # A model that put a section where the number goes named no passage.
        ('see <source n="6.2 Predictions from L(N)">', []),
        ("According to Source 6: paper.pdf, it does.", []),
        ("It does [3].", []),
    ],
)
def test_the_tag_rule_reads_the_prompts_own_tag_only(text: str, numbers: list[int]) -> None:
    assert mw.numbers_in_words(text, "tag") == numbers


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("According to Source 6: paper.pdf, it does.", [6]),
        ("- **Source 1** describes the second stage.", [1]),
        ("Sources 2, 4 and 5 agree.", [2, 4, 5]),
        ("Source 2 and Source 3 agree.", [2, 3]),
        # A section and a range name no passage in particular; open source is not one.
        ("Source 4.1 further clarifies that.", []),
        ("(Sources 1\u201310) describes the library.", []),
        ("It ships as open source 3 years later.", []),
        ("Source 112 is not a passage.", []),
    ],
)
def test_the_words_rule_reads_source_and_a_number(text: str, numbers: list[int]) -> None:
    assert mw.numbers_in_words(text, "words") == numbers


def test_a_sentence_that_already_cites_does_not_move() -> None:
    answers = [mw.Answer("a", "1", "plain", "In Source 3, [3] states it. Source 4 states it too.")]
    assert [m.numbers for m in mw.moved_sentences(answers, "both")] == [[4]]


def test_the_verdict_counts_a_written_number_only_when_the_passage_exists() -> None:
    assert mw.verdict('[source n="4"] It does.') == "unresolved"
    assert mw.verdict('[source n="4"] It does.', "tag") == "cited"
    assert mw.verdict('[source n="44"] It does.', "tag") == "unresolved"
    assert mw.verdict("Source 4 says it does.", "tag") == "uncited"
    assert mw.verdict("Source 4 says it does.", "both") == "cited"


def test_every_reading_kept_is_of_a_sentence_the_rules_move() -> None:
    rows: list[dict[str, Any]] = json.loads(
        (mw.FOLDER / "readings_2026-12-24.json").read_text(encoding="utf-8")
    )
    assert all(mw.numbers_in_words(r["text"], "both") == r["numbers"] for r in rows)
    # The sentences of the repository's own answers are read in full: none moves unread.
    read = {(r["answers"], r["answer"], r["text"]) for r in rows}
    moved = mw.moved_sentences(mw.recorded_answers(), "both")
    assert moved
    assert all((m.origin, m.name, m.text) in read for m in moved)


def test_no_more_than_sixty_answers_are_asked_for(tmp_path: Any) -> None:
    with pytest.raises(SystemExit, match="60 at most"):
        mw.collect([f"model-{i}" for i in range(6)], tmp_path / "answers.json")
