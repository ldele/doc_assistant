"""A passage shown or saved with an answer ends where a sentence ends, never inside a word."""

from __future__ import annotations

from doc_assistant.chat_controller.helpers import passage_excerpt

SENTENCE = "The model attends to every position at once. "  # 45 characters


def test_a_passage_that_fits_is_returned_whole() -> None:
    assert passage_excerpt("  Short passage, no full stop  ", 100) == "Short passage, no full stop"


def test_a_long_passage_ends_at_the_last_sentence_that_fits() -> None:
    text = SENTENCE * 10
    out = passage_excerpt(text, 100)
    assert out == (SENTENCE * 2).rstrip()
    assert out.endswith("once.")


def test_abbreviations_and_figure_numbers_do_not_end_a_sentence() -> None:
    first = (
        "Results follow Smith et al. Their method, e.g. the second one, is shown in Fig. 3 here"
    )
    text = first + " and so on. " + "More words follow after that point. " * 5
    out = passage_excerpt(text, len(first) + 12)
    assert out == first + " and so on."


def test_a_paragraph_break_is_an_end() -> None:
    text = "a" * 70 + " heading line without a stop\n\nNext paragraph " + "b" * 200
    out = passage_excerpt(text, 160)
    assert out == "a" * 70 + " heading line without a stop"


def test_without_a_sentence_end_it_stops_at_a_whole_word_with_an_ellipsis() -> None:
    text = "word " * 100
    out = passage_excerpt(text, 52)
    assert out.endswith("word\u2026")
    assert " wor\u2026" not in out
    assert len(out) <= 53


def test_a_sentence_end_too_early_is_not_used() -> None:
    text = "Short. " + "then a very long clause without any stop at all " * 10
    out = passage_excerpt(text, 200)
    assert out.endswith("\u2026")
    assert len(out) > 100


def test_a_closing_quote_stays_with_its_sentence() -> None:
    text = 'He wrote "attention is all you need." ' + "Another sentence here. " * 20
    out = passage_excerpt(text, 60)
    assert out == 'He wrote "attention is all you need." Another sentence here.'
