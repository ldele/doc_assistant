"""The abstract read from extracted text (interface review item 13).

The rule must give the abstract or nothing: text from a publisher's box under the word *Abstract*
is worse than none. Each case is a layout met in the public papers, reworded.
"""

from __future__ import annotations

import pytest

from doc_assistant.library.abstract import MAX_CHARS, find_abstract

_A = (
    "We study how small libraries answer questions over their own papers, and we measure how "
    "often a cited passage backs the sentence that cites it across three separate collections."
)
_B = (
    "Our results show that most sentences are backed, that the rest cluster in long answers, "
    "and that a second reading of the same passage repairs about half of them."
)


def _text(markdown: str) -> list[str]:
    return [p.text for p in find_abstract(markdown).parts]


@pytest.mark.parametrize(
    "label",
    [
        "## **Abstract**\n\n",
        "**Abstract** ",
        "_Abstract_ \u2014 ",
        "ABSTRACT\n",
        "**A B S T R A C T**\n",
    ],
)
def test_the_label_in_the_ways_papers_print_it(label: str) -> None:
    md = f"<!-- page:1 -->\n# A title\nA. Author\n{label}{_A}\n\n## **1 Introduction**\nBody.\n"
    assert _text(md) == [_A]


def test_an_abstract_all_in_bold_ends_where_the_bold_does() -> None:
    body = f"The body starts with no heading. {_B}"
    assert _text(f"# T\n**Abstract: {_A}**\n\n{body}\n") == [_A]
    assert _text(f"# T\n**Abstract: With** N **groups. {_A}**\n\n{body}\n") == [
        f"With N groups. {_A}"
    ]


def test_paragraphs_stay_apart_and_keywords_end_it() -> None:
    assert _text(f"# Abstract\n{_A}\n\n{_B}\n\n**Keywords:** libraries, citations\n") == [_A, _B]


def test_a_structured_abstract_keeps_its_labels() -> None:
    md = (
        f"## Abstract\n**Background** {_A}\n**Methods** {_B}\n\n**Keywords** a, b\n"
        "## **Background**\nBody.\n"
    )
    assert [(p.label, p.text) for p in find_abstract(md).parts] == [
        ("Background", _A),
        ("Methods", _B),
    ]


def test_labels_on_their_own_line_take_the_next_paragraph() -> None:
    md = f"## Abstract\n## **Objective**\n{_A}\n## **Results**\n{_B}\n## **Introduction**\nBody.\n"
    assert [(p.label, p.text) for p in find_abstract(md).parts] == [
        ("Objective", _A),
        ("Results", _B),
    ]


def test_boxes_between_the_label_and_the_text_are_skipped() -> None:
    md = (
        "## **Abstract**\n## OPEN ACCESS\n**Citation:** Author A (2026) A title.\n"
        "**Received:** March 20, 2026\n**Copyright:** \u00a9 2026 Author. Under the terms of\n"
        f"{_A}\nA Journal | https://doi.org/10.1/x October 1, 2026\n1 / 20\n<!-- page:2 -->\n"
        "License, which permits unrestricted use.\n**Funding:** None.\n## **Introduction**\nB.\n"
    )
    assert _text(md) == [_A]


def test_labelled_parts_go_on_over_the_page() -> None:
    md = (
        f"## Abstract\n**Methods** {_A}\n*Correspondence: a@b.org\n"
        "> \u00a9 The Author(s) 2026. **Open Access** This article is licensed.\n<!-- page:2 -->\n"
        f"**Conclusion** {_B}\n**Keywords** a\n"
    )
    assert [p.label for p in find_abstract(md).parts] == ["Methods", "Conclusion"]


def test_an_open_sentence_goes_on_over_the_page_when_no_box_is_open() -> None:
    md = f"## Abstract\n{_A[:-1]},\n<!-- page:2 -->\nand in a fourth one.\n## 1 Introduction\n"
    found = find_abstract(md)
    assert found.parts[0].text.endswith("collections, and in a fourth one.")
    assert not found.parts[0].cut


def test_a_sentence_that_could_go_on_in_two_places_is_cut_not_completed() -> None:
    md = (
        f"## Abstract\n**Data availability:** The data may only\n{_A[:-1]},\n<!-- page:2 -->\n"
        "be asked for in writing.\n## 1 Introduction\n"
    )
    (part,) = find_abstract(md).parts
    assert part.cut
    assert "in writing" not in part.text


@pytest.mark.parametrize(
    "md",
    [
        "",
        f"# A title\n{_A}\n## 1 Introduction\n",
        f"# A title\nAbstract concepts are hard to teach. {_A}\n## 1 Introduction\n",
        "## Abstract\nToo short.\n## 1 Introduction\n",
        f"## Abstract\n{_A}\n{_B}\nand it never ends",
        "## Abstract\n" + f"{_A}\n" * 2 + "**Keywords** a\n",
        "## Abstract\n" + ("x" * 90 + ".\n") * (MAX_CHARS // 90 + 2) + "**Keywords** a\n",
    ],
    ids=[
        "empty",
        "no label",
        "the word in a sentence",
        "stray label",
        "no end",
        "read twice",
        "the body",
    ],
)
def test_nothing_rather_than_a_guess(md: str) -> None:
    assert find_abstract(md).state == "none"


def test_markdown_marks_are_taken_off_and_words_kept() -> None:
    md = (
        "**Abstract** We introduce **C-Pack** , a _set_ of `tools` [here](http://x). "
        f"{_A}[1]\n**Keywords** a\n"
    )
    assert _text(md) == [f"We introduce C-Pack, a set of tools here. {_A}"]


def test_a_stamp_under_a_finished_abstract_is_left_out() -> None:
    assert _text(f"## Abstract\n{_A}\nREP-68-2927\n## 1 Introduction\n") == [_A]
