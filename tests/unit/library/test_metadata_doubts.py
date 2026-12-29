"""Guard tests for `library.metadata_doubts`: what is stored as the authors, and is not names."""

from __future__ import annotations

import pytest

from doc_assistant.library.metadata_doubts import authors_doubt


@pytest.mark.parametrize(
    "authors",
    [
        "Ada Quinn",
        "Martijn P. van den Heuvel , Edward T. Bullmore , Olaf Sporns",
        "Shaokai Ye 1 , Jessy Lauer 1,2 , & Mackenzie Weygandt Mathis",
        "S Bauer, N Kilbertus, IS Kohane, OF Berg",  # initials that spell a word
        "ABHIRAM BELLUR, ADA QUINN",
        "Kitchener, Hashem, Wahba",
        "Lucía Gómez-López und J\u00f6rg M\u00fcller",
    ],
)
def test_names_are_left_alone(authors: str) -> None:
    assert authors_doubt(authors, "On the rings of trees") is None


@pytest.mark.parametrize(
    ("authors", "said"),
    [
        ("PART I. DISCUSSION OF EXPERIMENTAL RESULTS", "not names?"),
        ("However, ideas from these techniques are unexplored for programs", "not names?"),
        ("Additional Key Words: Segmentation, Selective State Space", "not names?"),
        ("Prepared under the supervision of Prof. Ada Quinn.", "not names?"),
        ("Nobel Lecture, December 12, 1906", "more than names?"),
        ("Ring Journal 2009, 9:9 doi:10.1186/1471-9", "more than names?"),
        ("Ada Quinn, Spanish National Research Council, Spain", "more than names?"),
        ("On the rings of trees and their age", "the title, not names?"),
        ("Quinn, A. 2020. On the rings of trees and their age. In Rings", "the title, not names?"),
    ],
)
def test_what_is_no_list_of_names_is_said(authors: str, said: str) -> None:
    assert authors_doubt(authors, "On the rings of trees and their age") == said


def test_a_short_title_is_not_taken_for_the_authors() -> None:
    assert authors_doubt("Ada Quinn", "Ada Quinn") is None
