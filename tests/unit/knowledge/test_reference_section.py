"""The reference list is cut and what follows it is kept (KI-59, ROADMAP 95)."""

from __future__ import annotations

from itertools import pairwise

import pytest

from doc_assistant.ingest import citations
from doc_assistant.knowledge import reference_section
from doc_assistant.knowledge.reference_section import (
    body_spans,
    is_entry,
    passage_pieces,
    reference_spans,
)

BODY = (
    "## Results\n\n" + "The network settles into one of two states after training. " * 40 + "\n\n"
)
ENTRIES = (
    "- Smith, J., and Doe, A. (2019). Sleep and memory in mice. Neuron 12, 3-9.\n\n"
    "- Kalchbrenner, N. and Blunsom, P. Recurrent translation models. In EMNLP, 2013.\n\n"
    "- Zhu Y, Li Q. Attention in the wild. Nature. 2021;5:1-9.\n\n"
)
LIST = "## **References**\n\n" + ENTRIES
APPENDIX = "## A Training details\n\nWe trained every model for ten epochs on one machine.\n\n"


def kept(text: str) -> str:
    return "".join(text[a:b] for a, b in body_spans(text))


def test_an_appendix_after_the_list_is_kept() -> None:
    assert kept(BODY + LIST + APPENDIX) == BODY + APPENDIX


@pytest.mark.parametrize(
    "title",
    ["Acknowledgements", "Author contributions", "Declaration of competing interest", "Funding",
     "Data and code availability", "Publisher's note", "Index", "Methods References"],
)  # fmt: skip
def test_back_matter_after_the_list_goes_with_it(title: str) -> None:
    text = f"{BODY}{LIST}## **{title}**\n\nWe thank everyone.\n\n{APPENDIX}"
    assert kept(text) == BODY + APPENDIX


def test_a_methods_section_is_not_taken_for_back_matter() -> None:
    text = f"{BODY}{LIST}## Index construction\n\nWe build the index offline.\n"
    assert "We build the index offline." in kept(text)


def test_the_rest_of_the_list_is_cut_from_under_another_heading() -> None:
    # A two-column page: the conclusion's heading is read between two halves of the list.
    text = f"{BODY}{LIST}## Conclusion\n\nThe model generalises to new tasks.\n\n{ENTRIES}"
    out = kept(text)
    assert "The model generalises to new tasks." in out
    assert "Blunsom" not in out


def test_two_entries_in_a_content_section_are_not_a_list() -> None:
    two = "\n\n".join(ENTRIES.split("\n\n")[:2])
    assert "Blunsom" in kept(f"{BODY}{LIST}## Further reading\n\n{two}\n")


def test_a_page_number_read_as_a_heading_does_not_end_the_list() -> None:
    for mark in ("## _ll_", "## 312"):
        assert kept(f"{BODY}{LIST}{mark}\n\nMcNaughton cont., Hippocampus 4.\n") == BODY


def test_a_caption_after_the_list_ends_it() -> None:
    caption = "**Figure 9. Two models of short-term memory** The left one is ours.\n"
    assert kept(BODY + LIST + caption) == BODY + caption


def test_an_entry_that_names_a_figure_does_not_end_the_list() -> None:
    entry = "- Tufte, E. (1983). Figure 3 and other lies. Graphics Press.\n"
    assert kept(BODY + LIST + entry) == BODY


def test_a_list_in_the_first_half_is_cut_when_it_reads_as_one() -> None:
    text = "## Intro\n\nShort paper.\n\n" + LIST + APPENDIX * 40
    assert "Blunsom" not in kept(text)
    assert kept(text).count("ten epochs") == 40


def test_a_references_section_in_the_first_half_that_is_prose_stays() -> None:
    text = "## References\n\nWe discuss how references work.\n\n" + BODY
    assert reference_spans(text) == []


@pytest.mark.parametrize(
    "heading", ["## References Cited.", "References", "**Bibliography**", "## 7. References"]
)
def test_the_heading_spellings(heading: str) -> None:
    assert "Blunsom" not in kept(f"{BODY}{heading}\n\n{ENTRIES}")


def test_no_list_and_no_text() -> None:
    assert body_spans(BODY) == [(0, len(BODY))]
    assert body_spans("") == []


def test_the_spans_are_ordered_and_apart() -> None:
    text = f"{BODY}{LIST}{APPENDIX}{ENTRIES}{APPENDIX}## Funding\n\nNone.\n"
    spans = reference_spans(text)
    assert len(spans) == 3
    assert all(a < b for a, b in spans)
    assert all(left[1] < right[0] for left, right in pairwise(spans))


def test_the_entry_rules_match_the_reference_parser() -> None:
    """The two modules keep their own copy (the parser's package loads the embedding stack)."""
    assert reference_section.ENTRIES_MIN == citations.OUTSIDE_RUN_MIN
    assert reference_section.ENTRY_MAX_CHARS == citations.ENTRY_MAX_CHARS
    parsed = citations.extract_from_markdown("d", BODY + LIST).citations
    assert len(parsed) == 3
    assert all(is_entry(c.raw_text) for c in parsed)


def test_a_sentence_that_cites_is_not_an_entry() -> None:
    assert not is_entry("We follow Smith et al. (2019) and train for ten epochs.")
    assert not is_entry("The CamVid dataset (Brostow et al., 2009) has 701 images.")


def test_passages_are_taken_apart_where_the_list_starts_and_ends() -> None:
    """The heading sits in the second passage and the appendix in the last: each is split, and no
    character is lost or counted twice."""
    passages = [BODY, "The last finding.\n\n" + LIST[:60], LIST[60:] + APPENDIX, APPENDIX]
    body, lists = passage_pieces(passages)
    assert [passages[i][a:b] for i, a, b in body] == [
        BODY,
        "The last finding.\n\n",
        APPENDIX,
        APPENDIX,
    ]
    assert [i for i, _, _ in lists] == [1, 2]
    pieces = sorted(body + lists)
    assert "".join(passages[i][a:b] for i, a, b in pieces) == "".join(passages)


def test_passages_with_no_list_come_back_whole() -> None:
    assert passage_pieces([BODY, APPENDIX]) == ([(0, 0, len(BODY)), (1, 0, len(APPENDIX))], [])
    assert passage_pieces([]) == ([], [])
