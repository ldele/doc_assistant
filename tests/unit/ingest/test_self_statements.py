"""What a document states about itself (`self_statements`), and the fields read from it.

The shapes are the ones public papers print (PLOS, Frontiers, eLife, BMC, Scientific Reports), with
invented names, years and DOIs. Each reader is pinned with its near miss: past the head of a
document a year or a DOI is usually a cited work's.
"""

from __future__ import annotations

from doc_assistant.ingest.metadata_extractor import extract_metadata
from doc_assistant.ingest.self_statements import (
    cited_names,
    family,
    record_year,
    running_doi,
    self_statements,
)

_BODY = "The abstract runs on for a while. " * 120  # past the head's 3,000 characters


def _paged(*pages: str) -> str:
    return "".join(f"\n<!-- page:{i} -->\n\n{p}\n\n" for i, p in enumerate(pages, start=1))


# --- the DOI the journal prints --------------------------------------------------------------- #


def test_a_doi_in_the_first_pages_footer_is_the_documents_own() -> None:
    elife = "Doe and Roe. eLife 2025;14:RP10. DOI: https://doi.org/10.7554/eLife.10\n\n1 of 20"
    text = _paged(f"# On Things\n\n{_BODY}\n\n{elife}", "More.")
    assert running_doi(text) == "10.7554/eLife.10"
    assert extract_metadata(text).doi == "10.7554/eLife.10"


def test_a_footer_split_over_lines_is_read_past_its_page_number() -> None:
    foot = "**Journal of Things** | (2026) 16:3660\n\n1\n\n| https://doi.org/10.1038/s1-026-7"
    assert running_doi(_paged(f"{_BODY}\n\n{foot}", "More.")) == "10.1038/s1-026-7"


def test_a_footnote_at_the_foot_of_the_page_is_a_cited_work() -> None:
    note = "3 Roe R. On other things. https://doi.org/10.1000/cited"
    text = _paged(f"# On Things\n\n{_BODY}\n\n{note}", "More.")
    assert running_doi(text) is None
    assert extract_metadata(text).doi is None


def test_a_doi_on_half_the_pages_is_the_documents_own_and_a_cited_one_is_not() -> None:
    own, cited = "doi 10.1000/own.1 here", "as in 10.1000/cited.9"
    pages = [f"{own}\n\n{_BODY}", f"{cited}\n\nx", f"{own}\n\nx", "x\n\ny\n\nz"]
    assert running_doi(_paged(*pages)) == "10.1000/own.1"
    assert running_doi(_paged(f"{_BODY}\n\nx\n\ny", f"{cited}\n\nx", "x", "y")) is None


def test_a_document_with_no_pages_prints_no_running_doi() -> None:
    assert running_doi("An article. https://doi.org/10.1000/any") is None


def test_the_abstracts_own_doi_gives_way_to_the_papers() -> None:
    """eLife once gave the abstract a DOI of its own: the paper's, with a suffix."""
    head = "# On Things\n\nDOI: http://dx.doi.org/10.7554/eLife.04.001\n\n"
    foot = "Doe et al. eLife 2014;3:e04. DOI: https://doi.org/10.7554/eLife.04"
    assert extract_metadata(_paged(f"{head}{_BODY}\n\n{foot}", "x")).doi == "10.7554/eLife.04"
    # Another paper's DOI at the foot does not replace the head's.
    other = _paged(f"{head}{_BODY}\n\nhttps://doi.org/10.1000/other", "x")
    assert extract_metadata(other).doi == "10.7554/eLife.04.001"


# --- the year --------------------------------------------------------------------------------- #

_PREPRINT_DATES = (
    "Preprint posted 11 November 2024 Sent for Review 21 November 2024 "
    "Reviewed preprint v1 08 April 2025\n\n"
)


def test_the_version_of_record_dates_the_paper_not_its_preprint() -> None:
    head = f"# On Things\n\n{_PREPRINT_DATES}Version of Record 01 October 2026\n\n"
    assert record_year(head) == 2026
    assert extract_metadata(head).year == 2026


def test_a_sentence_about_a_version_of_record_dates_nothing() -> None:
    assert record_year("The version of record of this 2019 manuscript is available.") is None
    assert extract_metadata(f"# On Things\n\n{_PREPRINT_DATES}").year == 2024


def test_an_arxiv_id_after_an_underscore_in_the_file_name_gives_the_year() -> None:
    assert extract_metadata("# On Things\n\nBody.", filename="arxiv_2610.40685.pdf").year == 2026
    assert extract_metadata("# On Things\n\nBody.", filename="data12610.40685.pdf").year is None


# --- the authors ------------------------------------------------------------------------------ #

_CITATION = (
    "## CITATION\n\nDoe-Smith AB, van Roe C and Li D (2026) On things. _J. Things_ 1:2.\n\n"
)


def test_the_citation_lines_names_are_read() -> None:
    assert cited_names(_CITATION) == ["Doe-Smith AB", "van Roe C", "Li D"]
    assert [family(n) for n in cited_names(_CITATION)] == ["Doe-Smith", "van Roe", "Li"]
    assert cited_names("**Citation:** Li L, Ma X, et al. (2026) On things.") == ["Li L", "Ma X"]
    assert cited_names("A citation of Smith J is needed (2026).") == []


def test_an_editor_printed_before_the_authors_is_not_the_author() -> None:
    """The Frontiers page: the first line that reads as names under the title is the editor's."""
    editor = "## EDITED BY\n\nAna Pérez, University of Examples, Spain\n\n"
    page = f"## On the organisation of example things\n\n{editor}{_CITATION}"
    assert extract_metadata(page).authors == "Doe-Smith AB, van Roe C, Li D"


def test_a_name_line_the_citation_agrees_with_keeps_its_full_names() -> None:
    names = "Anna B. Doe-Smith, Carl van Roe and Dana Li"
    page = f"## On the organisation of example things\n\n{names}\n\n{_CITATION}"
    assert extract_metadata(page).authors == "Anna B. Doe-Smith, Carl van Roe, Dana Li"


# --- all of it, as the record keeps it -------------------------------------------------------- #


def test_the_running_line_states_the_issue_year_and_the_first_author() -> None:
    top = "Amling _et al. BMC Things_ (2026) 26:2758\n\nhttps://doi.org/10.1186/s1-026-1"
    said = self_statements(_paged(f"{top}\n\n{_BODY}\n\nx\n\ny", "x"))
    assert (said.years, said.first_author) == ({"issue": 2026}, "Amling")


def test_statements_that_differ_are_all_kept() -> None:
    page = f"{_CITATION}Version of Record 1 March 2027\n\n{_BODY}\n\n© The Author(s) 2025"
    said = self_statements(page)
    assert said.years == {"record": 2027, "citation": 2026, "copyright": 2025}
    assert said.first_author == "Doe-Smith"


def test_a_document_that_states_nothing_says_so() -> None:
    said = self_statements("# Notes\n\nOne.\n\nSmith et al. (2019) 12:3 is cited here.")
    assert (said.years, said.first_author, said.doi) == ({}, None, None)


def test_the_record_date_is_found_in_a_sidebar_read_after_the_text() -> None:
    """eLife's dates stand in a sidebar, read last on page 1, past the head of the text. On a later
    page the words are about another document."""
    dated = "Version of Record 01 October 2026"
    body = "word " * 1000
    first = f"<!-- page:1 -->\n# A title\n\n{body}\n{dated}\n\n<!-- page:2 -->\nmore"
    later = f"<!-- page:1 -->\n# A title\n\n{body}\n\n<!-- page:2 -->\n{dated}"
    assert extract_metadata(first).year == 2026
    assert self_statements(first).years["record"] == 2026
    assert "record" not in self_statements(later).years


def test_the_citation_is_found_in_a_sidebar_read_after_the_text() -> None:
    body = "word " * 1000
    text = (
        f"<!-- page:1 -->\n# A title\n\n{body}\n\n## CITATION\n\n"
        "Han Z, Xie M and Ju H (2026) A title.\n\n<!-- page:2 -->\nmore"
    )
    stated = self_statements(text)
    assert (stated.years["citation"], stated.first_author) == (2026, "Han")
