"""One reference's text, read into its parts. Every entry below is a published paper's, as a PDF
text layer gave it."""

from __future__ import annotations

import time

import pytest

from doc_assistant.ingest.reference_entry import (
    Entry,
    read_arxiv_id,
    read_doi,
    read_entry,
    read_year,
)


def _parts(e: Entry) -> tuple[str | None, int | None, str | None, str | None]:
    return e.authors, e.year, e.title, e.venue


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        (  # number, given names first, the year last, a venue in italics after "In"
            "[2] D. Bahdanau, K. Cho, and Y. Bengio. Neural machine translation by jointly "
            "learning to align and translate. In _ICLR_, 2015.",
            (
                "D. Bahdanau, K. Cho, and Y. Bengio",
                2015,
                "Neural machine translation by jointly learning to align and translate",
                "ICLR",
            ),
        ),
        (  # surnames first
            "Cipolla, R., Gal, Y., and Kendall, A. Multi-task learning using uncertainty to weigh "
            "losses. In _CVPR_, 2018.",
            (
                "Cipolla, R., Gal, Y., and Kendall, A.",
                2018,
                "Multi-task learning using uncertainty to weigh losses",
                "CVPR",
            ),
        ),
        (  # the year between authors and title
            "Chen, T., and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. _KDD_ "
            "1, 785-794.",
            (
                "Chen, T., and Guestrin, C.",
                2016,
                "XGBoost: a scalable tree boosting system",
                "KDD",
            ),
        ),
        (  # a journal's shortened name and volume, initials without stops
            "Munns R, Tester M. Mechanisms of salinity tolerance. Annu Rev Plant Biol. "
            "2008;59:651-81.",
            (
                "Munns R, Tester M.",
                2008,
                "Mechanisms of salinity tolerance",
                "Annu Rev Plant Biol",
            ),
        ),
        (  # a second sentence in the title is not the journal
            "Anderson KM, Wilson PW. An updated coronary risk profile. A statement for health "
            "professionals. Circulation. 1991;83(1):356-62.",
            (
                "Anderson KM, Wilson PW",
                1991,
                "An updated coronary risk profile",
                "Circulation",
            ),
        ),
        (  # bold first author, as one journal prints it
            "**Alpers GW** , Tuschen-Caffier B. 2001. Negative feelings and the desire to eat in "
            "bulimia nervosa. _Eating Behaviors_ **2** :339-352.",
            (
                "Alpers GW, Tuschen-Caffier B.",
                2001,
                "Negative feelings and the desire to eat in bulimia nervosa",
                "Eating Behaviors",
            ),
        ),
        (  # a title in quotation marks
            'J. Kober, J. Bagnell, and J. Peters, "Reinforcement learning in robotics: a survey," '
            "_The International Journal of Robotics Research_, vol. 32, 2013.",
            (
                "J. Kober, J. Bagnell, and J. Peters",
                2013,
                "Reinforcement learning in robotics: a survey",
                "The International Journal of Robotics Research",
            ),
        ),
        (  # a colon between authors and title
            "Smith, J., Doe, A.: Attention for long texts. In: Proc. of a Conference, pp. 1-10 "
            "(2019)",
            (
                "Smith, J., Doe, A.",
                2019,
                "Attention for long texts",
                "Proc. of a Conference",
            ),
        ),
        (  # an astronomy list: no title at all
            "Smith J., 2011, MNRAS, 441, 3359",
            ("Smith J.", 2011, None, "MNRAS"),
        ),
    ],
)
def test_each_style_comes_apart(
    text: str, parts: tuple[str | None, int | None, str | None, str | None]
) -> None:
    assert _parts(read_entry(text)) == parts


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("[12] A. Smith. A title long enough. 2019.", "12"),
        ("[AS17] A. Smith. A title long enough. 2017.", "AS17"),
        ("[GJS[+] 19] A. Smith. A title long enough. 2019.", "GJS+19"),
        ("A. Smith. A title long enough. 2019.", None),
    ],
)
def test_the_papers_own_number_is_read_and_left_out_of_the_authors(
    text: str, number: str | None
) -> None:
    e = read_entry(text)
    assert e.number == number
    assert e.authors == "A. Smith" and e.title == "A title long enough"


def test_an_accent_goes_back_on_its_letter() -> None:
    e = read_entry(
        "Petar Veli\u02c7ckovi\u00b4c and Pietro Li\u00f2. "
        "Alzheimer\u00b4s attention\u00a8 for all. 2018."
    )
    assert e.authors == "Petar Veli\u010dkovi\u0107 and Pietro Li\u00f2"
    # Only where it makes a letter: an accent before a space belongs to nothing certain.
    assert e.title == "Alzheimer\u00b4s attention\u00a8 for all"


def test_a_number_in_a_link_or_an_arxiv_id_is_not_the_year() -> None:
    assert read_year("A. Smith. A title. arXiv preprint arXiv:1901.02860, 2018.") == 2018
    assert read_year("A. Smith. A title. arXiv preprint arXiv:2004.05150.") is None
    assert read_year("A. Smith. A title. J. Things, pages 1998-2008, 2012.") == 2012
    # The article number after a journal's volume can look like a year.
    assert read_year("Guiné R. A title. Foods. 2024;13(13):2083.") == 2024
    # The day a page was looked at says nothing about when it was published.
    assert (
        read_year("OpenAI. Evals. https://github.com/openai/evals. Accessed: 2023-05-01.") is None
    )


def test_an_arxiv_number_is_read_only_where_the_text_names_arxiv() -> None:
    assert read_arxiv_id("arXiv preprint arXiv:1409.0473v7, 2014") == "1409.0473"
    assert read_arxiv_id("CoRR, abs/1412.6980, 2014") == "1412.6980"
    assert read_arxiv_id("arXiv:hep-th/9901001") == "hep-th/9901001"
    assert read_arxiv_id("J. Things 1409.0473") is None
    assert read_arxiv_id("arXiv, 1499.0473") is None  # there is no month 99


def test_a_doi_the_page_broke_is_put_together_and_a_stub_is_not_a_doi() -> None:
    assert read_doi("DOI: https://doi.org/10.1371/journal.pgen. 1005683, PMID: 1") == (
        "10.1371/journal.pgen.1005683"
    )
    assert read_doi("https://doi.org/10.1016/j.appet. 2021.105862, PMID") == (
        "10.1016/j.appet.2021.105862"
    )
    assert read_doi("(10.1038/nrn3901).") == "10.1038/nrn3901"
    assert read_doi("10.1016/0012-1606(88)90067-x, 1988") == "10.1016/0012-1606(88)90067-x"
    assert read_doi("https://doi.org/10.1 080/08998280") is None
    assert read_doi("https://doi.org/10.1002/1098-108X(1994 12)") is None
    assert read_doi("no doi here") is None
    # A page footer names the paper being read, not the reference.
    assert (
        read_doi("_JAMA_ 331 (2024). Reports | (2026) 16:36 | https://doi.org/10.1038/s4") is None
    )


@pytest.mark.parametrize(
    "text",
    ["", " ", "[1]", "....", "_", "_of The 32nd International Conference_", "10.1/x", "2019"],
)
def test_a_scrap_is_read_without_error_and_never_guessed_at(text: str) -> None:
    e = read_entry(text)
    assert e.authors is None and e.title is None


@pytest.mark.parametrize("ending", ["", ", J. A title. 2001.", " J. A title. 2001."])
def test_a_long_hyphenated_chain_is_read_at_once(ending: str) -> None:
    """A peptide's name could be cut in every way: 26 pieces took 31 s and froze the engine."""
    started = time.perf_counter()
    read_entry("-".join(["Ala", "Gly", "Ser", "Lys"] * 40) + ending)
    assert time.perf_counter() - started < 1.0
