"""Tests for document-level metadata extraction (Phase 4)."""

import pytest

from doc_assistant.ingest.metadata_extractor import (
    _arxiv_year_from_filename,
    _clean_markdown,
    _extract_doi,
    _extract_title,
    _extract_year,
    _is_skippable_heading,
    _looks_like_author_line,
    _reads_as_prose,
    extract_metadata,
    is_boilerplate_title,
)

# ============================================================
# Title
# ============================================================


def test_title_picks_first_real_heading():
    md = "## RESEARCH ARTICLE\n\n## **A real paper title**\n\nbody"
    assert _extract_title(md) == "A real paper title"


def test_title_prefers_h1_over_h2():
    """Some PDFs put a journal-citation H2 before the real H1 title."""
    md = (
        "## J. Physiol. (1952) 117, 500-544\n\n"
        "# A QUANTITATIVE DESCRIPTION OF MEMBRANE CURRENT\n\n"
        "body"
    )
    assert _extract_title(md) == "A QUANTITATIVE DESCRIPTION OF MEMBRANE CURRENT"


def test_title_skips_short_headings():
    md = "## OK\n\n## A substantial title\n"
    assert _extract_title(md) == "A substantial title"


# ============================================================
# DOI
# ============================================================


def test_doi_from_url():
    head = "see https://doi.org/10.7554/eLife.04250.001 for details"
    assert _extract_doi(head) == "10.7554/eLife.04250.001"


def test_doi_bare():
    assert _extract_doi("DOI: 10.1038/nrn3901") == "10.1038/nrn3901"


def test_a_labelled_doi_low_on_the_first_page_is_found_when_it_is_the_only_one():
    """A sidebar of addresses is read after the text beside it, past the head."""
    text = "x " * 3000 + "\n\n"
    address = "_4Metro North, Herston. Correspondence to A.F. e-mail: a.f@example.org_"
    page = "<!-- page:1 -->\n" + text + address + " doi:10.1038/nrn3901 \n\nREVIEWS\n\n9\n"
    rest = "<!-- page:2 -->\nmore, and a cited 10.1000/other-paper\n"
    assert _extract_doi(page[:2000], page + rest) == "10.1038/nrn3901"
    cites = page + "see also doi:10.1000/another-paper \n"
    assert _extract_doi(page[:2000], cites + rest) is None, "one of the two is a cited paper's"
    note = "<!-- page:1 -->\n" + text + "3 Roe R. On other things. doi:10.1000/cited \n\nA\n\nB\n"
    assert _extract_doi(page[:2000], note + rest) is None, "a footnote cites another work"


def test_doi_none():
    assert _extract_doi("no doi here") is None


# U01 (PLOS One), as indexed: the head's DOI wraps after a dot; each page's footer prints it whole.
_U01_HEAD = (
    "PLoS One 21(10): e0359542. https://doi.org/10.1371/journal. pone.0359542 \n\n"
    "**Editor:** Prem Chandra Pandey"
)
_U01_FOOTER = "PLOS One | https://doi.org/10.1371/journal.pone.0359542 October 1, 2026"


def test_a_doi_cut_by_a_line_break_is_rejoined_when_the_document_prints_it_whole():
    assert _extract_doi(_U01_HEAD, _U01_HEAD + _U01_FOOTER) == "10.1371/journal.pone.0359542"


def test_a_cut_doi_stays_cut_when_the_whole_form_is_printed_nowhere():
    # Joining blindly would take the next sentence's first word: `nrn3901.The`.
    head = "DOI: 10.1038/nrn3901. The authors declare"
    assert _extract_doi(head, head) == "10.1038/nrn3901"
    assert _extract_doi(_U01_HEAD, _U01_HEAD) == "10.1371/journal"


def test_a_whole_doi_followed_by_a_sentence_is_unchanged():
    head = "https://doi.org/10.1038/nrn3901. Pone results follow"
    assert _extract_doi(head, head + " 10.1038/nrn3901 again") == "10.1038/nrn3901"


# ============================================================
# Year
# ============================================================


def test_year_published_keyword():
    assert _extract_year("Published: 04 November 2022. Body.") == 2022


def test_year_parens():
    assert _extract_year("Some text (1996) more text") == 1996


def test_year_loose_fallback():
    assert _extract_year("just a year 1973 in prose") == 1973


def test_arxiv_year_from_filename():
    assert _arxiv_year_from_filename("1707.01836v1.pdf") == 2017
    assert _arxiv_year_from_filename("2403.01590v1.md") == 2024
    assert _arxiv_year_from_filename("1909.13868v2.pdf") == 2019


def test_arxiv_year_none_for_non_arxiv():
    assert _arxiv_year_from_filename("example_paper_1952.pdf") is None
    assert _arxiv_year_from_filename(None) is None


# ============================================================
# Author line detection
# ============================================================


def test_authors_multi_bold_with_separators():
    line = "**Laura E Suarez[1,2] *, Yossi Yovel[3] , Olaf Sporns[5] *** "
    ok, cleaned = _looks_like_author_line(line)
    assert ok
    assert "Laura E Suarez" in cleaned


def test_authors_heading_format():
    line = "## Eric Jonas[1] *, Konrad Kording[2][,][3][,][4]"
    ok, _ = _looks_like_author_line(line)
    assert ok


def test_authors_by_prefix():
    line = "#### By A. L. HODGKIN AND A. F. HUXLEY"
    ok, _ = _looks_like_author_line(line)
    assert ok


def test_authors_rejects_abstract():
    line = "Abstract: this paper discusses authors and citations."
    ok, _ = _looks_like_author_line(line)
    assert not ok


def test_authors_rejects_affiliation_line():
    line = "1 Harvard University, Cambridge, MA USA"
    ok, _ = _looks_like_author_line(line)
    assert not ok


def test_authors_rejects_email_line():
    line = "PRANAVSR@CS.STANFORD.EDU AWNI@CS.STANFORD.EDU"
    ok, _ = _looks_like_author_line(line)
    assert not ok


def test_authors_rejects_discourse_lead():
    """A discourse/section sentence is never an author list (observed on ACM-style papers)."""
    assert not _looks_like_author_line("However, ideas from these techniques are unexplored.")[0]
    assert not _looks_like_author_line("Additional Key Words and Phrases: Medical Segmentation")[0]
    assert not _looks_like_author_line("We present a hybrid model, and we evaluate it.")[0]


# ============================================================
# Cleaning + boilerplate skips (2026-07 enrichment wiring)
# ============================================================


def test_clean_markdown_strips_backslash_artifacts():
    # markdown hard-break backslashes leaked into author names ("WIESEL\")
    assert _clean_markdown("D. H. HUBEL\\ AND T. N. WIESEL\\") == "D. H. HUBEL AND T. N. WIESEL"


def test_clean_markdown_strips_strikethrough():
    """The sibling of the `*` and `_` strips, which this function had and this one did not.

    Found 2026-08-30 by driving the per-part re-run over a real document: it stored
    `~~Neuroscience and Biobehavioral Reviews~~` as the title, markers included, and `docLabel`
    put that straight into the library grid.
    """
    assert _clean_markdown("~~Neuroscience and Biobehavioral Reviews~~") == (
        "Neuroscience and Biobehavioral Reviews"
    )
    assert _clean_markdown("A ~single~ tilde too") == "A single tilde too"


def test_a_candidate_ending_in_a_colon_is_a_lead_in_not_a_title():
    """ "Preprint of the paper:" is what comes *before* a title, and it was stored AS one.

    Found 2026-08-30 by re-running metadata over the 16 untitled documents in the live library.
    The mid-string colon that real titles use must survive — that is the half this could break.
    """
    assert _is_skippable_heading("Preprint of the paper:")
    assert _is_skippable_heading("## Cite this article as:")
    assert not _is_skippable_heading("ColBERT: Efficient and Effective Passage Search")


def test_a_manuscript_banner_above_the_title_is_not_the_title():
    """PubMed Central's banners, the real shapes of three manuscripts that re-extracted to the
    banner where the stored title was right (2026-12-02)."""
    nih = (
        "## NIH Public Access **Author Manuscript** \n"
        "_J Example_ . Author manuscript; available in PMC 2008 September 26. \n"
        "Published in final edited form as: \n"
        "## **A Study of Reaching in Two Arms** \nbody"
    )
    assert _extract_title(nih) == "A Study of Reaching in Two Arms"
    hhs = "## **HHS Public Access** \n## **Neurons That Set a Mood** \nbody"
    assert _extract_title(hhs) == "Neurons That Set a Mood"
    assert not _is_skippable_heading("Public Access to Research Data")


def test_a_link_above_the_title_is_not_the_title():
    """A Nature Methods article prints its DOI link in bold above the title."""
    md = (
        "Articles \n**https://doi.org/10.1000/example-0001** \n"
        "## **Tracking Many Animals at Once** \nbody"
    )
    assert _extract_title(md) == "Tracking Many Animals at Once"
    assert _is_skippable_heading("10.1000/example-0001")
    assert _is_skippable_heading("doi: 10.1000/example-0001")


def test_a_stored_title_is_named_boilerplate_by_the_extractors_own_test():
    for page_text in ("Disclaimer", "Published in final edited form as:", "HHS Public Access"):
        assert is_boilerplate_title(page_text), page_text
    for title in ("Human Connectomics", "Pointer Networks", "Attention Is All You Need"):
        assert not is_boilerplate_title(title), title


def test_title_skips_publisher_copyright_line():
    """A Springer-style licence line must not be mistaken for the title."""
    md = (
        "# The Author(s), under exclusive licence to Springer Nature\n\n"
        "# The Past, Present, and Future State of the Field\n\nbody"
    )
    assert _extract_title(md) == "The Past, Present, and Future State of the Field"


def test_title_strips_leading_dash_artifact():
    """Real shape of `reranking_bert_nogueira_2019.pdf` (KI-26 residual).

    The hyphen of "RE-RANKING" lands at the front of the heading during extraction, and the
    leading dash rode all the way into the library grid, where it sorted the document first.
    """
    md = "## - PASSAGE RE RANKING WITH BERT\n\n## **Rodrigo Nogueira**\n\nbody"
    assert _extract_title(md) == "PASSAGE RE RANKING WITH BERT"


@pytest.mark.parametrize(
    ("codepoint", "name"),
    [
        (0x002D, "HYPHEN-MINUS"),
        (0x2013, "EN DASH"),
        (0x2014, "EM DASH"),
        (0x2022, "BULLET"),
        (0x00B7, "MIDDLE DOT"),
        (0x25AA, "BLACK SMALL SQUARE"),
        (0x25CF, "BLACK CIRCLE"),
    ],
)
def test_title_strips_any_leading_bullet_glyph(codepoint: int, name: str):
    """Whatever glyph the extractor emits, a title never legitimately opens on one.

    Parametrized by codepoint rather than by literal: ruff's RUF001 rejects ambiguous dash
    characters in source, and the number says which dash it is without asking the reader to tell
    an en dash from an em dash at a glance. ``name`` only labels the test id.
    """
    glyph = chr(codepoint)
    assert _extract_title(f"# {glyph} A substantial paper title\n\nbody") == (
        "A substantial paper title"
    )


def test_title_keeps_internal_and_trailing_dashes():
    """Only a *leading* run is stripped: hyphenated words and en-dash ranges must survive."""
    md = "# Cross-encoder re-ranking for open-domain QA\n\nbody"
    assert _extract_title(md) == "Cross-encoder re-ranking for open-domain QA"


# ============================================================
# End-to-end
# ============================================================


def test_extract_metadata_full_paper():
    md = (
        "## **A paper about something**\n\n"
        "**Alice Author, Bob Builder, and Carol Coder**\n\n"
        "Abstract. This work...\n\n"
        "Published 2024. DOI: 10.1234/foo.bar.5678\n"
    )
    m = extract_metadata(md)
    assert m.title == "A paper about something"
    assert m.authors and "Alice" in m.authors
    assert m.year == 2024
    assert m.doi == "10.1234/foo.bar.5678"
    assert m.confidence >= 0.9


def test_extract_metadata_arxiv_year_hint_used():
    md = "## **Some Paper**\n\n**Foo Bar, Baz Qux**\n\nbody only"
    m = extract_metadata(md, filename="2403.01590v1.pdf")
    assert m.year == 2024


def test_extract_metadata_arxiv_year_overrides_loose_year():
    """When head has a stray in-text year, arxiv filename should win."""
    md = "## **Paper**\n\n**Foo, Bar**\n\nCites (Smith, 1996) earlier work."
    m = extract_metadata(md, filename="1707.01836v1.pdf")
    assert m.year == 2017


# ============================================================
# KI-26 — banner titles, author-line titles, and years read from the wrong place.
# Each case below is a *real document* from the corpus, reduced to the shape that broke it.
# ============================================================


def test_frontiers_banner_is_not_a_title_and_the_citation_block_supplies_the_real_one():
    """`fnana-*.pdf`: the access banner is an H2 *above* the title, so it won the pick — 7 of 97
    documents were stored as "OPEN ACCESS". The real title is in the self-citation block."""
    md = (
        "TYPE Review PUBLISHED 29 October 2024 DOI 10.3389/fnana.2024.1419108\n\n"
        "## OPEN ACCESS\n\n"
        "EDITED BY Huijiao Liu, China Agricultural University, China\n\n"
        "CITATION\n\n"
        "Pedrao LFAT, Medeiros POS and Falquetto B (2024) Parkinson's disease models and death "
        "signaling: what do we know until now? _Front. Neuroanat._ 18:1419108. doi: 10.3389/x\n\n"
        "## COPYRIGHT\n"
    )
    meta = extract_metadata(md, filename="fnana-18-1419108.pdf")
    assert meta.title == (
        "Parkinson's disease models and death signaling: what do we know until now?"
    )
    assert meta.year == 2024


def test_page_furniture_is_never_a_title():
    for banner in ("OPEN ACCESS", "Disclaimer", "Graphical abstract", "ORIGINAL ARTICLE"):
        md = f"## {banner}\n\n## **The actual paper title goes here**\n\nbody"
        assert _extract_title(md) == "The actual paper title goes here", banner


def test_bold_title_beats_a_later_author_heading():
    """`2606.31856v1.pdf` / `41304_2021_Article_335.pdf`: the title is a bold line and the
    *authors* are the heading. Preferring headings stored the authors as the title on both."""
    md = (
        "**Low-dimensional topology of deep neural networks**\n\n"
        "## **Junyu Ren**[1] **Lek-Heng Lim**[1]\n\n"
        "## **Abstract**\n\nWe study layered models…\n"
    )
    assert _extract_title(md) == "Low-dimensional topology of deep neural networks"


def test_a_real_title_that_looks_like_names_is_still_a_title():
    """The counter-example that rules out any capitalisation heuristic for author lines."""
    md = "## **Attention Is All You Need**\n\n## **Abstract**\n\nThe dominant sequence…\n"
    assert _extract_title(md) == "Attention Is All You Need"


def test_year_ignores_citation_years_in_the_abstract():
    """`dpr_karpukhin_2020.pdf`: no publication keyword in the header, so the unbounded loose scan
    reached into the abstract and returned a *cited* paper's year — it was stored as 2012."""
    md = (
        "## **Dense Passage Retrieval for Open-Domain Question Answering**\n\n"
        "**Vladimir Karpukhin, Barlas Oguz, Sewon Min**\n\nFacebook AI\n\n"
        "## **Abstract**\n\n"
        "Traditional sparse models such as TF-IDF or BM25 (Robertson, 2012) are the de facto…\n"
    )
    assert extract_metadata(md, filename="dpr_karpukhin_2020.pdf").year == 2020
    assert _extract_year(md) is None  # nothing in the front matter claims a year


def test_published_year_beats_accepted_year():
    """`41304_2021_Article_335.pdf`: "Accepted: 14 December 2020 / Published online: 10 June 2021"
    was read as 2020 — the submission date, not the publication date."""
    md = "# **A paper**\n\nAccepted: 14 December 2020 / Published online: 10 June 2021\n"
    assert _extract_year(md) == 2021


def test_published_keyword_may_cross_a_line_break():
    """PMC author manuscripts wrap the line; a `[^\n]` gap missed it and fell through to the PMC
    *availability* year (`nihms-326467.pdf` was stored as 2013 for a 2012 paper)."""
    md = (
        "NIH Public Access **Author Manuscript**\n\n"
        "_Curr Opin Neurobiol_. Author manuscript; available in PMC 2013 February 1.\n\n"
        "## Published in final edited form as:\n\n"
        "Curr Opin Neurobiol. 2012 February ; 22(1): 144\n"
    )
    assert _extract_year(md) == 2012


def test_journal_running_header_supplies_the_year():
    """`chazal_2004-ecg.pdf`: the issue date lives in the IEEE running header, and the only keyword
    in the document is its 2003 submission date."""
    md = (
        "IEEE TRANSACTIONS ON BIOMEDICAL ENGINEERING, VOL. 51, NO. 7, JULY 2004 1196\n\n"
        "## Automatic Classification of Heartbeats\n\n"
        "Manuscript received April 25, 2003; revised January 2004.\n"
    )
    assert _extract_year(md) == 2004


def test_filename_year_fills_in_but_never_overrides_the_document():
    """A filename year is the *downloader's* claim: better than a loose scan, weaker than the
    document stating its own date."""
    scan = "SOME OLD SCANNED PAPER\n\nbody text with no metadata at all\n"
    assert extract_metadata(scan, filename="hebb_1949.pdf").year == 1949
    stated = "# **A paper**\n\nPublished 3 March 2018\n"
    assert extract_metadata(stated, filename="paper_2017.pdf").year == 2018


def test_the_papers_own_arxiv_stamp_beats_a_filename_year():
    """A page saved from arXiv prints its own stamp above the title: the paper stating its date."""
    md = (
        "License: CC BY 4.0\n\narXiv:1706.03762v7 [cs.CL] 02 Aug 2023\n\n# **A paper**\n\n"
        "## Abstract\n\nThe text.\n"
    )
    assert extract_metadata(md, filename="name_2019.html").year == 2017


def test_a_cited_arxiv_number_does_not_beat_a_filename_year():
    """Another paper's number says nothing about this one's date, stamped or not."""
    cited = "# **A paper**\n\nBuilds on BERT (arXiv:1810.04805).\n\n## Abstract\n\nThe text.\n"
    assert extract_metadata(cited, filename="name_2020.html").year == 2020
    in_body = "# **A paper**\n\n## Abstract\n\nSee arXiv:1810.04805v2 [cs.CL] for BERT.\n"
    assert extract_metadata(in_body, filename="name_2020.html").year == 2020


def test_arxiv_id_in_a_filename_is_not_a_year():
    """`1904.01169v3.pdf` is arXiv 2019, not the year 1904 — the arXiv tier owns that filename."""
    from doc_assistant.ingest.metadata_extractor import _year_from_filename

    assert _year_from_filename("1904.01169v3.pdf") is None
    assert _arxiv_year_from_filename("1904.01169v3.pdf") == 2019
    assert _year_from_filename("dpr_karpukhin_2020.pdf") == 2020
    assert _year_from_filename("PIIS0002929724003008.pdf") is None  # digits inside a longer token


# ============================================================
# KI-89 — a sentence of body text stored as the document's authors.
# ============================================================

#: Reduced from `pointer_networks_vinyals_2015.pdf` (public, arXiv 1506.03134). The head is cut at
#: 3,000 characters, which leaves the second Introduction paragraph as a fragment short enough to
#: pass the 400-character test; it starts with a capital and has a comma, so it was the authors.
_POINTER_NETWORKS_HEAD = (
    "## **Pointer Networks**\n\n"
    "**Oriol Vinyals** Google Brain\n\n"
    "**Meire Fortunato** **Navdeep Jaitly** Department of Mathematics, UC Berkeley "
    "Google Brain\n\n"
    "## **Abstract**\n\n"
    "We introduce a new neural architecture to learn the conditional probability of an output "
    "sequence with elements that are discrete tokens corresponding to positions in an input.\n\n"
    "## **1 Introduction**\n\n"
    "Nonetheless, these methods still require the size of the output dictionary to be fixed "
    "_a priori_ . Because of this constraint we cannot directly apply this framework to "
    "combinatorial problems where the size of the output dictionary depends on the le"
)


def test_a_sentence_is_never_stored_as_the_authors():
    """The real shape: the bold names are read, and with them gone the answer is None, never
    the prose (the author block reader reads the names this test once had to give up on)."""
    meta = extract_metadata(_POINTER_NETWORKS_HEAD, filename="pointer_networks_vinyals_2015.pdf")
    assert meta.title == "Pointer Networks"
    assert meta.authors == "Oriol Vinyals, Meire Fortunato, Navdeep Jaitly"
    no_names = "\n\n".join(
        part for part in _POINTER_NETWORKS_HEAD.split("\n\n") if "Google Brain" not in part
    )
    assert extract_metadata(no_names, filename="pointer_networks_vinyals_2015.pdf").authors is None


def test_a_prose_candidate_falls_through_to_the_real_author_line():
    """A sentence-case line under the chosen title is passed over, and the scan goes on."""
    md = (
        "## Example Methods Journal\n\n"
        "Joint estimation, identification and tracking of many animals with one network\n\n"
        "Ada Quinn, Bo Rhee, Cyril Tamm and Dora Ulm\n\n"
        "## Abstract\n"
    )
    assert extract_metadata(md).authors == "Ada Quinn, Bo Rhee, Cyril Tamm and Dora Ulm"


@pytest.mark.parametrize(
    "line",
    [
        "Nonetheless, these methods still require the size of the output dictionary to be fixed.",
        # Opens like a sentence even though its capitals outnumber its lowercase words.
        "Prepared under the supervision of Prof. Ada B. Quinn. Prepared under the supervision of "
        "Prof. Ada B. Quinn.",
        "Joint estimation, identification and tracking of many animals with one network",
    ],
)
def test_prose_is_not_an_author_line(line: str):
    assert _reads_as_prose(line)
    assert not _looks_like_author_line(line)[0]


#: KI-115, from the installed-build walk of 2026-12-19 (test files written for it, not documents).
_WALK_SENTENCE = (
    "Quorvane notes by Müller and García: the café at Orléans measured 37 °C "
    "\u2013 \u201cnaïve\u201d estimates failed."
)


@pytest.mark.parametrize(
    "line",
    [
        _WALK_SENTENCE,
        "Second plain " + _WALK_SENTENCE,
        # Each mark alone: a colon that a sentence goes on from, and a sentence's closing stop.
        "Notes by Ada Quinn and Bo Rhee: what the survey found",
        "Ada Quinn and Bo Rhee measured it, and the estimates failed.",
        "Ada Quinn and Bo Rhee met at the café.",
    ],
)
def test_a_line_with_a_sentence_mark_is_prose(line: str):
    """KI-115: its lowercase words come in runs of three or fewer, so the run test passed it."""
    assert _reads_as_prose(line)
    assert not _looks_like_author_line(line)[0]


@pytest.mark.parametrize(
    "text",
    [
        "Second plain " + _WALK_SENTENCE,
        "# Fresh\n\n" + _WALK_SENTENCE,
    ],
)
def test_the_walks_files_store_no_authors(text: str):
    assert extract_metadata(text).authors is None


def test_names_with_accents_under_a_title_are_still_the_authors():
    """The walk's third file: its names line ends without a stop and must stay the authors."""
    md = (
        "# Étude des légumes\n\nZoé Müller, José García\n"
        "Cette étude décrit la récolte des légumes près d\u2019Orléans pendant l\u2019été."
    )
    assert extract_metadata(md).authors == "Zoé Müller, José García"


_LONG_AUTHOR_LIST = (
    "Ada Quinn, Bo Rhee, Cyril Tamm, Dora Ulm, Emil Vass, Fay Wren, Gil Xu, Hana Yoon, "
    "Ivo Zeller, Jun Abe, Kai Bello, Lena Cruz, Mila Dorn, Nils Egger, Omar Faris, Pia Gruber, "
    "Quinn Hale, Rosa Ibsen, Sven Jarl, Tara Kahn, Uma Lind, Vito Marr, and Wim Nolte"
)


@pytest.mark.parametrize(
    "line",
    [
        _LONG_AUTHOR_LIST,
        "Pieter J. van den Berg, Edward T. Moss, Olaf Lind",
        "Luc de Vries, Maria O'Dwyer, and Richard B. Kell",
        # The boundary: a connective plus a two-word particle is three lowercase words in a row,
        # and here the lowercase words even outnumber the capitalised ones.
        "Smit and van der Berg",
        "J. van der Berg and M. de la Cruz",
        "Jose Ortega y Gasset and Ana de los Rios",
        # A role phrase is a run of four, but the names outnumber it and the line opens with one.
        "Jane Doe, John Smith, on behalf of the Example Consortium",
        # A stop after an initial or a short word, and a label's colon, are not sentence marks.
        "Ada Quinn, Bo Rhee, et al.",
        "Quinn A., Rhee B., Tamm C.",
        "Authors: Ada Quinn and Bo Rhee",
    ],
)
def test_real_author_lines_still_pass_the_prose_guard(line: str):
    assert not _reads_as_prose(line)
    ok, cleaned = _looks_like_author_line(line)
    assert ok
    assert cleaned == line


@pytest.mark.parametrize(
    "name",
    [
        "Proceedings of the National Academy of Sciences of the United States of America",
        "Journal of the American Statistical Association",
        "Neuroscience and Biobehavioral Reviews",
    ],
)
def test_a_journal_name_is_not_prose(name: str):
    """A periodical is KI-54's problem; this guard must not start rejecting them."""
    assert not _reads_as_prose(name)


def test_journal_citation_heading_is_skipped_case_insensitively():
    """The skip rule was dead code: `_is_skippable_heading` lowercases, `_JOURNAL_HEADER` was
    anchored on `^[A-Z]`. Only the (now removed) H1-over-H2 preference was hiding it."""
    from doc_assistant.ingest.metadata_extractor import _is_skippable_heading

    assert _is_skippable_heading("J. Physiol. (1952) 117, 500-544")
    assert not _is_skippable_heading("Dense Passage Retrieval for Open-Domain Question Answering")


# ============================================================
# The author block: every name between the title and the abstract (2026-12-08). Shapes reduced
# from the public papers; invented names where the shape came from elsewhere.
# ============================================================

_COPY = chr(0xA9)  # the ORCID mark some PDFs extract as a copyright sign


def _authors(body: str, title: str = "# **A Study of Example Systems**") -> str | None:
    return extract_metadata(f"{title}\n\n{body}\n\n## **Abstract**\n\nWe study things.\n").authors


def test_bold_rows_with_footnote_marks_inside_the_bold():
    body = "**Ada Lovelace[1*]**\n\n**Grace Hopper[1*] Alan Turing[2] Emmy Noether[3]**"
    assert _authors(body) == "Ada Lovelace, Grace Hopper, Alan Turing, Emmy Noether"


def test_one_author_per_line_with_affiliation_and_e_mail():
    """`ai_usage_cards_2023.pdf`: the name, then the place, then the address."""
    body = (
        "Jan Philip Wahle University of Gottingen Gottingen, Germany wahle@uni-goettingen.de\n\n"
        "Saif M. Mohammad National Research Council Canada Ottawa, Canada saif@nrc.ca"
    )
    assert _authors(body) == "Jan Philip Wahle, Saif M. Mohammad"


def test_what_follows_the_last_e_mail_is_an_affiliation():
    """`bge_cpack_xiao_2023.pdf`: name, address, place; the place is not a name."""
    body = (
        "Shitao Xiao stxiao@baai.ac.cn Beijing Academy of AI Beijing, China\n\n"
        "Niklas Muennighoff n.m@gmail.com HuggingFace Beijing, China"
    )
    assert _authors(body) == "Shitao Xiao, Niklas Muennighoff"


def test_code_spans_separate_names_on_one_line():
    """`ntm_graves_2014.pdf`; its affiliation line under them is not a name list."""
    body = (
        "Alex Graves `gravesa@example.com` Greg Wayne `gw@example.com` "
        "Ivo Danihelka `id@example.com`\n\nGoogle DeepMind, London, UK"
    )
    assert _authors(body) == "Alex Graves, Greg Wayne, Ivo Danihelka"


def test_a_date_stamp_and_orcid_marks_around_the_names():
    """Nature Communications prints the received date before the names and ORCID marks after."""
    body = (
        f"Received: 18 December 2025 Simon Schlehuber {_COPY} 1 , Moritz Gutsch (iD) 1, "
        f"Thomas Hendrickson[2] & Stephan von Delft {_COPY} 1,3 Accepted: 6 May 2026"
    )
    assert (
        _authors(body) == "Simon Schlehuber, Moritz Gutsch, Thomas Hendrickson, Stephan von Delft"
    )


def test_capitals_with_the_affiliation_in_normal_case():
    body = "ADA LOVELACE, YUE LI, and ZIYU LIU, University of Example, Example City, Country"
    assert _authors(body) == "ADA LOVELACE, YUE LI, ZIYU LIU"


def test_a_capitals_line_alone_is_not_a_name():
    """A subtitle in capitals (`hebb_1949.pdf`'s A NEUROPSYCHOLOGICAL THEORY) is not an author."""
    assert _authors("A NEUROPSYCHOLOGICAL THEORY\n\nD. O. HEBB McGill University") == "D. O. HEBB"


def test_a_roman_line_in_a_bold_block_is_an_affiliation():
    """`order_matters_vinyals_2015.pdf`: the names are bold, "Google Brain" under them is not."""
    body = "## **Oriol Vinyals, Samy Bengio, Manjunath Kudlur**\n\nGoogle Brain"
    assert _authors(body) == "Oriol Vinyals, Samy Bengio, Manjunath Kudlur"


def test_names_before_a_university_on_the_same_line():
    """`U11`: the date line under the names was stored as the authors."""
    body = (
        "Bruno Costa Florian Gunsilius University of Michigan Emory University\n\nOctober 1, 2026"
    )
    assert _authors(body) == "Bruno Costa Florian Gunsilius"


def test_names_set_as_a_plain_heading_are_read():
    """eLife's PDFs extract the author line as a heading."""
    body = "## Eric Jonas[1] *, Konrad Kording[2][,][3]\n\n1Department of Example, University of X"
    assert (
        _authors(body, title="## Automatic discovery of cell types")
        == "Eric Jonas, Konrad Kording"
    )


def test_a_heading_at_the_title_level_ends_the_block_a_sub_heading_does_not():
    head = (
        "# A Report on Things\n\n### Ada Lovelace\n\n#### Grace Hopper, Alan Turing\n\nSome text."
    )
    assert extract_metadata(head).authors == "Ada Lovelace, Grace Hopper, Alan Turing"
    head = (
        "# The Cost of Access\n\nJennifer Kemp\n\nInvest in Open Infrastructure,\n\n"
        "# Executive Summary\n"
    )
    assert extract_metadata(head).authors == "Jennifer Kemp"


def test_a_menu_of_one_word_lines_is_not_an_author_block():
    """A web page's language menu under its title (a wiki article): no names, and none invented."""
    head = "# Retrieval-augmented generation\n\nDeutsch\n\nBahasa Indonesia\n\nEspanol\n\nText."
    assert extract_metadata(head).authors is None


@pytest.mark.parametrize("furniture", ["Open Access", "Research Article"])
def test_page_furniture_set_like_a_name_is_not_one(furniture: str):
    assert _authors(f"**{furniture}**") is None


# ============================================================
# A year the document states past its head (2026-12-08)
# ============================================================

_FILLER = "Body text without any year in it at all. " * 120  # past the 3,000-character head


def test_a_copyright_year_at_the_end_beats_a_loose_year_in_the_head():
    md = f"# **A Paper**\n\nFirst seen in 2018.\n\n{_FILLER}\n\n{_COPY} The Author(s) 2025\n"
    assert extract_metadata(md).year == 2025


def test_a_publication_line_past_the_head_fills_a_blank_year():
    assert (
        extract_metadata(f"# **A Paper**\n\n{_FILLER}\n\nPublished online: 12 April 2022\n").year
        == 2022
    )
    assert (
        extract_metadata(f"# **A Paper**\n\n{_FILLER}\n\nPublished December 6, 2021.\n").year
        == 2021
    )


def test_a_sentence_about_other_work_is_not_a_stated_year():
    assert (
        extract_metadata(
            f"# **A Paper**\n\n{_FILLER}\n\nIt was published in 1998 by others.\n"
        ).year
        is None
    )


def test_a_year_the_head_states_is_not_overridden_by_the_text():
    md = f"# **A Paper**\n\nPublished: 3 March 2020\n\n{_FILLER}\n\n{_COPY} 2024 Reprint House\n"
    assert extract_metadata(md).year == 2020


def test_a_hyphen_moved_to_the_front_of_the_title_goes_back() -> None:
    """KI-110: `reranking_bert_nogueira_2019.pdf` reads `## - PASSAGE RE RANKING WITH BERT`."""
    from doc_assistant.ingest.metadata_extractor import extract_metadata

    body = "We use BERT for passage re-ranking. Re-ranking is the second stage.\n"
    md = "## - PASSAGE RE RANKING WITH BERT \n\n## **Rodrigo Nogueira**\n\n" + body
    assert extract_metadata(md).title == "PASSAGE RE-RANKING WITH BERT"
    # No dash opened the heading: the title is as the page prints it.
    plain = "## PASSAGE RE RANKING WITH BERT\n\n" + body
    assert extract_metadata(plain).title == "PASSAGE RE RANKING WITH BERT"
    # The text hyphenates no pair of the title, or two of them: left as read.
    none = "## - PASSAGE RE RANKING WITH BERT\n\nWe rank passages again with a model.\n"
    assert extract_metadata(none).title == "PASSAGE RE RANKING WITH BERT"
    two = "## - POST HOC CONCEPT BOTTLENECK MODELS\n\nA post-hoc method. A concept-bottleneck.\n"
    assert extract_metadata(two).title == "POST HOC CONCEPT BOTTLENECK MODELS"
    one = "## - POST HOC STOCHASTIC CONCEPT MODELS\n\nPost-hoc methods need no retraining.\n"
    assert extract_metadata(one).title == "POST-HOC STOCHASTIC CONCEPT MODELS"


# A year that is another paper's, or no year at all (2026-12-24)
_MADE_IN = (
    "# **A Paper**\n\nJane Quinn, Omar Reyes\n\n## Abstract\n\n{}\n\n" + _FILLER + "\n\n© 2019 X\n"
)


@pytest.mark.parametrize(
    "sentence",
    [
        "We build on the model of arXiv:1706.03762 and its successors.",
        "This was published by Smith et al. (1998) and never repeated.",
        "The effect was first published by Smith and Jones (1998), who used mice.",
        "Accuracy by age: (a) all, (b) young, (c) old. The survey of 1998 had fewer.",
        "Funded by grant 9912.4455 of the science office.",
    ],
)
def test_a_year_in_the_abstract_that_is_not_the_papers(sentence: str) -> None:
    assert extract_metadata(_MADE_IN.format(sentence)).year == 2019


def test_a_year_to_come_is_a_subject_not_a_date() -> None:
    assert extract_metadata("# **Towards 2050: a plan**\n\nJane Quinn, 2021\n").year == 2021
    assert extract_metadata("# **Towards 2050: a plan**\n\nJane Quinn\n").year is None


def test_a_paper_named_in_the_first_lines_does_not_date_this_one() -> None:
    """An arXiv web page has no *Abstract* heading, so its first lines run into the abstract."""
    md = "# **Ring Galaxies**\n\nThe galaxy first described by Hoag (1950), is the prototype.\n"
    assert extract_metadata(md).year is None


def test_the_year_of_a_report_by_someone_is_kept() -> None:
    assert extract_metadata("# **A Report**\n\nPrepared by Jane Quinn (2019)\n").year == 2019


def test_an_arxiv_number_dates_the_paper_only_in_its_own_place() -> None:
    stamp = "# **A Paper**\n\n## Abstract\n\nWords.\n\narXiv:1908.10084v1 [cs.CL] 27 Aug 2019\n"
    assert _extract_year(stamp) == 2019
    assert _extract_year("arXiv:1908.10084\n\n# **A Paper**\n\n## Abstract\n\nWords.\n") == 2019
    assert _extract_year("# **A Paper**\n\n## Abstract\n\nSee arXiv:1706.03762.\n") is None


def test_a_title_with_a_large_number_is_not_a_journal_line() -> None:
    assert extract_metadata("# **Learning from 10000 images**\n\nJane Quinn\n").title == (
        "Learning from 10000 images"
    )
    assert extract_metadata(
        "# J. Physiol. (1952) 117, 500-544\n\n# **Of Nerves in Squid**\n"
    ).title == ("Of Nerves in Squid")


def test_an_orcid_mark_read_as_letters_is_not_part_of_a_name() -> None:
    """The mark's glyphs come out as ``fc)`` in some Frontiers papers."""
    text = (
        "## A title about trust in the workplace\n\n"
        "Amanda Vega \u00a9 1*, Alexander Haro fc) 2 and Erika Cercado \u00a9 3\n\n## Abstract\n"
    )
    assert extract_metadata(text).authors == "Amanda Vega, Alexander Haro, Erika Cercado"
