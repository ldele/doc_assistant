"""Tests for tier-1 citation extraction (Phase 4).

Pure-logic tests — no DB. Matching is tested separately as an integration test.
"""

import pytest

from doc_assistant.ingest.citations import (
    _first_author_surname,
    _split_refs,
    _title_similarity,
    cited_up_to,
    detect_references_section,
    extract_from_markdown,
)

# ============================================================
# Section detection
# ============================================================


def test_detect_references_h2_bold():
    md = "# Paper\nfoo\n## **References**\n- author year title.\n"
    section = detect_references_section(md)
    assert section is not None
    start, end = section
    body = md[start:end]
    assert "author year title" in body


def test_detect_references_h4_caps():
    md = "intro\n\n#### REFERENCES\n- ref one\n- ref two\n"
    section = detect_references_section(md)
    assert section is not None


def test_detect_references_bibliography_alias():
    md = "intro\n\n## Bibliography\nfoo\n"
    assert detect_references_section(md) is not None


def test_detect_references_terminates_at_acknowledgements():
    md = (
        "## References\n"
        "- ref one with year 2020\n"
        "- ref two with year 2021\n"
        "## Acknowledgements\n"
        "This is gratitude.\n"
    )
    section = detect_references_section(md)
    assert section is not None
    body = md[section[0] : section[1]]
    assert "ref one" in body
    assert "gratitude" not in body


def test_no_references_section_returns_none():
    md = "# A lecture transcript\n\nThis is just prose.\n"
    assert detect_references_section(md) is None


# ============================================================
# Splitting
# ============================================================


def test_split_bullet_refs():
    block = (
        "- Author A. Title (1999). Journal.\n"
        "- Author B. Title (2000). Journal.\n"
        "- Author C. Title (2001). Journal.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 3


def test_split_numbered_refs():
    block = "1. Foo (1999).\n2. Bar (2000).\n3. Baz (2001).\n"
    parts = _split_refs(block)
    assert len(parts) == 3


# The faults measured on the public corpus (2026-11-30): each list below is made up, shaped
# like the reader's markdown of a real one.


def test_split_fills_a_numbering_gap_from_entries_read_into_one_line():
    # Two columns run together: entries 4 and 5 sit inside entry 3's text.
    block = (
        "- [1] A. Alpha. One title. In CVPR, 2015.\n"
        "- [2] B. Beta. Two title. In ICCV, 2016.\n"
        "- [3] C. Gamma. Three title. In NIPS, 2014. [4] D. Delta. Four title. In ECCV, 2012."
        " [5] E. Eps. Five title. In ICML, 2013.\n"
        "- [6] F. Phi. Six title. In CVPR, 2017.\n"
    )
    parts = _split_refs(block)
    assert [p[:5] for p in parts] == ["- [1]", "- [2]", "- [3]", "[4] D", "[5] E", "- [6]"]


def test_split_continues_the_numbering_after_the_last_line_start():
    block = (
        "11. Alpha A. One title. J Foo. 2021.\n"
        "12. Beta B. Two title. J Bar. 2021. 13. Gamma C. Three title. J Baz. 2022.\n"
        "14. Delta D. Four title. J Qux. 2020. 15. Eps E. Five title. Report; 2019.\n"
    )
    assert len(_split_refs(block)) == 5


def test_split_never_invents_a_missing_number():
    # Entry 3 is absent from the text: entry 2 keeps everything up to entry 4's line.
    block = (
        "1. Alpha A. One. J Foo. 2021.\n"
        "2. Beta B. Two. J Bar. 2021, vol 4. Gamma C. Three. 2022.\n"
        "4. Delta D. Four. J Qux. 2020.\n"
    )
    assert len(_split_refs(block)) == 3


def test_split_reads_bold_and_indented_numbers():
    block = (
        "**1.** Alpha A. One title. J Foo. 2021;3:1-9.\n\n"
        "**2.** Beta B. Two title. J Bar. 2020;4:2-8.\n\n"
        "   - **3.** Gamma C. Three title. J Baz. 2019;5:3-7.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 3
    assert (
        extract_from_markdown("d", "## References\n" + block)
        .citations[0]
        .raw_text.startswith("Alpha A.")
    )


def test_split_joins_an_unnumbered_bullet_to_the_entry_before_it():
    block = (
        "1. Alpha, A. Price effects in a field experiment on\n"
        "- electricity conservation. _Int. Econ. Rev._ 63, 1-2 (2022).\n"
        "2. Beta, B. Two title. _J. Econom._ 249, 3 (2025).\n"
        "3. Gamma, C. Three title. _Science_ 1, 4 (2024).\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 3
    assert "electricity conservation" in parts[0]


def test_split_bulleted_list_splits_an_unbulleted_entry_after_a_break():
    block = (
        "- Bayer, Justin and Osendorfer, Christian. One title. arXiv, 2013.\n"
        "- Cheng, Wei-Chen and Kok, Stanley. Two title. In Interspeech, 2014.\n\n"
        "Cho, Kyunghyun and van Merrienboer, Bart. Three title. arXiv, 2014.\n"
        "- Devlin, Jacob. Four title. In ACL, 2014.\n"
    )
    assert len(_split_refs(block)) == 4


def test_split_bulleted_list_keeps_a_continued_entry_whole():
    # A page break inside an entry: the text before the break does not end as an entry does.
    block = (
        "- Bayer, Justin. One title. In Proceedings of the IEEE Conference on\n\n"
        "Computer Vision and Pattern Recognition, 2013.\n"
        "- Cheng, Wei-Chen. Two title. In Interspeech, 2014.\n"
        "- Devlin, Jacob. Three title. In ACL, 2014.\n"
    )
    assert len(_split_refs(block)) == 3


def test_split_joins_an_indented_bullet_that_finishes_a_cut_entry():
    # A page break inside an entry: the reader nests the rest as an indented bullet.
    block = (
        "- Alpha, Ann. 2019. Survive and Resist: The\n\n"
        "   - Definitive Guide to Things. City University Press.\n"
        "- Beta, Bob. 2020. Two title. Other Press.\n"
        "   - Gamma, Cy. 2021. Three title. Third Press.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 3
    assert parts[0].endswith("City University Press.")


def test_split_keeps_the_entries_before_the_first_bullet():
    # The reader bullets some entries of an author-year list and not others.
    block = (
        "Bayer, Justin and Osendorfer, Christian. One title. arXiv, 2013.\n\n"
        "Bourlard, H. and Morgan, N. Two title. Kluwer, 1993.\n\n"
        "- Cheng, Wei-Chen and Kok, Stanley. Three title. In Interspeech, 2014.\n\n"
        "- Cho, Kyunghyun. Four title. arXiv, 2014.\n\n"
        "- Devlin, Jacob. Five title. In ACL, 2014.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 5
    assert parts[0].startswith("Bayer") and parts[1].startswith("Bourlard")


def test_split_reads_a_surname_with_a_spacing_accent_as_an_author():
    # A PDF text layer sets the accent of Koutník (U+00B4) as a character of its own.
    block = (
        "- Jaeger, Herbert. One title. Neural Networks, 2007.\n\n"
        "Kalchbrenner, N. and Blunsom, P. Two title. In EMNLP, 2013.\n\n"
        "Koutn\u00b4ik, Jan and Schmidhuber, J\u00a8urgen. Three title. arXiv, 2014.\n\n"
        "- Lin, Tsung-Yi. Four title. arXiv, 2014.\n"
        "- Marcus, Mitchell. Five title. Computational linguistics, 1993.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 5
    assert parts[2].startswith("Koutn")


def test_split_reads_past_a_page_number_between_two_entries():
    block = (
        "- Mikolov, Tomas. One title. PhD thesis, 2012.\n\n"
        "- Mikolov, Tomas and Zweig, Geoffrey. Two title. In SLT, 2012.\n\n"
        "7\n<!-- page:8 -->\n\n\n"
        "Mikolov, Tomas, Martin, Burget. Three title. In INTERSPEECH, 2010.\n\n"
        "- Pascanu, Razvan. Four title. arXiv, 2013.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 4
    assert parts[1].rstrip().endswith("-->")  # the page number is dropped, the marker kept
    assert parts[2].startswith("Mikolov, Tomas, Martin")


def test_split_joins_a_bullet_that_carries_on_a_cut_sentence():
    block = (
        "- Rogers, David. One title. J. Chem. Inf., 2010.\n\n"
        "- Ruddigkeit, Lars. Enumeration of 166 billion small molecules in the universe\n\n"
        "- database gdb-17. J. Chem. Inf., 52(11), 2012.\n\n"
        "- Rupp, Matthias. Three title. Phys. Rev. Lett., 2012.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 3
    assert parts[1].endswith("52(11), 2012.")


def test_split_keeps_an_entry_that_opens_on_a_surname_particle():
    # `van Bentham` after an entry cut short is an author, not the cut sentence going on.
    block = (
        "- Alpha, Ann. One title. In Proceedings of the\n\n"
        "- van Bentham, J. Two title. Kluwer, 1983.\n"
        "- Beta, Bob. Three title. Press, 2020.\n"
    )
    assert len(_split_refs(block)) == 3


def test_detects_a_numbered_list_with_no_heading():
    md = (
        "# A letter\n\nBody text citing [1] and [3].\n\n"
        "- [1] A. Alpha, Phys. Rev. Lett. 1, 1 (2018).\n"
        "- [2] B. Beta, Phys. Rev. D 2, 2 (2019).\n"
        "- [3] C. Gamma, JCAP 3, 3 (2020).\n"
    )
    result = extract_from_markdown("d", md)
    assert result.references_section_found
    assert result.count == 3


def test_a_short_bracketed_list_with_no_heading_is_not_a_reference_list():
    md = "# Notes\n\n[1] first step\n[2] second step\n\nDone.\n"
    assert detect_references_section(md) is None


def test_a_heading_with_a_full_stop_or_a_colon_opens_the_list():
    for heading in (
        "## References Cited.",
        "## References:",
        "## **Bibliography.**",
        "## \\ **References** )",  # one stray mark either side, as OCR leaves on a scan
    ):
        md = f"Body.\n\n{heading} \n\n1. A. Alpha, A paper. J. One 1, 1 (2018).\n"
        assert detect_references_section(md) is not None, heading


# A list numbered with bare numbers and no heading, the reader setting a quote mark before some
# entries and a bullet before others, with a page footer and marker between entries 3 and 4.
_BARE_LIST = (
    "## Acknowledgments\n\nWe thank the workshop.\n\n"
    "> 1 A. B. Alpha, A first book (Press, City, 1994).\n\n"
    "> 2 C. Beta, D. Gamma, A second paper. J. Two 10, 1-9 (2008).\n\n"
    "> 3 E. Delta, A third paper. J. Three 118, e2102 (2021).\n\n"
    "JOURNAL 3 of 4 https://doi.org/10.9999/journal.0001\n\n\n\n<!-- page:4 -->\n\n"
    "- 4 F. Epsilon, G. Zeta, A fourth paper whose entry the page cuts in\n\n"
    "<!-- page:5 -->\n\n"
    "the middle. J. Four 41, 203-226 (1997).\n\n"
    "- 5 H. Eta, A fifth paper. J. Five 5, 5 (2020).\n"
)


def test_a_bare_numbered_list_with_no_heading_is_read():
    result = extract_from_markdown("d", _BARE_LIST)
    assert result.references_section_found
    assert result.numbered
    assert result.count == 5
    assert result.citations[0].raw_text.startswith("A. B. Alpha")


def test_page_furniture_after_a_bare_entry_is_not_part_of_it():
    third, fourth = extract_from_markdown("d", _BARE_LIST).citations[2:4]
    assert third.doi is None
    assert "JOURNAL" not in third.raw_text
    assert fourth.raw_text.endswith("cuts in the middle. J. Four 41, 203-226 (1997).")


def test_a_bare_numbered_list_without_years_is_not_a_reference_list():
    md = "# Method\n\n1 Collect the samples.\n\n2 Weigh them.\n\n3 Record the weights.\n"
    result = extract_from_markdown("d", md)
    assert not result.references_section_found
    assert result.count == 0


# ============================================================
# First-author surname
# ============================================================


def test_surname_caps_with_initials_and():
    assert _first_author_surname("A. L. HODGKIN AND A. F. HUXLEY") == "hodgkin"


def test_surname_comma_format():
    assert _first_author_surname("Hodgkin, A. L.") == "hodgkin"


def test_surname_initials_after_name():
    assert _first_author_surname("Suarez LE, Yovel Y") == "suarez"


def test_surname_with_backslash_artifact():
    """Extraction sometimes leaves stray backslashes — they shouldn't break parsing."""
    assert _first_author_surname("D. H. HUBEL\\ AND T. N. WIESEL\\") == "hubel"


def test_surname_none_for_empty():
    assert _first_author_surname(None) is None
    assert _first_author_surname("") is None


# ============================================================
# Title similarity
# ============================================================


def test_title_similarity_identical():
    assert _title_similarity("foo bar baz", "foo bar baz") == 1.0


def test_title_similarity_different():
    s = _title_similarity("hello world", "completely unrelated text")
    assert s < 0.5


def test_title_similarity_handles_diacritics():
    """Normalization should make these effectively identical."""
    s = _title_similarity("Álvarez-Carretero S.", "Alvarez Carretero S")
    assert s > 0.9


# ============================================================
# End-to-end on synthetic markdown
# ============================================================


def test_extract_from_markdown_minimal():
    md = (
        "# A paper\n\n"
        "## References\n\n"
        "- Smith, J. (2020) On things. Journal.\n"
        "- Doe, J. (2021) On other things. Journal.\n"
        "- Roe, R. (2022) Yet more. Journal.\n"
    )
    r = extract_from_markdown("doc-1", md)
    assert r.references_section_found is True
    assert r.count == 3
    assert all(c.year is not None for c in r.citations)


def test_extract_from_markdown_no_section():
    md = "# A lecture\n\nNo references here.\n"
    r = extract_from_markdown("doc-1", md)
    assert r.references_section_found is False
    assert r.count == 0


# ============================================================
# What the body cites (the cross-check against the list)
# ============================================================

_EN_DASH = chr(0x2013)


def test_cited_up_to_reads_single_numbers_lists_and_ranges_before_the_list():
    md = (
        "As shown [1], and later [2, 3], and in [4" + _EN_DASH + "6].\n\n"
        "## References\n\n[1] A. B. (2020) One. J.\n[9] C. D. (2021) Nine. J.\n"
    )
    assert cited_up_to(md) == 6


def test_cited_up_to_reads_the_whole_text_when_no_list_was_found():
    """A list the parser missed is what the cross-check is for (KI-101)."""
    md = "Shown [1] and [2].\n\n|MI|Myocardial|References|\n[3] E. F. (2019) Three. J.\n"
    assert cited_up_to(md) == 3


def test_intervals_exponents_and_table_rows_are_not_citations():
    md = (
        "Cited [1] and [2] and [3] and [4] and [5].\n"
        "Age 92 [86" + _EN_DASH + "98] and p 10[-][60].\n"
        "| 25.3 | [7" + _EN_DASH + "90] |\n"
    )
    assert cited_up_to(md) == 5


def test_a_stray_bracket_far_past_the_citations_is_not_a_numbered_style():
    assert cited_up_to("See [1] and [2], and the year [100].") is None
    assert cited_up_to("No brackets at all.") is None


def test_a_list_whose_entries_open_with_their_number_is_numbered():
    numbered = "## References\n\n1. Smith J (2020) On things. Journal.\n2. Doe J (2021) More. J.\n"
    author_year = (
        "## References\n\n- Smith, J. (2020) On things. Journal.\n- Doe, J. (2021) More. J.\n"
    )
    assert extract_from_markdown("d", numbered).numbered is True
    assert extract_from_markdown("d", author_year).numbered is False


# --- a list the reader set in a table, or ran past another heading (KI-101) ------------------- #

_TABLE_PAGE = (
    "Body text that cites [1] to [6].\n\n"
    "|MI|Myocardial infarction|**References**|**References**|\n"
    "|---|---|---|---|\n"
    "|OR|Odds ratio|1.|Smith J. On things and how they are. J Things.|\n"
    "|SBP|Systolic blood pressure||2020;1:1-2.|\n"
    "|TG|Triglycerides|2.|Doe J. On more things. J Things. 2021;2:3-4.|\n"
    "|WC|Waist circumference||Roe R. Still entry two, continued. 2021.|\n"
    "|**Notes**|**Notes**|3.|Hoe H. Entry three. J Things. 2020;3:1-2.|\n\n"
    "## **Supplementary Information**\n\n"
    "4. Poe P. On other things. J Things. 2019;3:5-6.\n\n"
    "The online version contains supplementary material.\n\n"
    "5. 5. Lowe L. A number printed twice. J Things. 2018;4:7-8.\n\n"
    "## **Acknowledgements**\n\n"
    "We thank everyone.\n\n"
    "6. Moe M. The last entry. J Things. 2017;5:9-10.\n\n"
    "## **Funding**\n\n"
    "None.\n"
)


def test_a_references_heading_inside_a_table_is_read_with_its_rows() -> None:
    result = extract_from_markdown("d", _TABLE_PAGE)
    assert result.references_section_found and result.numbered
    raw = [c.raw_text for c in result.citations]
    assert len(raw) == 6
    assert raw[0].startswith("Smith J") and "2020;1:1-2." in raw[0]
    assert "Myocardial" not in " ".join(raw) and "Odds ratio" not in " ".join(raw)
    assert "Still entry two" in raw[1]


def test_a_numbered_list_goes_on_past_headings_set_between_its_entries() -> None:
    raw = [c.raw_text for c in extract_from_markdown("d", _TABLE_PAGE).citations]
    assert [r[:6] for r in raw[3:]] == ["Poe P.", "Lowe L", "Moe M."]
    assert not any("We thank" in r or "supplementary material" in r for r in raw)


def test_the_list_stops_at_the_first_number_it_does_not_print() -> None:
    """Nothing is invented: a later list that starts again from 1 is not read into this one."""
    md = (
        "## References\n\n1. Smith J. One. J. 2020.\n2. Doe J. Two. J. 2021.\n"
        "3. Roe R. Three. J. 2022.\n\n## Appendix\n\n1. First step of a method.\n\n"
        "5. Moe M. Five, with four missing. J. 2023.\n"
    )
    assert extract_from_markdown("d", md).count == 3


def test_a_line_start_heading_leaves_a_table_that_names_references_alone() -> None:
    md = (
        "|Section|Pages|\n|---|---|\n|References|12|\n\n"
        "## References\n\n1. Smith J. One. J. 2020.\n2. Doe J. Two. J. 2021.\n"
        "3. Roe R. Three. J. 2022.\n"
    )
    assert extract_from_markdown("d", md).count == 3


# --- an entry set past the section's end, a link-only entry, a page marker ------------------- #


def test_a_number_the_list_skips_is_found_past_the_heading_that_ended_it() -> None:
    """Two columns read as one can set an entry behind the next heading: it goes back in place."""
    md = (
        "## References\n\n1. Smith J. One. J Things. 2020.\n2. Doe J. Two. J Things. 2021.\n"
        "3. Roe R. Three. J Things. 2022.\n5. Moe M. Five. J Things. 2023.\n\n"
        "## Publisher's note\n\nClaims stay neutral.\n\n"
        "4. Lowe L. Four, set after the note. J Things. 2019.\n"
    )
    raw = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert [r[:5] for r in raw] == ["Smith", "Doe J", "Roe R", "Lowe ", "Moe M"]


def test_a_number_the_text_never_prints_stays_missing() -> None:
    md = (
        "## References\n\n1. Smith J. One. J Things. 2020.\n2. Doe J. Two. J Things. 2021.\n"
        "3. Roe R. Three. J Things. 2022.\n5. Moe M. Five. J Things. 2023.\n\n"
        "## Funding\n\nNone.\n"
    )
    assert extract_from_markdown("d", md).count == 4


def test_a_numbered_entry_that_is_only_a_link_is_kept() -> None:
    md = (
        "## References\n\n[1] Smith J. One. J Things. 2020.\n"
        "[2] https://github.com/example/tool\n[3] Doe J. Two. J Things. 2021.\n"
    )
    raw = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert raw == [
        "Smith J. One. J Things. 2020.",
        "https://github.com/example/tool",
        "Doe J. Two. J Things. 2021.",
    ]


def test_a_short_line_with_no_number_and_no_year_is_still_dropped() -> None:
    md = (
        "## References\n\nSmith J. One. J Things. 2020.\n\nsee www.example.org\n\n"
        "Doe J. Two. J Things. 2021.\n"
    )
    assert "www.example.org" not in " ".join(
        c.raw_text for c in extract_from_markdown("d", md).citations
    )


def test_a_page_marker_inside_an_entry_leaves_its_text() -> None:
    md = (
        "## References\n\n1. Smith J. One that runs over\n<!-- page:12 -->\n"
        "a page break. J Things. 2020.\n2. Doe J. Two. J Things. 2021.\n"
        "3. Roe R. Three. J Things. 2022.\n"
    )
    first = extract_from_markdown("d", md).citations[0]
    assert "page:" not in first.raw_text and "<!--" not in first.raw_text
    assert "over a page break" in first.raw_text


# --- a list set after the next section, behind a figure and a table --------------------------- #

_DEFERRED = (
    "Body that cites [1] to [3].\n\n## **REFERENCES**\n\n"
    "**----- Start of picture text -----**<br>\nImages GT Model-A<br>"
    "**----- End of picture text -----**<br>\n\n"
    "Fig. 7. Examples of the results of both models, side by side on one page.\n\n"
    "|Model|AP|\n|---|---|\n|A|70.4|\n\n"
    "## **5 CONCLUSION**\n\nWe present a simple block and show where it helps.\n\n"
)


def test_a_numbered_list_set_after_the_next_section_is_read() -> None:
    md = _DEFERRED + (
        "- [1] Smith J. One. J Things. 2020.\n\n- [2] Doe J. Two. J Things. 2021.\n\n"
        "- [3] Roe R. Three. J Things. 2022.\n"
    )
    result = extract_from_markdown("d", md)
    raw = [c.raw_text for c in result.citations]
    assert result.numbered and len(raw) == 3
    assert not any("picture text" in r or "Fig. 7" in r or "|Model|" in r for r in raw)


def test_a_list_of_steps_after_the_section_is_not_taken_as_references() -> None:
    md = _DEFERRED + ("1. Load the images.\n\n2. Train the model.\n\n3. Score the results.\n")
    raw = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert not any("Load the images" in r for r in raw)


def test_an_author_year_list_is_kept_over_a_numbered_list_after_it() -> None:
    md = (
        "## References\n\nSmith J. 2020. One. J Things.\n\nDoe J. 2021. Two. J Things.\n\n"
        "Roe R. 2022. Three. J Things.\n\n## Appendix\n\n"
        "1. Moe M. A cited note. 2019.\n\n2. Lowe L. Another. 2018.\n\n"
        "3. Poe P. A third. 2017.\n"
    )
    raw = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert [r[:5] for r in raw] == ["Smith", "Doe J", "Roe R"]


# Bold first authors, entries ending on a PMID or a link (eLife), and author-year lists the
# reading order breaks up (two-column journals). Made-up entries in the journals' shapes.


def test_split_reads_bold_first_authors_whose_entries_end_on_a_pmid_or_a_link():
    block = (
        "- **Alpha AB** , Beta C. 2020. One title. _Journal_ **19** :353-361. DOI: https://doi.org/"
        "10.1/x, PMID: 32048687\n\n"
        "**Gamma D** , Delta E. 2021. Two title. _Journal_ **5** :e2. DOI: https://doi.org/10.1/"
        "s1046-2023(03)00029-x\n\n"
        "**Epsilon F** . 2022. Three title. Computer Software. https:// cran.r-project.org/web/x/"
        "index.html\n\n"
        "**\u00d6zt\u00fcrk-\u00c7olak A** , Zeta G. 2024. Four title. _Genetics_ "
        "**227** :1. PMID: 1\n\n"
        "- **Eta H** , Theta I. 2023. Five title. _Journal_ **2** :3. PMID: 2\n"
        "- **Iota J** . 2023. Six title. _Journal_ **2** :4. PMID: 5\n"
        "- **Kappa K** . 2024. Seven title. _Journal_ **2** :5. PMID: 6\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 7
    assert parts[3].startswith("**\u00d6zt")


def test_split_parts_bold_authors_run_into_one_line_a_group_author_too():
    block = (
        "- **Alpha AB** , Beta C. 2018. One. _Genetics_ **210** :357. PMID: 30287514 "
        "**Beta DR** , "
        "Gamma LE. 2008. Two. _BMC_ **9** :90. PMID: 18803813\n\n"
        "- **Gamma JA** , Delta G. 2024. Three. _Review_ **32** :869. PMID: 38602883 "
        "**World Health Organization** . 2022. Four. Geneva.\n"
        "- **Zhang X** , Yu HW. 2014. Five. _Frontiers_ **5** :689.\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 5
    assert parts[3].startswith("**World Health Organization**")


def test_split_reads_past_a_page_footer_set_as_n_of_m():
    block = (
        "- **Alpha AB** , Beta C. 2002. One. _Cytology_ **219** :1-60. PMID: 12211627\n\n\n"
        "17 of 20\n\n<!-- page:18 -->\n\n\n"
        "**Beta A** , Gamma SJ. 2024. Two. _Genetics_ **227** :2. PMID: 38301657\n\n"
        "- **Gamma B** . 2025. Three. _Journal_ **1** :1. PMID: 3\n"
        "- **Delta C** . 2025. Four. _Journal_ **1** :2. PMID: 4\n"
    )
    parts = _split_refs(block)
    assert len(parts) == 4
    assert "17 of 20" not in parts[0]


def test_split_parts_author_year_entries_run_onto_one_line():
    block = (
        "Bannikova E. Y., Vakulik V. G., 2011, MNRAS, 411, 557 Bell E. F., McIntosh D. H., 2003, "
        "ApJS, 149, 289\n\n"
        "Zhang A., Kong X., 2025, ApJS, 279, 52 van den Bosch F. C., Aquino D., 2008, MNRAS, "
        "387, 79\n\n"
        "Graham A. W., 2005, Publ. Astron. Soc. Australia, 22, 118 Gil de Paz A., Madore B. F., "
        "2005, ApJS, 156, 345\n"
    )
    parts = _split_refs(block)
    assert [p.split(",")[0] for p in parts] == [
        "Bannikova E. Y.",
        "Bell E. F.",
        "Zhang A.",
        "van den Bosch F. C.",
        "Graham A. W.",
        "Gil de Paz A.",
    ]


def test_split_keeps_a_volume_and_page_inside_one_entry():
    # A number then a capitalised word inside an entry is not a new author without initials.
    block = (
        "Alpha A., 2001, Proc. SPIE 4841 Instrument Design, 12\n\n"
        "Beta B., 2002, ApJ, 570, 100\n\nGamma C., 2003, ApJ, 580, 200\n"
    )
    assert len(_split_refs(block)) == 3


_SCRAMBLED = (
    "We thank the survey team.\n\n## **DATA AVAILABILITY**\n\n"
    "The data are public (Dey et al. 2019).\n\n"
    "Kelvin L. S., Hasan I., 2023, MNRAS, 520, 2484\n\n"
    "- Meert A., Vikram V., 2015, MNRAS, 446, 3943\n\n"
    "Yang X., et al., 2021, ApJ, 909, 143\n\n"
    "## **REFERENCES**\n\n"
    "Abraham L., Abraham S., 2025, ApJ, 978, 137\n\n"
    "Baldry I. K., Glazebrook K., 2004, ApJ, 600, 681\n\n"
    "Bertin E., Arnouts S., 1996, A&AS, 117, 393\n\n"
    "## **APPENDIX A: INDIVIDUAL GALAXY ATLAS**\n\n"
    "Figures A1-A6 show the individual decomposition figures.\n\n"
    "Blanton M. R., et al., 2001, AJ, 121, 2358\n\n"
    "Dom\u00ednguez S\u00e1nchez H., Huertas-Company M., Tuccillo D., \n\n"
    "Fischer J. L., 2018, MNRAS, 476, 3661\n\n"
    "Kauffmann G., et al., 2003, MNRAS, 341, 54\n\n"
    "**Figure A1.** Individual galaxy decomposition figures.\n"
)


def test_an_author_year_list_broken_by_reading_order_is_read_whole():
    raw = [c.raw_text for c in extract_from_markdown("d", _SCRAMBLED).citations]
    assert [r.split(",")[0] for r in raw] == [
        "Kelvin L. S.",
        "Meert A.",
        "Yang X.",
        "Abraham L.",
        "Baldry I. K.",
        "Bertin E.",
        "Blanton M. R.",
        "Dom\u00ednguez S\u00e1nchez H.",
        "Kauffmann G.",
    ]
    assert "Fischer J. L." in raw[7]  # an author list cut by a paragraph break carries on
    assert not any("Figures A1" in r or "data are public" in r for r in raw)


def test_entries_outside_the_section_need_a_run_and_the_list_order():
    # Two paragraphs before the heading are too few; entries after an appendix heading that sort
    # before the list's last are another list.
    md = (
        "Kelvin L. S., 2023, MNRAS, 520, 2484\n\nYang X., 2021, ApJ, 909, 143\n\n"
        "## References\n\nSmith J., 2020, ApJ, 1, 2\n\nTaylor K., 2021, ApJ, 3, 4\n\n"
        "## Appendix\n\nAbel A., 2001, AJ, 1, 1\n\nBaker B., 2002, AJ, 2, 2\n\n"
        "Cole C., 2003, AJ, 3, 3\n"
    )
    raw = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert [r.split(",")[0] for r in raw] == ["Smith J.", "Taylor K."]


def test_a_running_header_inside_the_list_is_not_an_entry():
    header = "Alpha, Beta _et al_ . eLife 2023;12:e84566. DOI: https://doi.org/10.7554/eLife.84566"
    pages = "".join(
        f"<!-- page:{n} -->\n\n{header}\n\nBody text of page {n}, long enough to be a page.\n\n"
        for n in range(1, 5)
    )
    md = pages + (
        "## References\n\n**Alpha AB** , Beta C. 2020. One. _J_ **1** :1. PMID: 1\n\n"
        f"<!-- page:5 -->\n\n{header}\n\n"
        "**Beta CD** , Gamma E. 2021. Two. _J_ **2** :2. PMID: 2\n\n"
        "**Gamma EF** . 2022. Three. _J_ **3** :3. PMID: 3\n"
    )
    raw = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert len(raw) == 3
    assert not any("eLife 2023;12" in r for r in raw)


def test_a_table_at_the_foot_of_a_page_does_not_join_two_entries():
    """A table with no caption is stored last on its page, there in the middle of the list."""
    table = (
        "<!-- table:rules:page=2:begin -->\n<!-- table-extracted-by: rules page=2 table=1 -->\n"
        "| Author(s) | Year |\n| --- | --- |\n| Suarez | 2022 |\n<!-- table:rules:page=2:end -->"
    )
    before = "**Bassett DS**, Bullmore ET. 2009. Human brain networks. _Curr Opin Neurol_ 22:340."
    after = "**Bassett DS**, Porter MA. 2013. Robust detection of communities. _Chaos_ 23:013142."
    md = f"## References\n\n{before}\n\n2 of 25\n\n{table}\n<!-- page:3 -->\n\n{after}\n"
    found = [c.raw_text for c in extract_from_markdown("d", md).citations]
    assert len(found) == 2
    assert not any("Suarez" in entry or "table" in entry for entry in found)


# ============================================================
# Lists cut short or run together (2026-12-29)
# ============================================================

_SURNAMES = (
    "Abel",
    "Bohr",
    "Curie",
    "Dirac",
    "Euler",
    "Fermi",
    "Gauss",
    "Hertz",
    "Ising",
    "Jones",
)


def _author_year(names: tuple[str, ...], *, last_page: int = 60) -> list[str]:
    """Made-up entries that end on a page number, as many styles print them."""
    return [
        f"{n}, A., and Other, B. ({1990 + i}). A study of things number {n}. J. Tests {i + 3}, "
        f"{40 + 7 * i}. {last_page + 13 * i}."
        for i, n in enumerate(names)
    ]


def _surnames_read(markdown: str) -> list[str]:
    result = extract_from_markdown("d", markdown)
    return [c.raw_text.split(",")[0].split(" ")[0] for c in result.citations]


def test_a_page_number_that_ends_an_entry_does_not_number_the_next_one():
    entries = _author_year(_SURNAMES)
    md = "# T\n\nBody.\n\n## References\n\n" + "\n\n".join(entries) + "\n"
    result = extract_from_markdown("d", md)
    assert _surnames_read(md) == list(_SURNAMES)
    assert not result.numbered


def test_a_numbered_list_run_onto_one_line_is_still_split_past_the_page_numbers_in_it():
    line = " ".join(f"{i}. {e}" for i, e in enumerate(_author_year(_SURNAMES[:5]), start=1))
    result = extract_from_markdown("d", f"# T\n\n## References\n\n{line}\n")
    assert [c.number for c in result.citations] == ["1", "2", "3", "4", "5"]


def test_a_heading_with_no_word_in_it_does_not_end_the_list():
    e = _author_year(_SURNAMES)
    md = (
        "# T\n\n## References\n\n" + "\n\n".join(e[:4]) + "\n\n<!-- page:9 -->\n\n## **ll**\n\n"
        "" + "\n\n".join(e[4:]) + "\n\n## Appendix\n\nMore text.\n"
    )
    assert _surnames_read(md) == list(_SURNAMES)


def test_an_author_year_list_goes_on_past_whole_sections_set_inside_it():
    e = _author_year(_SURNAMES)
    prose = "The method was tried on several samples and it behaved as expected in each of them."
    md = (
        "# T\n\n## References\n\n" + "\n\n".join(e[:1]) + f"\n\n## What comes next\n\n{prose}\n\n"
        f"{prose}\n\n{prose}\n\n## Closing words\n\n{prose}\n\n" + "\n\n".join(e[1:]) + "\n"
    )
    assert _surnames_read(md) == list(_SURNAMES)


def test_one_odd_paragraph_does_not_stop_a_list_that_goes_on_past_a_heading():
    e = _author_year(_SURNAMES)
    odd = "the committee on standards. Rules for tests, third printing, 1994."
    md = (
        "# T\n\n## References\n\n" + "\n\n".join(e[:3]) + "\n\n## Closing words\n\nSome prose.\n\n"
        "" + "\n\n".join([*e[3:6], odd, *e[6:]]) + "\n"
    )
    names = _surnames_read(md)
    assert [n for n in names if n in _SURNAMES] == list(_SURNAMES)


def test_a_second_list_that_starts_again_from_a_is_not_joined_to_the_first():
    first, second = _author_year(_SURNAMES), _author_year(("Aston", "Bragg", "Compton", "Debye"))
    md = (
        "# T\n\n## References\n\n" + "\n\n".join(first) + "\n\n## Appendix\n\nProofs.\n\n"
        "" + "\n\n".join(second) + "\n"
    )
    assert _surnames_read(md) == list(_SURNAMES)


def test_entries_past_a_heading_that_are_in_no_order_are_another_list():
    # Given names first: a letter past the list's last proves nothing when the run has no order.
    first = [f"{n} Other. A study of {n}. J. Tests, {1990 + i}." for i, n in enumerate(_SURNAMES)]
    second = ["Yann Late", "Kai Early", "Dora Middle"]
    appendix = [f"{n}, and Some One. Another study. J. Tests, 2001." for n in second]
    md = (
        "# T\n\n## References\n\n" + "\n\n".join(first) + "\n\n## Appendix\n\nProofs.\n\n"
        "" + "\n\n".join(appendix) + "\n"
    )
    assert _surnames_read(md) == list(_SURNAMES)


@pytest.mark.parametrize("heading", ["Reference List", "**Reference List**", "List of References"])
def test_reference_list_is_a_references_heading(heading: str):
    md = f"# T\n\n## {heading}\n\n" + "\n\n".join(_author_year(_SURNAMES)) + "\n"
    assert _surnames_read(md) == list(_SURNAMES)


def test_split_parts_entries_that_end_on_a_bracketed_identifier():
    entries = [
        f"{n} AB, Other C. A study of {n} things. J Tests {1990 + i};4:10-19. [PubMed: 10{i}22{i}]"
        for i, n in enumerate(_SURNAMES)
    ]
    block = "\n\n".join(entries[:6]) + "\n\n" + "\n\n".join(f"- {e}" for e in entries[6:])
    assert _split_refs(block)[:6] == entries[:6]
    assert len(_split_refs(block)) == len(entries)
