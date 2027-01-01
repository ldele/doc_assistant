"""The ingestion measures under evals/ingestion/: the runner, the scorers, the guards.

The documents are not in the repository, so the end-to-end test builds a one-file corpus in a
temporary folder and scores it with the app's own reader.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from evals.ingestion.measure import __main__ as runner
from evals.ingestion.measure import (
    common,
    fetch,
    home,
    jats,
    marked_lists,
    metadata_warnings,
    passages,
    pdf_figures,
    pdf_tables,
    pdf_text,
    references,
    text_formats,
)

TEXT_FORMATS_TRUTH = common.TRUTH / "text-formats"


def _note(key: str) -> dict:
    return {
        "file": key,
        "headings": [{"level": 1, "text": "Methods of the study"}],
        "sections": [
            {
                "heading": "Methods of the study",
                "first": "We sampled twelve sites along the river in spring.",
                "last": "Every sample was weighed twice by two people.",
            }
        ],
        "tables": [{"first_cell": "Site name", "rows": 2, "cols": 2}],
        "furniture": [{"kind": "navigation", "string": "Skip to main content"}],
    }


HTML = """<html><body><nav>Skip to main content</nav><main>
<h1>Methods of the study</h1>
<p>We sampled twelve sites along the river in spring.</p>
<table><tr><th>Site name</th><th>Mass</th></tr><tr><td>North</td><td>7.2</td></tr></table>
<p>Every sample was weighed twice by two people.</p>
</main></body></html>"""


def test_the_scorer_finds_body_headings_and_tables_and_flags_furniture() -> None:
    md = "# Methods of the study\n\nWe sampled twelve sites along the river in spring.\n\n"
    md += "| Site name | Mass |\n| --- | --- |\n| North | 7.2 |\n\nSkip to main content\n"
    r = text_formats.score(_note("html/x.html"), md, b"", "html")
    assert r["body"] == 0.5  # the last sentence is missing
    assert r["head"] == 1.0 and r["hprec"] == 1.0
    assert r["grid"] == 1.0 and r["xgrid"] == 0
    assert r["furn"] == 1.0  # the navigation line was kept


def test_a_run_scores_a_document_with_the_apps_reader(tmp_path: Path) -> None:
    corpus, notes = tmp_path / "corpus", tmp_path / "notes"
    (corpus / "formats" / "html").mkdir(parents=True)
    (corpus / "formats" / "html" / "x.html").write_text(HTML, encoding="utf-8")
    (notes / "html").mkdir(parents=True)
    note = yaml.safe_dump(_note("html/x.html"))
    (notes / "html" / "x.html.yaml").write_text(note, encoding="utf-8")

    args = text_formats.parse_args(["t", "--corpus", str(corpus)])
    results = text_formats.run(args, notes_dirs=[notes])
    r = results["html/x.html"]
    assert r["body"] == 1.0 and r["head"] == 1.0 and r["grid"] == 1.0


def test_a_document_missing_from_the_corpus_is_skipped_not_fatal(tmp_path: Path) -> None:
    notes = tmp_path / "notes"
    (notes / "html").mkdir(parents=True)
    (notes / "html" / "x.html.yaml").write_text(
        yaml.safe_dump(_note("html/x.html")), encoding="utf-8"
    )
    args = text_formats.parse_args(["--corpus", str(tmp_path / "empty")])
    assert text_formats.run(args, notes_dirs=[notes]) == {}


def test_a_repository_note_wins_over_a_local_note_of_the_same_file(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    for d in (first, second):
        (d / "html").mkdir(parents=True)
        (d / "html" / "x.html.yaml").write_text("file: html/x.html\n", encoding="utf-8")
    (second / "html" / "y.html.yaml").write_text("file: html/y.html\n", encoding="utf-8")
    paths = text_formats.note_paths(tmp_path, [first, second])
    assert paths == [first / "html" / "x.html.yaml", second / "html" / "y.html.yaml"]


def test_the_runner_lists_categories_and_refuses_an_unknown_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert runner.main(["list"]) == 0
    assert "text-formats" in capsys.readouterr().out
    assert runner.main(["no-such-category"]) == 2


def test_the_corpus_folder_comes_from_the_argument_then_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PV_EVAL_CORPUS", str(tmp_path / "env"))
    assert common.corpus_root(str(tmp_path / "arg")) == (tmp_path / "arg").resolve()
    assert common.corpus_root() == (tmp_path / "env").resolve()
    monkeypatch.delenv("PV_EVAL_CORPUS")
    assert common.corpus_root() == common.REPO / "local" / "public-corpus"


def test_the_pdf_set_is_the_eval_papers_and_the_unseen_papers_with_springer_by_hand() -> None:
    files, _ = fetch.entries("pdf")
    names = [f["file"] for f in files]
    assert len(names) == len(set(names)) == 52
    assert sum(n.startswith("eval/") for n in names) == 28
    by_hand = {f["file"].split("/")[1][:3] for f in files if f["by_hand"]}
    assert by_hand == {"U07", "U08", "U09", "V01", "V02", "V03", "V07", "V08", "V09"}
    xml, _ = fetch.entries("jats")
    assert len(xml) == 18
    assert all(f["url"].endswith("/fullTextXML") and len(f["sha256"]) == 64 for f in xml)


def test_fetch_verify_only_reports_what_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    entry = {"file": "html/x.html", "url": "https://example.invalid/x", "sha256": "0" * 64}
    (manifests / "text-formats.yaml").write_text(yaml.safe_dump({"files": [entry]}), "utf-8")
    monkeypatch.setattr(fetch, "MANIFESTS", manifests)
    code = fetch.main(["text-formats", "--verify-only", "--corpus", str(tmp_path / "c")])
    assert code == 1 and "absent: html/x.html" in capsys.readouterr().out


# --- guards on what the repository holds ---


def _manifest() -> dict:
    path = common.MANIFESTS / "text-formats.yaml"
    manifest: dict = yaml.safe_load(path.read_text(encoding="utf-8"))
    return manifest


def test_no_committed_note_quotes_a_file_whose_licence_forbids_it() -> None:
    licence = {f["file"]: f.get("licence") for f in _manifest()["files"]}
    for note in TEXT_FORMATS_TRUTH.glob("*/*.yaml"):
        key = yaml.safe_load(note.read_text(encoding="utf-8"))["file"]
        assert licence.get(key) in common.COMMITTABLE_LICENCES, key


def test_every_committable_file_of_the_set_has_its_note_committed() -> None:
    committed = {
        yaml.safe_load(p.read_text(encoding="utf-8"))["file"]
        for p in TEXT_FORMATS_TRUTH.glob("*/*.yaml")
    }
    for entry in _manifest()["files"]:
        if entry.get("licence") in common.COMMITTABLE_LICENCES:
            assert entry["file"] in committed, entry["file"]


def test_the_quick_subset_names_files_of_the_set() -> None:
    files = {f["file"] for f in _manifest()["files"]}
    assert set(text_formats.QUICK) <= files


# --- PDF tables and figures ---


def _found(tables: list[tuple[int, list[list[str]]]], uncertain=(), lonely=()) -> dict:
    return {
        "pages_read": [],
        "tables": [{"page": p, "rows": rows} for p, rows in tables],
        "uncertain": list(uncertain),
        "lonely": list(lonely),
    }


def test_pieces_count_boxes_on_truth_pages_and_false_tables_elsewhere() -> None:
    found = _found([(3, [["a"]]), (3, [["b"]]), (5, [["c"]]), (9, [["d"]])], uncertain=[4])
    r = pdf_tables.score_pieces({3: 1, 4: 1, 5: 2}, found)
    assert r["truth"] == 4
    assert r["found"] == 3  # p3 one (of two boxes), p4 the doubted one, p5 one of two
    assert r["kept"] == 2 and r["extra"] == 1 and r["uncertain"] == 1
    assert r["false"] == 1  # page 9 holds no table
    # truth on chosen pages only: page 9 is not known, so it is not scored
    assert pdf_tables.score_pieces({3: 1, 4: 1, 5: 2}, found, whole_paper=False)["false"] == 0


def test_a_cell_counts_only_in_its_own_column() -> None:
    grid = {
        "page": 2,
        "header_rows": 1,
        "rows": [["Site", "Mass"], ["North", "7.2"], ["South", "1,5"]],
    }
    shifted = [["Site", "Mass"], ["", "North", "7.2"], ["South", "1.5"]]
    good = [["Site", "Mass"], ["North", "7.2"], ["South", "15"]]  # commas set aside
    r = pdf_tables.score_grid(grid, _found([(2, shifted), (2, good)]))
    assert r == {"cells": 4, "right": 4, "anywhere": 4}
    alone = pdf_tables.score_grid(grid, _found([(2, shifted)]))
    assert alone["right"] == 1 and alone["anywhere"] == 3  # South only; 1.5 is not 15
    assert pdf_tables.score_grid(grid, _found([(3, good)]))["right"] == 0  # another page


JATS = """<article><body>
<fig id="f1"><label>Figure 1</label><caption><p>Sites sampled along the river.</p></caption></fig>
<fig id="f1s"><label>Figure 1-figure supplement 1</label><caption><p>Online.</p></caption></fig>
<table-wrap><label>Table 1</label><table>
<tr><th>Site</th><th>Mass</th></tr><tr><td>North</td><td>7.2</td></tr><tr><td>South</td><td>1.5</td></tr>
</table></table-wrap></body></article>"""


def test_tables_and_figures_score_against_the_publishers_xml(tmp_path: Path) -> None:
    xml = tmp_path / "U01_PMC1.xml"
    xml.write_text(JATS, encoding="utf-8")
    assert jats.papers(tmp_path) == {"U01": xml}
    half = _found([(4, [["Site", "Mass"], ["North", "7.2"]]), (6, [["x", "y"]])])
    r = pdf_tables.score_xml(xml, half)
    assert r["xml_found"] == 1 and r["xml_cells"] == 6 and r["cells_hit"] == 4
    assert r["stray"] == 1 and r["shape_ok"] == 0  # 2 rows found of 3
    rows = [
        {
            "page": 2,
            "kind": "chart",
            "caption": "Figure 1. Sites sampled along the",
            "key": "figure 1",
            "method": "image_block",
        },
        {"page": 3, "kind": "chart", "caption": "", "key": None, "method": "largest_block"},
    ]
    f = pdf_figures.score(xml, rows)
    assert f["xml_figures"] == 1 and f["online_only"] == 1 and f["matched"] == 1
    assert f["no_label"] == 1 and f["caption_recall"] == [0.8] and f["caption_precision"] == [1.0]


def test_the_table_truth_names_files_of_the_pdf_manifest() -> None:
    files = {f["file"] for f in fetch.entries("pdf")[0]}
    for name in ("unseen.yaml", "eval-pages.yaml"):
        for key, paper in pdf_tables.load_truth(name).items():
            assert paper["file"] in files, key
            assert all(isinstance(p, int) and n >= 0 for p, n in paper["pieces"].items()), key
    unseen = pdf_tables.load_truth("unseen.yaml")
    grids = yaml.safe_load(pdf_tables.GRIDS.read_text(encoding="utf-8"))
    assert set(grids) <= set(unseen)
    truth_keys = set(unseen) | set(pdf_tables.load_truth("eval-pages.yaml"))
    assert set(pdf_tables.QUICK) <= truth_keys


def test_the_figures_quick_subset_has_publisher_xml() -> None:
    with_xml = {f["file"][:3] for f in fetch.entries("jats")[0]}
    assert set(pdf_figures.QUICK) <= with_xml


def test_every_unseen_paper_is_cc_by() -> None:
    for f in fetch.load_manifest("pdf-unseen")["files"]:
        assert f["licence"] == "CC-BY-4.0", f["file"]


# --- the scratch home, references, metadata and warnings ---


def test_a_home_is_never_the_owners_library_nor_a_non_ascii_path(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        home.check_home(common.REPO / "data")
    with pytest.raises(SystemExit):
        home.check_home(common.REPO / "data" / "inner")
    with pytest.raises(SystemExit):
        home.check_home(Path("C:/homes/café"))
    assert home.check_home(Path("C:/homes/eval-x")).name == "eval-x"


def test_a_paper_key_comes_from_its_file_name() -> None:
    assert home.key_of("U01_plos_0359542.pdf") == "U01"
    assert home.key_of("V12_arxiv_2610.40766.pdf") == "V12"
    assert home.key_of("resnet_he_2015.pdf") == "resnet_he_2015"


def test_a_reference_count_is_exact_for_a_numbered_list_and_within_two_for_author_year() -> None:
    exact = {"count": 40, "kind": "exact"}
    assert references.score_paper(40, exact)["within"]
    r = references.score_paper(39, exact)
    assert not r["within"] and r["short"] == 1 and r["recovered"] == 39
    est = {"count": 37, "kind": "estimate"}
    assert references.score_paper(35, est)["within"]
    r = references.score_paper(44, est)
    assert not r["within"] and r["over"] == 5 and r["recovered"] == 37
    assert references.score_paper(12, None) == {"parsed": 12, "count": None}


def test_a_stored_title_is_right_padded_cut_or_wrong() -> None:
    true = "Attention Is All You Need"
    assert metadata_warnings.title_kind("Attention is all you need", true)[0] == "right"
    assert metadata_warnings.title_kind("Attention Is All You Need Ashish Vaswani", true)[0] == (
        "padded"
    )
    assert metadata_warnings.title_kind("Attention Is All", true)[0] == "cut"
    assert metadata_warnings.title_kind("Provided proper attribution", true)[0] == "wrong"
    assert metadata_warnings.title_kind("", true)[0] == "blank"


def test_the_reference_and_metadata_truth_cover_files_of_the_pdf_set() -> None:
    files = {f["file"] for f in fetch.entries("pdf")[0]}
    for key, paper in references.load_truth().items():
        assert paper["file"] in files, key
        assert paper["kind"] in references.TOLERANCE and paper["count"] > 0, key
    meta = yaml.safe_load(metadata_warnings.META_TRUTH.read_text(encoding="utf-8"))
    keys = {home.key_of(f.split("/")[-1]) for f in files}
    assert set(meta["openalex"]) == keys
    assert all(v["year"] and v["title"] for v in meta["openalex"].values())


def test_the_home_quick_subset_names_files_of_the_pdf_set() -> None:
    files = [f["file"] for f in fetch.entries("pdf")[0]]
    for q in home.QUICK:
        assert sum(f.startswith(q) for f in files) == 1, q


def test_the_wide_docx_are_files_of_the_text_formats_set() -> None:
    files = {f["file"] for f in fetch.entries("text-formats")[0]}
    assert set(home.WIDE_DOCX) <= files


def test_a_passage_judgement_reads_the_prompt_the_rank_and_the_source() -> None:
    returned = [
        ("other.pdf", "Nothing here."),
        ("v09_paper.pdf", "Tonatia maresi: Least Concern"),
        ("v09_paper.pdf", "TONATIA MARESI is listed as least concern in Table 2"),
    ]
    r = passages.judge(["Tonatia maresi", "least concern"], ["v09_paper"], returned)
    assert r == {"in_prompt": True, "rank": 2, "source": True, "missing": []}
    spread = [("a.pdf", "BMI 27.1"), ("b.pdf", "current smoker")]
    r = passages.judge(["current smoker", "27.1", "kg"], ["u08"], spread)
    assert (r["in_prompt"], r["rank"], r["source"], r["missing"]) == (False, None, False, ["kg"])
    assert passages.judge(["x"], [], [("a.pdf", "x")])["source"] is None


def test_the_passage_cases_load_and_cite_documents_of_the_measured_home() -> None:
    from doc_assistant.eval import load_cases_yaml

    long = load_cases_yaml(passages.CASE_SETS["long-tables"])
    assert len(long) == 9
    assert all(c.expected_substrings and c.expected_citations for c in long)
    names = [f["file"].split("/")[-1] for f in fetch.entries("pdf")[0]]
    names += [w.split("/")[-1] for w in home.WIDE_DOCX]
    for c in long:
        assert any(cite in n for cite in c.expected_citations for n in names), c.id
    assert len(load_cases_yaml(passages.CASE_SETS["public"])) == 18


JATS_TEXT = """<article><front><article-meta><abstract>
<p>We sampled twelve rivers in spring and weighed every fish caught twice over.</p>
<sec><title>Supplementary Information</title><p>The online version contains extra material
for readers who want the whole data set at once.</p></sec></abstract></article-meta></front>
<body><sec><title>Methods of the study</title>
<p>Each site was visited on three mornings in a row by two people with nets and a bucket
of river water.</p>
<p>Fish were measured<xref>4</xref> with a ruler and released where they were caught.</p>
<fig><caption><p>Map of the twelve river sites used in the study area.</p></caption></fig>
</sec><sec><title>Funding</title><p>This work was paid for by a small grant from a river
trust.</p></sec></body></article>"""


def test_the_text_truth_is_the_abstract_and_body_without_back_matter(tmp_path: Path) -> None:
    xml = tmp_path / "U99_PMC1.xml"
    xml.write_text(JATS_TEXT, encoding="utf-8")
    truth = pdf_text.read_truth(xml)
    texts = [t for _, t in truth["paragraphs"]]
    assert texts[0].startswith("We sampled twelve rivers")
    assert not any("online version" in t or "river trust" in t or "Map of" in t for t in texts)
    assert ("title", "Methods of the study") in truth["paragraphs"]
    # A superscript glued to its word is two words, as in the PDF text.
    assert pdf_text.words("measured4 with") == ["measured", "4", "with"]
    assert ("trust", "this", "work") not in truth["all_runs"]  # runs follow the XML's order
    assert ("paid", "for", "by", "a", "small", "grant") in truth["all_runs"]


def test_text_scores_recall_order_and_added_words_by_kind(tmp_path: Path) -> None:
    xml = tmp_path / "U99_PMC1.xml"
    xml.write_text(JATS_TEXT, encoding="utf-8")
    truth = pdf_text.read_truth(xml)
    md = """<!-- page:1 -->
We sampled twelve rivers in spring and weighed every fish caught twice over.

<!-- page:2 -->
Fish were measured 4 with a ruler and released where they were caught.

River Journal 2026

Each site was visited on three mornings in a row by twopeople with nets and a bucket of river
water.
"""
    stored, pages = pdf_text.read_stored(md)
    r = pdf_text.score_paper(truth, stored, pages)
    assert r["paragraphs"] == 3 and r["placed"] == 3
    assert r["out_of_place"] == 1  # the methods' two paragraphs are stored the other way round
    assert 0.6 < r["found"] / r["runs"] < 1  # "twopeople" loses the runs across it
    assert r["added_kinds"]["joined"] == 1
    assert r["added_kinds"].get("other") == 3  # river journal 2026, on one page only


def test_a_garbled_run_and_a_repeated_line_are_told_apart() -> None:
    assert pdf_text._GARBLED.search("pppppppp")
    assert not pdf_text._GARBLED.search("gggg")  # a DNA sequence
    assert pdf_text._joined("decisionmaking", {"decision", "making"})
    assert not pdf_text._joined("making", {"decision", "making"})


def test_a_marked_list_stopped_early_is_flagged_when_it_is_not_the_beginning() -> None:
    truth = {"count": 12, "kind": "exact"}
    fine = {**references.score_paper(12, truth), "stored": 11, "early": [True, True], "why": None}
    wrong = {**fine, "early": [True, False]}
    lines = marked_lists.report({"A": fine, "B": wrong})
    assert "<--" not in lines[1]
    assert "<--" in lines[2]
    assert lines[-1].startswith("stopped early: 3 of 4")
    assert marked_lists._opening("12. Alder, A. The growth", 5) == "alder"
