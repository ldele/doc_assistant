"""The ingestion measures under evals/ingestion/: the runner, the text-format scorer, the guards.

The documents are not in the repository, so the end-to-end test builds a one-file corpus in a
temporary folder and scores it with the app's own reader.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from evals.ingestion.measure import __main__ as runner
from evals.ingestion.measure import common, fetch, text_formats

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
