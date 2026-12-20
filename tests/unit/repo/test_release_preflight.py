"""Guards for the release preflight (`scripts/release_preflight.py`).

Two jobs:
1. Run the checks that are cheap and always-true-in-CI as ordinary tests, so a regression fails on
   every push rather than only when someone remembers to run the preflight before a release.
2. Pin the preflight's own logic, because two of its checks were WRONG on their first run and both
   failed in the "looks green" direction — the dangerous one.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from scripts import release_preflight as preflight
from scripts.release_preflight import (
    BACKEND_REQUIRED,
    _just_recipes,
    check_backend_contents,
    check_dev_commands,
    check_versions,
    collect_versions,
)

# --- checks worth running on every push, not just at release time -----------------


def test_all_version_strings_agree() -> None:
    """v0.4.0 bumped four of them and missed `uv.lock`.

    CI and the Docker build install with `--locked`, which fails rather than re-resolving, so the
    job died *before* the gates ran — a red build that looked like a broken runner, on `main`, for
    days. Cheap to check, expensive to miss."""
    result = check_versions()
    assert result.status == "PASS", f"{result.detail}: {result.notes}"


def test_every_file_carrying_a_version_is_actually_read() -> None:
    """The list of sources, pinned — because the second version bug was a file nobody opened.

    `apps/desktop/src-tauri/Cargo.toml` and its lock sat at 0.4.1 through v0.4.2, v0.5.0 and
    v0.5.1 while `check_versions` reported green, because it never read them and neither did
    `docs/RELEASE.md` §1. The test above cannot catch that: agreement among the files you *do*
    read says nothing about the one you skip. Adding a version-carrying file to the repo means
    adding it here and to the runbook table."""
    assert set(collect_versions()) == {
        "pyproject.toml",
        "uv.lock",
        "src/doc_assistant/__init__.py",
        "apps/desktop/package.json",
        "apps/desktop/package-lock.json",
        'apps/desktop/package-lock.json (packages[""])',
        "apps/desktop/src-tauri/tauri.conf.json",
        "apps/desktop/src-tauri/Cargo.toml",
        "apps/desktop/src-tauri/Cargo.lock",
    }


def test_no_version_source_reads_as_a_placeholder() -> None:
    """A reader that quietly stops finding its value must not be able to look like agreement.

    Every miss returns a sentinel — `(not found)`, `(missing)` — and sentinels compare equal to
    each other, so a broken parse in *all* sources would make `check_versions` pass on nine
    identical placeholders. Requiring each value to look like a version closes that."""
    unparsed = {k: v for k, v in collect_versions().items() if not re.match(r"^\d+\.\d+\.\d+", v)}
    assert not unparsed, f"not version strings — the reader is broken, not the version: {unparsed}"


def test_no_developer_commands_in_shipped_ui() -> None:
    """The app's only failure message once read "backend unreachable. Run `just api`" (KI-39).

    A task runner and a repository recipe, shown to someone who installed an .exe. Anything a user
    is told to run must exist on their machine."""
    result = check_dev_commands()
    assert result.status == "PASS", f"{result.detail}: {result.notes}"


# --- the preflight's own logic (both of these were wrong on the first run) ---------


def _backend(root: Path, *, onnx_yaml: bool = True, models: bool = True) -> Path:
    """A frozen backend folder in the one-dir shape, with or without what KI-34 lost."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "doc-assistant-api.exe").write_bytes(b"MZ" + b"\0" * 1024)
    onnx = root / BACKEND_REQUIRED[0]
    onnx.mkdir(parents=True)
    if onnx_yaml:
        (onnx / "layout_rf.yaml").write_text("model: rf\n", encoding="utf-8")
    if models:
        (root / BACKEND_REQUIRED[1] / "models--BAAI--bge-base-en-v1.5").mkdir(parents=True)
    return root


def _point_at(monkeypatch: pytest.MonkeyPatch, root: Path, floor_mib: float = 0.0) -> None:
    monkeypatch.setattr(preflight, "BACKEND", root)
    monkeypatch.setattr(preflight, "BACKEND_EXE", root / "doc-assistant-api.exe")
    monkeypatch.setattr(preflight, "BACKEND_MIN_MIB", floor_mib)


def test_a_complete_backend_folder_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _point_at(monkeypatch, _backend(tmp_path))
    assert check_backend_contents().status == preflight.OK


def test_the_KI34_build_fails_by_path_not_by_luck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KI-34 shipped without PyMuPDF's layout YAML and could not read a PDF. The one-file build
    could only see that as a size cliff; the folder is checked for the files themselves."""
    _point_at(monkeypatch, _backend(tmp_path, onnx_yaml=False))
    check = check_backend_contents()
    assert check.status == preflight.FAIL
    assert "onnx/*.yaml" in check.detail


def test_a_missing_model_cache_or_a_short_folder_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _point_at(monkeypatch, _backend(tmp_path / "a", models=False))
    assert check_backend_contents().status == preflight.FAIL
    _point_at(monkeypatch, _backend(tmp_path / "b"), floor_mib=1.0)  # a few KB, floor 1 MiB
    check = check_backend_contents()
    assert check.status == preflight.FAIL and "below" in check.detail


def test_just_recipes_are_read_from_the_justfile() -> None:
    """`just` is an ordinary English word.

    Matching `just \\w+` flagged "just now", "just a" and "just the" — three false positives on the
    first run. Only a real recipe name makes `just X` a command, so the names come from the
    justfile."""
    recipes = _just_recipes()
    assert {"api", "sidecar", "test"} <= recipes, f"parsed recipes look wrong: {sorted(recipes)}"
    for prose_word in ("now", "a", "the", "before"):
        assert prose_word not in recipes


@pytest.mark.parametrize("phrase", ["just now", "just a moment", "just the tags"])
def test_ordinary_english_is_not_a_dev_command(phrase: str) -> None:
    """Pins the false-positive fix: prose containing "just" must never trip the check."""
    word = phrase.split()[1]
    assert word not in _just_recipes()


# --- does `versions` actually CATCH a drift, or only read the files? --------------


VERSION_FILES: dict[str, str] = {
    "pyproject.toml": '[project]\nname = "doc-assistant"\nversion = "{v}"\n',
    "uv.lock": '[[package]]\nname = "doc-assistant"\nversion = "{v}"\n',
    "src/doc_assistant/__init__.py": '__version__ = "{v}"\n',
    "apps/desktop/package.json": '{{"name": "doc-assistant-desktop", "version": "{v}"}}\n',
    "apps/desktop/package-lock.json": (
        '{{"name": "doc-assistant-desktop", "version": "{v}", '
        '"packages": {{"": {{"name": "doc-assistant-desktop", "version": "{v}"}}}}}}\n'
    ),
    "apps/desktop/src-tauri/tauri.conf.json": '{{"version": "{v}"}}\n',
    "apps/desktop/src-tauri/Cargo.toml": (
        '[package]\nname = "doc-assistant-desktop"\nversion = "{v}"\n'
    ),
    "apps/desktop/src-tauri/Cargo.lock": (
        'version = 3\n\n[[package]]\nname = "serde"\nversion = "1.0.0"\n\n'
        '[[package]]\nname = "doc-assistant-desktop"\nversion = "{v}"\n'
    ),
}


def _fake_repo(tmp_path: Path, *, drifted: str | None = None) -> Path:
    """A minimal tree carrying all nine version strings, one optionally left behind at 0.4.1."""
    for rel, template in VERSION_FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(template.format(v="0.4.1" if rel == drifted else "9.9.9"), encoding="utf-8")
    return tmp_path


def test_the_control_passes_when_every_source_agrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without this, the drift tests below could pass for the wrong reason (a broken reader)."""
    monkeypatch.setattr(preflight, "ROOT", _fake_repo(tmp_path))
    result = check_versions()
    assert result.status == "PASS", f"{result.detail}: {result.notes}"
    assert "9.9.9" in result.detail


@pytest.mark.parametrize("drifted", sorted(VERSION_FILES))
def test_a_version_left_behind_in_any_single_file_fails(
    drifted: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One stale file out of nine must fail — for **every** file, not just the ones we remember.

    Parametrised over the source list rather than spot-checked, because the failure this guards
    was a file that was never looked at: a hand-written test would have covered the five someone
    already had in mind, which is exactly the set that was not the problem. `Cargo.toml` and
    `Cargo.lock` shipped at 0.4.1 through three tagged releases."""
    monkeypatch.setattr(preflight, "ROOT", _fake_repo(tmp_path, drifted=drifted))
    result = check_versions()
    assert result.status == "FAIL", f"a stale {drifted} went unnoticed"
    assert any(drifted in note and "0.4.1" in note for note in result.notes), (
        f"the report must name the stale file and its value; got {result.notes}"
    )


# --- artifact_fresh: history, not mtimes -----------------------------------------


def test_the_shipped_path_list_is_pinned() -> None:
    """Same lesson as the version-source list: a freshness check is worth its path list.

    A path missing from `SHIPPED_PATHS` is a change that can alter the installer while the
    preflight reports the artifact fresh — invisible, exactly like the Cargo files were to
    `versions`. `Cargo.lock`'s absence is deliberate and argued in the constant's comment."""
    assert set(preflight.SHIPPED_PATHS) == {
        "src/",
        "apps/api/",
        "apps/__init__.py",
        "apps/cli.py",
        "pyproject.toml",
        "uv.lock",
        "scripts/build_sidecar.py",
        "scripts/doc_assistant_api.spec",
        "apps/desktop/src/",
        "apps/desktop/public/",
        "apps/desktop/index.html",
        "apps/desktop/package.json",
        "apps/desktop/package-lock.json",
        "apps/desktop/vite.config.ts",
        "apps/desktop/svelte.config.js",
        "apps/desktop/tsconfig.json",
        "apps/desktop/src-tauri/src/",
        "apps/desktop/src-tauri/build.rs",
        "apps/desktop/src-tauri/Cargo.toml",
        "apps/desktop/src-tauri/tauri.conf.json",
        "apps/desktop/src-tauri/tauri.windows.conf.json",
        "apps/desktop/src-tauri/capabilities/",
        "apps/desktop/src-tauri/nsis/",
        "apps/desktop/src-tauri/icons/",
    }
    assert "apps/desktop/src-tauri/Cargo.lock" not in preflight.SHIPPED_PATHS
    for path in preflight.SHIPPED_PATHS:
        assert (Path(__file__).resolve().parents[3] / path).exists(), f"{path} does not exist"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True, text=True)


def _write(repo: Path, rel: str, text: str) -> Path:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway repo with one shipped file and one that is not, each in its own commit."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "test")
    _write(tmp_path, "src/doc_assistant/__init__.py", '__version__ = "1.0.0"\n')
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "shipped code")
    monkeypatch.setattr(preflight, "ROOT", tmp_path)
    return tmp_path


def test_a_docs_commit_does_not_make_the_artifact_stale(repo: Path) -> None:
    """The everyday case that must stay quiet: writing a DEVLOG entry changes no shipped byte."""
    _write(repo, "docs/DEVLOG.md", "an entry\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: an entry")
    found = preflight._newest_shipped_change()
    assert found is not None
    assert "shipped code" in found[0], f"a docs commit moved the freshness bar: {found[0]}"


def test_a_checkout_that_only_touches_mtimes_does_not_make_the_artifact_stale(repo: Path) -> None:
    """**The regression test.** `git checkout main` re-materialises files with today's date and
    byte-identical content; the old mtime comparison called that a source edit and demanded a
    rebuild that would have changed nothing (2026-09-02, blob `a789456…` on both sides)."""
    stamped = repo / "src/doc_assistant/__init__.py"
    future = datetime.now(tz=UTC).timestamp() + 86_400
    os.utime(stamped, (future, future))
    found = preflight._newest_shipped_change()
    assert found is not None
    # The premise, asserted so this test cannot quietly stop testing anything: under the old
    # comparison that file *was* the newest thing in the tree, which is why it failed the check.
    assert preflight._mtime_aware(stamped) > found[1], "the bumped mtime is not actually newer"
    assert "shipped code" in found[0], f"an mtime bump was read as an edit: {found[0]}"
    assert found[1] < datetime.now(tz=UTC) + timedelta(hours=1), "the future mtime leaked through"


def test_an_uncommitted_edit_to_shipped_code_DOES_make_the_artifact_stale(repo: Path) -> None:
    """mtime is still trusted where it means something: a file git reports as modified."""
    _write(repo, "src/doc_assistant/__init__.py", '__version__ = "2.0.0"\n')
    found = preflight._newest_shipped_change()
    assert found is not None
    assert "uncommitted" in found[0], f"an unsaved edit went unnoticed: {found[0]}"


def test_a_committed_edit_to_shipped_code_moves_the_bar(repo: Path) -> None:
    """The check must still do its job — this is the KI-34 case it exists for."""
    _write(repo, "src/doc_assistant/__init__.py", '__version__ = "2.0.0"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feat: real change")
    found = preflight._newest_shipped_change()
    assert found is not None
    assert "real change" in found[0], f"a shipped edit did not move the bar: {found[0]}"


def test_the_lock_cargo_rewrites_during_the_build_is_not_a_source_edit(repo: Path) -> None:
    """Cargo rewrites `Cargo.lock` *while building*, so every release ends with a lock newer than
    the artifact it just produced. Counting it would fail this check on every release — which is
    what happened at 0.6.0. See the argument in the `SHIPPED_PATHS` comment."""
    _write(repo, "apps/desktop/src-tauri/Cargo.lock", 'name = "x"\nversion = "0.6.0"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "chore: pin Cargo.lock")
    found = preflight._newest_shipped_change()
    assert found is not None
    assert "shipped code" in found[0], f"the build's own output read as a source edit: {found[0]}"


@pytest.mark.parametrize(
    ("rel", "shipped"),
    [
        ("src/doc_assistant/rag.py", True),
        ("uv.lock", True),
        ("apps/desktop/src-tauri/icons/icon.ico", True),
        ("uv.lock.bak", False),  # a bare startswith over the tuple would call this shipped
        ("apps/desktop/src-tauri/icons.old/icon.ico", False),
        ("apps/desktop/src-tauri/Cargo.lock", False),  # written by the build being judged
        ("docs/DEVLOG.md", False),
        ("tests/unit/repo/test_release_preflight.py", False),
        ("scripts/release_preflight.py", False),  # this file cannot make the artifact stale
        ("apps/desktop/src-tauri/target/release/x.exe", False),  # build output
    ],
)
def test_shipped_paths_match_exactly_not_by_bare_prefix(rel: str, shipped: bool) -> None:
    """A directory entry matches by prefix; a file entry matches only itself."""
    assert preflight._is_shipped(rel) is shipped


# --- rg012: parsing the harness log ------------------------------------------------


@pytest.mark.parametrize(
    ("size", "why"),
    [
        ("1572", "a size that rounds to a whole number - every build before 0.6.0"),
        ("1572.4", "a size with a decimal fraction - 0.6.0, which stopped matching"),
        ("1,572.4", "a thousands separator, should the harness ever emit one"),
    ],
)
def test_the_harness_log_line_parses_whatever_size_powershell_printed(size: str, why: str) -> None:
    """`Round($bytes/1MB, 1)` prints a decimal fraction unless the size lands on a whole number.

    The pattern accepted digits and commas only, so it matched by luck for four releases and then
    silently stopped: 0.6.0's installer rounded to 1572.4, the line did not match, and a PASS
    earned minutes earlier reported as "no RG-012 run matches this installer". A parser that drops
    the record it is looking for fails as *absence of evidence*, which is the expensive direction -
    it argues for re-running a 20-minute gate that already passed."""
    stamp = "9/1/2026 10:53:16 PM"
    line = f"installer chosen: Provenote_0.6.0_x64-setup.exe ({size} MB, built {stamp})"
    m = preflight._CHOSEN.search(line)
    assert m is not None, f"did not parse {why}"
    assert m.group(2) == size
    assert m.group(3) == stamp


def test_the_parsed_timestamp_is_the_format_the_harness_actually_writes() -> None:
    """The date is parsed with an exact `strptime` format, so the two must be pinned together."""
    line = "installer chosen: x.exe (1572.4 MB, built 9/1/2026 10:53:16 PM)"
    m = preflight._CHOSEN.search(line)
    assert m is not None
    assert datetime.strptime(m.group(3).strip(), "%m/%d/%Y %I:%M:%S %p") == datetime(
        2026, 9, 1, 22, 53, 16
    )


# --- rg012: two verdicts, the citation half judged with the app's own parser -----------------

_BUILT = "9/1/2026 10:53:16 PM"
_BUILT_AT = datetime(2026, 9, 1, 22, 53, 16)


def _run_log(
    *,
    python: str = "False",
    origin: str | None = "allowed",
    chunks: int | None = 322,
    turns: int | None = 3,
    built: str = _BUILT,
) -> str:
    """A harness log in the shape `scripts/rg012/rg012-run.ps1` writes (pinned there too)."""
    lines = [
        f"[17:40:00] {preflight._RUN_START}",
        f"[17:40:00] python on PATH? {python}   (must be False)",
        f"[17:40:44] installer chosen: Provenote_0.6.0_x64-setup.exe (1572.4 MB, built {built})",
    ]
    if origin is not None:
        lines.append(f"[17:47:00] window origin http://tauri.localhost: {origin}")
    if chunks is not None:
        lines.append(f"[17:48:00] chunk_count after ingest: {chunks}")
    if turns is not None:
        lines.append(f"[17:48:01] turns planned: {turns}")
    return "\n".join(lines) + "\n"


def _answer(run_dir: Path, name: str, answer: str, n_sources: int = 10, bom: bool = True) -> None:
    """A saved turn result. PowerShell 5.1's `Out-File -Encoding utf8` writes a BOM."""
    payload = json.dumps({"answer": answer, "sources": [{}] * n_sources})
    (run_dir / name).write_text(payload, encoding="utf-8-sig" if bom else "utf-8")


def _run(tmp_path: Path, answers: list[str | None], **log: object) -> tuple[Path, str]:
    run_dir = tmp_path / "run-20260916-120000"
    run_dir.mkdir(parents=True)
    text = _run_log(turns=len(answers), **log)  # type: ignore[arg-type]
    (run_dir / "rg012.log").write_text(text, encoding="utf-8")
    for k, answer in enumerate(answers, start=1):
        if answer is not None:
            _answer(run_dir, f"turn-{k}-result.json", answer)
    return run_dir, text


@pytest.mark.parametrize(
    "answer",
    [
        "BERT re-ranks passages [1] and improves MRR [2].",
        "BERT re-ranks passages [Source 1] and [Sources 2, 4].",
    ],
)
def test_a_canonical_or_a_labelled_citation_is_cited(answer: str) -> None:
    """The KI-35 shape: the harness once counted only `[n]` and scored `[Source n]` as uncited,
    which was filed as an application bug. Judging with `audit_citations` cannot drift that way."""
    assert preflight.classify_turn(1, {"answer": answer, "sources": [{}] * 10}).kind == "cited"


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (
            "BERT re-ranks [Source 1: reranking_bert_nogueira_2019.pdf].",
            "the 2026-08-06 run 2 form",
        ),
        ("BERT re-ranks passages [12].", "a source number past the ten retrieved"),
    ],
)
def test_an_attempt_that_resolves_nothing_is_unresolved_not_uncited(answer: str, why: str) -> None:
    """`0 valid / N attempts` is our contract broken; `0 / 0` is the model declining. Different
    fixes, so they must never share a verdict."""
    turn = preflight.classify_turn(1, {"answer": answer, "sources": [{}] * 10})
    assert turn.kind == "unresolved", why


def test_an_answer_with_no_citation_of_any_form_is_uncited() -> None:
    turn = preflight.classify_turn(1, {"answer": "BERT re-ranks passages.", "sources": [{}] * 10})
    assert turn.kind == "uncited"


def test_one_cited_turn_of_three_passes_the_citation_half(tmp_path: Path) -> None:
    """llama3.1:8b cites all-or-nothing per answer (KI-36): two declines are the model, not a
    bug."""
    run_dir, text = _run(tmp_path, ["No citation here.", "Cited [2].", "Also none."])
    turns = preflight.read_run_turns(run_dir, preflight._last_run(text))
    assert preflight.rg012_citation(turns).status == preflight.OK
    assert preflight.rg012_packaging(text, turns).status == preflight.OK


def test_no_cited_turn_fails_the_citation_half_and_leaves_packaging_green(tmp_path: Path) -> None:
    """A citation FAIL must never read as a broken build (RIGOR_TODO RG-012, 2026-08-14)."""
    run_dir, text = _run(tmp_path, ["None.", "None either.", "Still none."])
    turns = preflight.read_run_turns(run_dir, text)
    citation = preflight.rg012_citation(turns)
    assert citation.status == preflight.FAIL
    assert "grounding" in citation.detail
    assert preflight.rg012_packaging(text, turns).status == preflight.OK


def test_an_unresolved_turn_fails_even_when_another_turn_cited(tmp_path: Path) -> None:
    run_dir, text = _run(tmp_path, ["Cited [1].", "Tried [Source 1: paper.pdf].", "None."])
    citation = preflight.rg012_citation(preflight.read_run_turns(run_dir, text))
    assert citation.status == preflight.FAIL
    assert "prompt/parser" in citation.detail


def test_a_turn_with_no_saved_answer_fails_both_halves_as_could_not_look(tmp_path: Path) -> None:
    """A missing file is not evidence of an uncited answer; the check says it could not look."""
    run_dir, text = _run(tmp_path, ["Cited [1].", None, "Cited [3]."])
    turns = preflight.read_run_turns(run_dir, text)
    assert [t.kind for t in turns] == ["cited", "missing", "cited"]
    assert preflight.rg012_citation(turns).status == preflight.FAIL
    assert "could not judge" in preflight.rg012_citation(turns).detail
    assert preflight.rg012_packaging(text, turns).status == preflight.FAIL


def test_an_unreadable_result_file_is_missing_not_a_crash(tmp_path: Path) -> None:
    run_dir, text = _run(tmp_path, ["Cited [1].", "Cited [2].", "Cited [3]."])
    (run_dir / "turn-2-result.json").write_text("{not json", encoding="utf-8")
    turns = preflight.read_run_turns(run_dir, text)
    assert turns[1].kind == "missing"
    assert "unreadable" in turns[1].detail


def test_the_result_file_reads_with_or_without_the_powershell_bom(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _answer(run_dir, "turn-1-result.json", "Cited [1].", bom=True)
    _answer(run_dir, "turn-2-result.json", "Cited [2].", bom=False)
    turns = preflight.read_run_turns(run_dir, _run_log(turns=2))
    assert [t.kind for t in turns] == ["cited", "cited"]


def test_a_single_turn_run_cannot_pass_the_citation_half(tmp_path: Path) -> None:
    """Every run before 2026-09-16 used one turn and one `result.json`. Reading such a run as a
    pass
    would let a stale copy of the harness restore the coin flip without anyone noticing."""
    run_dir = tmp_path / "out-legacy"
    run_dir.mkdir()
    _answer(run_dir, "result.json", "Cited [1] and [2].")
    text = _run_log(turns=None)
    turns = preflight.read_run_turns(run_dir, text)
    assert [t.kind for t in turns] == ["cited"]
    citation = preflight.rg012_citation(turns)
    assert citation.status == preflight.FAIL
    assert "coin flip" in citation.detail
    assert preflight.rg012_packaging(text, turns).status == preflight.OK


def test_python_on_path_fails_packaging(tmp_path: Path) -> None:
    run_dir, text = _run(tmp_path, ["Cited [1].", "Cited [1].", "Cited [1]."], python="True")
    turns = preflight.read_run_turns(run_dir, text)
    assert preflight.rg012_packaging(text, turns).status == preflight.FAIL


def test_a_refused_window_origin_fails_packaging_though_every_turn_answered(
    tmp_path: Path,
) -> None:
    """KI-67, the 0.7.0 candidate: installed, indexed, answered and cited from PowerShell, while
    the app's own window could read nothing. A pass on that run would ship a dead window."""
    run_dir, text = _run(tmp_path, ["Cited [1].", "Cited [2].", "Cited [3]."], origin="REFUSED")
    turns = preflight.read_run_turns(run_dir, text)
    check = preflight.rg012_packaging(text, turns)
    assert check.status == preflight.FAIL
    assert "window's origin" in check.detail
    assert preflight.rg012_citation(turns).status == preflight.OK  # two verdicts, never one


def test_a_run_that_never_asked_as_the_window_fails_packaging(tmp_path: Path) -> None:
    """Every run before KI-67 lacks the line: it cannot say whether the window could connect."""
    run_dir, text = _run(tmp_path, ["Cited [1].", "Cited [2].", "Cited [3]."], origin=None)
    check = preflight.rg012_packaging(text, preflight.read_run_turns(run_dir, text))
    assert check.status == preflight.FAIL
    assert "never asked" in check.detail


def test_a_run_that_stopped_before_ingest_says_where_it_stopped(tmp_path: Path) -> None:
    text = _run_log(chunks=None, turns=None) + "[17:45:00] FAIL: no /api/health after ~600s\n"
    check = preflight.rg012_packaging(text, [])
    assert check.status == preflight.FAIL
    assert check.notes == ["[17:45:00] FAIL: no /api/health after ~600s"]


def test_only_the_last_run_in_an_appended_log_is_judged() -> None:
    """The 2026-08-15 archive holds runs 3 and 4 in one log. Reading the first installer line and
    any pass line scored the file by its earliest good run; the last run is the one its saved
    files belong to."""
    first = _run_log(turns=None)
    second = _run_log(chunks=0, turns=None)
    last = preflight._last_run(first + second)
    assert last.startswith(preflight._RUN_START)
    assert "chunk_count after ingest: 0" in last
    assert "chunk_count after ingest: 322" not in last
    assert preflight.rg012_packaging(last, []).detail == "ingest produced 0 chunks"


def _archive(root: Path, name: str, answers: list[str], age_s: int) -> None:
    run_dir = root / "out" / name
    run_dir.mkdir(parents=True)
    log = run_dir / "rg012.log"
    log.write_text(_run_log(turns=len(answers)), encoding="utf-8")
    for k, answer in enumerate(answers, start=1):
        _answer(run_dir, f"turn-{k}-result.json", answer)
    t = datetime.now().timestamp() - age_s
    os.utime(log, (t, t))


def _installer(tmp_path: Path, built: datetime = _BUILT_AT) -> Path:
    installer = tmp_path / "Provenote_0.6.0_x64-setup.exe"
    installer.write_bytes(b"MZ")
    os.utime(installer, (built.timestamp(), built.timestamp()))
    return installer


def test_the_newest_run_on_the_artifact_decides_and_earlier_runs_stay_visible(
    tmp_path: Path,
) -> None:
    """Re-running until green is indistinguishable from ignoring the gate — so a later pass may
    decide, but the failure before it is printed beside it, never silently dropped."""
    archives = tmp_path / "host"
    _archive(archives, "run-old", ["None.", "None.", "None."], age_s=3600)
    _archive(archives, "run-new", ["Cited [1].", "None.", "Cited [4]."], age_s=60)
    packaging, citation = preflight.check_rg012(_installer(tmp_path), archives)
    assert (packaging.status, citation.status) == (preflight.OK, preflight.OK)
    assert citation.detail.startswith("run-new:")
    assert any("run-old" in n and "citation FAIL" in n for n in packaging.notes)


def test_a_run_against_a_different_build_does_not_count(tmp_path: Path) -> None:
    archives = tmp_path / "host"
    _archive(archives, "run-1", ["Cited [1].", "Cited [2].", "Cited [3]."], age_s=60)
    checks = preflight.check_rg012(_installer(tmp_path, datetime(2026, 9, 2, 9, 0, 0)), archives)
    assert [c.status for c in checks] == [preflight.FAIL]
    assert "DIFFERENT build" in checks[0].detail


# --- checklists: assumed stale until touched after the previous tag ---------------------------


def _tagged_repo_with_checklists(repo: Path) -> Path:
    for rel in preflight.CHECKLISTS:
        _write(repo, rel, "# checklist as of the last release" + chr(10))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: checklists for 1.0.0")
    _git(repo, "tag", "-a", "v1.0.0", "-m", "1.0.0")
    return repo


def test_the_checklist_list_is_pinned() -> None:
    """Same lesson as the version files: a check is worth exactly its file list."""
    assert set(preflight.CHECKLISTS) == {"docs/release-ux-checklist.md", "docs/security.md"}


def test_untouched_checklists_fail_after_a_tag(repo: Path) -> None:
    """The failure this exists for: a release cut against the previous release's walkthrough."""
    _tagged_repo_with_checklists(repo)
    _write(repo, "src/doc_assistant/__init__.py", '__version__ = "1.1.0"' + chr(10))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feat: something shipped")
    check = preflight.check_checklists_refreshed("1.1.0")
    assert check.status == preflight.FAIL, check
    assert len(check.notes) == len(preflight.CHECKLISTS)


def test_a_committed_refresh_passes(repo: Path) -> None:
    _tagged_repo_with_checklists(repo)
    for rel in preflight.CHECKLISTS:
        _write(repo, rel, "# refreshed for 1.1.0" + chr(10))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: refresh the release checklists")
    assert preflight.check_checklists_refreshed("1.1.0").status == preflight.OK


def test_an_uncommitted_refresh_also_passes(repo: Path) -> None:
    """The runbook refreshes them before the release commit; a dirty edit is one in progress."""
    _tagged_repo_with_checklists(repo)
    for rel in preflight.CHECKLISTS:
        _write(repo, rel, "# refreshed, not yet committed" + chr(10))
    assert preflight.check_checklists_refreshed("1.1.0").status == preflight.OK


def test_one_stale_checklist_is_enough_to_fail(repo: Path) -> None:
    _tagged_repo_with_checklists(repo)
    _write(repo, preflight.CHECKLISTS[0], "# only this one refreshed" + chr(10))
    check = preflight.check_checklists_refreshed("1.1.0")
    assert check.status == preflight.FAIL
    assert check.notes == [
        f"{preflight.CHECKLISTS[1]}: no change since v1.0.0 — refresh it (docs/RELEASE.md §0)"
    ]


def test_no_tag_means_skip_not_fail(repo: Path) -> None:
    """A first release has nothing to be stale against."""
    assert preflight.check_checklists_refreshed("1.1.0").status == preflight.SKIP


def test_the_release_s_own_tag_is_not_the_previous_one(repo: Path) -> None:
    """Seen at v0.7.0: run after the tag, the check compared the release with itself and failed."""
    _tagged_repo_with_checklists(repo)
    for rel in preflight.CHECKLISTS:
        _write(repo, rel, "# refreshed for 1.1.0" + chr(10))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: refresh the release checklists")
    _git(repo, "tag", "-a", "v1.1.0", "-m", "1.1.0")
    check = preflight.check_checklists_refreshed("1.1.0")
    assert check.status == preflight.OK, check
    assert "v1.0.0" in check.detail


def test_commits_after_the_release_s_own_tag_still_compare_with_the_previous_one(
    repo: Path,
) -> None:
    """A docs commit on top of the tag must not bring the false failure back."""
    _tagged_repo_with_checklists(repo)
    for rel in preflight.CHECKLISTS:
        _write(repo, rel, "# refreshed for 1.1.0" + chr(10))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: refresh the release checklists")
    _git(repo, "tag", "-a", "v1.1.0", "-m", "1.1.0")
    _write(repo, "README.md", "after the tag" + chr(10))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: after the tag")
    assert preflight.check_checklists_refreshed("1.1.0").status == preflight.OK


def test_a_release_with_only_its_own_tag_means_skip(repo: Path) -> None:
    """The first release, run after tagging: there is still nothing to be stale against."""
    _tagged_repo_with_checklists(repo)
    assert preflight.check_checklists_refreshed("1.0.0").status == preflight.SKIP


# --- ci: the GitHub Actions state of HEAD (the 0.8.1 incident) -------------------------
# `gh` is faked in every test: no network, and the answers are the shapes `gh run list --json`
# printed for the real red run on f1340b9.

SHA = "f1340b9128be68f2cb009b1d0d4dcf6e3628242d"  # pragma: allowlist secret


def _gh_answers(
    monkeypatch: pytest.MonkeyPatch,
    runs: object = None,
    *,
    returncode: int = 0,
    stdout: str | None = None,
    stderr: str = "",
    raises: type[BaseException] | None = None,
    jobs: object = None,
) -> list[tuple[str, ...]]:
    """Make `preflight._gh` answer as told; returns the argument lists it was called with.

    `jobs` is what `gh run view` answers for any run; by default, a run that skipped nothing but
    the stand-in."""
    calls: list[tuple[str, ...]] = []

    def fake(*args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if raises is FileNotFoundError:
            raise FileNotFoundError("gh")
        if raises is subprocess.TimeoutExpired:
            raise subprocess.TimeoutExpired(["gh", *args], 60)
        if args[:2] == ("run", "view"):
            answer = {"jobs": jobs if jobs is not None else _jobs()}
            return subprocess.CompletedProcess(["gh", *args], 0, json.dumps(answer), "")
        out = stdout if stdout is not None else json.dumps(runs if runs is not None else [])
        return subprocess.CompletedProcess(["gh", *args], returncode, out, stderr)

    monkeypatch.setattr(preflight, "_gh", fake)
    return calls


def _jobs(*skipped: str) -> list[dict[str, str]]:
    """A run's jobs as `gh run view --json jobs` gives them: a full run skips only the stand-in."""
    names = ["Changed paths", "Lint / Type / Test / Security", "Docker — Headless API image"]
    left_out = {*skipped, *([] if skipped else [preflight._CI_STAND_IN])}
    return [
        {"name": n, "conclusion": "skipped" if n in left_out else "success"}
        for n in [*names, preflight._CI_STAND_IN]
    ]


def _ci_run(
    conclusion: str = "success",
    status: str = "completed",
    name: str = "CI",
    created: str = "2026-12-10T12:15:38Z",
) -> dict[str, str]:
    return {
        "status": status,
        "conclusion": conclusion if status == "completed" else "",
        "name": name,
        "url": f"https://github.com/o/r/actions/runs/{created}",
        "createdAt": created,
    }


def test_a_red_ci_run_on_head_fails_the_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 0.8.1 incident: f1340b9 was red, and nothing on the release path read it."""
    calls = _gh_answers(monkeypatch, [_ci_run("failure")])
    check = preflight.check_ci(SHA)
    assert check.status == preflight.FAIL
    assert "f1340b9" in check.detail and "CI" in check.detail
    assert calls == [("run", "list", "--commit", SHA, "--json", preflight._CI_FIELDS)]


def test_a_green_ci_run_on_head_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _gh_answers(monkeypatch, [_ci_run("success")])
    assert preflight.check_ci(SHA).status == preflight.OK


@pytest.mark.parametrize("conclusion", ["timed_out", "startup_failure"])
def test_a_run_that_timed_out_or_never_started_is_red(
    conclusion: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gh_answers(monkeypatch, [_ci_run(conclusion)])
    assert preflight.check_ci(SHA).status == preflight.FAIL


def test_a_green_rerun_supersedes_the_red_run_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The newest run per workflow decides, whatever order gh lists them in."""
    runs = [
        _ci_run("success", created="2026-12-10T13:00:00Z"),
        _ci_run("failure", created="2026-12-10T12:00:00Z"),
    ]
    _gh_answers(monkeypatch, runs)
    assert preflight.check_ci(SHA).status == preflight.OK
    _gh_answers(monkeypatch, list(reversed(runs)))
    assert preflight.check_ci(SHA).status == preflight.OK


def test_a_red_newer_run_is_not_hidden_by_an_older_green_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _gh_answers(
        monkeypatch,
        [
            _ci_run("success", created="2026-12-10T12:00:00Z"),
            _ci_run("failure", created="2026-12-10T13:00:00Z"),
        ],
    )
    assert preflight.check_ci(SHA).status == preflight.FAIL


def test_one_red_workflow_fails_even_when_another_is_green(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _gh_answers(monkeypatch, [_ci_run("success", name="CI"), _ci_run("failure", name="CodeQL")])
    check = preflight.check_ci(SHA)
    assert check.status == preflight.FAIL and "CodeQL" in check.detail


@pytest.mark.parametrize("status", ["in_progress", "queued", "waiting"])
def test_a_run_still_going_warns_and_never_passes(
    status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gh_answers(monkeypatch, [_ci_run(status=status)])
    check = preflight.check_ci(SHA)
    assert check.status == preflight.WARN and status in check.detail


def test_a_red_workflow_fails_even_while_another_is_still_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _gh_answers(
        monkeypatch, [_ci_run(status="in_progress", name="A"), _ci_run("failure", name="B")]
    )
    assert preflight.check_ci(SHA).status == preflight.FAIL


@pytest.mark.parametrize("conclusion", ["cancelled", "skipped", "neutral", ""])
def test_a_finished_run_that_did_not_succeed_is_never_a_pass(
    conclusion: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gh_answers(monkeypatch, [_ci_run(conclusion)])
    assert preflight.check_ci(SHA).status == preflight.WARN


def test_an_unpushed_commit_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """gh answers an empty list, exit 0, for a commit GitHub has never seen."""
    _gh_answers(monkeypatch, [])
    check = preflight.check_ci(SHA)
    assert check.status == preflight.WARN and "not pushed" in check.detail


def test_a_missing_gh_warns_instead_of_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    _gh_answers(monkeypatch, raises=FileNotFoundError)
    check = preflight.check_ci(SHA)
    assert check.status == preflight.WARN and "not installed" in check.detail


def test_a_signed_out_gh_warns_and_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    _gh_answers(
        monkeypatch,
        returncode=4,
        stdout="",
        stderr="To get started with GitHub CLI, please run:  gh auth login\n",
    )
    check = preflight.check_ci(SHA)
    assert check.status == preflight.WARN
    assert any("gh auth login" in n for n in check.notes)


def test_a_hung_gh_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    _gh_answers(monkeypatch, raises=subprocess.TimeoutExpired)
    assert preflight.check_ci(SHA).status == preflight.WARN


@pytest.mark.parametrize("stdout", ["not json", '{"runs": []}', "[1, 2]"])
def test_an_unreadable_gh_answer_warns(stdout: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _gh_answers(monkeypatch, stdout=stdout)
    assert preflight.check_ci(SHA).status == preflight.WARN


def test_a_green_run_that_skipped_jobs_is_not_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """A docs-only commit is green with the Python job skipped, even on top of a red one."""
    _gh_answers(monkeypatch, [_ci_run()], jobs=_jobs("Lint / Type / Test / Security"))
    check = preflight.check_ci(SHA)
    assert check.status == preflight.WARN and "1 job(s) skipped" in check.detail
    assert any("Lint / Type / Test / Security" in n for n in check.notes)
    assert any(preflight._CI_RUN_ALL in n for n in check.notes)


@pytest.mark.parametrize("jobs", [[], ["not a job"], [{"name": "no conclusion"}]])
def test_a_green_run_whose_jobs_cannot_be_read_warns(
    jobs: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gh_answers(monkeypatch, [_ci_run()], jobs=jobs)
    check = preflight.check_ci(SHA)
    assert check.status == preflight.WARN and "unread" in check.detail


def test_the_stand_in_job_and_the_manual_run_exist_in_the_workflow() -> None:
    """Renaming the job would make every full run warn; dropping the trigger, the advice fail."""
    text = (preflight.ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert f"name: {preflight._CI_STAND_IN}\n" in text
    assert "workflow_dispatch:" in text


def test_ci_asks_about_head_when_no_commit_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """The commit asked about is the one being released, read from git."""
    monkeypatch.setattr(
        preflight, "_run", lambda *args: SHA if args[:2] == ("git", "rev-parse") else ""
    )
    calls = _gh_answers(monkeypatch, [_ci_run("success")])
    preflight.check_ci()
    assert calls[0][3] == SHA


def test_ci_runs_between_tree_clean_and_the_artifact_checks() -> None:
    """Pinned so a reshuffle of `main` cannot quietly drop the check."""
    import inspect

    src = inspect.getsource(preflight.main)
    assert (
        src.index("check_tree_clean()")
        < src.index("check_ci()")
        < src.index("check_artifact_fresh(")
    )
