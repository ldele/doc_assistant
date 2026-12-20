"""The known issues are public (ADR-074), so a `KI-nn` in the repository must lead somewhere.

While the file was local-only, most issues named in the code and the documents had no account in a
clone. These tests hold the two things a machine can check: every cited number has an entry, and
the file carries no personal path. They cannot recognise a private document in a sentence, so a
new entry is still read before its commit.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
KNOWN_ISSUES = "docs/KNOWN_ISSUES.md"

CITED = re.compile(r"\bKI-\d+\b")
# The three shapes an entry takes: a section, a bullet row of the index, a table row of the index.
ENTRY = re.compile(r"^(?:#{2,3} |- \*\*|\| \[)(KI-\d+)\b", re.MULTILINE)
# A home directory on Windows, macOS or Linux, or any other absolute Windows path.
PERSONAL_PATH = re.compile(r"\b[A-Za-z]:[\\/](?![\\/])\S+|(?<![\w.])/(?:Users|home)/\w+")


def _tracked(*pathspecs: str) -> list[str]:
    """Return the tracked files matching the pathspecs, as repository-relative paths."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *pathspecs],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout.decode("utf-8")
    return [rel for rel in out.split("\0") if rel and (REPO_ROOT / rel).is_file()]


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")


def entries(text: str) -> set[str]:
    """Return the issue numbers a known-issues file gives an entry to."""
    return set(ENTRY.findall(text))


def personal_paths(text: str) -> list[str]:
    """Return the absolute paths in a text that name somebody's machine."""
    return PERSONAL_PATH.findall(text)


def test_the_known_issues_are_tracked() -> None:
    assert _tracked(KNOWN_ISSUES), (
        f"{KNOWN_ISSUES} is not tracked: every KI-nn would dangle (ADR-074)"
    )


def test_every_cited_issue_has_an_entry() -> None:
    have: set[str] = set()
    for rel in [KNOWN_ISSUES, *_tracked("docs/archive/KNOWN_ISSUES-*.md")]:
        have |= entries(_read(rel))

    missing: dict[str, str] = {}
    for rel in _tracked("."):
        for ki in CITED.findall(_read(rel)):
            if ki not in have:
                missing.setdefault(ki, rel)

    assert not missing, f"cited with no entry in {KNOWN_ISSUES} or its archives: {missing}"


def test_the_known_issues_hold_no_personal_path() -> None:
    assert not personal_paths(_read(KNOWN_ISSUES))


@pytest.mark.parametrize(
    "line",
    [
        r"the log is C:\runs\walk.txt",
        "backed up to D:/backups/data",
        "under /Users/someone/library",
        "under /home/someone/library",
    ],
)
def test_a_personal_path_is_seen(line: str) -> None:
    assert personal_paths(line)


@pytest.mark.parametrize(
    "line",
    [
        "served from `http://tauri.localhost` and `tauri://localhost`",
        r"moved to `%PROGRAMDATA%\doc_assistant\chroma`",
        "`GET /api/library/documents`, `src/doc_assistant/config.py:466`",
    ],
)
def test_an_ordinary_line_is_not_a_personal_path(line: str) -> None:
    assert not personal_paths(line)


def test_an_entry_is_read_in_each_of_its_shapes() -> None:
    text = "## KI-1 — a\n- **KI-2** (b)\n| [KI-3](x.md) | c |\nsee KI-4 for the rest\n"

    assert entries(text) == {"KI-1", "KI-2", "KI-3"}
