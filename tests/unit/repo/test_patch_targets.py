"""Every patch a test names by a string points at something that exists (ADR-067).

A patch with ``raising=False``, or in a test skipped on this machine, passes with its target gone.
This reads the strings instead. It cannot tell whether the code under test reads the name it
finds: patch the module that owns a name, never a package that re-exports it
(`src/doc_assistant/CLAUDE.md`).
"""

from __future__ import annotations

import ast
import importlib
from collections.abc import Iterator
from pathlib import Path

TESTS = Path(__file__).resolve().parents[2]
_OURS = ("doc_assistant.", "apps.")


def _targets(source: str) -> Iterator[tuple[int, str]]:
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        func, first = node.func, node.args[0]
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name not in ("setattr", "delattr", "patch"):
            continue
        target = first.value if isinstance(first, ast.Constant) else None
        if isinstance(target, str) and target.startswith(_OURS):
            yield node.lineno, target


def _resolves(target: str) -> bool:
    """As pytest resolves it: import the longest module prefix, then walk the attributes."""
    parts = target.split(".")
    found: object = importlib.import_module(parts[0])
    path = parts[0]
    for part in parts[1:]:
        path = f"{path}.{part}"
        if not hasattr(found, part):
            try:
                importlib.import_module(path)
            except ImportError:
                return False
        found = getattr(found, part)
    return True


def test_every_string_patch_target_exists() -> None:
    read = 0
    gone = []
    for path in sorted(TESTS.rglob("test_*.py")):
        for line, target in _targets(path.read_text(encoding="utf-8")):
            read += 1
            if not _resolves(target):
                gone.append(f"{path.relative_to(TESTS).as_posix()}:{line} {target}")
    assert gone == []
    assert read > 0


def test_a_target_that_moved_is_named() -> None:
    call = 'monkeypatch.setattr("doc_assistant.config.NOT_THERE", 1, raising=False)'
    assert [t for _, t in _targets(call)] == ["doc_assistant.config.NOT_THERE"]
    assert not _resolves("doc_assistant.config.NOT_THERE")
    assert not _resolves("doc_assistant.not_there.x")
    assert _resolves("doc_assistant.config.os.replace")
