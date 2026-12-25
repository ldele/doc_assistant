"""Which documents' files are not where the library expects them (ROADMAP 35).

A document keeps working without its file: its text, passages and figures are the library's own.
What stops is opening the original, showing its pages and reading it again, so the Library says it
on the tile instead of leaving it to be found in the *Source* pane.

**Asked once when the Library is shown, never on each draw**, and a folder of many documents is
listed once: 10,000 files took 0.03 s in one folder and 0.1 s in a folder each (2026-12-24, a
local disk). A folder on a drive that is not connected is answered from its root and its files are
not looked for at all: on a network share each of those would wait for its own timeout.

The rule is `documents.resolve_source_path`'s, which the document page and every action use: the
stored path, else this library's own copy of that file (it was copied or moved), else the same file
name in its sources folder, and always only inside the library's folders (ADR-061 choice 4).
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import structlog
from sqlalchemy import select

from doc_assistant import config
from doc_assistant.db.models import Document, SourceRoot
from doc_assistant.db.session import session_scope

log = structlog.get_logger(__name__)

#: ``file``: its folder is there and it is not. ``drive``: the folder it was added from cannot be
#: reached at all. ``outside``: it is there, but outside this library's folders, so the app does
#: not open it.
Missing = Literal["file", "drive", "outside"]


class _Folders:
    """Whether a file is there. A folder of several documents is listed once; a folder of one is
    not worth listing (six times the cost of asking for its file)."""

    def __init__(self, paths: Iterable[str]) -> None:
        self._documents = Counter(os.path.normcase(os.path.dirname(p)) for p in paths)
        self._names: dict[str, set[str]] = {}

    def holds(self, path: str) -> bool:
        folder, name = os.path.split(path)
        key = os.path.normcase(folder)
        if self._documents[key] == 1:
            return os.path.exists(path)
        names = self._names.get(key)
        if names is None:
            try:
                with os.scandir(folder) as entries:
                    names = {os.path.normcase(e.name) for e in entries}
            except OSError:
                names = set()
            self._names[key] = names
        return os.path.normcase(name) in names


def missing_files() -> tuple[dict[str, Missing], int]:
    """The documents whose file cannot be opened now, by id, and how many were looked at."""
    from doc_assistant.checks.stored_paths import is_confined, own_copies

    own = Path(config.DOCS_PATH)
    with session_scope() as session:
        rows = session.execute(
            select(Document.id, Document.filename, Document.source_original).where(
                Document.is_archived.is_(False)
            )
        ).all()
        roots = [str(p) for p in session.scalars(select(SourceRoot.path)) if p]
    unreachable = tuple(
        os.path.join(os.path.normcase(os.path.abspath(r)), "") for r in roots if not _is_dir(r)
    )
    folders = _Folders(os.path.abspath(str(source)) for _, _, source in rows if source)
    allowed: dict[str, bool] = {}
    found: dict[str, Missing] = {}
    for doc_id, filename, source in rows:
        path = os.path.abspath(str(source or ""))
        away = bool(source) and os.path.normcase(path).startswith(unreachable or ("\0",))
        kind: Missing = "drive" if away else "file"
        if source and not away and folders.holds(path):
            folder = os.path.dirname(path)
            if folder not in allowed:
                allowed[folder] = is_confined(folder, "source")
            if allowed[folder]:
                continue
            kind = "outside"
        copies = [str(p) for p in own_copies(source, own)]
        if any(folders.holds(p) for p in [*copies, os.path.join(str(own), str(filename))]):
            continue
        found[str(doc_id)] = kind
    if found:
        log.info("missing_files_found", missing=len(found), documents=len(rows))
    return found, len(rows)


def _is_dir(path: str) -> bool:
    try:
        return Path(path).is_dir()
    except OSError:
        return False
