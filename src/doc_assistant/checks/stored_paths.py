"""Where a path stored in the library may be acted on (ADR-061 choice 4, security S-7, review G1).

A library stores absolute paths: each document's source file and cached text, each figure's image.
They are right on the computer and in the folder that made the library, and wrong anywhere else.
A library copied with a file manager still names the original's files, and before this module a
re-run, a delete or the orphan sweep would act on them: a re-run of a copy's text deleted the
original's cache file (2026-11-01, a scratch copy).

So every place that **deletes, overwrites or serves** a file through a stored path asks
:func:`confine` first, and gets the path back only when it lies where that kind of file belongs:

* ``cache``: under the open library's cache folder (``config.CACHE_PATH``);
* ``figure``: under its figures folder (``ingest.figures.FIGURE_DIR``);
* ``source``: under its own sources folder, the source folder in its settings, or a root it has
  registered (ADR-046).

Anything else is refused, logged, and left alone; the caller says so in words. It holds for every
library, the app's own included, and for reading as much as for writing: the original's cached
text may have been read again since the copy was made.

**What a copy needs instead is its own file** (2026-12-24). A copied or moved library has the same
folders inside it, so what a stored path says after ``cache`` or ``sources`` is also where the open
library keeps the file: :func:`own_copies`. Every reader of a stored path looks there before it
says that the file is missing; :class:`SourceFiles` is that rule for source files,
``ingest.cache.own_cache`` for cached text, ``ingest.figures.stored_image`` for figures.

A root registered by a *reference* add is the folder of a file the person chose, so a row added
that way passes the source check. That is what S9 says a root check alone cannot stop.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import structlog

from doc_assistant import config

log = structlog.get_logger(__name__)

Purpose = Literal["cache", "figure", "source"]


def _key(path: Path) -> str | None:
    """The path's resolved, case-folded spelling, or None when it cannot be resolved.

    Resolved so a junction or a symlink inside an allowed folder that points out of it is judged
    by where it lands, and ``..`` cannot walk out.
    """
    try:
        return os.path.normcase(str(path.resolve()))
    except (OSError, RuntimeError, ValueError):
        return None


def _inside(path: Path, base: Path) -> bool:
    p, b = _key(path), _key(base)
    if p is None or b is None:
        return False
    return p == b or p.startswith(b.rstrip(os.sep) + os.sep)


def source_bases() -> list[Path]:
    """Where a document's source file may be: the library's own sources folder, the source folder
    its settings name, and every folder it references files in.

    The registry's own row for the library folder is left out. The first two already say it, and in
    a library that was copied it names the original's folder until the next scan corrects it."""
    from sqlalchemy import select

    from doc_assistant import app_settings
    from doc_assistant.db.models import SourceRoot
    from doc_assistant.db.session import session_scope

    referenced = select(SourceRoot.path).where(SourceRoot.kind != "library")
    bases = [Path(config.DOCS_PATH)]
    try:
        bases.append(app_settings.get_source_dir())
    except Exception as e:  # unreadable settings must not open every path
        log.warning("source_dir_unreadable", error=str(e))
    try:
        with session_scope() as session:
            bases.extend(Path(p) for p in session.scalars(referenced) if p)
    except Exception as e:  # a registry that will not answer leaves the library's own folders
        log.warning("source_roots_unreadable", error=str(e))
    return bases


def bases_for(purpose: Purpose) -> list[Path]:
    if purpose == "cache":
        return [Path(config.CACHE_PATH)]
    if purpose == "figure":
        # Asked of the module that writes figure images, which owns the layout: every image sits
        # in `figure_dir(doc_hash)`, so the figures folder is that directory's parent.
        from doc_assistant.ingest.figures import figure_dir

        return [figure_dir("_").parent]
    return source_bases()


def is_confined(stored: str | Path, purpose: Purpose) -> bool:
    """Whether ``stored`` lies where a ``purpose`` file of the open library belongs."""
    path = Path(stored)
    return any(_inside(path, base) for base in bases_for(purpose))


def confine(stored: str | Path | None, purpose: Purpose) -> Path | None:
    """``stored`` as a path when it may be acted on, else None (logged once per call).

    None for an empty value too, so callers need one branch: no path to act on.
    """
    if stored is None or not str(stored).strip():
        return None
    path = Path(stored)
    if is_confined(path, purpose):
        return path
    _refused(purpose, path)
    return None


def own_copies(stored: str | Path | None, base: Path) -> Iterator[Path]:
    """Where the open library would keep the file that ``stored`` names in the folder it was copied
    or moved from: what follows ``base``'s own name in the path, under ``base``.

    A name may come up twice (``.../cache/papers/cache/a.md``), so the longest answer is first.
    Nothing is looked at on the disk, and nothing outside ``base`` is ever given."""
    parts = str(stored or "").replace("\\", "/").split("/")
    if ".." in parts:
        return
    for i, part in enumerate(parts[:-1]):
        if part.casefold() == base.name.casefold():
            yield base.joinpath(*parts[i + 1 :])


def _plain(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


class SourceFiles:
    """Where documents' source files are now. Made once and asked for many documents: it reads the
    library's folders when it is made."""

    def __init__(self) -> None:
        self._own = Path(config.DOCS_PATH)
        bases = source_bases()
        self._bases = [_plain(b) for b in bases]
        self._resolved = [key for b in bases if (key := _key(b)) is not None]

    def _in_library(self, stored: str) -> bool:
        key = _plain(stored)
        return any(key == b or key.startswith(b.rstrip(os.sep) + os.sep) for b in self._bases)

    def _may_open(self, path: Path) -> bool:
        key = _key(path)
        return key is not None and any(
            key == b or key.startswith(b.rstrip(os.sep) + os.sep) for b in self._resolved
        )

    def now(self, stored: str | None) -> str:
        """``stored``, or this library's own copy of that file when the path is another folder's
        and the copy is there. For comparing paths; looks at the disk only for such a path."""
        if not stored or self._in_library(stored):
            return stored or ""
        return str(next((c for c in own_copies(stored, self._own) if c.is_file()), stored))

    def find(self, stored: str | None, filename: str | None = None) -> Path | None:
        """The file to open: the stored path, else this library's own copy, else a file called
        ``filename`` at the top of its sources folder. Only ever one inside the library."""
        candidates = [Path(stored)] if stored else []
        candidates += own_copies(stored, self._own)
        if filename:
            candidates.append(self._own / filename)
        for path in candidates:
            if path.exists():
                if self._may_open(path):
                    return path
                _refused("source", path)
        return None


def _refused(purpose: Purpose, path: Path) -> None:
    # S-11: a security control fired. The file's name, never its folder or its content.
    log.warning("security_path_refused", control="stored_paths", purpose=purpose, file=path.name)
