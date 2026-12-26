"""What ``--rebuild`` may clear, and what it must read again.

A rebuild empties both passage stores and fills them from the files. Two things made it lose what
it was meant to renew (2026-12-24): with the app open, Windows keeps the stores' files, so nothing
was cleared and the run said it was done; and a document whose file was not where the run looked
lost its passages, or its row with its folders and tags. So a rebuild that cannot do its work is
refused before it changes anything, and it reads the documents added from other folders too. A
document that stays without its file (`cleanup`: somebody filed it, or its drive is not connected)
is indexed again from its saved text (:func:`documents_without_their_file`).
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable
from pathlib import Path

import structlog
from sqlalchemy import select

from doc_assistant import config
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope

from .cache import locate_cache
from .cleanup import SourcePresence, touched_by_a_person
from .extractors import is_supported
from .registry import excluded_paths, pathkey

log = structlog.get_logger(__name__)

#: What a store's folder is called between being moved out of the way and being deleted.
_ASIDE = ".clearing"


class RebuildRefusedError(Exception):
    """The rebuild did not run and nothing was changed. The text is a sentence for the person."""


def refuse_without_library_folder() -> None:
    """Refuse when the library folder is not there and there are documents to lose."""
    if config.DOCS_PATH.is_dir():
        return
    with session_scope() as session:
        if session.execute(select(DBDocument.id).limit(1)).first() is None:
            return
    raise RebuildRefusedError(
        f"The library folder was not found: {config.DOCS_PATH}. Connect its drive, or put the "
        "folder back, then run it again. Nothing was changed."
    )


def clear_stores() -> None:
    """Empty both passage stores, or leave both as they were and say why.

    Each folder is renamed first, which fails as a whole while a program holds a file in it.
    Deleting what could be deleted, as before, left the index in use without some of its files.
    """
    moved: list[tuple[Path, Path]] = []
    for store in (Path(config.CHROMA_PATH), Path(config.PC_CHROMA_PATH)):
        aside = store.with_name(store.name + _ASIDE)
        try:
            if aside.exists():  # a rebuild that was cut short here
                shutil.rmtree(aside)
            if store.exists():
                store.rename(aside)
                moved.append((store, aside))
        except OSError as e:
            for original, away in reversed(moved):
                away.rename(original)
            log.warning("rebuild_refused_stores_in_use", folder=str(store), error=str(e))
            raise RebuildRefusedError(
                "The search index is in use, so it could not be cleared. Close the app, then "
                "run it again. Nothing was changed."
            ) from e
    for store, aside in moved:
        shutil.rmtree(aside, ignore_errors=True)  # a leftover goes at the next rebuild
        store.mkdir(parents=True, exist_ok=True)


def _without_their_file() -> tuple[list[Path], int]:
    """The stored paths of the documents that stay although their file cannot be opened now, and
    how many of them have no saved text either."""
    files = SourcePresence()
    found: list[Path] = []
    without = 0
    with session_scope() as session:
        for row in session.scalars(select(DBDocument)):
            source = str(row.source_original or "")
            if not source or not row.chunk_count or files.find(source) is not None:
                continue
            if files.gone(source) and not touched_by_a_person(session, row):
                continue  # deleted, and nobody did anything with it: it goes, as in any run
            if locate_cache(None, source) is None:
                without += 1
            else:
                found.append(Path(source))
    return sorted(found), without


def documents_without_their_file() -> list[Path]:
    """The documents a rebuild reads from their saved text, by the path they have now."""
    return _without_their_file()[0]


def refuse_to_lose_passages() -> None:
    """Refuse when a document that stays has neither its file nor a saved text: what the index
    holds of it is all there is."""
    _, without = _without_their_file()
    if without:
        what = "1 document has" if without == 1 else f"{without} documents have"
        raise RebuildRefusedError(
            f"{what} neither a file nor a saved text here, and would lose what the search index "
            "holds. Connect the drive they are on, or remove them from the library, then run it "
            "again. Nothing was changed."
        )


def documents_elsewhere(walked: Iterable[Path]) -> list[Path]:
    """The files of documents already in the library that a walk of its folder does not reach: the
    ones added from another folder. Excluded files stay out, as they do in the walk."""
    seen = {pathkey(p) for p in walked}
    with session_scope() as session:
        sources = [str(s) for s in session.scalars(select(DBDocument.source_original)) if s]
        seen |= excluded_paths(session)
    found: list[Path] = []
    for source in sorted(sources):
        path = Path(source)
        if pathkey(path) not in seen and is_supported(path) and path.is_file():
            seen.add(pathkey(path))
            found.append(path)
    return found
