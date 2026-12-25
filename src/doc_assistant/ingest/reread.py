"""Reading one document again without ever leaving it without its text (*Re-run… > Text & chunks*).

A re-run used to delete the cached text and then read the file. An app closed in between left the
document with passages and no text, and a file that could not be read this time lost what an
earlier read had given. So the new text is written **aside** and the old one stays in use until the
new passages are stored:

1. extract into ``cache/.rereading/<document id>/``; nothing in use is touched;
2. write a **note** there: the old hash, the new hash, the files set aside;
3. store the new passages in both vector stores, beside the old ones;
4. commit the ``Document`` row with the new hash. **This is the one moment the document changes;**
5. move the new text into place, drop the old passages, remove the folder.

:func:`settle` is steps 5 and "undo", and it decides by reading the row: the new hash is there, so
finish; it is not, so take back whatever step 3 left. The same function ends a re-run that worked,
one that failed, and one the app was closed in the middle of (:func:`settle_all`, called when the
engine opens the library and when an index run starts). Every step of it can be repeated, so a
second interruption is settled the same way.

**A book is stored in several writes** (`store.ADD_BATCH`), and any passage of a text reads as the
whole text being there. :class:`LongWrite` leaves a mark while such a book is being stored, so one
cut short between two writes is taken out again and indexed at the next run.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import IO, Any

import structlog
from langchain_chroma import Chroma
from sqlalchemy import select

from doc_assistant import config
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope

from . import store as store_module
from .cache import entry_paths, extract_into, get_cache_path
from .fsutil import atomic_write_text
from .store import settle_figures

log = structlog.get_logger(__name__)

#: Where re-runs in progress keep their new text, under ``config.CACHE_PATH``: the same disk as
#: the cache, so moving a file into place is one rename.
_FOLDER = ".rereading"
_NOTE = "note.json"
_LOCK = "lock"
#: Where a book being stored in several writes is marked, beside it. One folder per text.
_STORING = ".storing"


def _root() -> Path:
    return Path(config.CACHE_PATH) / _FOLDER


def _row_hash(document_id: str) -> str | None:
    with session_scope() as session:
        found = session.execute(
            select(DBDocument.doc_hash).where(DBDocument.id == document_id)
        ).scalar_one_or_none()
    return str(found) if found else None


def folder_lock(folder: Path) -> IO[bytes] | None:
    """Hold ``folder`` for this process, or ``None`` when another one is working in it.

    The system lets go when the process ends, however it ends, so a folder nobody holds is one
    whose re-run was cut short."""
    handle = (folder / _LOCK).open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


class LongWrite:
    """The mark of one text being stored in more than one write. Nothing for a shorter one."""

    def __init__(self, doc_hash: str) -> None:
        self._folder = Path(config.CACHE_PATH) / _STORING / doc_hash
        self._held: IO[bytes] | None = None

    def begin(self, passages: int) -> None:
        """Call before each store is written, with how many passages it gets."""
        if passages > store_module.ADD_BATCH and self._held is None:
            self._folder.mkdir(parents=True, exist_ok=True)
            self._held = folder_lock(self._folder)

    def end(self) -> None:
        """Both stores hold the whole text. Not called when a write failed: the mark then stays,
        and what is left of the text goes at the next start."""
        if self._held is not None:
            self.release()
            shutil.rmtree(self._folder, ignore_errors=True)

    def release(self) -> None:
        """Let go of the mark without removing it. Safe to repeat."""
        if self._held is not None:
            self._held.close()
            self._held = None


def _settle_long_writes() -> None:
    root = Path(config.CACHE_PATH) / _STORING
    if not root.is_dir():
        return
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            held = folder_lock(folder)
            if held is None:  # another process is storing it now
                continue
            held.close()
            _delete_passages(folder.name, None)  # whatever its row says: the text is not whole
            shutil.rmtree(folder)
            log.warning(
                "half_stored_document_taken_out",
                doc_hash=folder.name,
                hint="the app was closed while it was being stored; the next index run reads it",
            )
        except Exception as e:
            log.warning("half_stored_document_not_settled", doc_hash=folder.name, error=str(e))


class Reread:
    """One document being read again. :meth:`extract`, then :meth:`note` before the stores are
    written, then :meth:`close` whatever happened."""

    def __init__(self, document_id: str, source: Path) -> None:
        self.document_id = document_id
        self.source = source
        self.old_hash = _row_hash(document_id)
        self._live = get_cache_path(source)
        self._folder = _root() / document_id
        if self._folder.exists():  # an earlier one that could not be settled
            self._hold().close()
            settle(self._folder)
        self._folder.mkdir(parents=True, exist_ok=True)
        self._held: IO[bytes] | None = self._hold()
        self._aside = self._folder / self._live.name

    def _hold(self) -> IO[bytes]:
        held = folder_lock(self._folder)
        if held is None:
            raise RuntimeError("another copy of the app is reading this document again")
        return held

    def extract(self) -> str:
        """Read the file from scratch into the folder set aside. The text in use stays."""
        return extract_into(self.source, self._aside, reason="read_again")

    def note(self, new_hash: str) -> None:
        """Write down what is about to change. From here on, :func:`settle` can finish or undo."""
        note = {
            "version": 1,
            "document_id": self.document_id,
            "source": str(self.source),
            "old_hash": self.old_hash,
            "new_hash": new_hash,
            "files": [p.name for p in entry_paths(self._aside) if p.exists()],
        }
        atomic_write_text(self._folder / _NOTE, json.dumps(note))

    def close(self, stores: Iterable[Chroma] | None = None) -> None:
        """Finish or undo, by what the document's row says. Never raises: what could not be
        settled now is settled when the library is next opened."""
        if self._held is None:
            return
        self._held.close()
        self._held = None
        try:
            settle(self._folder, stores)
        except Exception as e:
            log.warning("reread_not_settled", document_id=self.document_id, error=str(e))


def _read_note(folder: Path) -> dict[str, Any] | None:
    """The folder's note, or ``None`` when the re-run never got as far as changing anything."""
    try:
        note = json.loads((folder / _NOTE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(note, dict) or note.get("version") != 1:
        raise ValueError("a re-run's note this version cannot read")
    return note


def settle(folder: Path, stores: Iterable[Chroma] | None = None) -> None:
    """End one re-run: finish it when the document's row holds the new text, undo it when not."""
    note = _read_note(folder)
    if note is not None:
        document_id, old, new = note["document_id"], note["old_hash"], note["new_hash"]
        kept = _row_hash(document_id)
        if kept == new:
            _put_in_place(folder, get_cache_path(Path(note["source"])), set(note["files"]))
        dropped = old if kept == new else new
        if kept is not None and dropped is not None and dropped != kept:
            settle_figures(document_id, kept=kept, dropped=dropped)
        if dropped != kept:
            _drop_passages(dropped, stores)
        log.info("reread_settled", document_id=document_id, finished=kept == new)
    shutil.rmtree(folder)


def _put_in_place(folder: Path, live: Path, files: set[str]) -> None:
    """Move the new cache entry over the old one, fingerprint last.

    A file the note names and the folder no longer holds was moved before an interruption. One the
    note does not name does not exist for the new text, so the old text's goes."""
    live.parent.mkdir(parents=True, exist_ok=True)
    for new, old in zip(entry_paths(folder / live.name), entry_paths(live), strict=True):
        if new.name not in files:
            old.unlink(missing_ok=True)
        elif new.exists():
            os.replace(new, old)


def _drop_passages(doc_hash: str | None, stores: Iterable[Chroma] | None) -> None:
    """Remove one text's passages from both stores, unless a document still holds that text."""
    if not doc_hash:
        return
    with session_scope() as session:
        if session.execute(select(DBDocument.id).where(DBDocument.doc_hash == doc_hash)).first():
            return
    _delete_passages(doc_hash, stores)


def _delete_passages(doc_hash: str, stores: Iterable[Chroma] | None) -> None:
    for store in stores if stores is not None else _open_stores():
        ids = list(store.get(where={"doc_hash": doc_hash}, include=[]).get("ids", []))
        if ids:
            store.delete(ids=ids)


def _open_stores() -> list[Chroma]:
    """Both stores, without the search model: deleting by a filter embeds nothing."""
    from doc_assistant.providers.embeddings import get_active_model_name, get_collection_name

    collection = get_collection_name(get_active_model_name())
    return [
        Chroma(persist_directory=str(p), embedding_function=None, collection_name=collection)
        for p in (config.CHROMA_PATH, config.PC_CHROMA_PATH)
    ]


def settle_all() -> int:
    """Settle every re-run an earlier session was closed in the middle of. Returns how many.

    One directory listing when there is none, whatever the size of the library. Never raises: one
    that cannot be settled is logged and tried again the next time. Books cut short between two
    writes are taken out first (:class:`LongWrite`), and moves of files are ended last."""
    from .moved import settle_moves

    _settle_long_writes()
    settled = _settle_rereads()
    settle_moves(_open_stores)
    return settled


def _settle_rereads() -> int:
    root = _root()
    if not root.is_dir():
        return 0
    settled = 0
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            held = folder_lock(folder)
            if held is None:  # another process is in the middle of it
                continue
            held.close()
            settle(folder)
            settled += 1
        except Exception as e:
            log.warning("reread_not_settled", folder=folder.name, error=str(e))
    if settled:
        log.info("rereads_settled", count=settled)
    return settled
