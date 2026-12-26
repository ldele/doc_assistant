"""Which fault keeps a library from opening, so a repair is offered only for damage (ADR-062,
choice 4).

Five faults: *missing*, *in use*, *unreadable*, *damaged* (``library.db``) and *index damaged* (the
vector stores). Only the last two may offer a repair. A repair would do harm in the other three:
it would set aside a library another program is writing, or one on a drive that is slow to wake.
What cannot be sorted is ``None``, is shown in its own words, and offers nothing: a wrong sort
fails safe.

``library.db`` is sorted from SQLite's error codes, never from its texts. The vector stores'
messages are no contract at all, so those are read again, by SQLite and then by a process of their
own (``index_probe``).

Nothing here moves or repairs anything. Reading the vector stores is not free of writes: the
library that reads them updates its own file as it opens it, so a healthy store's file differs
after a check, with the same passages in it. Light on purpose: the engine's front imports this
before the search stack.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import structlog

from doc_assistant import config
from doc_assistant.db.address import sqlite_uri
from doc_assistant.db.errors import LibraryMissingError
from doc_assistant.services import index_probe

log = structlog.get_logger(__name__)

Fault = Literal["missing", "in_use", "unreadable", "damaged", "index_damaged"]

LIBRARY_DB = "library.db"
STORES = ("chroma", "chroma_pc")
#: The files SQLite keeps beside a database. They belong to it: a rollback journal left beside a
#: new database would be applied to it.
COMPANIONS = ("-journal", "-wal", "-shm")

#: SQLite's primary result codes (the low byte of the extended ones, part of its file-format
#: promise), by what they say here. Numbers: the type stubs do not know the module's names.
_BY_CODE: dict[int, Fault] = {
    5: "in_use",  # BUSY
    6: "in_use",  # LOCKED
    3: "unreadable",  # PERM
    8: "unreadable",  # READONLY
    10: "unreadable",  # IOERR
    14: "unreadable",  # CANTOPEN
    23: "unreadable",  # AUTH
    11: "damaged",  # CORRUPT
    26: "damaged",  # NOTADB
    # The update of its tables failed: the file reads, its contents are not what they should be.
    1: "damaged",  # ERROR
    17: "damaged",  # SCHEMA
    19: "damaged",  # CONSTRAINT
    20: "damaged",  # MISMATCH
}
#: Windows: the file is open in another program (sharing violation, lock violation).
_HELD_OPEN = (32, 33)


class EmptyDatabaseError(Exception):
    """``library.db`` is a file of zero bytes beside a library's own files."""


@dataclass(frozen=True)
class LibraryPaths:
    """Where the parts of the library at ``home`` are. ``base`` holds the vector stores and the
    keyword index: the folder itself, or a place under ``%PROGRAMDATA%`` when the folder's path is
    not plain ASCII (KI-11)."""

    home: Path
    base: Path

    @classmethod
    def of(cls, home: Path) -> LibraryPaths:
        return cls(home, config.chroma_base_for(home))

    @classmethod
    def current(cls) -> LibraryPaths:
        return cls.of(config.DATA_PATH)

    @property
    def database(self) -> Path:
        return self.home / LIBRARY_DB

    @property
    def stores(self) -> list[Path]:
        """The vector stores that exist."""
        return [self.base / s for s in STORES if (self.base / s).is_dir()]


@dataclass(frozen=True)
class Finding:
    """What a check found wrong. ``fault`` is ``None`` when it could not be sorted."""

    fault: Fault | None
    detail: str


def _causes(error: BaseException) -> list[BaseException]:
    """``error`` and everything it came from, SQLAlchemy's wrapped driver error included."""
    found: list[BaseException] = []
    queue: list[BaseException | None] = [error]
    while queue:
        e = queue.pop(0)
        if e is None or e in found:
            continue
        found.append(e)
        orig = getattr(e, "orig", None)
        queue += [orig if isinstance(orig, BaseException) else None, e.__cause__, e.__context__]
    return found


def cause_in_words(error: BaseException) -> str:
    """One line for what went wrong: the first cause's own words, without SQLAlchemy's page of
    statement and link."""
    while error.__cause__ is not None:
        error = error.__cause__
    text = str(getattr(error, "orig", None) or error).strip()
    return text.splitlines()[0].rstrip(".") if text else type(error).__name__


def sort_error(error: BaseException) -> Fault | None:
    """Which fault an error from opening ``library.db`` is, or ``None`` when it says nothing."""
    for e in _causes(error):
        if isinstance(e, LibraryMissingError):
            return "missing"
        if isinstance(e, EmptyDatabaseError):
            return "damaged"
        code = getattr(e, "sqlite_errorcode", None)
        if isinstance(e, sqlite3.Error) and isinstance(code, int):
            return _BY_CODE.get(code & 0xFF)
        if isinstance(e, OSError):
            return _os_fault(e)
    return None


def _os_fault(error: OSError) -> Fault | None:
    if getattr(error, "winerror", None) in _HELD_OPEN or _held_open(error):
        return "in_use"
    if isinstance(error, FileNotFoundError):
        return "missing"
    return "unreadable"


def _held_open(error: OSError) -> bool:
    """Whether another program holds the file ``error`` names. Python's ``open`` drops Windows' own
    code and says *permission denied* for both; renaming the file to its own name gives it."""
    if not isinstance(error, PermissionError) or not isinstance(
        error.filename, (str, os.PathLike)
    ):
        return False
    try:
        os.rename(error.filename, error.filename)
    except OSError as e:
        return getattr(e, "winerror", None) in _HELD_OPEN
    return False


#: How long a check waits for another program to finish writing a vector store.
_WRITE_WAIT_S = 5.0


def _ask_to_write(path: Path) -> None:
    """Raise when this SQLite file cannot be written now: another program is writing it, or it is
    read-only. Writes nothing: a transaction that is taken and given back."""
    db = sqlite3.connect(
        sqlite_uri(path, "rw"), uri=True, timeout=_WRITE_WAIT_S, isolation_level=None
    )
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("ROLLBACK")
    finally:
        db.close()


def _read_sqlite(path: Path, statement: str) -> str:
    """The first value ``statement`` returns, without waiting for a lock.

    Read-only, except beside a rollback journal: only a writer may roll back what an ended program
    left half done, and that is what opening the library does anyway."""
    mode = "rw" if path.with_name(path.name + "-journal").exists() else "ro"
    db = sqlite3.connect(sqlite_uri(path, mode), uri=True, timeout=0)
    try:
        row = db.execute(statement).fetchone()
    finally:
        db.close()
    return str(row[0]) if row else ""


def refuse_blank_database(paths: LibraryPaths) -> None:
    """Raise when ``library.db`` is empty while the library's other parts are there. SQLite reads
    such a file as a new database, so the library would open with nothing in it and say nothing.
    A first run that was cut short has the empty file alone, and starts again."""
    db = paths.database
    if db.is_file() and db.stat().st_size == 0 and (paths.stores or _holds(paths.home / "cache")):
        raise EmptyDatabaseError("library.db is empty")


def _holds(folder: Path) -> bool:
    try:
        return next(folder.iterdir(), None) is not None
    except OSError:
        return False


def _sort_reading(error: BaseException) -> Fault | None:
    """The fault an error of this module's own reading is. SQLite's general code (1) means damage
    when an update of the tables fails with it; from two fixed statements that only read, it says
    that the question could not be asked, which is no reason to offer a repair."""
    if getattr(error, "sqlite_errorcode", 0) & 0xFF == 1:
        return None
    return sort_error(error)


def check_database(paths: LibraryPaths) -> Finding | None:
    """Read all of ``library.db``; ``None`` when it is sound.

    SQLite's own check of every page, so its time grows with the file (44 ms for 28 papers, about
    16 s expected at 10,000): asked for, or after a start that ended badly, never at every start.
    """
    db = paths.database
    try:
        if not db.is_file():
            raise LibraryMissingError(paths.home)
        refuse_blank_database(paths)
        said = _read_sqlite(db, "PRAGMA quick_check(1)")
    except (sqlite3.Error, OSError, EmptyDatabaseError) as e:
        return Finding(_sort_reading(e), cause_in_words(e))
    if said == "ok":
        return None
    # The first line only names the database; the second says what is wrong with it.
    return Finding("damaged", said.splitlines()[-1] if said else "its check failed")


def check_index(paths: LibraryPaths) -> Finding | None:
    """Read the vector stores; ``None`` when they are sound, or when there are none.

    Opening a store writes to it, so one that cannot be written fails to open in the same words as
    a damaged one. That is asked first, of every file, and answered as what it is."""
    for store in paths.stores:
        try:
            for file in store.rglob("*"):
                if file.is_file():
                    with file.open("r+b") as handle:  # opened for writing, never written
                        handle.read(1)
            if (store / "chroma.sqlite3").is_file():
                _read_sqlite(store / "chroma.sqlite3", "SELECT count(*) FROM sqlite_master")
                _ask_to_write(store / "chroma.sqlite3")
        except (sqlite3.Error, OSError) as e:
            fault = _sort_reading(e)
            return Finding("index_damaged" if fault == "damaged" else fault, cause_in_words(e))
    result = index_probe.probe(paths.stores)
    if result.outcome == "sound":
        return None
    return Finding("index_damaged" if result.outcome == "damaged" else None, result.detail)


#: What each fault says, before the cause's own words.
_SENTENCES: dict[Fault, str] = {
    "in_use": "Another program is using this library. Close it, then try again",
    "unreadable": "This library's files cannot be read or changed. Check that its drive is "
    "connected, that you may change the folder, and that its files are not read-only",
    "damaged": "This library's database is damaged",
    "index_damaged": "This library's search index is damaged",
}


def sentence(finding: Finding, home: Path) -> str | None:
    """The fault as the window says it; ``None`` for one that could not be sorted."""
    if finding.fault is None:
        return None
    if finding.fault == "missing":
        return f"The library at {home} was not found."
    return f"{_SENTENCES[finding.fault]} ({finding.detail})."
