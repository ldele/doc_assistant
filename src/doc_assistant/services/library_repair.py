"""Set a damaged part of a library aside so it can be made again (ADR-062, choice 3).

Four repairs, each asked for by a person and carried out by the engine at its next start, before
it opens anything (``DOC_REPAIR``): an engine that is up holds open the very files a repair moves.

What every repair keeps to:

* **A move is a rename, on the same drive.** Nothing is copied, deleted or overwritten. A name
  already taken gets a suffix.
* **The fault is checked again first.** A repair asked twice, or asked for a library that opens
  after all, moves nothing and says so. One that is in use, or cannot be read, is refused.
* **All of it or none of it.** When a rename fails, the ones before it are put back and the file
  that held it up is named.
* **The order survives a power cut.** The database moves last, so a repair cut short leaves the
  same damaged library, and the same repair can be asked for again.

Parts go to ``repair/<date-time>/`` in the library, or beside the vector stores when those live
elsewhere (KI-11). A whole library goes next to where it was, as ``<folder>.repair-<date-time>``.
Only the person deletes them.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

import structlog

from doc_assistant import config
from doc_assistant.db.address import sqlite_uri
from doc_assistant.services.library_fault import (
    COMPANIONS,
    LIBRARY_DB,
    STORES,
    Fault,
    Finding,
    LibraryPaths,
    cause_in_words,
    check_database,
    check_index,
    sentence,
    sort_error,
)

log = structlog.get_logger(__name__)

Action = Literal["rebuild-index", "rebuild-library", "new-library", "reset-settings"]
ACTIONS: tuple[Action, ...] = get_args(Action)

#: The folder inside a library (or beside its vector stores) that holds what was set aside.
REPAIR_FOLDER = "repair"
#: What a whole library's folder is called once it is set aside: ``<name>.repair-<date-time>``.
_ASIDE = ".repair-"
_SETTINGS = "settings.json"
#: The concept map is drawn from ``library.db`` and names its rows, so it goes with it.
_CONCEPT_MAP = "skeleton"
_NOTE = "where-these-were.txt"


class RepairRefusedError(Exception):
    """The repair did not run and nothing was moved. The text is a sentence for the person."""


@dataclass(frozen=True)
class Move:
    source: Path
    target: Path


@dataclass(frozen=True)
class RepairOutcome:
    """What a repair did. ``refused`` is why it moved nothing; ``None`` when it moved something."""

    action: Action
    moves: list[Move] = field(default_factory=list)
    refused: str | None = None

    @property
    def makes_library(self) -> bool:
        """Whether a new ``library.db`` has to be made now."""
        return bool(self.moves) and self.action in ("rebuild-library", "new-library")


def parse_action(asked: str | None) -> Action | None:
    """The repair named in ``DOC_REPAIR``; ``None`` for none, and for a word that is not one."""
    word = (asked or "").strip()
    if not word:
        return None
    if word not in ACTIONS:
        log.warning("repair_unknown", asked=word)
        return None
    return word


def offered(fault: Fault | None) -> list[Action]:
    """The repairs of a library with this fault. Only damage has any."""
    if fault == "damaged":
        return ["rebuild-library", "new-library"]
    if fault == "index_damaged":
        return ["rebuild-index"]
    return []


# --- what moves where ---


def _with_companions(file: Path) -> list[Path]:
    return [file, *(file.with_name(file.name + c) for c in COMPANIONS)]


def _index_parts(paths: LibraryPaths) -> list[Path]:
    keyword = _with_companions(paths.base / config.SPARSE_INDEX_FILENAME)
    return [p for p in [*(paths.base / s for s in STORES), *keyword] if p.exists()]


def _database_parts(paths: LibraryPaths) -> list[Path]:
    """The database last: see the module's note on the order."""
    database, *companions = _with_companions(paths.database)
    return [p for p in [paths.home / _CONCEPT_MAP, *companions, database] if p.exists()]


def _free(path: Path, *others: Callable[[Path], Path]) -> Path:
    """``path``, or ``path-2``, ``path-3`` … so that neither it nor what ``others`` make of it is
    taken."""
    n, candidate = 1, path
    while any(os.path.lexists(p) for p in [candidate, *(f(candidate) for f in others)]):
        n += 1
        candidate = path.with_name(f"{path.name}-{n}")
    return candidate


def stamp_of(now: datetime) -> str:
    return now.strftime("%Y-%m-%d-%H%M")


def plan(action: Action, paths: LibraryPaths, stamp: str) -> list[Move]:
    """Every rename the repair would make, in order. Reads the folder; moves nothing."""
    if action == "reset-settings":
        source = paths.home / _SETTINGS
        if not source.is_file():
            return []
        return [Move(source, _free(source.with_name(f"{_SETTINGS}.bak-{stamp}")))]
    if action == "new-library":
        return _plan_whole(paths, stamp)
    home = _free(paths.home / REPAIR_FOLDER / stamp)
    base = home if paths.base == paths.home else _free(paths.base / REPAIR_FOLDER / stamp)
    moves = [Move(p, base / p.name) for p in _index_parts(paths)]
    if action == "rebuild-library":
        moves += [Move(p, home / p.name) for p in _database_parts(paths)]
    return moves


def _plan_whole(paths: LibraryPaths, stamp: str) -> list[Move]:
    if not paths.home.is_dir() or not paths.home.name:
        return []  # not there, or a whole drive, which cannot be renamed
    beside = paths.home.with_name(f"{paths.home.name}{_ASIDE}{stamp}")
    target = _free(beside, config.chroma_base_for)
    moves = []
    if paths.base != paths.home and paths.base.is_dir():
        # Its stores live under a name made from its path (KI-11): left where they are, the new
        # library at the same path would read the old one's passages. They go where the app would
        # look for them if the moved library were opened again.
        moves.append(Move(paths.base, config.chroma_base_for(target)))
    return [*moves, Move(paths.home, target)]


# --- the moves themselves ---


def _busy(file: Path) -> bool:
    """Whether another program is writing this SQLite file now.

    Read-only: opened for writing, SQLite throws away a ``-wal`` or ``-journal`` it can make
    nothing of, and with it work somebody might still recover (measured 2026-12-24). A program
    that only has the file open is caught by the rename, which Windows refuses."""
    try:
        db = sqlite3.connect(sqlite_uri(file), uri=True, timeout=0)
        try:
            db.execute("SELECT count(*) FROM sqlite_master").fetchone()
        finally:
            db.close()
    except sqlite3.Error as e:
        return sort_error(e) == "in_use"  # damage is why we are here
    return False


def _databases(moves: list[Move]) -> Iterator[Path]:
    for move in moves:
        if move.source.is_dir():
            yield from (p for p in (move.source / n for n in _SQLITE_NAMES) if p.is_file())
        elif move.source.name in _SQLITE_NAMES:
            yield move.source


_SQLITE_NAMES = (
    LIBRARY_DB,
    config.SPARSE_INDEX_FILENAME,
    "chroma.sqlite3",
    *(f"{s}/chroma.sqlite3" for s in STORES),
)


def _held_open(source: Path) -> Path:
    """The file that keeps ``source`` from being renamed: Windows refuses to rename a folder while
    a file in it is open, and does not say which. Renaming a file to its own name asks."""
    if source.is_dir():
        for file in source.rglob("*"):
            if file.is_file():
                try:
                    os.rename(file, file)
                except OSError:
                    return file
    return source


def _undo(done: list[Move]) -> list[Move]:
    """Put back what was moved, last first. Returns what could not be."""
    stuck = []
    for move in reversed(done):
        try:
            os.rename(move.target, move.source)
        except OSError as e:
            log.error("repair_undo_failed", source=str(move.source), error=str(e))
            stuck.append(move)
    return stuck


def _make_targets(moves: list[Move], made: list[Path]) -> None:
    """Make the folders the moves go into, noting in ``made`` the ones that were not there."""
    for parent in dict.fromkeys(m.target.parent for m in moves):
        for folder in reversed([p for p in [parent, *parent.parents] if not p.exists()]):
            folder.mkdir()
            made.append(folder)


def _drop_empty(made: list[Path]) -> None:
    for folder in reversed(made):
        try:
            folder.rmdir()
        except OSError:
            log.debug("repair_folder_kept", folder=str(folder))


def _move_all(moves: list[Move]) -> None:
    """Make every rename, or put all of them back and raise :class:`RepairRefusedError`."""
    made: list[Path] = []
    done: list[Move] = []
    current = moves[0]
    try:
        _make_targets(moves, made)
        for current in moves:
            if os.path.lexists(current.target):
                raise FileExistsError(f"{current.target} is already there")
            os.rename(current.source, current.target)
            done.append(current)
    except OSError as e:
        held = _held_open(current.source)
        stuck = _undo(done)
        _drop_empty(made)
        log.warning("repair_move_failed", source=str(current.source), error=str(e))
        why = f"{held} could not be moved ({e.strerror or e})."
        if stuck:
            where = "; ".join(f"{m.source.name} is now in {m.target.parent}" for m in stuck)
            raise RepairRefusedError(f"{why} Not everything could be put back: {where}.") from e
        raise RepairRefusedError(
            f"{why} Close the program that uses it, then try again. Nothing was changed."
        ) from e


def _leave_note(outcome: RepairOutcome) -> None:
    """Beside the parts, where each one was, for whoever opens the folder later. A repair is done
    without it, so it is best effort."""
    for folder in dict.fromkeys(m.target.parent for m in outcome.moves):
        if folder.parent.name != REPAIR_FOLDER:
            continue
        lines = [
            f"{m.target.name}   was   {m.source}"
            for m in outcome.moves
            if m.target.parent == folder
        ]
        text = "Provenote set these aside. Each was here before:\n\n" + "\n".join(lines) + "\n"
        try:
            with (folder / _NOTE).open("x", encoding="utf-8") as note:
                note.write(text)
        except OSError as e:
            log.warning("repair_note_not_written", folder=str(folder), error=str(e))


# --- checking first, then moving ---


def _refuse(finding: Finding, home: Path) -> RepairRefusedError:
    said = sentence(finding, home) or f"The library could not be checked ({finding.detail})."
    return RepairRefusedError(f"{said} Nothing was moved.")


def _check_first(action: Action, paths: LibraryPaths, update_tables: Callable[[], object]) -> None:
    """Raise unless the damage this action is for is there now."""
    database = check_database(paths)
    if action == "rebuild-index":
        if database is not None:
            raise _refuse(database, paths.home)
        index = check_index(paths)
        if index is None:
            raise RepairRefusedError("The search index can be read. Nothing was moved.")
        if index.fault != "index_damaged":
            raise _refuse(index, paths.home)
        return
    if database is None:
        try:
            update_tables()
        except Exception as e:  # sorted below; anything unsorted refuses the repair
            database = Finding(sort_error(e), cause_in_words(e))
    if database is None:
        raise RepairRefusedError("The library's database can be read. Nothing was moved.")
    if database.fault != "damaged":
        raise _refuse(database, paths.home)


def carry_out(
    action: Action,
    paths: LibraryPaths,
    *,
    update_tables: Callable[[], object],
    now: datetime | None = None,
) -> RepairOutcome:
    """Do what was asked, or say why not. Never raises for a repair that could not be made.

    ``update_tables`` brings an existing database's tables up to date and lets go of the file: a
    file that reads well may still fail there, which is damage too.
    """
    try:
        if action != "reset-settings":
            _check_first(action, paths, update_tables)
        moves = plan(action, paths, stamp_of(now or datetime.now()))
        if not moves:
            what = (
                "The settings are already the defaults."
                if action == "reset-settings"
                else "There is nothing to set aside."
            )
            raise RepairRefusedError(f"{what} Nothing was moved.")
        busy = next((f for f in _databases(moves) if _busy(f)), None)
        if busy is not None:
            raise RepairRefusedError(
                f"Another program is using {busy}. Close it, then try again. Nothing was moved."
            )
        _move_all(moves)
    except RepairRefusedError as e:
        log.warning("repair_refused", action=action, reason=str(e))
        return RepairOutcome(action, refused=str(e))
    outcome = RepairOutcome(action, moves)
    _leave_note(outcome)
    log.warning(
        "repair_done",
        action=action,
        moved=[{"from": str(m.source), "to": str(m.target)} for m in moves],
    )
    return outcome


# --- what the window says before and after ---

#: What each repair keeps, loses and does next. The moves are listed beside it, from :func:`plan`.
_ABOUT: dict[Action, tuple[str, str, str]] = {
    "rebuild-index": (
        "Rebuild the search index",
        "Your documents, folders, chats, concepts and marks stay as they are.",
        "Every document in the library is then read again from its file, which takes about as "
        "long as indexing it the first time. A document whose file is gone cannot be searched "
        "until the file is back.",
    ),
    "rebuild-library": (
        "Rebuild the library from its documents",
        "Your documents and their extracted text stay where they are. The rebuilt library will "
        "not have your folders, chats, concepts, definitions or marks, nor the documents you "
        "added from other folders: those are in the file set aside.",
        "The app then asks before it reads your documents folder again.",
    ),
    "new-library": (
        "Start a new library",
        "The whole folder is set aside, with your documents, chats, settings and saved keys.",
        "The app then starts an empty library at the same place, and you choose a provider again.",
    ),
    "reset-settings": (
        "Reset settings",
        "Your library and your saved keys are not touched.",
        "The app goes back to its defaults: the documents folder, the provider and model, "
        "servers of your own, MCP and the update check.",
    ),
}


@dataclass(frozen=True)
class RepairPreview:
    """One repair, as the window describes it before anything moves."""

    action: Action
    label: str
    keeps: str
    then: str
    #: The parts that would move, by full path.
    moves: list[str]
    #: Where they would go; the last part is the date and time it is asked at.
    target: str


def preview(action: Action, paths: LibraryPaths, now: datetime | None = None) -> RepairPreview:
    label, keeps, then = _ABOUT[action]
    moves = plan(action, paths, stamp_of(now or datetime.now()))
    targets = dict.fromkeys(
        str(m.target if action in ("new-library", "reset-settings") else m.target.parent)
        for m in reversed(moves)
    )
    return RepairPreview(
        action, label, keeps, then, [str(m.source) for m in moves], " and ".join(targets)
    )


def previews(fault: Fault | None, paths: LibraryPaths) -> list[RepairPreview]:
    """The repairs this fault offers that have something to move, ready to be shown."""
    return [p for p in (preview(a, paths) for a in offered(fault)) if p.moves]


@dataclass(frozen=True)
class SetAside:
    """Something an earlier repair moved, still on the disk."""

    path: str
    bytes: int


def set_aside(paths: LibraryPaths) -> list[SetAside]:
    """What earlier repairs left, newest first, with the space it takes."""
    found: list[Path] = []
    for folder in dict.fromkeys([paths.home / REPAIR_FOLDER, paths.base / REPAIR_FOLDER]):
        found += _children(folder, lambda p: p.is_dir())
    found += _children(paths.home.parent, lambda p: p.name.startswith(paths.home.name + _ASIDE))
    found += _children(paths.home, lambda p: p.name.startswith(f"{_SETTINGS}.bak-"))
    whole = []
    for path in sorted(found, key=_when, reverse=True):
        elsewhere = config.chroma_base_for(path)
        size = _size(path) + (_size(elsewhere) if elsewhere != path and path.is_dir() else 0)
        whole.append(SetAside(str(path), size))
    return whole


def _children(folder: Path, wanted: Callable[[Path], bool]) -> list[Path]:
    try:
        return [p for p in folder.iterdir() if wanted(p)]
    except OSError:
        return []


def _when(path: Path) -> str:
    """The date and time in the name, which sorts as text."""
    for mark in (_ASIDE, ".bak-"):
        if mark in path.name:
            return path.name.rpartition(mark)[2]
    return path.name


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total
