"""A file moved or renamed outside the app is the same document (ROADMAP 70, 2026-12-24).

A document's row holds the path its file had. When the file is moved in Explorer, a run saw one
document whose file is gone and one new file. The command-line run then removed the first, with
its folders, tags and corrections, and indexed the second as new; a run from the app skipped the
second, because its text was known, and left the first with its file missing.

:func:`follow_moved_files` pairs documents and files before anything is removed. The file's
**bytes** come first (the SHA-256 kept beside the cached text, `cache.source_record_path`), so a
file is known even when a new version reads it differently; then its **text**, by the hash the
document is recorded under. Nothing is guessed: no name, no size, no date alone.

**A path can hold another document's file now** (papers renumbered: 02 becomes 03, 01 becomes 02).
By the path alone, the notes of one paper would go to another, so a document whose file is not the
one it was read from is looked for too. One whose file was replaced and is nowhere else keeps its
path (ADR-047). One whose file is nowhere, and whose path another document has now, is given a name
of its own (*01 (replaced).pdf*), under which nothing is found: its file is missing, which is true.

**The moves of a run are made together** (:func:`_carry_out`), because one's new place can be
another's old one. A plan is written first; :func:`settle_moves` ends one that was cut short, when
the engine opens the library or an index run starts. The cached text moves with its file, so
nothing is read or embedded again.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from langchain_chroma import Chroma
from sqlalchemy import select

from doc_assistant import config
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope

from . import registry
from .cache import (
    SourceRecord,
    document_hash,
    entry_paths,
    get_cache_path,
    is_cache_fresh,
    load_or_extract,
    read_source_record,
    source_differs,
)
from .cleanup import SourcePresence
from .fsutil import atomic_write_text
from .store import ADD_BATCH
from .workers import warm_extraction_cache

log = structlog.get_logger(__name__)

#: Where a run's moves are planned and the cached texts wait, under ``config.CACHE_PATH``.
_FOLDER = ".moving"
_PLAN = "plan.json"


@dataclass(frozen=True)
class _Seat:
    """A document and the file at its path now, if any. ``record`` is the file it was read from."""

    document_id: str
    doc_hash: str
    source: str
    file: Path | None
    cache: Path
    record: SourceRecord | None


def _file_is_gone(source: str, files: SourcePresence) -> bool:
    """The clean-up's own rule, so what it would call deleted is what is looked for here first:
    not there, not in this library's own folders, and not on a drive that cannot be reached."""
    return files.find(source) is None and files.gone(source)


class _Files:
    """The bytes and texts of files, each read once."""

    def __init__(self) -> None:
        self._sha: dict[Path, str | None] = {}
        self._text: dict[Path, str | None] = {}

    def size(self, path: Path) -> int | None:
        try:
            return path.stat().st_size
        except OSError:
            return None

    def sha(self, path: Path) -> str | None:
        from .sources_manifest import sha256_file

        if path not in self._sha:
            try:
                self._sha[path] = sha256_file(path)
            except OSError:
                self._sha[path] = None
        return self._sha[path]

    def text_hash(self, path: Path) -> str | None:
        """What a document read from ``path`` now is recorded under; None when it gives no text."""
        if path not in self._text:
            try:
                text = load_or_extract(path)
                self._text[path] = document_hash(text, path) if text.strip() else None
            except Exception as e:  # the run meets the same file and says so in its own terms
                log.warning("moved_file_not_read", file=path.name, error=str(e))
                self._text[path] = None
        return self._text[path]


def follow_moved_files(
    files: Iterable[Path], stores: Collection[Chroma], *, workers: int = 1
) -> int:
    """Give each document whose file is elsewhere now the file that holds it.

    ``files`` is a walk of the library folder. Returns how many documents were followed. A file no
    row names, and one that changed, is read here when it is not cached, which the run would do
    anyway."""
    seats, gone = _seats()
    known = {registry.pathkey(p) for s in seats for p in (s.source, s.file) if p}
    new = sorted(p for p in files if registry.pathkey(p) not in known)
    read = _Files()
    found = _pair(seats, gone, new, read, workers)
    if not found:
        return 0
    moves = [_Move(s, found[s.document_id]) for s in seats if s.document_id in found]
    taken = {registry.pathkey(p) for p in found.values()}
    for seat in seats:
        if seat.document_id in found or registry.pathkey(seat.file or seat.source) not in taken:
            continue
        name = _a_name_of_its_own(Path(seat.source), known)
        known.add(registry.pathkey(name))
        moves.append(_Move(seat, name))
    _carry_out(moves, stores)
    log.info("moved_files_followed", documents=len(found), replaced=len(moves) - len(found))
    return len(found)


def a_known_path_changed(files: Iterable[Path]) -> bool:
    """Whether one of ``files`` is at a document's path and is not what the document was read
    from. Asks for sizes and dates only."""
    from .store import build_path_index

    known = build_path_index()
    for path in files:
        if registry.pathkey(path) in known:
            cached = get_cache_path(path)
            if cached.exists() and path.exists() and source_differs(path, cached):
                return True
    return False


def _seats(document_id: str | None = None) -> tuple[list[_Seat], set[str]]:
    """Every document that can be asked about (or that one), and the ids of those whose file is
    gone. One on a drive that is not connected is left out: nothing can be said of it."""
    asked = select(
        DBDocument.id, DBDocument.doc_hash, DBDocument.source_original, DBDocument.source_cache
    )
    if document_id is not None:
        asked = asked.where(DBDocument.id == document_id)
    with session_scope() as session:
        rows = session.execute(asked).all()
    presence = SourcePresence()
    seats: list[_Seat] = []
    gone: set[str] = set()
    for row_id, doc_hash, source, cached in rows:
        if not source:
            continue
        file = presence.find(str(source))
        if file is None:
            if not presence.gone(str(source)):
                continue
            gone.add(str(row_id))
        cache = get_cache_path(file or Path(str(source)))
        # Until 2026-12-20 `paper.pdf` and `paper.html` shared one cache: what lies beside a cache
        # that is not named as today's may be the other one's.
        own = not cached or Path(str(cached).replace("\\", "/")).name == cache.name
        record = read_source_record(cache) if own else None
        seats.append(_Seat(str(row_id), str(doc_hash), str(source), file, cache, record))
    return seats, gone


def _pair(
    seats: list[_Seat], gone: set[str], new: list[Path], read: _Files, workers: int
) -> dict[str, Path]:
    """``{document id: the file that holds it now}``, for the documents that are not at home."""
    away = [s for s in seats if s.document_id in gone]
    open_files = list(new)
    changed: list[_Seat] = []  # the file at its path is not the one it was read from
    misread: set[str] = set()  # of those, the ones whose record is the new file's already
    for seat in seats:
        if seat.file is None or not seat.cache.exists():
            continue
        if seat.record is not None and source_differs(seat.file, seat.cache):
            if seat.record.sha256 is None or read.sha(seat.file) != seat.record.sha256:
                changed.append(seat)
                open_files.append(seat.file)
        elif is_cache_fresh(seat.file, seat.cache) and _cached_hash(seat) != seat.doc_hash:
            # A run from the app read the file that is there now and left the document alone.
            changed.append(seat)
            misread.add(seat.document_id)
            open_files.append(seat.file)
    if not (away or changed) or not open_files:
        return {}

    found: dict[str, Path] = {}
    by_bytes: dict[tuple[int, str], _Seat] = {}
    for seat in [*away, *changed]:
        if seat.document_id in misread:
            continue
        if seat.record is not None and seat.record.sha256:
            by_bytes.setdefault((seat.record.size, seat.record.sha256), seat)
    sizes = {size for size, _ in by_bytes}
    for path in open_files:
        size = read.size(path)
        if size is None or size not in sizes:
            continue
        seat_there = by_bytes.pop((size, read.sha(path) or ""), None)
        if seat_there is not None and seat_there.file != path:
            found[seat_there.document_id] = path

    # A file saved again in place (a PDF somebody marked up) with a copy of the old one beside it:
    # the same text, so the document is where it was.
    used = set(found.values())
    unsure = [s for s in changed if s.document_id in found and s.file not in used]
    left = [p for p in open_files if p not in used]
    others = [s for s in [*away, *changed] if s.document_id not in found]
    warm_extraction_cache(
        left if others else [s.file for s in unsure if s.file is not None], workers
    )
    for seat in unsure:
        if seat.file is not None and read.text_hash(seat.file) == seat.doc_hash:
            del found[seat.document_id]

    texts = {p: read.text_hash(p) for p in left} if others else {}
    at_home = {s.document_id for s in others if s.file and texts.get(s.file) == s.doc_hash}
    by_text = {s.doc_hash: s for s in others if s.document_id not in at_home}
    for path, text in texts.items():
        seat_by_text = by_text.pop(text, None) if text else None
        if seat_by_text is not None and seat_by_text.file != path:
            found[seat_by_text.document_id] = path
    return found


def _cached_hash(seat: _Seat) -> str:
    """What the cached text is recorded under; the document's own hash when it cannot be told."""
    try:
        text = seat.cache.read_text(encoding="utf-8")
        return (
            document_hash(text, seat.file or Path(seat.source)) if text.strip() else seat.doc_hash
        )
    except OSError:
        return seat.doc_hash


def _a_name_of_its_own(source: Path, known: Collection[str]) -> Path:
    n = 1
    while True:
        name = f"{source.stem} (replaced{'' if n == 1 else f' {n}'}){source.suffix}"
        path = source.with_name(name)
        if registry.pathkey(path) not in known and not path.exists():
            return path
        n += 1


# --- carrying it out -------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Move:
    seat: _Seat
    path: Path


def repoint(document_id: str, path: Path, stores: Iterable[Chroma]) -> None:
    """Record that this document's file is ``path`` now."""
    seats, _ = _seats(document_id)
    _carry_out([_Move(seat, path) for seat in seats], list(stores))


def _carry_out(moves: list[_Move], stores: Collection[Chroma]) -> None:
    """Make these moves, all or, after an interruption, all the same (:func:`settle_moves`)."""
    from .reread import folder_lock

    folder = Path(config.CACHE_PATH) / _FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    held = folder_lock(folder)
    if held is None:
        log.warning("moved_files_not_followed", hint="another copy of the app is doing it")
        return
    try:
        if (folder / _PLAN).exists():  # an earlier one that could not be ended when it was asked
            _finish(folder, stores)
            for left in folder.iterdir():
                if left.is_dir():
                    shutil.rmtree(left)
        steps = [_step(move) for move in moves]
        _write_plan(folder, {"version": 1, "gathered": False, "moves": steps})
        _finish(folder, stores)
    finally:
        held.close()
    shutil.rmtree(folder, ignore_errors=True)


def _step(move: _Move) -> dict[str, Any]:
    """One move as the plan holds it. The cached text goes along when it is still the document's
    (not read again since from the file that is there now) and the new place has none."""
    seat, there = move.seat, get_cache_path(move.path)
    source_left = not Path(seat.source).exists()
    theirs = (
        read_source_record(seat.cache) == seat.record
        and (seat.record is not None or source_left)
        and _cached_hash(seat) == seat.doc_hash
    )
    has_text = move.path.exists() and there.exists() and is_cache_fresh(move.path, there)
    return {
        "id": seat.document_id,
        "from": seat.source,
        "to": str(move.path),
        "cache": str(seat.cache),
        "take_text": theirs and seat.cache.exists() and not has_text,
        "source_left": source_left,
    }


def _write_plan(folder: Path, plan: dict[str, Any]) -> None:
    atomic_write_text(folder / _PLAN, json.dumps(plan))


def _finish(folder: Path, stores: Iterable[Chroma]) -> None:
    """Do what the plan says. Each step can be repeated, so it does not matter where it stopped."""
    plan = json.loads((folder / _PLAN).read_text(encoding="utf-8"))
    if plan.get("version") != 1:
        raise ValueError("a plan of moves this version cannot read")
    moves: list[dict[str, Any]] = plan["moves"]
    if not plan["gathered"]:
        for move in moves:
            if move["take_text"]:
                waiting = folder / move["id"]
                waiting.mkdir(exist_ok=True)
                for n, part in enumerate(entry_paths(Path(move["cache"]))):
                    if part.exists():
                        os.replace(part, waiting / str(n))
                move["parts"] = sorted(p.name for p in waiting.iterdir())
        plan["gathered"] = True
        _write_plan(folder, plan)

    _write_places(moves, list(stores))

    for move in moves:
        if move.get("parts"):
            place = get_cache_path(Path(move["to"]))
            place.parent.mkdir(parents=True, exist_ok=True)
            for n, part in enumerate(entry_paths(place)):  # the fingerprint last
                waiting_part = folder / move["id"] / str(n)
                if str(n) not in move["parts"]:
                    part.unlink(missing_ok=True)
                elif waiting_part.exists():
                    os.replace(waiting_part, part)
    kept = {registry.pathkey(get_cache_path(Path(m["to"]))) for m in moves}
    for move in moves:
        old = Path(move["cache"])
        if move["source_left"] and not move["take_text"] and registry.pathkey(old) not in kept:
            for part in entry_paths(old):  # its file is read again where it is now
                part.unlink(missing_ok=True)


def _write_places(moves: list[dict[str, Any]], stores: list[Chroma]) -> None:
    """The new paths, wherever the old ones are kept: the passages of both stores, the keyword
    index, the file list and the rows, those together."""
    from doc_assistant.answer import sparse_index

    with session_scope() as session:
        wanted = [m["id"] for m in moves]
        hashes: dict[str, str] = {}
        for start in range(0, len(wanted), 500):  # SQLite's own limit on values in one question
            rows = session.execute(
                select(DBDocument.id, DBDocument.doc_hash).where(
                    DBDocument.id.in_(wanted[start : start + 500])
                )
            ).all()
            hashes.update({str(i): str(h) for i, h in rows})
    index = sparse_index.index_path(config.PC_CHROMA_PATH)
    places: dict[str, dict[str, str]] = {}
    for move in moves:
        path = Path(move["to"])
        places[move["id"]] = {
            "source_original": str(path),
            "source_cache": str(get_cache_path(path)),
            "filename": path.name,
        }
        doc_hash = hashes.get(move["id"])
        if doc_hash is None:
            continue
        for store in stores:
            _relabel_passages(store, doc_hash, places[move["id"]])
        sparse_index.relabel(index, doc_hash, places[move["id"]])
    left = {registry.pathkey(m["from"]) for m in moves}
    with session_scope() as session:
        for move in moves:
            row = session.get(DBDocument, move["id"])
            if row is None:
                continue
            # The file list is about paths. One that still has a file keeps its line.
            if move["source_left"] and registry.pathkey(move["to"]) not in left:
                registry.follow_move(session, Path(move["from"]), Path(move["to"]))
            for name, value in places[move["id"]].items():
                setattr(row, name, value)
            log.info("moved_file_followed", document_id=move["id"], file=row.filename)


def _relabel_passages(store: Chroma, doc_hash: str, fields: dict[str, Any]) -> None:
    got = store.get(where={"doc_hash": doc_hash}, include=["metadatas"])
    ids = [str(i) for i in got["ids"]]
    metadatas: list[Any] = [{**(m or {}), **fields} for m in got["metadatas"]]
    for start in range(0, len(ids), ADD_BATCH):
        store._collection.update(
            ids=ids[start : start + ADD_BATCH], metadatas=metadatas[start : start + ADD_BATCH]
        )


def settle_moves(open_stores: Any) -> None:
    """End the moves an earlier run was cut short in. ``open_stores`` is only called when there
    are some. Never raises: what cannot be ended now is tried again the next time."""
    from .reread import folder_lock

    folder = Path(config.CACHE_PATH) / _FOLDER
    if not folder.is_dir():
        return
    held = folder_lock(folder)
    if held is None:
        return
    try:
        if (folder / _PLAN).exists():
            _finish(folder, open_stores())
            log.info("moved_files_settled")
    except Exception as e:
        log.warning("moved_files_not_settled", error=str(e))
        return
    finally:
        held.close()
    shutil.rmtree(folder, ignore_errors=True)


def follow_a_known_text(
    path: Path, doc_hash: str, stores: Collection[Chroma], known: Collection[str] | None
) -> None:
    """A file whose text is already in the library: when the document's own file is gone, this is
    where it went. ``known`` holds the path keys of every row, so a file at its usual place costs
    no query. A document whose file is still there keeps it: this one is a copy."""
    if known is not None and registry.pathkey(path) in known:
        return
    with session_scope() as session:
        row = session.execute(
            select(DBDocument.id, DBDocument.source_original).where(
                DBDocument.doc_hash == doc_hash
            )
        ).first()
        if row is None or not row[1]:
            return
        document_id, source = str(row[0]), str(row[1])
        if registry.pathkey(source) == registry.pathkey(path):
            return
    if _file_is_gone(source, SourcePresence()):
        repoint(document_id, path, stores)
