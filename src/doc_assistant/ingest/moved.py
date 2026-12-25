"""A file moved or renamed outside the app is the same document (ROADMAP 70, 2026-12-24).

A document's row holds the path its file had. When the file is moved in Explorer, a run saw one
document whose file is gone and one new file. The command-line run then removed the first, with
its folders, tags and corrections, and indexed the second as new; a run from the app skipped the
second, because its text was known, and left the first with its file missing.

:func:`follow_moved_files` pairs the two before anything is removed. The file's **bytes** come
first (the SHA-256 kept beside the cached text, `cache.source_record_path`), so a file is known
even when a new version reads it differently; then its **text**, by the hash the document is
recorded under. Nothing is guessed: no name, no size, no date alone.

:func:`repoint` then writes the new path wherever the old one is kept: the passages of both
stores, the keyword index, the file list, and last the row. No passage is read or embedded again.
"""

from __future__ import annotations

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
    document_hash,
    entry_paths,
    get_cache_path,
    load_or_extract,
    read_source_record,
)
from .cleanup import SourcePresence
from .store import ADD_BATCH
from .workers import warm_extraction_cache

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class _Lost:
    """A document whose file is not where its row says."""

    document_id: str
    doc_hash: str
    source: str
    cache: str | None


def _file_is_gone(source: str, files: SourcePresence) -> bool:
    """The clean-up's own rule, so what it would call deleted is what is looked for here first:
    not there, not in this library's own folders, and not on a drive that cannot be reached."""
    return files.find(source) is None and files.gone(source)


def follow_moved_files(
    files: Iterable[Path], stores: Collection[Chroma], *, workers: int = 1
) -> int:
    """Give each document whose file is gone the file among ``files`` that holds it now.

    ``files`` is a walk of the library folder. Returns how many documents were followed. A file no
    row names is read here when it is not cached, which the run would do anyway; with no file
    gone, or none new, nothing is read.
    """
    with session_scope() as session:
        rows = session.execute(
            select(
                DBDocument.id,
                DBDocument.doc_hash,
                DBDocument.source_original,
                DBDocument.source_cache,
            )
        ).all()
    presence = SourcePresence()
    lost = [
        _Lost(str(i), str(h), str(s), str(c) if c else None)
        for i, h, s, c in rows
        if s and _file_is_gone(str(s), presence)
    ]
    if not lost:
        return 0
    known = {registry.pathkey(str(s)) for _, _, s, _ in rows if s}
    new = sorted(p for p in files if registry.pathkey(p) not in known)
    if not new:
        return 0

    followed = 0
    unmatched: list[Path] = []
    by_bytes = _by_bytes(lost)
    for path in new:
        found = _with_the_same_bytes(path, by_bytes)
        if found is None:
            unmatched.append(path)
            continue
        repoint(found.document_id, path, stores)
        lost.remove(found)
        followed += 1

    if lost and unmatched:
        by_text = {d.doc_hash: d for d in lost}
        warm_extraction_cache(unmatched, workers)
        for path in unmatched:
            try:
                text = load_or_extract(path)
                found = by_text.pop(document_hash(text, path), None) if text.strip() else None
            except Exception as e:  # the run meets the same file and says so in its own terms
                log.warning("moved_file_not_read", file=path.name, error=str(e))
                continue
            if found is not None:
                repoint(found.document_id, path, stores)
                followed += 1
    if followed:
        log.info("moved_files_followed", documents=followed)
    return followed


def _by_bytes(lost: Iterable[_Lost]) -> dict[int, dict[str, _Lost]]:
    """``{size: {sha256: document}}`` for the documents whose file's bytes were recorded."""
    found: dict[int, dict[str, _Lost]] = {}
    for document in lost:
        record = read_source_record(Path(document.cache)) if document.cache else None
        if record is not None and record.sha256:
            found.setdefault(record.size, {}).setdefault(record.sha256, document)
    return found


def _with_the_same_bytes(path: Path, by_bytes: dict[int, dict[str, _Lost]]) -> _Lost | None:
    """The lost document this file is, once: a second copy of the file finds nothing. Hashed only
    when the sizes agree."""
    from .sources_manifest import sha256_file

    try:
        same_size = by_bytes.get(path.stat().st_size)
        return same_size.pop(sha256_file(path), None) if same_size else None
    except OSError:
        return None


def repoint(document_id: str, path: Path, stores: Iterable[Chroma]) -> None:
    """Record that this document's file is ``path`` now.

    The row last: a run cut short before it finds the document lost again and does the rest."""
    from doc_assistant.answer import sparse_index
    from doc_assistant.checks.stored_paths import confine

    with session_scope() as session:
        row = session.get(DBDocument, document_id)
        if row is None:
            return
        doc_hash, old_source, old_cache = row.doc_hash, row.source_original, row.source_cache
    fields = {
        "source_original": str(path),
        "source_cache": str(get_cache_path(path)),
        "filename": path.name,
    }
    for store in stores:
        _relabel_passages(store, str(doc_hash), fields)
    sparse_index.relabel(sparse_index.index_path(config.PC_CHROMA_PATH), str(doc_hash), fields)
    with session_scope() as session:
        registry.follow_move(session, Path(old_source), path)
        row = session.get(DBDocument, document_id)
        if row is not None:
            row.source_original = fields["source_original"]
            row.source_cache = fields["source_cache"]
            row.filename = fields["filename"]
    log.info("moved_file_followed", document_id=document_id, file=path.name)

    cached = confine(old_cache, "cache")
    if cached is not None and registry.pathkey(cached) != registry.pathkey(fields["source_cache"]):
        for part in entry_paths(cached):
            try:
                part.unlink(missing_ok=True)
            except OSError as e:
                log.warning("moved_file_cache_not_removed", file=part.name, error=str(e))


def _relabel_passages(store: Chroma, doc_hash: str, fields: dict[str, Any]) -> None:
    got = store.get(where={"doc_hash": doc_hash}, include=["metadatas"])
    ids = [str(i) for i in got["ids"]]
    metadatas: list[Any] = [{**(m or {}), **fields} for m in got["metadatas"]]
    for start in range(0, len(ids), ADD_BATCH):
        store._collection.update(
            ids=ids[start : start + ADD_BATCH], metadatas=metadatas[start : start + ADD_BATCH]
        )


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
