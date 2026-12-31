"""Orphan detection + cross-store cleanup for ingest.

Removes what a no-longer-current document leaves behind across the three stores:
stale/gone SQLite rows, their Chroma chunks (+ optionally the cached ``.md``), and
the on-disk figure PNG dirs. Depends only on the ``cache`` layer (re-hashes a source
to detect a content change).

**What a person typed or filed is never lost here** (2026-12-24). A document whose file is gone
goes only when nobody did anything with it; one that is in a folder, has a tag, a corrected title,
a note, a field, a marked reference list or is archived stays, passages and all, and the Library
shows *File missing* on it.
And a file is gone only when the folder that held it can be looked into: a drive that is not
connected deletes nothing.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
from langchain_chroma import Chroma
from sqlalchemy import select
from sqlalchemy.orm import Session

from doc_assistant.checks.stored_paths import SourceFiles
from doc_assistant.chroma_read import get_all
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.models import DocumentField, DocumentMeta, Figure, PlaceMark, RemovedKeyword
from doc_assistant.db.session import session_scope

from .cache import (
    document_hash,
    entry_paths,
    load_or_extract,
    own_cache,
)
from .figures import figure_dir

log = structlog.get_logger(__name__)


class SourcePresence:
    """Whether documents' files are there, gone, or out of reach. Made once a run."""

    def __init__(self) -> None:
        from doc_assistant.checks.stored_paths import source_bases

        from .registry import pathkey

        self._where = SourceFiles()
        self._key = pathkey
        self._bases = sorted(
            ((pathkey(b), _is_dir(b)) for b in source_bases()), key=lambda b: -len(b[0])
        )

    def find(self, source: str) -> Path | None:
        """The document's file: where its row says, or this library's own copy of it."""
        return self._where.find(source)

    def gone(self, source: str) -> bool:
        """Whether a file that :meth:`find` does not give was deleted, as far as can be seen: the
        folder it was added from is there, and it is not. Asked of the deepest one, so a folder on
        a drive inside another folder answers for itself."""
        if not source:
            return True
        if Path(source).exists():
            return False  # there, and outside this library's folders: a copied library
        key = self._key(source)
        for base, reachable in self._bases:
            if key.startswith(os.path.join(base, "")):
                return reachable
        return _is_dir(Path(source).parent)


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:  # a network path that does not answer
        return False


def _find_orphan_hashes(
    hash_to_meta: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Classify stored doc-hashes that no current source still produces.

    Returns ``(gone, stale)``:

    * ``gone``  — the hash's source file no longer exists on disk, and the folder it was in can be
      looked into (:class:`SourcePresence`).
    * ``stale`` — the source file is still there, but its current (cache-backed)
      content now hashes to something else, so this pre-change hash is a leftover
      duplicate. This is exactly what a Marker table-splice creates: splicing
      tables into the cached ``.md`` changes ``doc_hash(text)``, so an incremental
      ingest adds the new-hash document *beside* the old one. Detecting only
      ``gone`` (the original behaviour) left these stale copies behind, so the
      store ended up with two hashes per changed file and only ``--rebuild``
      (a full wipe + re-embed) could clean it.

    Each surviving source is re-hashed once via ``load_or_extract`` (cache-backed,
    so cheap when the cache is fresh — the splice case). A source that can't be
    read, or extracts empty, is left untouched: a transient extract failure must
    never delete live chunks.
    """
    source_to_hashes: dict[str, set[str]] = {}
    for h, meta in hash_to_meta.items():
        source_to_hashes.setdefault(str(meta.get("source_original", "")), set()).add(h)

    files = SourcePresence()
    gone: list[str] = []
    stale: list[str] = []
    for source, hashes in source_to_hashes.items():
        path = files.find(source)
        if path is None:
            if files.gone(source):
                gone.extend(hashes)
            continue
        try:
            text = load_or_extract(path)
            current = document_hash(text, path)
        except Exception as e:
            log.warning("rehash_failed", file=path.name, error=str(e), hint="keeping it")
            continue
        if not text.strip():
            continue
        stale.extend(h for h in hashes if h != current)
    return gone, stale


def _dead_rows_without_passages(stored_hashes: set[str]) -> tuple[list[str], dict[str, str]]:
    """Dead rows the vector store cannot name, because the document has no passages (KI-46).

    A file that gave no text is recorded with a passage count of zero, so nothing in the store
    carries its hash. By document id: rows recorded before `document_hash` can share one (the same
    number of empty pages reads the same). Returns ``(gone, replaced)``:

    * ``gone``     — its source file no longer exists.
    * ``replaced`` — another row of the same file, its value here, holds what the file gives today,
      with passages: a scan whose text came through later, listed twice.

    **A row that is alone for its file stays, whatever the file gives this time.** A read that
    fails or comes back empty says nothing against it, and when the file does give text the run
    finds the row by its path and keeps its id (ADR-047). With a second row there, a failed or
    empty read leaves both. A row that counts passages the store does not hold is left too: that is
    another search model or a half-finished write, not a document without text.
    """
    from .registry import pathkey

    by_source: dict[str, list[tuple[str, str, str, int | None]]] = {}
    with session_scope() as session:
        rows = session.execute(
            select(
                DBDocument.id,
                DBDocument.doc_hash,
                DBDocument.source_original,
                DBDocument.chunk_count,
            )
        ).all()
    for doc_id, h, source, count in rows:
        key = pathkey(source) if source else ""
        by_source.setdefault(key, []).append((str(doc_id), str(h), str(source), count))

    files = SourcePresence()
    gone: list[str] = []
    replaced: dict[str, str] = {}
    for same_file in by_source.values():
        empty = [r for r in same_file if r[3] == 0 and r[1] not in stored_hashes]
        if not empty:
            continue
        path = files.find(empty[0][2])
        if path is None:
            if files.gone(empty[0][2]):
                gone.extend(r[0] for r in empty)
            continue
        read = {r[1]: r[0] for r in same_file if r[3]}  # what the file gave, and its row
        if not read:
            continue
        try:
            text = load_or_extract(path)
            current = read.get(document_hash(text, path)) if text.strip() else None
        except Exception as e:
            log.warning("rehash_failed", file=path.name, error=str(e), hint="keeping it")
            continue
        if current is not None:
            replaced.update({r[0]: current for r in empty})
    return gone, replaced


#: The columns of `DocumentMeta` a person fills in.
_TYPED = ("title_override", "authors_override", "year_override", "kind_override")


def touched_by_a_person(session: Session, row: DBDocument) -> bool:
    """Whether somebody typed or filed something on this document: a folder, a keyword added or
    removed, a corrected title, author, year or kind, a note, a field they chose, a marked
    reference list, or the archive."""
    meta = session.get(DocumentMeta, row.id)
    return bool(
        row.folders
        or row.tags
        or (row.notes or "").strip()
        or row.is_archived
        or (meta is not None and any(getattr(meta, name) is not None for name in _TYPED))
        or _chosen_fields(session, row.id)
        or _removed_keywords(session, row.id)
        or _place_marks(session, row.id)
    )


def _chosen_fields(session: Session, document_id: str) -> list[DocumentField]:
    """The fields a person gave the document, not the ones the app proposes."""
    return list(
        session.scalars(
            select(DocumentField).where(
                DocumentField.document_id == document_id, DocumentField.origin == "curated"
            )
        )
    )


def _removed_keywords(session: Session, document_id: str) -> list[RemovedKeyword]:
    """The app's keywords a person took off the document (ADR-078)."""
    return list(
        session.scalars(select(RemovedKeyword).where(RemovedKeyword.document_id == document_id))
    )


def _place_marks(session: Session, document_id: str) -> list[PlaceMark]:
    """The places a person showed the app on the document's pages (ADR-077)."""
    return list(session.scalars(select(PlaceMark).where(PlaceMark.document_id == document_id)))


def hand_over(session: Session, row: DBDocument, kept: DBDocument) -> bool:
    """Give ``kept`` what a person typed or filed on ``row``, a second row of the same file that is
    about to go. Where both say something, ``kept`` keeps its own; the notes are joined.

    True when ``kept`` got a marked place: its references were read without it, so the caller
    reads them again (:func:`read_marked_lists`) once this is committed."""
    kept.folders.extend(f for f in row.folders if f not in kept.folders)
    kept.tags.extend(t for t in row.tags if t not in kept.tags)
    notes = [n for n in (kept.notes, row.notes) if n and n.strip()]
    kept.notes = "\n\n".join(dict.fromkeys(notes)) or None
    kept.is_archived = kept.is_archived or row.is_archived
    for gone in _removed_keywords(session, row.id):
        if session.get(RemovedKeyword, (kept.id, gone.word_key)) is None:
            session.add(
                RemovedKeyword(
                    document_id=kept.id,
                    word_key=gone.word_key,
                    name=gone.name,
                    score=gone.score,
                    rank=gone.rank,
                    removed_at=gone.removed_at,
                )
            )
        kept.keywords = [k for k in kept.keywords if k.name.casefold() != gone.word_key]
    typed = session.get(DocumentMeta, row.id)
    if typed is not None:
        meta = session.get(DocumentMeta, kept.id)
        if meta is None:
            meta = DocumentMeta(document_id=kept.id)
            session.add(meta)
        for name in _TYPED:
            if getattr(meta, name) is None:
                setattr(meta, name, getattr(typed, name))
    held = {
        f.concept_id: f
        for f in session.scalars(select(DocumentField).where(DocumentField.document_id == kept.id))
    }
    for chosen in _chosen_fields(session, row.id):
        if chosen.concept_id in held:
            held[chosen.concept_id].origin = "curated"
        else:
            session.add(
                DocumentField(document_id=kept.id, concept_id=chosen.concept_id, origin="curated")
            )
    marked = False
    for mark in _place_marks(session, row.id):
        if session.get(PlaceMark, (kept.id, mark.kind)) is not None:
            continue
        session.add(
            PlaceMark(
                document_id=kept.id,
                kind=mark.kind,
                place_json=mark.place_json,
                marked_at=mark.marked_at,
                lost_at=mark.lost_at,
            )
        )
        marked = True
    return marked


def read_marked_lists(document_ids: list[str]) -> None:
    """Read the references of documents that were handed a mark, from its place. A list that cannot
    be read must not stop the run: the mark is kept, and the next re-run reads it."""
    from doc_assistant.library.reference_marks import read_references

    for document_id in document_ids:
        try:
            read_references(document_id)
        except Exception as e:
            log.warning("marked_list_not_read", document_id=document_id, error=str(e))


def _remove_rows_without_passages(gone: list[str], replaced: dict[str, str]) -> list[str]:
    """Delete those rows; the hashes no row holds any more.

    A replaced row first hands what a person did with it to the row that has the passages: the
    document may have been filed while it was unreadable. A gone one that was filed stays."""
    if not gone and not replaced:
        return []
    hashes: set[str] = set()
    kept_filed = 0
    marked: list[str] = []
    with session_scope() as session:
        for doc_id in [*gone, *replaced]:
            row = session.get(DBDocument, doc_id)
            if row is None:
                continue
            kept = session.get(DBDocument, replaced[doc_id]) if doc_id in replaced else None
            if kept is not None:
                if hand_over(session, row, kept):
                    marked.append(str(kept.id))
            elif touched_by_a_person(session, row):
                kept_filed += 1
                continue
            hashes.add(str(row.doc_hash))
            session.delete(row)
        session.flush()
        still = session.execute(
            select(DBDocument.doc_hash).where(DBDocument.doc_hash.in_(hashes))
        ).scalars()
        hashes -= {str(h) for h in still}
    read_marked_lists(marked)
    log.info(
        "removing_rows_without_passages",
        gone=len(gone) - kept_filed,
        replaced=len(replaced),
        kept=kept_filed,
    )
    return sorted(hashes)


def remove_gone_rows(gone: list[str]) -> tuple[list[str], list[str]]:
    """Delete the rows of documents whose file is gone. Returns ``(removed, kept)`` hashes: kept
    are the documents a person did something with, which keep their passages too."""
    removed: list[str] = []
    kept: list[str] = []
    with session_scope() as session:
        for h in gone:
            rows = session.scalars(select(DBDocument).where(DBDocument.doc_hash == h)).all()
            if any(touched_by_a_person(session, row) for row in rows):
                kept.append(h)
                continue
            for row in rows:
                session.delete(row)
            removed.append(h)
    log.info("removing_orphans", count=len(removed))
    if kept:
        log.warning(
            "documents_kept_without_their_file",
            count=len(kept),
            hint="their files are gone; they are in folders or carry tags, notes or corrections, "
            "so they stay, and the Library shows them as missing their file",
        )
    return removed, kept


@dataclass(frozen=True)
class OrphanHashes:
    """The two kinds of dead hash, kept apart because they have different consequences.

    * ``gone``  — the source file no longer exists. The document is over: its row, its chunks,
      its figure PNGs all go.
    * ``stale`` — the source file is still there and now extracts to different text. **Only the
      chunks are dead.** The document, its identity and every sidecar hanging off that identity
      survive (ADR-047).
    * ``kept`` — the source file no longer exists, and a person filed the document or typed
      something on it. Nothing of it goes. A file with the same text found elsewhere in this run
      is that document's file again: renamed or moved, not new.

    They were one list until ADR-047, which is precisely how a re-extraction came to delete data.
    """

    gone: list[str]
    stale: list[str]
    kept: list[str] = field(default_factory=list)

    @property
    def dead_chunk_hashes(self) -> list[str]:
        """Hashes whose *vectors* must go — both kinds, since neither still describes the file."""
        return [*self.gone, *self.stale]


def cleanup_orphans_sqlite(db_for_metadata: Chroma) -> OrphanHashes:
    """Remove SQLite rows for documents whose source file is gone.

    Classifies dead hashes into ``gone`` and ``stale`` (see ``_find_orphan_hashes``) and deletes
    rows for ``gone`` only, and of those only the ones nobody filed or typed on (the others are
    returned as ``kept``). Returns both, because the caller cleans Chroma for both and the figure
    PNGs for neither-but-gone.

    The store cannot name a document with no passages, so those rows are read from the database
    (`_dead_rows_without_passages`, KI-46); the ones that go are counted as ``gone``.
    """
    data = get_all(db_for_metadata, include=["metadatas"])
    hash_to_meta: dict[str, dict[str, Any]] = {}
    for meta in data["metadatas"]:
        if meta and meta.get("doc_hash"):
            hash_to_meta[meta["doc_hash"]] = meta

    gone, stale = _find_orphan_hashes(hash_to_meta)
    empty_gone = _remove_rows_without_passages(*_dead_rows_without_passages(set(hash_to_meta)))
    if not gone and not stale:
        return OrphanHashes(empty_gone, [])

    # **Only `gone` deletes a row** (ADR-047). A `stale` hash means the source file is still
    # there and merely extracts differently now — which is a re-extraction, not a disappearance.
    # Deleting its row FK-cascades the citations and doc_similarities, orphans every sidecar
    # keyed on the document id, and forces `process_one_document` to mint a fresh identity,
    # defeating the ADR-047 fallback before it is ever consulted. Measured the day that was
    # still the behaviour: a corpus-wide re-extraction destroyed 767 of 881 figure rows, 1,170
    # keywords and 381 epistemics rows on a 97-document library.
    if stale:
        log.info(
            "content_changed_keeping_rows",
            count=len(stale),
            hint="source still present; the document keeps its id and sidecars (ADR-047). "
            "Its pre-change chunks are removed from Chroma and re-embedded.",
        )
    removed, kept = remove_gone_rows(gone) if gone else ([], [])
    return OrphanHashes(gone=removed + empty_gone, stale=stale, kept=kept)


def cleanup_orphans_chroma(
    db: Chroma, orphan_hashes: list[str], also_clean_cache: bool = False
) -> None:
    """Delete chunks for orphan documents from a Chroma store.

    When ``also_clean_cache`` is set the cached ``.md`` sidecar and its letter-spacing
    record are removed too — but ONLY for orphans whose source file is gone. A
    content-changed document is also an orphan (its pre-change hash no longer matches), yet
    its cache holds the *new* content the fresh hash re-ingests from; deleting it would
    destroy the live extraction. Gate cache removal on source existence, not on orphan-ness.
    """
    if not orphan_hashes:
        return

    orphan_set = set(orphan_hashes)
    orphan_caches: list[Path] = []
    if also_clean_cache:
        files = SourceFiles()
        data = get_all(db, include=["metadatas"])
        for meta in data["metadatas"]:
            if not meta or meta.get("doc_hash") not in orphan_set:
                continue
            if files.find(str(meta.get("source_original", ""))) is not None:
                continue  # source still here — its cache is the live copy, keep it
            # ADR-061 choice 4: only a cache file inside this library's cache folder goes.
            cache_path = own_cache(str(meta.get("source_cache", "")), "")
            if cache_path is not None:
                orphan_caches.append(cache_path)

    for h in orphan_hashes:
        db.delete(where={"doc_hash": h})

    if also_clean_cache and orphan_caches:
        for cache_path in set(orphan_caches):
            try:
                for part in entry_paths(cache_path):  # the text, and every record beside it
                    part.unlink(missing_ok=True)
            except Exception as e:
                log.warning("cache_delete_failed", file=cache_path.name, error=str(e))
        log.info("removed_orphan_caches", count=len(set(orphan_caches)))


def hashes_with_no_figure_rows(hashes: list[str]) -> list[str]:
    """Of ``hashes``, the ones no `Figure` row still claims — i.e. dead directories.

    The complement of what `store.repoint_figures` rescues. A re-extracted document's figure
    *rows* carry their PNGs to the new hash, so its old directory is not garbage — it has moved.
    A directory with no rows behind it has nothing to move it and nothing to read it, so it is
    exactly the leak the pre-ADR-047 blanket sweep used to catch by accident.
    """
    if not hashes:
        return []
    with session_scope() as session:
        claimed = {
            str(h)
            for h in session.execute(
                select(Figure.doc_hash).where(Figure.doc_hash.in_(hashes))
            ).scalars()
        }
    return [h for h in hashes if h not in claimed]


def cleanup_orphan_figures(orphan_hashes: list[str]) -> None:
    """Remove the on-disk figure PNG dirs for orphan documents.

    Figure *rows* FK-cascade-delete with their Document (``cleanup_orphans_sqlite``),
    but the cropped PNGs under ``FIGURE_DIR/{doc_hash}/`` (``figures.figure_dir``) are
    on-disk sidecars with no DB cascade — without this sweep they accumulate forever
    as documents are removed or their content changes. Keyed by ``doc_hash``, so it is
    correct for BOTH orphan kinds (``_find_orphan_hashes``): a gone source, and a
    content change (a new ``doc_hash`` leaves the old hash's figure dir dead — its PNGs
    never match the current content). Re-extraction writes the new hash's dir afresh.

    Gated by the same ``scope is None`` guard as the whole cleanup block (in ``main``);
    a ``--path`` run must not delete out-of-scope figures.

    **Pass it ``gone`` hashes only** (ADR-047). It used to receive stale ones too, on the
    reasoning that a content change minted a new document whose old figure dir was dead. That
    reasoning no longer holds: the document keeps its identity across a re-extraction, and its
    figures are crops of *the PDF's pages* — the text extractor changing cannot invalidate them.
    ``_repoint_figures`` moves the dir to the new hash instead.

    Coupling: ingest cleanup <-> the figures on-disk layout (``config.FIGURE_DIR /
    {doc_hash}/``, via ``figures.figure_dir``). If that layout changes, this follows it.
    """
    if not orphan_hashes:
        return
    removed = 0
    for h in orphan_hashes:
        fig_dir = figure_dir(h)
        if not fig_dir.exists():
            continue
        # Per-hash try/except (not rmtree(ignore_errors=True)) so a locked PNG on Windows
        # surfaces a warning instead of a silently-incomplete sweep, and ``removed``
        # counts actual deletions — mirrors cleanup_orphans_chroma's cache-delete posture.
        try:
            shutil.rmtree(fig_dir)
            removed += 1
        except OSError as e:
            log.warning("figure_dir_delete_failed", dir=str(fig_dir), error=str(e))
    if removed:
        log.info("removed_orphan_figures", count=removed)
