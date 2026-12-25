"""The documents the library lists and search cannot reach (ADR-062, *Rebuild the search index*).

After the vector stores are set aside every document is in this state, whichever folder it came
from, and a Re-index walks one folder only. So the rebuild hands the ingest this list instead. The
same list is what is left when a rebuild was stopped half way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from doc_assistant.checks.stored_paths import SourceFiles
from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope


@dataclass(frozen=True)
class Unindexed:
    files: list[Path]
    """Where to read each one again."""
    gone: int
    """How many more have no file where the library says."""


def unindexed_documents(searchable: set[str]) -> Unindexed:
    """The documents whose text is not among the ``searchable`` hashes.

    A document that has no passages at all, such as a scan with no text, is not waiting for
    anything and is left out."""
    with session_scope() as session:
        rows = session.execute(
            select(Document.doc_hash, Document.source_original, Document.filename)
            .where(Document.chunk_count.is_(None) | (Document.chunk_count > 0))
            .order_by(Document.filename)
        ).all()
    where = SourceFiles()
    found = [
        where.find(source, name) for doc_hash, source, name in rows if doc_hash not in searchable
    ]
    files = [p for p in found if p is not None]
    return Unindexed(files, len(found) - len(files))
