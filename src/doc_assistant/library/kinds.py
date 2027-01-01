"""What a document is: a paper, a book, a thesis, a report, or something else (ADR-079).

What a person set wins, then what the catalogue they imported says. With neither there is no kind:
the screen shows a sign from the document's length and says why, and nothing here guesses.

It changes no answer and no search.
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from doc_assistant.db.models import DocumentMeta, ExternalMetadata

#: Every kind, in the order the editor lists them. Stored as written here.
KINDS = ("paper", "book", "thesis", "report", "other")


def chosen_kind(meta: DocumentMeta | None) -> str | None:
    """The kind a person set, or None."""
    return meta.kind_override if meta is not None else None


def catalogue_kinds(
    session: Session, documents: Iterable[tuple[str, str | None]]
) -> dict[str, str]:
    """The kind the imported catalogue gives each document, by id, from ``(id, source path)``.

    A document it says nothing about is left out. Without an imported catalogue this is one query
    and no file is asked for."""
    from doc_assistant.adapters import zotero
    from doc_assistant.checks.stored_paths import SourceFiles
    from doc_assistant.ingest.registry import pathkey

    said = {
        path: kind
        for path, item_type in session.execute(
            select(ExternalMetadata.path_key, ExternalMetadata.item_type).where(
                ExternalMetadata.source == zotero.SOURCE
            )
        )
        if (kind := zotero.kind_of(item_type)) is not None
    }
    if not said:
        return {}
    files = SourceFiles()
    now = {pathkey(files.now(path)): kind for path, kind in said.items()}
    found = ((doc_id, now.get(pathkey(files.now(path)))) for doc_id, path in documents if path)
    return {doc_id: kind for doc_id, kind in found if kind is not None}
