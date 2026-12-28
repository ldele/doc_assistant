"""Which documents still wait for the last steps of an index run (KI-121).

`ingest.main` reads every file, then fills the metadata, checks the text and runs the figure and
reference passes on what it read. A program or a computer that stops in between used to leave the
documents already read without them for good: the stores and the library know them, so later runs
skip them.

So each document is marked in the transaction that stores its row (:func:`mark`,
`store.upsert_document_in_sqlite`), and the mark goes when its steps are done (:func:`done`). The
next run takes what is still marked into its own last steps (:func:`left_over`).

**A missing record is not the test.** A library made before 0.9.0 has none either, and its
documents are only ever processed when the user asks. A document read again has the record of its
old text. Neither says that a run died; the mark does.
"""

from __future__ import annotations

import structlog
from sqlalchemy import delete, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from doc_assistant.db.models import Document, UnfinishedDocument
from doc_assistant.db.session import session_scope

log = structlog.get_logger(__name__)

#: How often the last steps are tried on one document. A second time, because what stopped the
#: first was most likely not the document; no third, because a file a native reader dies on would
#: end every later run at the same place. *Re-run…* still works on a document given up on.
TRIES = 2


def mark(session: Session, document_id: str) -> None:
    """Its last steps are to run. Call in the transaction that stores its row."""
    session.flush()  # the row first: nothing tells SQLAlchemy that this one points at it
    session.merge(UnfinishedDocument(document_id=document_id, tries_left=TRIES))


def left_over() -> set[str]:
    """The text hashes of the documents still marked, but for those given up on."""
    with session_scope() as session:
        return {
            str(doc_hash)
            for doc_hash in session.scalars(
                select(Document.doc_hash)
                .join(UnfinishedDocument, UnfinishedDocument.document_id == Document.id)
                .where(UnfinishedDocument.tries_left > 0)
            ).all()
        }


def trying(document_id: str) -> None:
    """One try is used, whatever happens next. Nothing for a document without a mark."""
    with session_scope() as session:
        session.execute(
            update(UnfinishedDocument)
            .where(UnfinishedDocument.document_id == document_id)
            .values(tries_left=UnfinishedDocument.tries_left - 1)
        )


def done(document_id: str) -> None:
    """Its last steps ran. Safe to repeat, and never raises: a mark that stays costs one more
    pass over the document, not the run that did the work."""
    try:
        with session_scope() as session:
            session.execute(
                delete(UnfinishedDocument).where(UnfinishedDocument.document_id == document_id)
            )
    except SQLAlchemyError as e:
        log.warning("unfinished_mark_not_removed", document_id=document_id, error=str(e))
