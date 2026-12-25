"""A document's details as the person sees them: what they wrote, else what the app read (ADR-013).

For queries that read ``title``, ``authors`` or ``year`` of many documents. One look-up by primary
key for each document read.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import ColumnElement, func, select

from doc_assistant.db.models import Document, DocumentMeta


def shown(field: str, document: Any = Document) -> ColumnElement[Any]:
    """The shown ``title``, ``authors`` or ``year`` of ``document``, the model or an alias."""
    written = (
        select(getattr(DocumentMeta, f"{field}_override"))
        .where(DocumentMeta.document_id == document.id)
        .scalar_subquery()
    )
    return func.coalesce(written, getattr(document, field))
