"""Document-connections wire models (ADR-027 D1): the library's documents that cite one document.

What that document cites is ``references`` (2026-08-10), and the papers similar to it are
``similar`` (ADR-080): one list answers one question.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from doc_assistant.library import DocConnections


class CitedByPayload(BaseModel):
    """One in-corpus document citing the subject (deduped; mirrors ``library.CitedByDoc``)."""

    document_id: str
    filename: str
    title: str | None
    n_citations: int


class DocConnectionsPayload(BaseModel):
    """What *Connections* on a document's page shows."""

    cited_by: list[CitedByPayload]

    @classmethod
    def from_bundle(cls, b: DocConnections) -> DocConnectionsPayload:
        return cls(
            cited_by=[
                CitedByPayload(
                    document_id=d.document_id,
                    filename=d.filename,
                    title=d.title,
                    n_citations=d.n_citations,
                )
                for d in b.cited_by
            ],
        )
