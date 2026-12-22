"""Abstract wire models: what a document says it is about (interface review item 13).

Mirrors `doc_assistant.library.abstract`; the TypeScript side is `core/types/abstract.ts`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from doc_assistant.library.abstract import DocumentAbstract


class AbstractPartPayload(BaseModel):
    """One paragraph; ``label`` is a structured abstract's (*Methods*), ``cut`` says it goes on
    in the document."""

    label: str | None
    text: str
    cut: bool


class DocumentAbstractPayload(BaseModel):
    """``state``: ``found``, ``none`` (no labelled abstract in the text) or ``no_text`` (the
    extracted text is not on disk)."""

    document_id: str
    state: Literal["found", "none", "no_text"]
    parts: list[AbstractPartPayload]

    @classmethod
    def from_view(cls, document_id: str, v: DocumentAbstract) -> DocumentAbstractPayload:
        return cls(
            document_id=document_id,
            state=v.state,
            parts=[AbstractPartPayload(label=p.label, text=p.text, cut=p.cut) for p in v.parts],
        )
