"""Similar-papers wire models (ADR-080): the papers that stand out as close to one paper."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from doc_assistant.library import SimilarPaper, SimilarPapers


class SimilarPaperPayload(BaseModel):
    """One paper of the list. The screen has every document's title already; this is its id."""

    document_id: str
    cites_it: bool
    cited_by_it: bool


class SimilarPapersPayload(BaseModel):
    """Mirrors ``library.SimilarPapers``: closest first, never a number."""

    state: Literal["ready", "working", "no_text", "alone"]
    close: list[SimilarPaperPayload]
    n_close: int
    nearest: list[SimilarPaperPayload]

    @classmethod
    def from_found(cls, found: SimilarPapers) -> SimilarPapersPayload:
        def row(p: SimilarPaper) -> SimilarPaperPayload:
            return SimilarPaperPayload(
                document_id=p.document_id, cites_it=p.cites_it, cited_by_it=p.cited_by_it
            )

        return cls(
            state=found.state,
            close=[row(p) for p in found.close],
            n_close=found.n_close,
            nearest=[row(p) for p in found.nearest],
        )
