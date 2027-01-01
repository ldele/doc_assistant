"""Reference-list wire models — the Library document view's References block.

One document's bibliography as the paper carries it: every extracted reference in one list,
with the ones already in the library carrying the ``document_id`` that makes them a link.
Distinct from ``connections`` (semantic neighbours + incoming citations) on purpose — that
bundle describes the document's neighbourhood, this one describes what the paper cites.

The list is capped server-side; ``total``/``shown`` carry the honest counts, and the cap
never drops a reference the user owns (see ``library.citations.document_references``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from apps.api.models.reference_list import MarkedPlacePayload

if TYPE_CHECKING:
    from doc_assistant.library import DocumentReferences
    from doc_assistant.library.reference_marks import SavedPlace


class ReferencePayload(BaseModel):
    """One extracted reference.

    ``document_id`` set ⇒ the reference resolved to a document in the library and the UI
    links it. The parts (``number`` to ``arxiv_id``) are regex-extraction output parsed from
    ``raw_text``, not metadata the library vouches for — ``library_title`` is the owned
    document's own title and is the label to trust when the two disagree. ``split`` False: show
    ``raw_text``, the parts cannot stand for it. ``web_url`` is an address for the person's
    browser (``library.citations.web_link``); nothing is fetched here.
    """

    raw_text: str | None
    number: str | None
    title: str | None
    authors: str | None
    year: int | None
    venue: str | None
    doi: str | None
    arxiv_id: str | None
    split: bool
    web_kind: Literal["doi", "arxiv", "search"] | None
    web_url: str | None
    document_id: str | None
    filename: str | None
    library_title: str | None


class DocReferencesPayload(BaseModel):
    """A document's reference list + the counts that keep a capped list honest.

    ``in_library`` is counted over **all** references, not just the shown ones, so the
    header's "N of your documents" claim stays true under the cap.
    """

    references: list[ReferencePayload]
    total: int
    in_library: int
    shown: int
    #: Where a person marked the list (ADR-077), or null for the app's own.
    place: MarkedPlacePayload | None
    #: Why the list cannot be marked in this document, or null when it can.
    cannot_mark: str | None

    @classmethod
    def from_view(
        cls, v: DocumentReferences, place: SavedPlace | None, cannot_mark: str | None
    ) -> DocReferencesPayload:
        return cls(
            place=MarkedPlacePayload.from_place(place) if place is not None else None,
            cannot_mark=cannot_mark,
            references=[
                ReferencePayload(
                    raw_text=r.raw_text,
                    number=r.number,
                    title=r.title,
                    authors=r.authors,
                    year=r.year,
                    venue=r.venue,
                    doi=r.doi,
                    arxiv_id=r.arxiv_id,
                    split=r.split,
                    web_kind=r.web_kind,
                    web_url=r.web_url,
                    document_id=r.target_document_id,
                    filename=r.target_filename,
                    library_title=r.library_title,
                )
                for r in v.references
            ],
            total=v.total,
            in_library=v.in_library,
            shown=v.shown,
        )
