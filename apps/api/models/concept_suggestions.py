"""Wire models of the suggested concepts (ADR-080) and of a concept's mentions (ADR-059).

Ids are document and concept ids throughout; the client resolves a document's title itself, as it
does for the graph."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from doc_assistant.knowledge.concept_suggestions import Suggestion, SuggestionList
    from doc_assistant.knowledge.mention_lookup import ConceptMentions


class SuggestionEvidencePayload(BaseModel):
    document_id: str
    chunk_key: str
    sentence: str


class SuggestionPayload(BaseModel):
    """One phrase offered. `term_id` is set when the vocabulary already holds it as a term."""

    key: str
    label: str
    sources: list[Literal["shared", "spelled_out", "named_by_paper"]]
    document_ids: list[str]
    titles: int
    short_forms: list[str]
    evidence: list[SuggestionEvidencePayload]
    term_id: str | None = None

    @classmethod
    def from_suggestion(cls, s: Suggestion) -> SuggestionPayload:
        return cls(
            key=s.key,
            label=s.label,
            sources=list(s.sources),  # type: ignore[arg-type]  # the module's three constants
            document_ids=list(s.document_ids),
            titles=s.titles,
            short_forms=list(s.short_forms),
            evidence=[
                SuggestionEvidencePayload(
                    document_id=e.document_id, chunk_key=e.chunk_key, sentence=e.sentence
                )
                for e in s.evidence
            ],
            term_id=s.term_id,
        )


class AnsweredSuggestionPayload(BaseModel):
    key: str
    label: str
    answer: Literal["taken", "not_concept"]


class SuggestionListPayload(BaseModel):
    """`built_at` is null until someone has looked for concepts in this library."""

    built_at: datetime | None
    waiting: list[SuggestionPayload]
    answered: list[AnsweredSuggestionPayload]
    #: Documents the library gained since the list was made.
    n_documents_added: int = 0

    @classmethod
    def from_list(cls, listing: SuggestionList) -> SuggestionListPayload:
        return cls(
            built_at=listing.built_at,
            n_documents_added=listing.n_documents_added,
            waiting=[SuggestionPayload.from_suggestion(s) for s in listing.waiting],
            answered=[
                AnsweredSuggestionPayload(key=k, label=label, answer=answer)
                for k, label, answer in listing.answered
            ],
        )


class SuggestionAnswerRequest(BaseModel):
    """`answer: null` takes the answer back. `label` renames a concept as it is taken on."""

    key: str
    answer: Literal["taken", "not_concept"] | None
    label: str | None = None


class SuggestionAnswerResponse(BaseModel):
    concept_id: str | None = None


class MentionPlacePayload(BaseModel):
    chunk_key: str
    role: Literal["counts", "proposes", "apart"]
    how: str
    before: str
    text: str
    after: str
    detail: str
    other_label: str | None = None


class DocumentMentionsPayload(BaseModel):
    """`counted`, `proposed` and `apart` are of every place; `places` may hold fewer."""

    document_id: str
    counted: int
    proposed: int
    apart: int
    places: list[MentionPlacePayload]


class MentionTotalPayload(BaseModel):
    role: Literal["counts", "proposes", "apart"]
    how: str
    places: int


class ConceptMentionsPayload(BaseModel):
    """One page of documents. `index_missing`: the search index is not built yet, so nothing was
    read, which is not the same as nothing found."""

    concept_id: str
    label: str
    documents: list[DocumentMentionsPayload]
    found: list[MentionTotalPayload]
    offset: int
    page_size: int
    documents_using: int
    index_missing: bool

    @classmethod
    def from_mentions(cls, m: ConceptMentions, page_size: int) -> ConceptMentionsPayload:
        return cls.model_validate(
            {
                "concept_id": m.concept_id,
                "label": m.label,
                "documents": [
                    {
                        "document_id": d.document_id,
                        "counted": d.counted,
                        "proposed": d.proposed,
                        "apart": d.apart,
                        "places": [vars(p) for p in d.places],
                    }
                    for d in m.documents
                ],
                "found": [{"role": r, "how": h, "places": n} for r, h, n in m.found],
                "offset": m.offset,
                "page_size": page_size,
                "documents_using": m.documents_using,
                "index_missing": m.index_missing,
            }
        )
