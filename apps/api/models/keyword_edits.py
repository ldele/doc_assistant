"""Wire models for the keywords a person edits (ADR-078). Mirrors `library.keyword_edits`; the
TypeScript side is `core/types/keywordEdits.ts`."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from doc_assistant.library.keyword_edits import KeywordAdded, PaperKeywords


class PaperKeywordsPayload(BaseModel):
    """One paper's words: the person's, the app's others, and the app's the person removed."""

    own: list[str]
    found: list[str]
    removed: list[str]

    @classmethod
    def from_words(cls, words: PaperKeywords) -> PaperKeywordsPayload:
        return cls(**asdict(words))


class KeywordRequest(BaseModel):
    word: str


class AddKeywordRequest(BaseModel):
    word: str
    document_ids: list[str]


class KeywordAddedPayload(BaseModel):
    word: str
    added: int
    already: int

    @classmethod
    def from_added(cls, a: KeywordAdded) -> KeywordAddedPayload:
        return cls(**asdict(a))
