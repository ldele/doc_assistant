"""*In your library?*: the search window's check of what was typed (`read_surface.in_library`).

The same outcome the MCP tool gives, laid out for a person: the nearest documents by their Library
titles, each with its passages, and each passage with the key that opens it in its document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from doc_assistant.chat_controller import _chunk_key
from doc_assistant.chat_controller.helpers import passage_excerpt
from doc_assistant.library.abstract import _plain
from doc_assistant.library.source_view import page_from_meta
from doc_assistant.read_surface.in_library import Holds, by_document, look
from doc_assistant.read_surface.search import NO_DOCUMENTS, Retrieve, _records

#: Characters of a passage shown in the row: two lines or so.
EXCERPT_CHARS = 180


@dataclass(frozen=True)
class NearPassage:
    """One passage: its door (``chunk_key``), its page and its first words."""

    chunk_key: str | None
    page: int | None
    excerpt: str


@dataclass(frozen=True)
class NearestDocument:
    """A document some passages came from; ``title`` is the Library's, else its file name."""

    document_id: str | None
    title: str
    passages: list[NearPassage] = field(default_factory=list)


@dataclass(frozen=True)
class LibraryAnswer:
    """What the row shows. ``outcome`` is ``empty`` when the library holds no documents yet."""

    outcome: str
    missing_words: list[str]
    documents: list[NearestDocument]


#: Heading marks, line breaks written as tags, and the lines the extractor puts around the words
#: of a picture.
_MARKS = re.compile(r"(?m)^#{1,6}\s+|<br\s*/?>|-{3,} (?:Start|End) of picture text -{3,}")


def _excerpt(text: str) -> str:
    """The start of a passage on one line, without the Markdown the indexer wrote."""
    return passage_excerpt(_plain(_MARKS.sub(" ", text)), EXCERPT_CHARS)


def in_your_library(retrieve: Retrieve, holds: Holds, question: str) -> LibraryAnswer:
    """Search once for ``question`` and say whether the library covers it."""
    looked = look(retrieve, holds, question)
    groups = by_document(looked.found)
    records = _records(
        {str(c.metadata["document_id"]) for c, _ in looked.found if c.metadata.get("document_id")}
    )
    documents = []
    for passages in groups.values():
        meta = passages[0][0].metadata
        document_id = str(meta["document_id"]) if meta.get("document_id") else None
        documents.append(
            NearestDocument(
                document_id=document_id,
                title=(
                    records[document_id][0]
                    if document_id in records
                    else str(meta.get("filename") or "unknown")
                ),
                passages=[
                    NearPassage(
                        chunk_key=_chunk_key(chunk.metadata),
                        page=page_from_meta(chunk.metadata),
                        excerpt=_excerpt(chunk.page_content),
                    )
                    for chunk, _ in passages
                ],
            )
        )
    return LibraryAnswer(
        outcome="empty" if looked.note == NO_DOCUMENTS else looked.verdict.outcome,
        missing_words=looked.verdict.missing,
        documents=documents,
    )
