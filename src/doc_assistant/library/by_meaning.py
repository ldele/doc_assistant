"""Documents ranked by how close their text is in meaning to a few words (ROADMAP 58).

An option of the search window beside its literal search. It uses the vectors indexing already
stored and the search model the engine holds, so it needs no language model, stores nothing and
costs one lookup.

A document stands where its closest passage does. There is no cut-off: the store always has a
nearest passage, and how near is near enough differs by model and by question, so the caller says
"closest" and never "about".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import select

from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope

#: Documents returned: what the search window's own list shows.
MAX_DOCUMENTS = 8
#: A longer request is read by its opening; the search model reads no more than a page anyway.
MAX_CHARS = 200
#: Passages asked for. One long document can hold the nearest fifty, so a second, wider look
#: follows when the first names too few documents. Structural, not tuned: the order
#: is the same whichever is used.
_LOOKS = (50, 400)
#: Characters of the closest passage, to show why the document is there.
_PASSAGE = 160


class PassageStore(Protocol):
    """The part of the vector store this needs (``langchain_chroma.Chroma``)."""

    def similarity_search_with_score(
        self,
        query: str,
        k: int = ...,
        filter: dict[str, Any] | None = ...,
    ) -> list[tuple[Any, float]]:
        """The nearest passages and how far each is, nearest first."""


@dataclass(frozen=True)
class CloseDocument:
    """One document and the opening of its passage closest to the words."""

    document_id: str
    passage: str


def _live(ids: list[str]) -> set[str]:
    with session_scope() as session:
        rows = session.execute(
            select(Document.id).where(Document.id.in_(ids)).where(Document.is_archived.is_(False))
        )
        return {str(i) for (i,) in rows}


def _opening(text: str) -> str:
    """The passage's first words as they read: no styling marks, and not the end of the sentence a
    passage may begin with (". Similar to…")."""
    line = " ".join(re.sub(r"[*`#]|(?<!\w)_|_(?!\w)", "", text).split())
    line = re.sub(r"^[^\w(\[]+", "", line)
    if len(line) <= _PASSAGE:
        return line
    return line[:_PASSAGE].rsplit(" ", 1)[0] + "…"


def closest_documents(store: PassageStore, text: str) -> list[CloseDocument]:
    """The documents whose text is closest in meaning to ``text``, the closest first.

    Empty for no words and for an empty library. A passage kept out of the answers' search
    (``keep_for_retrieval`` false) is kept out of this one too."""
    asked = text.strip()[:MAX_CHARS]
    if not asked:
        return []
    closest: dict[str, str] = {}
    for k in _LOOKS:
        found = store.similarity_search_with_score(
            asked, k=k, filter={"keep_for_retrieval": {"$ne": False}}
        )
        closest = {}
        for passage, _ in found:
            doc_id = passage.metadata.get("document_id")
            if doc_id:
                closest.setdefault(str(doc_id), passage.page_content)
        live = _live(list(closest))
        closest = {i: t for i, t in closest.items() if i in live}
        if len(closest) >= MAX_DOCUMENTS or len(found) < k:
            break
    return [CloseDocument(i, _opening(t)) for i, t in list(closest.items())[:MAX_DOCUMENTS]]
