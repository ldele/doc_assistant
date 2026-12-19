"""`search_library` and `get_passage`: ranked passages for a question (ADR-066 choices 1, 3, 9).

Passages, not an answer: the caller's own model writes the answer, so nothing here calls a model
or bills one. Retrieval is the chat's own (hybrid, reranked, at the locked settings), handed in by
the engine that holds it, so this module loads no model of its own.

Each passage carries its document, page and a stable id, its text, the same text inside the
chat's fence (`pipeline.fence_passage`), and what the text check found in it (`source_checks`).

A passage id names a passage *of one version of its document's text*: ``{key}@{version}``, the
chat's join key (`chat_controller._chunk_key`) and the head of the text's hash. A key alone is a
position (the n-th block), so once a document is re-read the same key names other text; with the
version, `get_passage` answers an id from before the change with nothing rather than with that
other text (A8', case 1). An id without a version is still read, as the chat's own keys are.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document as Chunk
from sqlalchemy import select

from doc_assistant.checks.source_checks import addressed_to_ai
from doc_assistant.config import TOP_K
from doc_assistant.db.models import Document, DocumentMeta
from doc_assistant.db.session import session_scope
from doc_assistant.library.documents import count_documents, effective_metadata
from doc_assistant.read_surface.shapes import Passage, PassageContext, SearchResult

#: The engine's retrieval: ``(question, top_k, scope=…)`` to ``(chunk, score)`` pairs, best first.
#: `RAGPipeline.retrieve_with_scores` is the one the app passes.
Retrieve = Callable[..., list[tuple[Chunk, float]]]

#: The most passages one call returns. A wire-size bound; the default is the chat's own top-k.
MAX_TOP_K = 20

NO_DOCUMENTS = "The library holds no documents yet."
NO_FOLDER = "No folder has this id."
EMPTY_SCOPE = "The folder or documents named hold no indexed documents."
NOTHING_FOUND = "No passage matched the question."


def _scope(folder_id: str | None, document_ids: list[str] | None) -> frozenset[str] | None:
    """The ``doc_hash`` set to search within, ``None`` for the whole library.

    A folder and a list together: the documents of the list that are in the folder."""
    if folder_id is None and not document_ids:
        return None
    from doc_assistant.library.folders import folder_doc_hashes

    hashes: set[str] | None = set(folder_doc_hashes(folder_id)) if folder_id is not None else None
    if document_ids:
        with session_scope() as session:
            named = {
                str(h)
                for h in session.execute(
                    select(Document.doc_hash).where(
                        Document.id.in_(document_ids), Document.is_archived.is_(False)
                    )
                ).scalars()
            }
        hashes = named if hashes is None else hashes & named
    return frozenset(hashes or ())


def _folder_exists(folder_id: str) -> bool:
    from doc_assistant.library.folders import get_folder

    return get_folder(folder_id) is not None


def _records(document_ids: set[str]) -> dict[str, tuple[str, str | None, int | None]]:
    """``document id -> (title, authors, year)``, the person's edits applied."""
    if not document_ids:
        return {}
    with session_scope() as session:
        docs = list(
            session.execute(select(Document).where(Document.id.in_(document_ids))).scalars()
        )
        overrides = {
            m.document_id: m
            for m in session.execute(
                select(DocumentMeta).where(DocumentMeta.document_id.in_(document_ids))
            ).scalars()
        }
        out: dict[str, tuple[str, str | None, int | None]] = {}
        for d in docs:
            title, authors, year = effective_metadata(d, overrides.get(d.id))
            out[str(d.id)] = ((title or "").strip() or d.filename, authors, year)
        return out


#: Hex characters of the text's hash an id carries: enough to tell two versions apart.
_VERSION_CHARS = 12


def passage_id_for(meta: dict[str, Any]) -> str | None:
    """The id a passage is handed out under: its key and its text's version (module doc)."""
    from doc_assistant.chat_controller import _chunk_key

    key = _chunk_key(meta)
    doc_hash = str(meta.get("doc_hash") or "")
    if key is None or not doc_hash:
        return key
    return f"{key}@{doc_hash[:_VERSION_CHARS]}"


def _split_id(passage_id: str) -> tuple[str, str | None]:
    key, sep, version = passage_id.partition("@")
    return key, (version or None) if sep else None


def _passage(n: int, chunk: Chunk, score: float, records: dict[str, Any]) -> Passage:
    from doc_assistant.answer.pipeline import fence_passage

    meta = chunk.metadata
    doc_id = meta.get("document_id")
    title, authors, year = records.get(
        str(doc_id), (str(meta.get("filename") or "unknown"), None, None)
    )
    from doc_assistant.library.source_view import page_from_meta

    page = page_from_meta(meta)
    return Passage(
        passage_id=passage_id_for(meta),
        document_id=str(doc_id) if doc_id is not None else None,
        title=title,
        authors=authors,
        year=year,
        page=page if isinstance(page, int) else None,
        section=meta.get("section"),
        score=float(score),
        fenced=fence_passage(chunk, n),
        addressed_to_ai=addressed_to_ai(chunk.page_content),
    )


def search_library(
    retrieve: Retrieve,
    question: str,
    *,
    top_k: int = TOP_K,
    folder_id: str | None = None,
    document_ids: list[str] | None = None,
) -> SearchResult:
    """Ranked passages for ``question``, from the whole library or within a folder or documents.

    Never widens a scope that holds nothing: an unknown folder, or a list of documents that are
    not indexed, returns no passages and says why. An empty library is answered without calling
    retrieval at all."""
    top_k = max(1, min(top_k, MAX_TOP_K))
    asked = question.strip()

    def empty(note: str) -> SearchResult:
        return SearchResult(question=asked, passages=[], count=0, note=note, folder_id=folder_id)

    if count_documents() == 0:
        return empty(NO_DOCUMENTS)
    if folder_id is not None and not _folder_exists(folder_id):
        return empty(NO_FOLDER)
    if not asked:
        return empty(NOTHING_FOUND)
    scope = _scope(folder_id, document_ids)
    if scope is not None and not scope:
        return empty(EMPTY_SCOPE)
    found = retrieve(asked, top_k, scope=scope)
    records = _records(
        {str(c.metadata["document_id"]) for c, _ in found if c.metadata.get("document_id")}
    )
    passages = [_passage(i + 1, c, s, records) for i, (c, s) in enumerate(found)]
    return SearchResult(
        question=asked,
        passages=passages,
        count=len(passages),
        note=None if passages else NOTHING_FOUND,
        folder_id=folder_id,
    )


#: The most characters `get_passage` reads on each side of a passage. A wire-size bound.
MAX_AROUND = 6000
#: The default: about a paragraph or two on each side.
DEFAULT_AROUND = 1500


def get_passage(
    store: Any, passage_id: str, *, around: int = DEFAULT_AROUND
) -> PassageContext | None:
    """A passage and the text around it, read from the document's extracted text.

    ``store`` is the engine's chunk store (`RAGPipeline.db`), which knows where each passage sits;
    the text itself is read from the cached document. ``None`` when the passage cannot be placed
    (an unknown id, or a passage whose position was never recorded): the caller says so rather
    than guessing at a position (`library.chunks.get_chunk_context`). ``None`` too for an id of an
    older version of the document's text, which would otherwise name other text (module doc)."""
    from doc_assistant.answer.pipeline import fence_passage
    from doc_assistant.library.chunks import get_chunk_context

    key, version = _split_id(passage_id)
    ctx = get_chunk_context(key, store, window=max(0, min(around, MAX_AROUND)))
    if ctx is None:
        return None
    if version is not None and not (ctx.doc_hash or "").startswith(version):
        return None
    title = _records({ctx.document_id}).get(ctx.document_id, (ctx.filename, None, None))[0]

    def fenced(text: str) -> str:
        if not text.strip():
            return ""
        meta = {"filename": ctx.filename, "page": ctx.page}
        return fence_passage(Chunk(page_content=text, metadata=meta), 1)

    return PassageContext(
        passage_id=passage_id,
        document_id=ctx.document_id,
        title=title,
        page=ctx.page,
        before=fenced(ctx.before),
        fenced=fenced(ctx.text),
        after=fenced(ctx.after),
        at_document_start=ctx.at_document_start,
        at_document_end=ctx.at_document_end,
        addressed_to_ai=addressed_to_ai(ctx.text),
    )
