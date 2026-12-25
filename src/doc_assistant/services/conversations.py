"""Conversation history — a read layer over the ``AnswerRecord`` store.

Every answered chat turn already persists one ``AnswerRecord`` keyed by an indexed
``session_id`` (``db/models.py``); this module groups those rows into conversations and
rehydrates a single conversation as a **read-only** transcript. It writes nothing — the one
mutation history needs (passing ``session_id`` into ``record_answer``) lives in
``chat_controller``. Rows with ``session_id IS NULL`` (pre-2026-07-13, before that wiring) are
excluded, so history populates from the fix forward.

Design lock: `docs/specs/feature-conversation-history.md` (Decisions 1, 3, 4; grilled 2026-07-13).
The rehydrated citation panel is intentionally **degraded** — ``retrieved_chunks_json`` persists
only ``{filename, page, section, chunk_excerpt}`` (not markers, figures, or the reviewer's
``full_text``), so reopened turns carry the excerpt + citation but no marker chips or figures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select

from doc_assistant.answer.chat_modes import DEFAULT_MODE, ChatMode, conversation_mode
from doc_assistant.answer.retrieval_scope import ScopeView, read_scope
from doc_assistant.db.models import AnswerRecord, ConversationMeta, Folder
from doc_assistant.db.session import session_scope
from doc_assistant.integrity.synthesis import only_citations
from doc_assistant.read_surface.shapes import ConversationLabels
from doc_assistant.services.chat_setup import ChatSetup, read_setup, setups_for
from doc_assistant.services.export import ExportSource, ExportTurn, render_conversation_markdown
from doc_assistant.services.turn_details import (
    RecordsView,
    ReviewView,
    TurnClaim,
    claims_for,
    describe_records,
    read_context,
    reviews_for,
)

_TITLE_MAX = 80


@dataclass(frozen=True)
class SetupFolder:
    """One folder a chat searches, by its current name; ``name is None`` = since deleted."""

    folder_id: str
    name: str | None


@dataclass(frozen=True)
class ConversationSummary:
    """One row in the sidebar list — a whole conversation, not a turn."""

    session_id: str
    title: str
    turn_count: int
    started_at: datetime
    last_at: datetime
    pinned: bool = False
    archived: bool = False
    # A7b (ADR-066 choice 7): the documents the answers cited and the folders holding them,
    # derived from the records on every read (`read_surface.conversations.labels_for`).
    labels: ConversationLabels = field(default_factory=ConversationLabels)
    # A8a: what the rail's Group reads: the chat's mode and the folders it searches (empty = the
    # whole library), from its stored setup or, for a chat from before A8, its last record.
    mode_name: str = DEFAULT_MODE.name
    folders: list[SetupFolder] = field(default_factory=list)


@dataclass(frozen=True)
class ConversationSource:
    """A rehydrated citation — enough for the read-only source panel (Decision 4)."""

    n: int
    citation: str
    excerpt: str


@dataclass(frozen=True)
class ConversationTurn:
    """One answered turn in a reopened conversation."""

    record_id: str
    question: str
    answer: str
    sources: list[ConversationSource]
    created_at: datetime
    # ADR-025 F2 — the scope the turn ran under (folders or a concept, A7b), else None. Replayed
    # from the record through `retrieval_scope.read_scope`, which reads both record shapes, so a
    # reopened conversation cannot present a scoped answer as a whole-library one; that would be
    # the same silent lie, just deferred.
    retrieval_scope: ScopeView | None = None
    # A7 — the chat mode this turn's answer prompt used and whether it is evaluated, replayed from
    # the record; None on a turn no answer prompt took part in and on records from before A7.
    chat_mode: str | None = None
    chat_mode_evaluated: bool | None = None
    # A8b (`turn_details`): the turn's claims with their recorded decisions, its lookup when the
    # records answered it, what it carried (`context_json`), its prompt version, and the
    # reviewer's verdict when one is recorded. All read from what the turn recorded.
    claims: list[TurnClaim] = field(default_factory=list)
    records: RecordsView | None = None
    context: dict[str, Any] | None = None
    prompt_version: str | None = None
    review: ReviewView | None = None
    # The person stopped the answer: the text is the part written by then, not checked.
    stopped: bool = False
    # The answer is citation markers and nothing else (KI-96), read from its text.
    only_citations: bool = False


@dataclass(frozen=True)
class ConversationDetail:
    """A reopened conversation: its title + ordered turns, and the chat mode its next turn uses."""

    session_id: str
    title: str
    turns: list[ConversationTurn]
    mode: ChatMode = DEFAULT_MODE
    # A8a: the chat's setup (stored, or worked out from its last record before A8).
    setup: ChatSetup = field(default_factory=ChatSetup)


def _truncate(text: str, limit: int = _TITLE_MAX) -> str:
    """Collapse whitespace and cap for a sidebar title."""
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed or "(untitled)"
    return collapsed[: limit - 1].rstrip() + "…"


def chat_title(own_title: str | None, first_question: str) -> str:
    """A chat's title: the one the person gave it, else its first question, cut to size."""
    return own_title or _truncate(first_question)


def _sources_from_json(retrieved_chunks_json: str | None) -> list[ConversationSource]:
    """Rebuild the citation list from the persisted chunk JSON.

    ``n`` is the 1-indexed retrieval position (the same numbering the answer's ``[n]`` markers
    reference — the list is stored in retrieval order). The citation string reproduces
    ``pipeline.format_citation``'s format exactly (``[n] name \xb7 p.N \xb7 "section"``) from the
    persisted fields, so a reopened source reads identically to a live one.
    """
    items = json.loads(retrieved_chunks_json or "[]")
    sources: list[ConversationSource] = []
    for i, chunk in enumerate(items):
        idx = i + 1
        parts = [f"[{idx}] {chunk.get('filename') or 'unknown'}"]
        if chunk.get("page"):
            parts.append(f"p.{chunk['page']}")
        if chunk.get("section"):
            parts.append(f'"{chunk["section"]}"')
        sources.append(
            ConversationSource(
                n=idx,
                citation=" \xb7 ".join(parts),
                excerpt=chunk.get("chunk_excerpt") or "",
            )
        )
    return sources


def set_conversation_meta(
    session_id: str,
    *,
    pinned: bool | None = None,
    archived: bool | None = None,
    deleted: bool | None = None,
    title: str | None = None,
) -> None:
    """Upsert a conversation's management flags — only the fields passed are changed.

    ``deleted=True`` **soft-deletes** (stamps ``deleted_at``, hiding it from the list while its
    ``AnswerRecord`` provenance is retained); ``deleted=False`` restores it. ``title`` sets a
    custom title (blank reverts to the derived first-question title). Creates the sidecar row on
    first action; an absent row means all-default (not pinned/archived/deleted, derived title)."""
    with session_scope() as session:
        meta = session.get(ConversationMeta, session_id)
        if meta is None:
            meta = ConversationMeta(session_id=session_id)
            session.add(meta)
        if pinned is not None:
            meta.pinned = pinned
        if archived is not None:
            meta.archived = archived
        if deleted is not None:
            meta.deleted_at = datetime.now(timezone.utc) if deleted else None
        if title is not None:
            meta.title_override = title.strip() or None


def set_conversations_deleted(session_ids: list[str], *, deleted: bool = True) -> int:
    """Soft-delete (or restore) many conversations at once. Returns how many rows were touched.

    One transaction, not N: the sidebar's "delete selected" is a single user action, and half of
    it succeeding is a worse outcome than none of it. Same semantics as ``set_conversation_meta``
    per row — ``deleted_at`` stamped or cleared, ``AnswerRecord`` provenance untouched — so a
    bulk delete is exactly N single deletes and is undone the same way.

    Unknown or duplicate ids are not an error: the sidecar row is created on first action, so
    "delete a conversation that has no meta row yet" is the ordinary case, and the count returned
    is of ids processed, deduped.
    """
    unique = list(dict.fromkeys(sid for sid in session_ids if sid))
    if not unique:
        return 0
    stamp = datetime.now(timezone.utc) if deleted else None
    with session_scope() as session:
        existing = {
            m.session_id: m
            for m in session.execute(
                select(ConversationMeta).where(ConversationMeta.session_id.in_(unique))
            )
            .scalars()
            .all()
        }
        for sid in unique:
            meta = existing.get(sid)
            if meta is None:
                meta = ConversationMeta(session_id=sid)
                session.add(meta)
            meta.deleted_at = stamp
    return len(unique)


def all_conversation_ids(*, include_deleted: bool = False) -> list[str]:
    """Every conversation id, newest-active first — **uncapped**, unlike ``list_conversations``.

    The list view caps at ~100 by design (Decision 10). An *export* must not: a backup that
    silently omits the 101st conversation is worse than no backup, because the omission is
    invisible exactly when it matters.
    """
    with session_scope() as session:
        stmt = (
            select(AnswerRecord.session_id)
            .where(AnswerRecord.session_id.is_not(None))
            .group_by(AnswerRecord.session_id)
            .order_by(func.max(AnswerRecord.created_at).desc())
        )
        if not include_deleted:
            stmt = stmt.where(
                AnswerRecord.session_id.not_in(
                    select(ConversationMeta.session_id).where(
                        ConversationMeta.deleted_at.is_not(None)
                    )
                )
            )
        return [str(row[0]) for row in session.execute(stmt).all()]


@dataclass(frozen=True)
class HistoryExport:
    """The whole chat history as one markdown document, plus what it actually covered."""

    markdown: str
    conversation_count: int
    turn_count: int


def export_all_conversations(*, dev: bool = False, include_deleted: bool = False) -> HistoryExport:
    """Render every conversation into a single markdown document.

    This exists to be run **before** a bulk delete: the sidebar's delete is a soft delete, but
    "your rows are still in the database" is not a restore path a person can act on, so the
    cleanup flow offers a file first.

    One document rather than a zip of many: it is greppable, it opens anywhere, and it needs no
    archive handling on either side. Conversations are separated by a rule and each carries its
    own heading with the session id, so a single conversation stays findable inside it.
    """
    ids = all_conversation_ids(include_deleted=include_deleted)
    titles = {c.session_id: c.title for c in list_conversations(limit=len(ids) or 1)}

    parts: list[str] = []
    total_turns = 0
    for sid in ids:
        turns = conversation_export_turns(sid)
        if not turns:  # a session_id with no persisted turns contributes nothing
            continue
        total_turns += len(turns)
        parts.append(
            render_conversation_markdown(
                turns,
                title=titles.get(sid) or _truncate(turns[0].question),
                subtitle=f"session {sid}",
                dev=dev,
            )
        )

    header = [
        "# Chat history export",
        "",
        f"_{len(parts)} conversation(s) · {total_turns} turn(s)._",
        "",
    ]
    if not parts:
        header.append("_No conversations to export yet._")
        return HistoryExport("\n".join(header) + "\n", 0, 0)
    body = "\n\n---\n\n".join(parts)
    return HistoryExport("\n".join(header) + "\n" + body, len(parts), total_turns)


def list_conversations(
    limit: int = 100,
    *,
    document_id: str | None = None,
    folder_id: str | None = None,
) -> list[ConversationSummary]:
    """The most-recently-active conversations (Decision 10: no prune, cap ~100). Soft-deleted
    conversations are excluded; pinned ones sort first, then newest-first within each group.

    Groups ``AnswerRecord`` by ``session_id`` (``NULL`` excluded); the title is the earliest
    turn's question (``original_query`` before its rewrite, else ``query``). Pin/archive flags
    come from the ``conversation_meta`` sidecar (absent row = defaults).

    Each conversation carries its **labels**, the documents its answers cited and the folders
    holding them, and ``document_id`` / ``folder_id`` keep only the conversations that cited that
    document or a document in that folder, both together = both must hold (A7b, G4). Both are
    the read surface's derivation (``read_surface.conversations``), read on every call; nothing
    is stored. The filter applies before the cap, so an older match is not cut off by newer
    conversations that do not match.
    """
    from doc_assistant.read_surface.conversations import cited_documents, keep_cited, labels_for

    with session_scope() as session:
        deleted_subq = select(ConversationMeta.session_id).where(
            ConversationMeta.deleted_at.is_not(None)
        )
        query = (
            select(
                AnswerRecord.session_id,
                func.count(AnswerRecord.id),
                func.min(AnswerRecord.created_at),
                func.max(AnswerRecord.created_at),
            )
            .where(AnswerRecord.session_id.is_not(None))
            .where(AnswerRecord.session_id.not_in(deleted_subq))
            .group_by(AnswerRecord.session_id)
            .order_by(func.max(AnswerRecord.created_at).desc())
        )
        filtering = document_id is not None or folder_id is not None
        cited: dict[str, set[str]] = {}
        if filtering:
            every = session.execute(query).all()
            cited = cited_documents(session, [str(row[0]) for row in every])
            kept = keep_cited(session, cited, document_id=document_id, folder_id=folder_id)
            agg = [row for row in every if str(row[0]) in kept][:limit]
        else:
            agg = list(session.execute(query.limit(limit)).all())
        if not agg:
            return []

        session_ids = [row[0] for row in agg]
        # One extra query for the earliest question per session (the title). Ascending by time,
        # first-seen-per-session wins — avoids an N+1 over the grouped sessions.
        title_rows = session.execute(
            select(
                AnswerRecord.session_id,
                AnswerRecord.query,
                AnswerRecord.original_query,
            )
            .where(AnswerRecord.session_id.in_(session_ids))
            .order_by(AnswerRecord.created_at.asc())
        ).all()
        titles: dict[str, str] = {}
        for sid, query, original_query in title_rows:
            if sid not in titles:
                titles[sid] = _truncate(original_query or query)

        flag_rows = session.execute(
            select(
                ConversationMeta.session_id,
                ConversationMeta.pinned,
                ConversationMeta.archived,
                ConversationMeta.title_override,
            ).where(ConversationMeta.session_id.in_(session_ids))
        ).all()
        flags = {sid: (bool(pinned), bool(archived)) for sid, pinned, archived, _ in flag_rows}
        overrides = {sid: title for sid, _, _, title in flag_rows if title}
        if not filtering:
            cited = cited_documents(session, [str(sid) for sid in session_ids])
        labels = labels_for(session, {str(sid): cited.get(str(sid), set()) for sid in session_ids})
        setups = setups_for([str(sid) for sid in session_ids])
        wanted_folders = {f for st in setups.values() for f in st.folder_ids}
        folder_names = (
            {
                str(fid): str(name)
                for fid, name in session.execute(
                    select(Folder.id, Folder.name).where(Folder.id.in_(wanted_folders))
                ).all()
            }
            if wanted_folders
            else {}
        )

        summaries = [
            ConversationSummary(
                session_id=sid,
                title=overrides.get(sid) or titles.get(sid, "(untitled)"),
                turn_count=count,
                started_at=started_at,
                last_at=last_at,
                pinned=flags.get(sid, (False, False))[0],
                archived=flags.get(sid, (False, False))[1],
                labels=labels[str(sid)],
                mode_name=setups[str(sid)].mode_name,
                folders=[
                    SetupFolder(folder_id=f, name=folder_names.get(f))
                    for f in setups[str(sid)].folder_ids
                ],
            )
            for sid, count, started_at, last_at in agg
        ]
        # Pinned first; stable sort preserves the newest-first order within each group.
        summaries.sort(key=lambda c: not c.pinned)
        return summaries


def conversation_export_turns(session_id: str) -> list[ExportTurn]:
    """Build export turns for a whole conversation from its durable ``AnswerRecord`` rows.

    The persisted records are the *complete* transcript, so a reopened or resumed chat exports
    the same as a live one (the in-memory session may hold only the newest turns, or none).
    Telemetry is best-effort from the persisted columns; the reviewer verdict and figures are
    not stored on ``AnswerRecord`` (sibling tables), so they're omitted here — a clean
    user transcript, not the live dev bundle."""
    turns: list[ExportTurn] = []
    with session_scope() as session:
        rows = (
            session.execute(
                select(AnswerRecord)
                .where(AnswerRecord.session_id == session_id)
                .order_by(AnswerRecord.created_at.asc())
            )
            .scalars()
            .all()
        )
        # Build inside the session scope — the ORM rows detach once it closes.
        for row in rows:
            chunks = json.loads(row.retrieved_chunks_json or "[]")
            sources = [
                ExportSource(
                    n=i + 1,
                    filename=chunk.get("filename"),
                    page=chunk.get("page"),
                    section=chunk.get("section"),
                    reranker_score=chunk.get("reranker_score"),
                    excerpt=chunk.get("chunk_excerpt"),
                )
                for i, chunk in enumerate(chunks)
            ]
            turns.append(
                ExportTurn(
                    question=row.original_query or row.query,
                    answer=row.answer,
                    standalone_query=row.query if row.original_query else None,
                    sources=sources,
                    token_input=row.token_input,
                    token_output=row.token_output,
                    latency_ms=row.latency_ms,
                    model_name=row.model_name,
                    embedding_model=row.embedding_model,
                    record_id=str(row.id),
                    stopped=bool(row.stopped),
                )
            )
    return turns


def get_conversation(session_id: str) -> ConversationDetail | None:
    """Rehydrate one conversation as a read-only transcript, or ``None`` if unknown."""
    with session_scope() as session:
        rows = (
            session.execute(
                select(AnswerRecord)
                .where(AnswerRecord.session_id == session_id)
                .order_by(AnswerRecord.created_at.asc())
            )
            .scalars()
            .all()
        )
        if not rows:
            return None
        record_ids = [str(row.id) for row in rows]
        claims = claims_for(record_ids)
        reviews = reviews_for(record_ids)
        turns = [
            ConversationTurn(
                record_id=str(row.id),
                question=row.original_query or row.query,
                answer=row.answer,
                sources=_sources_from_json(row.retrieved_chunks_json),
                created_at=row.created_at,
                retrieval_scope=read_scope(row.retrieval_scope_json),
                chat_mode=row.chat_mode,
                chat_mode_evaluated=row.chat_mode_evaluated,
                claims=claims.get(str(row.id), []),
                records=describe_records(row.records_json),
                context=read_context(row.context_json),
                prompt_version=row.prompt_version,
                review=reviews.get(str(row.id)),
                stopped=bool(row.stopped),
                only_citations=only_citations(row.answer),
            )
            for row in rows
        ]
        meta = session.get(ConversationMeta, session_id)
        title = chat_title(
            meta.title_override if meta else None, rows[0].original_query or rows[0].query
        )
    setup = read_setup(session_id)
    return ConversationDetail(
        session_id=session_id,
        title=title,
        turns=turns,
        mode=setup.mode if setup.derived else conversation_mode(session_id),
        setup=setup,
    )
