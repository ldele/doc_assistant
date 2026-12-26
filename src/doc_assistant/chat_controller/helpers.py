"""Pure formatters and turn-knob resolution, moved out of the original UI handler.

No I/O and no pipeline calls — everything here is a deterministic transform over the view models,
which is what makes the turn parity test
(``tests/integration/chat_controller/test_turn_parity.py``) meaningful."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import structlog
from langchain_core.documents import Document

from doc_assistant import app_settings
from doc_assistant.answer.pipeline import format_citation
from doc_assistant.answer.retrieval_scope import scope_dict, scope_label, scope_summary
from doc_assistant.chat_controller.events import FoundDocument
from doc_assistant.chat_controller.session import RagOverrides, _TurnKnobs
from doc_assistant.chat_controller.views import (
    ClaimView,
    ScopeConcept,
    ScopeFolder,
    ScopeView,
    SourceView,
)
from doc_assistant.checks.source_checks import addressed_to_ai
from doc_assistant.config import (
    EPISTEMICS_MARKERS_ENABLED,
    REVIEWER_EVIDENCE_CHARS,
    SYNTHESIS_MODE,
    TOP_K,
    USE_MULTI_QUERY,
)
from doc_assistant.integrity.provenance import (
    AnswerProvenance,
    ConfidenceSignals,
    RetrievedChunk,
    record_claims,
)
from doc_assistant.integrity.reviewer import ReviewResult
from doc_assistant.integrity.synthesis import MARKER_OK, MARKER_WEAK, Claim, segment_claims
from doc_assistant.knowledge.epistemics import MARKER_CONTESTED, MARKER_SUPERSEDED
from doc_assistant.library import folders_doc_hashes
from doc_assistant.providers import providers
from doc_assistant.services import export
from doc_assistant.services.turn_details import TurnClaim

log = structlog.get_logger(__name__)


# ============================================================
# Helpers (pure formatters, moved out of the original UI handler)
# ============================================================


def _is_local(provider: str, model: str | None = None) -> bool:
    """Whether ``provider``'s ``model`` runs on this computer and nobody bills it.

    ADR-011 (U1c, desktop provider switch): takes the caller's **effective** provider
    (``self.rag.provider``) rather than reading the import-time ``LLM_PROVIDER`` constant, so this
    stays truthful after a live switch. No default — every call site must say which provider it
    means. Since ADR-060 it asks the two facts instead of the name: an Ollama cloud model is not
    local, and LM Studio is.
    """
    facts = providers.describe(provider, model)
    return facts.billing.kind == "nobody" and facts.route.reach == "this_computer"


def _billing_chip(provider: str, model: str, *, priced: bool) -> str | None:
    """The cost line for a turn Provenote cannot price (``priced`` is false): any provider but
    Claude, or a Claude model with no known price, unless it runs here and nobody bills it
    (ADR-060's amendment). ``None`` keeps the priced or local line."""
    if priced or _is_local(provider, model):
        return None
    return providers.describe(provider, model).billing.chip


# The exception names that mean "nothing answered at that address", from the HTTP stacks the
# providers use (httpx/httpcore for Ollama, the Anthropic SDK's own wrapper). Matched by name so
# this module imports none of them.
_UNREACHABLE_ERRORS = frozenset({"ConnectError", "ConnectTimeout", "APIConnectionError"})


def _is_unreachable(exc: BaseException) -> bool:
    """Whether ``exc``, or anything it was raised from, says the engine could not be reached."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionError) or type(cur).__name__ in _UNREACHABLE_ERRORS:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _turn_failure_sentence(
    exc: BaseException, *, provider: str, model: str, ollama_host: str
) -> str:
    """The sentence a turn ends with when its answer could not be produced.

    Names the engine and what to do about it — the window used to show nothing under the
    question (release-ux-checklist §6, the user, 2026-10-26). Never the exception's message,
    which can carry request details; its type name is enough for a report.
    """
    from doc_assistant.providers.compatible import CompatibleError

    if _is_unreachable(exc):
        if provider.strip().lower() == "ollama":
            return (
                f"No answer: Ollama is not answering at {ollama_host}. Start it, or choose "
                "another answer engine in Settings."
            )
        if providers.is_compatible(provider):
            host = providers.host_of(providers.address_of(provider)) or "its address"
            return (
                f"No answer: {providers.display_name(provider)} is not answering at {host}. "
                "Start it, or choose another answer engine in Settings."
            )
        return (
            f"No answer: the answer engine ({provider}) could not be reached. Check the "
            "connection, or choose another answer engine in Settings."
        )
    if isinstance(exc, CompatibleError):
        # The reason is ours (`compatible._error_reason`): a status and the server's own message,
        # never the request or the key.
        return (
            f"No answer from {providers.display_name(provider)} ({model}): {exc.reason}. "
            "Try again, or choose another answer engine in Settings."
        )
    return (
        f"No answer: {provider} ({model}) failed while answering ({type(exc).__name__}). "
        "Try again, or choose another answer engine in Settings."
    )


# PR-M1 — human labels for the 7d evidence-layer markers (advisory chip, not a gate). KL1: phrased
# as a question and marked experimental; "contested in corpus" asserted a corpus measurement the
# Node-B stance pass cannot make (KI-33). Same words as SourceCard.svelte.
_MARKER_LABELS = {
    MARKER_CONTESTED: "contested? (experimental)",
    MARKER_SUPERSEDED: "superseded? (experimental)",
}


def _marker_chip(markers: list[str]) -> str:
    """A quiet inline chip for a source's 7d markers (PR-M1). Returns "" when clean, so a
    turn with no markers renders **byte-identically** to before (eval-comparability)."""
    if not markers:
        return ""
    labels = [_MARKER_LABELS.get(m, m) for m in markers]
    return " — ⚠ " + " · ".join(labels)


def _sources_block(sources: list[SourceView]) -> str:
    """The visible "Sources:" list — each line is ``citation`` + (PR-M1 marker chip, if
    any). Byte-identical to the citation-only form when no source carries a marker."""
    lines = [sv.citation + _marker_chip(sv.markers) for sv in sources]
    return "\n\n---\n**Sources:**\n" + "\n".join(lines)


def _overrides_note(
    eff_top_k: int,
    eff_synthesis_mode: str,
    eff_multi_query: bool,
    eff_markers_enabled: bool = EPISTEMICS_MARKERS_ENABLED,
    eff_reviewer_evidence_chars: int = REVIEWER_EVIDENCE_CHARS,
    markers_default: bool = EPISTEMICS_MARKERS_ENABLED,
) -> str:
    """ADR-010 Decision 5: provenance shows the *effective* knob values and flags any that
    differ from the locked default. Returns "" (no-op, byte-identical turn) when every
    effective value equals its default — i.e. ``overrides=None`` or an all-``None``
    ``RagOverrides``. The markers baseline is ``markers_default`` — the *persisted-effective*
    default (ADR-027 D2, E3), not the raw config constant: the persisted toggle is the user's
    chosen default, and stamping it "Session override (this answer only)" on every turn would
    be a provenance lie. Only a genuine per-turn U1b diff fires the note."""
    diffs = []
    if eff_top_k != TOP_K:
        diffs.append(f"top_k={eff_top_k} (default {TOP_K})")
    if eff_synthesis_mode != SYNTHESIS_MODE:
        diffs.append(f"synthesis_mode={eff_synthesis_mode} (default {SYNTHESIS_MODE})")
    if eff_multi_query != USE_MULTI_QUERY:
        diffs.append(f"multi_query={eff_multi_query} (default {USE_MULTI_QUERY})")
    if eff_markers_enabled != markers_default:
        diffs.append(
            f"epistemics_markers_enabled={eff_markers_enabled} (default {markers_default})"
        )
    if eff_reviewer_evidence_chars != REVIEWER_EVIDENCE_CHARS:
        diffs.append(
            f"reviewer_evidence_chars={eff_reviewer_evidence_chars} "
            f"(default {REVIEWER_EVIDENCE_CHARS})"
        )
    if not diffs:
        return ""
    return "\n\n**Session override (this answer only):** " + " · ".join(diffs)


def _resolve_turn_knobs(overrides: RagOverrides | None) -> _TurnKnobs:
    """Resolve the effective per-turn knobs from ``overrides`` + the locked defaults (ADR-010).

    Request-scoped: reads ``overrides``, the config constants, and (for the markers knob) the
    persisted answer-layer default — never a module global, so concurrent turns on the shared
    controller cannot leak. ``None`` = the default. The markers baseline is E3's three-layer
    resolution (ADR-027 D2): per-turn U1b override > persisted setting > config default —
    ``app_settings.effective_markers_enabled()`` supplies the lower two layers, re-read each
    turn so a Settings toggle applies from the very next turn without a restart (the ADR-011
    ``effective_llm`` precedent). ``multi_query`` here is the *effective* value carried into
    the provenance note only — the retrieval call passes the RAW ``overrides.use_multi_query``
    (``None`` → the pipeline's own default), a deliberately distinct path this resolution does
    not touch."""
    top_k = overrides.top_k if overrides and overrides.top_k is not None else TOP_K
    synthesis_mode = (
        overrides.synthesis_mode if overrides and overrides.synthesis_mode else SYNTHESIS_MODE
    )
    multi_query = (
        USE_MULTI_QUERY
        if overrides is None or overrides.use_multi_query is None
        else overrides.use_multi_query
    )
    markers_default = app_settings.effective_markers_enabled()
    markers_enabled = (
        markers_default
        if overrides is None or overrides.epistemics_markers_enabled is None
        else overrides.epistemics_markers_enabled
    )
    reviewer_evidence_chars = (
        overrides.reviewer_evidence_chars
        if overrides and overrides.reviewer_evidence_chars is not None
        else REVIEWER_EVIDENCE_CHARS
    )
    return _TurnKnobs(
        top_k=top_k,
        synthesis_mode=synthesis_mode,
        multi_query=multi_query,
        markers_enabled=markers_enabled,
        reviewer_evidence_chars=reviewer_evidence_chars,
        overrides_note=_overrides_note(
            top_k,
            synthesis_mode,
            multi_query,
            markers_enabled,
            reviewer_evidence_chars,
            markers_default=markers_default,
        ),
    )


def _resolve_concept_scope(concept_id: str) -> tuple[frozenset[str], ScopeView]:
    """A concept's documents (``concept_presence``, exact forms) as one turn's scope (A7b, G2).

    No presence, an unknown concept or a graph never built gives an empty set, and the turn
    retrieves nothing. ``graph_stale`` is the graph's staleness verdict at the time of the turn. A
    failed read empties the scope, never widens it."""
    from doc_assistant.db.models import Concept
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.concept_graph_view import concept_doc_hashes, graph_staleness

    try:
        with session_scope() as session:
            row = session.get(Concept, concept_id)
            name = str(row.label) if row is not None else concept_id
        staleness = graph_staleness()
        hashes = concept_doc_hashes(concept_id) if staleness is not None else frozenset()
    except Exception as e:  # pragma: no cover - defensive; a scope must never widen on error
        log.warning("scope_concept_resolve_failed", concept_id=concept_id, error=str(e))
        return frozenset(), ScopeView(concept=ScopeConcept(concept_id, concept_id), doc_count=0)
    stale = staleness is not None and staleness.stale
    return hashes, ScopeView(
        concept=ScopeConcept(concept_id=concept_id, name=name, graph_stale=stale),
        doc_count=len(hashes),
    )


def _resolve_scope(
    folder_ids: list[str] | None,
    concept_id: str | None = None,
) -> tuple[frozenset[str] | None, ScopeView | None]:
    """Resolve folder ids, or a concept, into ``(doc_hash scope, ScopeView)`` for one turn.

    ADR-025 F2, widened by A7b (`docs/specs/chat-scoped-questions.md`). ``None`` or ``[]`` and no
    concept → ``(None, None)``: the unscoped path, byte-identical to pre-F2.

    Several folders are searched as **one set**: the union of their members' hashes, each document
    once, read in one query (``library.folders_doc_hashes``). Duplicate ids count once. A folder
    that is unknown, deleted or empty contributes nothing and stays in ``ScopeView.folders`` with
    a count of 0, so the note can name it (G1). If the union is empty the set is **empty**, never
    ``None``: the caller then retrieves nothing. Collapsing "I couldn't honour your scope" into
    "I searched everything" is the silent-lie failure F2 exists to prevent, so the two cases stay
    structurally distinct all the way down. A failed read is treated the same way.
    """
    if concept_id is not None:
        return _resolve_concept_scope(concept_id)
    if not folder_ids:
        return None, None
    ids = list(dict.fromkeys(folder_ids))  # duplicates count once, first-asked order kept
    try:
        members = folders_doc_hashes(ids)
    except Exception as e:  # pragma: no cover - defensive; a scope must never widen on error
        log.warning("scope_resolve_failed", folder_ids=ids, error=str(e))
        return frozenset(), ScopeView(
            folders=[ScopeFolder(folder_id=i, folder_name=None, doc_count=0) for i in ids]
        )
    missing = [i for i in ids if i not in members.names]
    if missing:
        log.warning("scope_folder_missing", folder_ids=missing)
    union: set[str] = set()
    folders: list[ScopeFolder] = []
    for i in ids:
        hashes = members.hashes.get(i, frozenset())
        union |= hashes
        folders.append(
            ScopeFolder(folder_id=i, folder_name=members.names.get(i), doc_count=len(hashes))
        )
    return frozenset(union), ScopeView(folders=folders, doc_count=len(union))


def _scope_dict(scope: ScopeView | None) -> dict[str, Any] | None:
    """``ScopeView`` → the JSON shape persisted in ``answer_records.retrieval_scope_json``
    (``retrieval_scope.scope_dict``). ``None`` stays ``None``: an unscoped turn writes NULL."""
    return scope_dict(scope)


def _scope_label(scope: ScopeView | None) -> str | None:
    """One-line scope label for surfaces that show a constraint rather than a full note
    (the A/B compare card). ``None`` on an unscoped run."""
    return scope_label(scope)


def _scope_note(scope: ScopeView | None) -> str:
    """Provenance-card line naming the scope. ``""`` on an unscoped turn, so the default turn
    stays byte-identical (the turn-parity test pins this)."""
    if scope is None:
        return ""
    return "\n\n**Retrieval scope (this answer only):** " + scope_summary(scope)


def _no_sources_answer(scope: ScopeView | None, *, corpus_empty: bool) -> str:
    """The sentence for a turn that retrieved nothing, which no model is asked to write (KI-74).

    An empty ``Sources:`` block is not an instruction a model reliably obeys: at 0 chunks
    ``llama3.1:8b`` quoted a passage and cited ``[4]``. The citation check caught it, but only
    beside an answer already on screen, so this state is decided here and not left to a prompt.
    """
    if scope is not None and scope.concept is not None:
        name = scope.concept.name
        if scope.doc_count == 0:
            return (
                f"The concept **{name}** has no documents yet: the concept graph lists none "
                "where it is present, so nothing was searched. Rebuild the concept graph, then "
                "ask again."
            )
        return (
            f"Nothing in the documents where **{name}** is present matched this question, so "
            "there is nothing to answer from."
        )
    if scope is not None:
        named = [f.folder_name for f in scope.folders if f.folder_name is not None]
        if not named:
            if len(scope.folders) > 1:
                return "Those folders no longer exist, so nothing was searched."
            return "That folder no longer exists, so nothing was searched."
        if scope.doc_count == 0:
            if len(scope.folders) == 1:
                return (
                    f"The folder **{named[0]}** has no documents, so there is nothing to "
                    "answer from. Add documents to it, or ask the whole library."
                )
            return (
                "None of the chosen folders holds a document, so there is nothing to answer "
                "from. Add documents to them, or ask the whole library."
            )
        searched = [f.folder_name or "" for f in scope.searched]
        if len(scope.folders) == 1:
            return (
                f"Nothing in the folder **{searched[0]}** matched this question, so there is "
                "nothing to answer from."
            )
        return (
            f"Nothing in the folders {', '.join(f'**{n}**' for n in searched)} matched this "
            "question, so there is nothing to answer from."
        )
    if corpus_empty:
        return (
            "Your library has no documents yet, so there is nothing to answer from. "
            "Add documents from the Library, then ask again."
        )
    return "Nothing in your library matched this question, so there is nothing to answer from."


def _format_review_block(review: ReviewResult | None) -> str:
    """Render the reviewer's verdict as a sub-section of the provenance card."""
    if review is None:
        return ""
    if review.error:
        return f"\n\n**Reviewer:** _failed — {review.error}_"
    bits = [
        f"faithfulness `{review.faithfulness}/5`",
        f"citation density `{review.citation_density}/5`",
        f"hedging `{review.hedging_adequacy}/5`",
        f"unsupported claims: `{review.unsupported_claims_count}`",
    ]
    notes = f"  \n_Reviewer notes:_ {review.notes}" if review.notes else ""
    return "\n\n**Reviewer assessment:** " + " · ".join(bits) + notes


def _token_suffix(prov: AnswerProvenance, *, is_local: bool) -> str:
    """Header token tag — provider-aware. A local model shows ``local``. A server that reported
    no counts leaves zeros behind, and no answer costs zero tokens, so the header says what the
    usage line says (KI-85)."""
    if is_local:
        return " · local"
    total = (prov.token_input or 0) + (prov.token_output or 0)
    return f" · {total:,} tokens" if total else " · tokens not reported"


def _mode_suffix(prov: AnswerProvenance) -> str:
    """The card's mode entry (A7): the mode's name and whether it is evaluated; empty when the
    record names no mode."""
    if not prov.chat_mode:
        return ""
    state = "evaluated" if prov.chat_mode_evaluated else "not evaluated"
    return f" · **Mode** {prov.chat_mode} ({state})"


def _format_provenance_card(
    prov: AnswerProvenance,
    signals: ConfidenceSignals,
    *,
    review: ReviewResult | None = None,
    is_local: bool = False,
    source_strip_rendered: bool = False,
) -> str:
    """Render an AnswerProvenance as a plain-markdown card (no raw HTML).

    Clean answers get a compact three-line block; when a confidence signal
    fires the block expands with the signal breakdown, the reviewer verdict,
    and the full per-source retrieval-relevance scores, led by a ⚠ chip. Filenames are
    not repeated — they live in the always-visible "Sources:" block; the card
    keys scores by source number. Full per-chunk metadata is in the DB /
    `/export-record`.

    **Every score here is retrieval relevance from the cross-encoder reranker — how well a chunk
    matches the question. None of them is a judgement of the source's quality, and nothing in this
    app produces one.** Said explicitly at each mention because the numbers sit beside the
    epistemic assessment, where a bare decimal invites the other reading (user report 2026-08-05).

    ``source_strip_rendered`` suppresses the per-source list: when the ADR-027 D3 strip is on
    screen it already shows exactly these numbers, keyed the same way, so printing them again put
    the same measure in two places on one answer. The card keeps the *aggregate* signals (max,
    top-3 span) — those are the thresholds the confidence verdict is actually derived from, and
    they appear nowhere else.
    """
    id8 = prov.id[:8]
    latency_s = (prov.latency_ms or 0.0) / 1000.0
    meta = (
        f"**Model** `{prov.model_name or '?'}` · "
        f"**Embedding** `{prov.embedding_model or '?'}` · "
        f"**top_k** {prov.top_k} · **parent-child** {prov.use_parent_child}"
        f"{_mode_suffix(prov)}"
    )
    hint = f"_Review:_ `/review {id8}` · _Export:_ `/export-record {id8}`"

    if not signals.any():
        top = (
            f" · **best source relevance** `{signals.max_score:.3f}`"
            if signals.max_score is not None
            else ""
        )
        return (
            f"\n\n---\n"
            f"**Provenance:** `{id8}` · {latency_s:.1f}s"
            f"{_token_suffix(prov, is_local=is_local)}{top}  \n"
            f"{meta}  \n"
            f"{hint}"
        )

    sig_lines = (
        f"- best source relevance: `{signals.max_score:.3f}`"
        f"{' ⚠' if signals.weak_retrieval else ''}  \n"
        f"- top-3 relevance span: `{signals.top3_span:.3f}`"
        f"{' ⚠' if signals.score_cluster_concern else ''}  \n"
        f"- unique source documents: `{signals.unique_sources}`"
        f"{' ⚠' if signals.single_source_risk else ''}"
    )
    # Omitted when the source-evaluation strip already shows these numbers (see docstring).
    score_block = (
        ""
        if source_strip_rendered
        else "**Source relevance** (reranker score per source number above)\n"
        + "\n".join(
            f"- [{i + 1}] `{c.reranker_score:.3f}`"
            if c.reranker_score is not None
            else f"- [{i + 1}] `-`"
            for i, c in enumerate(prov.retrieved_chunks)
        )
        + "\n\n"
    )
    review_block = _format_review_block(review)
    return (
        f"\n\n---\n"
        f"⚠ **Low confidence: {', '.join(signals.reasons)}** · "
        f"`{id8}` · {latency_s:.1f}s{_token_suffix(prov, is_local=is_local)}  \n"
        f"{meta}  \n"
        f"**Prompt version** `{prov.prompt_version or '?'}`\n\n"
        f"**Confidence signals**  \n{sig_lines}"
        f"{review_block}\n\n"
        f"{score_block}"
        f"{hint}"
    )


def _format_stopped_card(prov: AnswerProvenance, *, is_local: bool) -> str:
    """The provenance card of a stopped answer: what was not done, and what the record holds."""
    billed = "" if is_local else " The provider may still bill the part it wrote."
    return (
        f"\n\n---\n"
        f"**Provenance:** `{prov.id[:8]}` · {(prov.latency_ms or 0.0) / 1000.0:.1f}s · stopped  \n"
        f"You stopped this answer before its end. Its claims were not checked, and its tokens "
        f"were not counted.{billed}  \n"
        f"**Model** `{prov.model_name or '?'}` · **Embedding** `{prov.embedding_model or '?'}`"
        f"{_mode_suffix(prov)}"
    )


def _chunk_key(meta: dict[str, Any]) -> str | None:
    """Epistemics-format join key (ADR-2 / E1.1): ``{document_id}:{chunk_index}`` for a flat
    /baseline chunk, ``{document_id}:p{parent_index}`` for a PC parent (which carries
    ``parent_index``, not ``chunk_index``). ``None`` only when ``document_id`` is missing.

    Both keys are now first-class: ``build_epistemics`` projects the marker sidecar onto **both**
    segmentations (KI-8 re-projection), so ``load_epistemics_index`` resolves either directly —
    no more coarse PC-parent text containment.
    """
    document_id = meta.get("document_id")
    if document_id is None:
        return None
    chunk_index = meta.get("chunk_index")
    if chunk_index is not None:
        return f"{document_id}:{chunk_index}"
    parent_index = meta.get("parent_index")
    if parent_index is not None:
        return f"{document_id}:p{parent_index}"
    return None


def _build_retrieved_chunks(
    scored: list[tuple[Document, float]],
    *,
    reviewer_evidence_chars: int = REVIEWER_EVIDENCE_CHARS,
) -> list[RetrievedChunk]:
    """Build the provenance RetrievedChunk list from (doc, score) pairs.

    ``reviewer_evidence_chars`` (U1b / ADR-010 amendment) defaults to the locked config
    value — callers pass the per-turn effective value to override it, request-scoped."""
    chunks: list[RetrievedChunk] = []
    for doc, score in scored:
        meta = doc.metadata
        chunks.append(
            RetrievedChunk(
                filename=meta.get("filename"),
                doc_id=meta.get("document_id") or meta.get("doc_hash"),
                page=meta.get("page"),
                section=meta.get("section"),
                reranker_score=float(score),
                chunk_excerpt=passage_excerpt(doc.page_content, STORED_EXCERPT_CHARS),
                # Wider grounding for the reviewer (not persisted/displayed).
                full_text=doc.page_content[:reviewer_evidence_chars],
                chunk_key=_chunk_key(meta),
            )
        )
    return chunks


#: How much of a passage the answer keeps with it (saved with the chat, exported) and how much the
#: source panel shows. Both are cut at a sentence's end by ``passage_excerpt``.
STORED_EXCERPT_CHARS = 400
SHOWN_EXCERPT_CHARS = 800

# A sentence ends at . ! ? or an ellipsis, with any closing quote or bracket, before a space.
_SENTENCE_END = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*(?=\s)")
_PARAGRAPH_END = re.compile(r"\n[ \t]*\n")
# Words a full stop follows without ending the sentence, in the papers this app reads.
_NOT_AN_END = frozenset(
    {"al", "e.g", "i.e", "cf", "vs", "fig", "figs", "eq", "eqs", "ref", "refs", "sec", "tab", "no"}
)


def _ends_a_sentence(text: str, end: int) -> bool:
    """Whether the stop that finishes at ``end`` closes a sentence: a capital or a new line
    follows, and the word before it is not an abbreviation."""
    stripped = text[end:].lstrip(" \t")
    if not stripped or stripped[0] == "\n":
        return True
    if not stripped[0].isupper() and stripped[0] not in '"\u201c([':
        return False
    words = re.findall(r"[\w.]+", text[:end].rstrip(".!?\u2026\"'\u201d\u2019)]"))
    return not (words and words[-1].lower() in _NOT_AN_END)


def passage_excerpt(text: str, limit: int) -> str:
    """The start of a passage, at most ``limit`` characters, ending where a sentence or a paragraph
    ends.

    When none ends in the second half of that span, it ends at the last whole word, followed by an
    ellipsis, so it never stops in the middle of a word. A passage that fits is returned whole.
    """
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    ends = [
        m.end()
        for m in _SENTENCE_END.finditer(head)
        if m.end() <= limit and _ends_a_sentence(text, m.end())
    ]
    ends += [m.start() for m in _PARAGRAPH_END.finditer(head) if m.start() <= limit]
    best = max(ends, default=0)
    if best >= limit // 2:
        return text[:best].rstrip()
    cut = text[:limit]
    space = max(cut.rfind(" "), cut.rfind("\n"))
    if space >= limit // 2:
        cut = cut[:space]
    return cut.rstrip() + "\u2026"


def _found_documents(scored: list[tuple[Document, float]]) -> list[FoundDocument]:
    """The documents the passages come from, each once, in the order of its best passage."""
    found: dict[str, FoundDocument] = {}
    for doc, _score in scored:
        document_id = doc.metadata.get("document_id") or None
        filename = doc.metadata.get("filename") or "unknown"
        seen = found.setdefault(
            str(document_id or filename),
            FoundDocument(str(document_id) if document_id else None, filename, 0),
        )
        seen.passages += 1
    return list(found.values())


def _build_source_views(
    scored: list[tuple[Document, float]], fig_paths: dict[str, str]
) -> list[SourceView]:
    """Build the render-ready source list (side-panel preview + figure path + key)."""
    views: list[SourceView] = []
    for i, (doc, score) in enumerate(scored):
        meta = doc.metadata
        preview = passage_excerpt(doc.page_content, SHOWN_EXCERPT_CHARS)
        figure_id = meta.get("figure_id") or None
        figure_path = fig_paths.get(figure_id) if figure_id else None
        views.append(
            SourceView(
                n=i + 1,
                citation=format_citation(doc, i + 1),
                excerpt=preview,
                figure_path=figure_path,
                chunk_key=_chunk_key(meta),
                figure_id=figure_id,
                reranker_score=round(float(score), 4),  # D3 strip signal (ADR-027)
                filename=meta.get("filename") or None,
                addressed_to_ai=addressed_to_ai(doc.page_content),
            )
        )
    return views


#: Presentation labels for a flagged claim's marker (KI-37 — see ``_build_claim_review``).
#: ``uncited`` and ``unresolved citation`` both come from ``MARKER_UNSUPPORTED``; the split is
#: ``Claim.citations``, which is empty only when the sentence carried no citation token at all.
BADGE_WEAK = "weakly grounded"
BADGE_UNCITED = "uncited"
BADGE_UNRESOLVED = "unresolved citation"


def _claim_badge(claim: Claim) -> str:
    """The label a flagged claim shows: what the structural marker actually found."""
    if claim.marker == MARKER_WEAK:
        return BADGE_WEAK
    # MARKER_UNSUPPORTED: either nothing was cited, or every number cited maps to no
    # retrieved source (out-of-range). Different defects, different fixes — say which.
    return BADGE_UNRESOLVED if claim.citations else BADGE_UNCITED


def _build_claim_review(claims: list[Claim], claim_ids: list[str]) -> tuple[str, list[ClaimView]]:
    """Render the adjudication section + per-claim view-models for *flagged* claims only.

    Quiet on clean answers (UX: inform, don't clutter): claims marked ``ok`` get
    no view-model; only ``weak``/``unsupported`` claims surface accept/reject/edit.
    All claims are persisted regardless (the eager adjudication log). The pure split
    of the old ``_build_claim_review`` (Decision 5): returns the markdown block + a list
    of :class:`ClaimView`; the renderer builds its own buttons from the view-models.

    **Badges say what the marker measures, not more** (KI-37, 2026-08-05). The marker layer is
    structural — it asks whether a sentence carries a citation that resolves to a retrieved
    source, nothing about whether the sentence is *true*. It used to render that as
    "unsupported", which (a) collided with the LLM reviewer's ``unsupported claims: N`` shown on
    the same card, where the word means "contradicted by / outrunning the evidence", and (b) read
    as an accusation on a *correct refusal* ("the sources do not mention X" cites nothing, and
    should not). ``MARKER_UNSUPPORTED`` and the persisted ``AnswerClaim.marker`` are unchanged —
    this is presentation only, and it splits the marker the same three ways the RG-012 gate does.
    """
    flagged = [(c, cid) for c, cid in zip(claims, claim_ids, strict=True) if c.marker != MARKER_OK]
    if not flagged:
        return (
            f"\n\n---\n🔎 **Interpretation** — all {len(claims)} claim(s) grounded "
            "in cited evidence.",
            [],
        )
    lines = [f"\n\n---\n⚠ **{len(flagged)} claim(s) to review** (evidence vs interpretation):"]
    views: list[ClaimView] = []
    for c, cid in flagged:
        n = c.claim_index + 1
        badge = _claim_badge(c)
        lines.append(f"- **#{n}** {c.text}  _({badge})_")
        views.append(ClaimView(claim_id=cid, n=n, text=c.text, badge=badge))
    return "\n".join(lines), views


def _build_claims_block(
    record_id: str, full_answer: str, retrieved_chunks: list[RetrievedChunk]
) -> tuple[str, list[ClaimView], list[TurnClaim]]:
    """Chunk 2a: segment the answer into claims, eager-persist them, and render the review block
    for the flagged ones (E1.2 — lifted from ``_handle_rag``). Advisory: any failure collapses to
    a "Claim adjudication unavailable" note + no flagged claims, never breaking the turn. Called
    only with a real ``record_id`` (the caller guards on it — no record, no claims).

    A8b: also every claim as the window highlights it (`turn_details.TurnClaim`), pending."""
    try:
        claims = segment_claims(full_answer, retrieved_chunks)
        claim_ids = record_claims(record_id, claims)
        block, flagged = _build_claim_review(claims, claim_ids)
        every = [
            TurnClaim(
                claim_id=cid,
                n=c.claim_index + 1,
                text=c.text,
                marker=c.marker,
                sources=list(dict.fromkeys(c.source_numbers)),
            )
            for c, cid in zip(claims, claim_ids, strict=True)
        ]
        return block, flagged, every
    except Exception as e:
        log.warning("claims_not_recorded", error=str(e))
        return f"\n\n_⚠ Claim adjudication unavailable: {e}_", [], []


def _export_sources(
    scored: list[tuple[Document, float]], fig_paths: dict[str, str]
) -> list[export.ExportSource]:
    """Map (doc, score) pairs to the export's source view (figure paths attached)."""
    sources: list[export.ExportSource] = []
    for i, (doc, score) in enumerate(scored):
        meta = doc.metadata
        fig_id = meta.get("figure_id", "")
        is_figure = meta.get("chunk_type") == "figure"
        sources.append(
            export.ExportSource(
                n=i + 1,
                filename=meta.get("filename"),
                page=meta.get("page"),
                section=meta.get("section"),
                reranker_score=float(score),
                is_figure=is_figure,
                image_path=fig_paths.get(fig_id) if is_figure else None,
                excerpt=passage_excerpt(doc.page_content, STORED_EXCERPT_CHARS),
            )
        )
    return sources


@dataclass(frozen=True)
class _ProvenanceInputs:
    """The inputs to one turn's provenance + reviewer capture (E1.2 — bundled so the extracted
    :meth:`ChatController._capture_provenance_and_review` stays a single-argument seam)."""

    standalone: str
    original_query: str | None
    full_answer: str
    retrieved_chunks: list[RetrievedChunk]
    model_name: str | None
    embedding_model: str
    top_k: int
    token_input: int | None
    token_output: int | None
    latency_ms: float
    session_id: str
    scope_view: ScopeView | None
    turn_provider: str
    turn_model: str
    # ADR-027 D2 (E3): the effective answer-layer epistemics flag for this turn, snapshotted
    # into the AnswerRecord (ADR-011 instrument discipline).
    markers_enabled: bool
    # Whether the always-on source-evaluation strip (ADR-027 D3) will render for this turn — i.e.
    # whether the per-source rerank scores are ALREADY on screen. The provenance card omits its own
    # copy of them when they are; see ``_provenance_card``. False when no concept graph exists, in
    # which case the card is the only per-source surface and keeps the list.
    source_strip_rendered: bool = False
    # A5: the window this turn's calls were fitted to and what gave way (`context.ContextRecord`).
    context: dict[str, Any] | None = None
    # A7: this turn's template hash (over the answer prompt its mode built and the rewrite
    # prompt), its mode's name, and whether that mode is evaluated.
    template_hash: str = ""
    chat_mode: str | None = None
    chat_mode_evaluated: bool | None = None
    # The person stopped the answer: it is recorded, and nothing checks it.
    stopped: bool = False


@dataclass(frozen=True)
class _ProvenanceOutcome:
    """What one turn's provenance + reviewer capture produced (E1.2)."""

    record_id: str | None
    provenance_block: str
    review: ReviewResult | None
    # A8b: the turn's prompt version as recorded, for *How this answer was made*.
    prompt_version: str | None = None
