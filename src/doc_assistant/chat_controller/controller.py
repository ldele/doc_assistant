"""``ChatController`` — the turn orchestration itself.

Slash-command dispatch, library-query routing, history-aware rewrite, retrieval, figure lookup,
source assembly, answer streaming, provenance capture, confidence gating + (flagged-only) reviewer,
claim segmentation + persistence, citation audit, usage accounting and export stashing."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import structlog
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from doc_assistant import app_settings, library
from doc_assistant.answer import chat_modes, compare, context
from doc_assistant.answer.commands import execute_command, library_command, parse_command
from doc_assistant.answer.pipeline import (
    RAGPipeline,
    fence_passage,
    format_citation,
    format_docs_for_prompt,
)
from doc_assistant.answer.prompts import REWRITE_PROMPT
from doc_assistant.answer.record_lookups import (
    RecordAnswer,
    ScopedQuestion,
    answer_command,
    answer_record_question,
    scoped_question,
)
from doc_assistant.answer.stopping import StopSignal
from doc_assistant.chat_controller.events import Failure, Result, Step, Token, TurnEvent
from doc_assistant.chat_controller.helpers import (
    _billing_chip,
    _build_claims_block,
    _build_retrieved_chunks,
    _build_source_views,
    _export_sources,
    _format_provenance_card,
    _format_stopped_card,
    _found_documents,
    _is_local,
    _no_sources_answer,
    _ProvenanceInputs,
    _ProvenanceOutcome,
    _resolve_scope,
    _resolve_turn_knobs,
    _scope_dict,
    _scope_label,
    _scope_note,
    _sources_block,
    _turn_failure_sentence,
    passage_excerpt,
)
from doc_assistant.chat_controller.session import RagOverrides, Session
from doc_assistant.chat_controller.views import (
    ClaimView,
    ScopeView,
    SourceEpistemics,
    SourceEvalSummary,
    SourceView,
    TurnResult,
    UsageView,
)
from doc_assistant.checks.source_checks import addressed_to_ai, sourced_links
from doc_assistant.config import (
    EPISTEMICS_MARKERS_ENABLED,
    OLLAMA_HOST,
    TOP_K,
    USE_MULTI_QUERY,
    USE_PARENT_CHILD,
)
from doc_assistant.ingest.figures import load_figure_image_paths
from doc_assistant.integrity.provenance import (
    AnswerProvenance,
    RetrievedChunk,
    adjudicate_claim,
    compute_confidence_signals,
    prompt_version_hash,
    record_answer,
    template_hash,
)
from doc_assistant.integrity.reviewer import (
    ReviewResult,
    persist_review,
    review_answer,
    reviewer_kind,
)
from doc_assistant.integrity.synthesis import (
    audit_citations,
    only_citations,
    render_evidence_markdown,
)
from doc_assistant.knowledge.epistemics import (
    ChunkEval,
    current_graph_version,
    derive_markers,
    load_source_evaluations,
)
from doc_assistant.library import document_years
from doc_assistant.providers import providers
from doc_assistant.providers.embeddings import get_active_model_name
from doc_assistant.providers.tracking import TokenCounter
from doc_assistant.read_surface import in_library
from doc_assistant.services import chat_setup, conversations, corpus_stats, export
from doc_assistant.services.turn_details import TurnClaim, describe_records

log = structlog.get_logger(__name__)


# ============================================================
# Controller
# ============================================================


def _reply_reserve(provider: str | None, model: str | None) -> int:
    """Tokens kept free for the reply when a turn is fitted (A5): the ``max_tokens`` the app
    sets on a Claude call, else the structural reserve (`context.REPLY_RESERVE_TOKENS`)."""
    if provider == "anthropic" and model:
        from doc_assistant.providers.llm import max_tokens_for

        return max_tokens_for(model, context.REPLY_RESERVE_TOKENS)
    return context.REPLY_RESERVE_TOKENS


def _original_query(question: str, standalone: str, typed: str | None) -> str | None:
    """The record's ``original_query``: what the person typed when the searched text differs.

    A scoped command (A7b) keeps its whole text here, so the history shows the command as typed
    while ``query`` holds the question alone. Otherwise, as before: the question when the rewrite
    changed it, else ``None``."""
    if typed is not None:
        return typed
    return question if standalone != question else None


def turn_template_hash(answer_prompt: ChatPromptTemplate) -> str:
    """The template hash of one turn (A7): over the answer prompt its chat mode built and the
    rewrite prompt, both of which shape the turn (A5). Computed per turn, so a mode switched
    between two turns gives each its own ``prompt_version``."""
    return template_hash(str(answer_prompt) + "\n" + str(REWRITE_PROMPT))


# A7 / row 40: evidence only searches a follow-up as typed, so the answer says so when it had one.
EVIDENCE_AS_TYPED_NOTE = (
    "_Evidence only searched your question as typed: the earlier turns were not used to "
    "rewrite it, since that takes a model call._"
)


class ChatController:
    """Owns the turn orchestration. Stateless across turns (the injected ``Session``
    carries per-conversation state). Imports the same library functions the old
    the original UI handler did; no UI-framework import."""

    def __init__(self, rag: RAGPipeline | None = None) -> None:
        self._preparing: threading.Thread | None = None
        self._preparing_lock = threading.Lock()
        if rag is not None:
            self.rag = rag  # test seam (cpc §13) — a fake; never carries a persisted selection
        else:
            self.rag = RAGPipeline()
            # ADR-011 (U1c): apply any persisted provider/model selection so a restart restores
            # it. A fresh RAGPipeline boots on the config default; only swap if the persisted
            # choice actually differs (skip a needless rebuild on the common no-switch boot).
            provider, model = app_settings.get_llm_selection()
            if (
                provider is not None
                and model is not None
                and (provider, model) != (self.rag.provider, self.rag.model)
            ):
                try:
                    self.rag.set_chat_model(provider, model)
                except ValueError as e:
                    # A selection this build cannot build (a server removed by hand from
                    # settings.json) must not stop the app from starting: the default answers,
                    # and Getting started names the selection as unknown.
                    log.warning("persisted_selection_unusable", provider=provider, error=str(e))

    # -- public API -------------------------------------------------------

    def chunk_count(self) -> int:
        return self.rag.chunk_count()

    def search_once(self) -> None:
        """Raise when the search index cannot be searched (ADR-062)."""
        self.rag.search_once()

    def corpus_stats(self) -> corpus_stats.CorpusStats:
        """What this corpus costs on this machine (ADR-037) — the Settings "Corpus" panel's facts.

        Assembled here rather than in the API shell because it needs the **live pipeline's** arm
        (whether the on-disk keyword index is the one actually serving), and reaching through a
        controller into a pipeline's private state from a router would put logic in the shell.
        """
        return corpus_stats.corpus_stats(
            documents=library.count_documents(),
            chunks=self.chunk_count(),
            keyword_index_on_disk=self.rag.sparse_index_active,
        )

    def rebuild_keyword_index(self) -> int:
        """Rebuild the on-disk keyword index and swap it in; returns the chunk count (ADR-037)."""
        return self.rag.rebuild_sparse_index()

    def release_keyword_index(self) -> None:
        """Let go of the index file before a new controller replaces this one (KI-77)."""
        self.rag.release_sparse_index()

    def forget_document(self, doc_hash: str) -> None:
        """Keep a removed document out of keyword results from now on (KI-78)."""
        self.rag.forget_document(doc_hash)

    def reconfigure(self, provider: str, model: str) -> None:
        """Switch the live generation provider/model (ADR-011, U1c desktop provider switch).

        Validates and persists the choice via ``app_settings`` (raises :class:`ValueError` for
        an unknown or keyless provider — the API maps that to 400), then swaps the pipeline's
        generation model with a **direct method call** — never a module-global mutation. An
        in-flight turn already holds its own chain reference (``pipeline.set_chat_model``'s own
        guarantee) and finishes on the old model; the very next turn picks up the new one.
        """
        app_settings.set_llm_selection(provider, model)
        self.rag.set_chat_model(provider, model)

    def refresh_chat_model(self) -> tuple[str, str]:
        """Rebuild the generation model from the *current* credentials, changing no selection.

        ADR-034: a key saved in the app while the process runs must reach the next turn. The
        pipeline's chat model was constructed with whatever key existed at boot (for a first-run
        install: none), so the credential change is only live once the model is rebuilt — hence a
        method distinct from :meth:`reconfigure`, which persists a *choice* the user did not make
        here. Returns the effective ``(provider, model)`` for the caller to report.
        """
        provider, model = app_settings.effective_llm()
        self.rag.set_chat_model(provider, model)
        log.info("chat_model_refreshed", provider=provider, model=model)
        return provider, model

    def prepare_chat_model(self) -> None:
        """Build the answer model now, so the first question does not wait for its import.

        For the engine to call once the library is open (ADR-062, choice 8). It starts from the
        current selection, which may have been made while the library was opening. Best-effort: a
        model that cannot be built is reported by setup, and by the turn that needs it.
        """
        try:
            self.refresh_chat_model()
            _ = self.rag.llm
        except Exception as e:
            log.warning("chat_model_not_prepared", error=str(e))

    def prepare_search(self) -> bool:
        """Start loading the model that ranks passages, for a question being typed.

        It takes seconds to load, and is left out of launch for that reason
        (``docs/performance.md``), so without this the first question waits for it. Returns at
        once; True when a load was started. Nothing is loaded for an empty library, which has no
        passage to rank. Best-effort: a load that fails is tried again by the question itself,
        which reports it.
        """
        with self._preparing_lock:
            under_way = self._preparing is not None and self._preparing.is_alive()
            if under_way or self.rag.reranker_loaded or self.chunk_count() == 0:
                return False
            self._preparing = threading.Thread(
                target=self._load_reranker, name="prepare-search", daemon=True
            )
            self._preparing.start()
            return True

    def _load_reranker(self) -> None:
        try:
            _ = self.rag.reranker
        except Exception as e:
            log.warning("search_not_prepared", error=str(e))

    def compare_retrieval(
        self,
        text: str,
        overrides: RagOverrides,
        scope_folder_ids: list[str] | None = None,
    ) -> compare.CompareResult:
        """Retrieval-only A/B compare (U6, ``feature-ab-compare-sandbox.md``).

        Runs ``retrieve_with_scores`` twice on the same raw query — A = locked defaults, B = the
        session ``overrides`` — and returns both ranked source sets + the diff + note. **$0**:
        retrieval only, no generation, no ``self.llm`` touch. Request-scoped: ``overrides`` rides
        the call, no module-global assigned (the ADR-010 isolation invariant). Only
        ``top_k``/``use_multi_query`` affect retrieval; the rest are answer-time (see the note).

        ``scope_folder_ids`` (ADR-025 F2; several since A7b) is applied to **both** sides. The
        comparison exists to isolate a knob, so the document set is held constant — and an
        unscoped diff shown while a folder scope is active would describe retrieval the next
        answer will not perform.
        """
        scope, scope_view = _resolve_scope(scope_folder_ids)
        eff_a: dict[str, int | bool] = {"top_k": TOP_K, "use_multi_query": USE_MULTI_QUERY}
        eff_b: dict[str, int | bool] = {
            "top_k": overrides.top_k if overrides.top_k is not None else TOP_K,
            "use_multi_query": (
                overrides.use_multi_query
                if overrides.use_multi_query is not None
                else USE_MULTI_QUERY
            ),
        }
        # A follows the global default (use_multi_query=None); B forces the override's value.
        pairs_a = self.rag.retrieve_with_scores(
            text, top_k=int(eff_a["top_k"]), use_multi_query=None, scope=scope
        )
        pairs_b = self.rag.retrieve_with_scores(
            text,
            top_k=int(eff_b["top_k"]),
            use_multi_query=overrides.use_multi_query,
            scope=scope,
        )
        return compare.build_result(
            text,
            [self._to_compare_source(d, s, i + 1) for i, (d, s) in enumerate(pairs_a)],
            [self._to_compare_source(d, s, i + 1) for i, (d, s) in enumerate(pairs_b)],
            eff_a,
            eff_b,
            _scope_label(scope_view),
        )

    @staticmethod
    def _to_compare_source(doc: Document, score: float, rank: int) -> compare.CompareSource:
        """Map one retrieved ``(Document, score)`` to a :class:`compare.CompareSource`.

        ``identity`` reuses the pipeline's dedup key (``doc_hash + "_" + sha256(page_content)``)
        so a source appearing on both sides matches exactly."""
        content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
        identity = f"{doc.metadata.get('doc_hash', '')}_{content_hash}"
        return compare.CompareSource(
            rank=rank,
            filename=str(doc.metadata.get("filename", "unknown")),
            page=doc.metadata.get("page"),
            section=doc.metadata.get("section"),
            score=float(score),
            excerpt=passage_excerpt(doc.page_content, 300),  # a preview for the compare card
            citation=format_citation(doc, rank),
            identity=identity,
        )

    def adjudicate(self, claim_id: str, decision: str, edited_text: str | None = None) -> None:
        """Record the user's verdict on one flagged claim. Lifts ``_resolve_claim``'s
        core; the renderer owns the success/error messaging (it catches and displays)."""
        adjudicate_claim(claim_id, decision, edited_text=edited_text)

    def export_conversation(self, session: Session, *, dev: bool) -> tuple[str, Path | None]:
        """Render a conversation to markdown, write to ``data/exports/``, and return
        ``(message, path)``. ``path`` is ``None`` when there is nothing to export.

        Sources from the **durable ``AnswerRecord`` transcript** by ``session_id`` — so a
        reopened or resumed past chat exports the same as a live one (the earlier turns live
        only in the store). The in-memory ``export_turns`` are richer (reviewer, figures,
        citation audit), so the dev bundle prefers them when this is a live session.

        Raises ``export.UnsafeExportName`` when the session id cannot name a file."""
        export.check_session_id(session.session_id)  # it names the file below
        in_memory = session.export_turns
        durable = conversations.conversation_export_turns(session.session_id)
        turns = in_memory if (dev and in_memory) else (durable or in_memory)
        if not turns:
            return ("Nothing to export yet. Ask a question first.", None)
        flavour = "debug" if dev else "transcript"
        subtitle = (
            f"Exported {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} · session "
            f"{session.session_id}"
        )
        md = export.render_conversation_markdown(
            turns, title="Provenote conversation", subtitle=subtitle, dev=dev
        )
        path = export.write_markdown(f"{session.session_id}-{flavour}.md", md)
        return (f"Exported {len(turns)} turn(s) ({flavour}). Saved to `{path}`.", path)

    def handle_message(
        self,
        session: Session,
        text: str,
        *,
        overrides: RagOverrides | None = None,
        scope_folder_ids: list[str] | None = None,
        mode_id: str | None = None,
        stop: StopSignal | None = None,
    ) -> Iterator[TurnEvent]:
        """Drive one turn. Ports ``on_message``'s dispatch order verbatim:
        (a) slash command, (b) pending claim-edit, (c) library query, (d) RAG path.

        ``overrides`` (ADR-010) only affects the RAG path — commands/library queries/claim
        edits have no retrieval or synthesis-mode knobs to override. Default ``None`` is
        byte-identical to before this feature existed.

        ``scope_folder_ids`` (ADR-025 F2; several since A7b) restricts retrieval to those folders'
        documents, searched as one set. ``None`` or ``[]`` is the whole library. Same RAG-path-only
        carve. Since A8a (`chat_setup`, ADR-025's addendum to S9) it and ``mode_id`` are the start
        screen's choice: the chat's first turn stores them on the chat, and every later turn reads
        the stored setup and ignores both. The safeguard against a forgotten scope is the line at
        the top of the chat, which always names it.

        ``/folder <name>: <question>`` and ``/concept <name>: <question>`` (A7b, G3) run the
        question as an ordinary turn on that folder's or concept's documents. The command's
        scope is the turn's: it replaces the picker's for this turn, and lasts this turn only.

        ``stop`` ends a RAG turn early (*Stop*). The words written so far are recorded and
        returned, marked stopped and not checked; with no word yet, nothing is recorded. A model
        writing the answer is cut off at once; a rewrite or a search under way ends first. Once
        the answer has its last word, a stop changes nothing."""
        # --- Slash commands ---
        started = time.monotonic()
        parsed = parse_command(text)
        if parsed is None or parsed[0] != "mode":
            # `/mode` reads the setup itself: on a chat with no turn yet it sets the start mode.
            scope_folder_ids = self._turn_scope(session, scope_folder_ids, mode_id)
        if parsed is not None:
            cmd, arg = parsed
            try:
                # `parse_command` lowercases its argument; a scoped question is asked as typed.
                typed_parts = text.strip()[1:].split(maxsplit=1)
                scoped = scoped_question(cmd, typed_parts[1] if len(typed_parts) > 1 else "")
            except Exception as e:
                yield Result(self._command_result(f"⚠ `/{cmd}` failed: {e}", route="command"))
                return
            if isinstance(scoped, ScopedQuestion):
                yield from self._rag_or_failure(
                    session,
                    scoped.question,
                    overrides,
                    [scoped.target_id] if scoped.kind == "folder" else None,
                    concept_id=scoped.target_id if scoped.kind == "concept" else None,
                    typed=text,
                    stop=stop,
                )
                return
            if isinstance(scoped, RecordAnswer):
                # An unknown or ambiguous name: the answer lists or asks; nothing is retrieved.
                yield Result(
                    self._records_result(session, text, scoped, via="command", started=started)
                )
                return
            try:
                # Export commands need the live session transcript, so they're handled here
                # (stateful) rather than in the stateless commands.execute_command dispatcher.
                if cmd == "mode":
                    # A8a (G2): an open chat never changes mode; `/mode <name>` offers a new chat.
                    reply = chat_setup.mode_command(session.session_id, arg)
                    result = self._command_result(reply.text, route="command")
                    if reply.action is not None and reply.mode_id is not None:
                        result.mode_offer = (reply.action, reply.mode_id)
                    yield Result(result)
                elif cmd in ("export", "export-conversation", "export_conversation"):
                    msg, path = self.export_conversation(session, dev=False)
                    yield Result(self._command_result(msg, download_path=path, route="command"))
                elif cmd in ("export-debug", "export_debug"):
                    msg, path = self.export_conversation(session, dev=True)
                    yield Result(self._command_result(msg, download_path=path, route="command"))
                elif (looked_up := answer_command(cmd, arg)) is not None:
                    # A6: `/folder`, `/concept`, `/document <title>` call the rules' lookups and
                    # are recorded as a rule-answered turn is.
                    yield Result(
                        self._records_result(
                            session, text, looked_up, via="command", started=started
                        )
                    )
                elif cmd == "library":
                    text_out, listing = library_command(arg)
                    result = self._command_result(text_out, route="command")
                    result.library = listing
                    yield Result(result)
                else:
                    yield Result(
                        self._command_result(
                            execute_command(
                                cmd, arg, provider=self.rag.provider, model=self.rag.model
                            ),
                            route="command",
                        )
                    )
            except Exception as e:
                # A failing command (empty/missing DB, no API key, …) must not break the
                # turn or the SSE stream — surface it as a normal result.
                yield Result(self._command_result(f"⚠ `/{cmd}` failed: {e}", route="command"))
            return

        # --- Chunk 2a: claim edit follow-up (a prior "✎ Edit" set this) ---
        pending_edit = session.awaiting_edit
        if pending_edit is not None:
            session.awaiting_edit = None
            try:
                adjudicate_claim(pending_edit["id"], "edited", edited_text=text)
                yield Result(
                    self._command_result(
                        f"✏️ Claim #{pending_edit['n']} updated.", route="claim_edit"
                    )
                )
            except Exception as e:
                yield Result(self._command_result(f"⚠ Edit failed: {e}", route="claim_edit"))
            return

        # --- Record questions (A6): answered from the library's records, no model called ---
        try:
            answered = answer_record_question(text)
        except Exception as e:
            yield Result(self._command_result(f"⚠ Library query failed: {e}", route="library"))
            return
        if answered is not None:
            yield Result(
                self._records_result(session, text, answered, via="rule", started=started)
            )
            return

        # --- RAG pipeline ---
        yield from self._rag_or_failure(session, text, overrides, scope_folder_ids, stop=stop)

    def _rag_or_failure(
        self,
        session: Session,
        text: str,
        overrides: RagOverrides | None,
        scope_folder_ids: list[str] | None,
        *,
        concept_id: str | None = None,
        typed: str | None = None,
        stop: StopSignal | None = None,
    ) -> Iterator[TurnEvent]:
        """The RAG path. A failure in it (the answer engine unreachable, a provider error) ends the
        turn with a sentence: the stream used to stop with nothing under the question."""
        try:
            yield from self._handle_rag(
                session,
                text,
                overrides,
                scope_folder_ids,
                concept_id=concept_id,
                typed=typed,
                stop=stop,
            )
        except Exception as e:
            provider, model = self.rag.provider, self.rag.model
            log.warning(
                "turn_failed",
                provider=provider,
                model=model,
                error=type(e).__name__,
                exc_info=True,
            )
            yield Failure(
                _turn_failure_sentence(e, provider=provider, model=model, ollama_host=OLLAMA_HOST)
            )

    # -- internal ---------------------------------------------------------

    @staticmethod
    def _turn_scope(
        session: Session, request_folder_ids: list[str] | None, request_mode_id: str | None
    ) -> list[str] | None:
        """The folder ids this turn searches: the chat's stored setup, stored by this turn if it
        is the first (A8a). If the setup cannot be read or written the request's scope is used,
        as before A8a, and the failure is logged: a turn never fails on its setup."""
        try:
            return chat_setup.scope_folder_ids(
                chat_setup.turn_setup(session.session_id, request_folder_ids, request_mode_id)
            )
        except Exception as e:
            log.warning("chat_setup_unavailable", error=str(e))
            return request_folder_ids

    def _command_result(
        self, answer: str, *, download_path: Path | None = None, route: str = "command"
    ) -> TurnResult:
        """Wrap a command/library/edit string as a minimal TurnResult (no sources,
        claims, or telemetry blocks)."""
        return TurnResult(
            answer=answer,
            mode="ai",
            sources=[],
            flagged_claims=[],
            usage=UsageView(0, 0, 0, None, _is_local(self.rag.provider)),
            standalone_query="",
            record_id=None,
            provenance_card_md="",
            claim_review_md="",
            sources_md="",
            usage_md="",
            citation_note_md="",
            download_path=download_path,
            route=route,
        )

    def _records_result(
        self, session: Session, text: str, answered: RecordAnswer, *, via: str, started: float
    ) -> TurnResult:
        """A turn answered from the library's records (A6, `docs/specs/chat-record-lookups.md`).

        Recorded with no passages, no model and no tokens; ``records_json`` names the lookup, its
        arguments and the ids it read. It cites nothing, so it adds no label to the conversation.
        It joins the history, so a follow-up can refer to it."""
        record_id: str | None = None
        try:
            record_id = record_answer(
                query=text,
                answer=answered.text,
                retrieved_chunks=[],
                latency_ms=(time.monotonic() - started) * 1000.0,
                session_id=session.session_id,
                records=answered.as_record(via),
            )
        except Exception as e:  # provenance is a sidecar, never blocks — but never silently
            log.warning("records_answer_record_failed", error=str(e))
        self._append_export_turn(
            session,
            export.ExportTurn(
                question=text, answer=answered.text, sources=[], record_id=record_id
            ),
        )
        session.history.append({"role": "user", "content": text})
        session.history.append({"role": "assistant", "content": answered.text})
        result = self._command_result(answered.text, route="library")
        result.record_id = record_id
        result.records = describe_records(answered.as_record(via))
        return result

    def _attach_source_evaluation(
        self,
        sources: list[SourceView],
        scored: list[tuple[Document, float]],
        *,
        markers_enabled: bool = EPISTEMICS_MARKERS_ENABLED,
    ) -> SourceEvalSummary | None:
        """ADR-027 **D3**: attach the always-on per-source epistemic evaluation (coverage/direction
        + doc year) to every retrieved source, and return the strip-level freshness. Independent of
        the D2/E3 answer-influence toggle — the strip **always** renders when a concept graph
        exists; ``markers_enabled`` only governs whether the *answer-surface* marker chips
        (``sv.markers``, E1.1) are populated from the same read. Scoped, indexed reads (KI-18), no
        LLM, no provider touched.

        The per-source join is a direct ``chunk_key`` lookup (E1.1 re-projection — flat + PC both
        resolve). Freshness: ``stale`` when the epistemics sidecar's
        ``graph_version`` differs from the current skeleton's — the graph was rebuilt without a
        ``compute_epistemics`` re-run. Returns ``None`` (no strip) when no concept graph is built.

        Advisory: any failure logs a **WARNING** and returns ``None`` rather than breaking the turn
        — a silent failure under an always-on strip is a silently-lying UI."""
        try:
            current = current_graph_version()
            if current is None:
                return None  # no concept graph built → nothing to assess, no strip
            chunk_keys = [sv.chunk_key for sv in sources if sv.chunk_key is not None]
            evals, sidecar_version = load_source_evaluations(chunk_keys)
            document_ids = [
                str(d) for d in (doc.metadata.get("document_id") for doc, _ in scored) if d
            ]
            years = document_years(document_ids)
            for sv, (doc, _score) in zip(sources, scored, strict=True):
                document_id = doc.metadata.get("document_id")
                year = years.get(str(document_id)) if document_id is not None else None
                ev: ChunkEval | None = (
                    evals.get(sv.chunk_key) if sv.chunk_key is not None else None
                )
                sv.evaluation = SourceEpistemics(
                    coverage=ev.coverage if ev is not None else None,
                    superseded=ev.superseded if ev is not None else False,
                    n_claims=ev.n_claims if ev is not None else 0,
                    year=year,
                )
                if ev is not None and markers_enabled:
                    sv.markers = derive_markers(
                        1 if ev.coverage == "contested" else 0, 1 if ev.superseded else 0
                    )
            return SourceEvalSummary(
                graph_version=sidecar_version or current,
                stale=sidecar_version is not None and sidecar_version != current,
            )
        except Exception as exc:
            # Advisory strip must never break a turn — but never silently, either (see above).
            log.warning("attach_source_evaluation_failed", error=str(exc))
            return None

    def _capture_provenance_and_review(self, pin: _ProvenanceInputs) -> _ProvenanceOutcome:
        """Record the answer's provenance + (when a heuristic signal fires and a reviewer is
        available) run the confined LLM reviewer, returning the rendered card block (E1.2 — the
        88-line block lifted verbatim out of ``_handle_rag``). Never blocks the answer: any failure
        collapses to a "Provenance capture failed" card and an empty ``record_id`` (the caller then
        skips claim adjudication). The ``overrides_note``/``scope_note`` suffix is appended by the
        caller, which owns those turn knobs."""
        prov_version = prompt_version_hash(
            template_hash=pin.template_hash,
            top_k=pin.top_k,
            use_parent_child=USE_PARENT_CHILD,
            embedding_model=pin.embedding_model,
        )
        record_id: str | None = None
        review: ReviewResult | None = None
        try:
            record_id = record_answer(
                query=pin.standalone,
                original_query=pin.original_query,
                answer=pin.full_answer,
                retrieved_chunks=pin.retrieved_chunks,
                model_name=pin.model_name,
                embedding_model=pin.embedding_model,
                prompt_version=prov_version,
                top_k=pin.top_k,
                use_parent_child=USE_PARENT_CHILD,
                token_input=pin.token_input,
                token_output=pin.token_output,
                latency_ms=pin.latency_ms,
                session_id=pin.session_id,
                retrieval_scope=_scope_dict(pin.scope_view),
                epistemics_markers_enabled=pin.markers_enabled,
                answer_route=providers.describe(pin.turn_provider, pin.turn_model).as_record(
                    pin.turn_provider
                ),
                context=pin.context,
                chat_mode=pin.chat_mode,
                chat_mode_evaluated=pin.chat_mode_evaluated,
                stopped=pin.stopped,
            )
            prov = AnswerProvenance(
                id=record_id,
                query=pin.standalone,
                original_query=pin.original_query,
                answer=pin.full_answer,
                retrieved_chunks=pin.retrieved_chunks,
                model_name=pin.model_name,
                embedding_model=pin.embedding_model,
                prompt_version=prov_version,
                top_k=pin.top_k,
                use_parent_child=USE_PARENT_CHILD,
                token_input=pin.token_input,
                token_output=pin.token_output,
                latency_ms=pin.latency_ms,
                chat_mode=pin.chat_mode,
                chat_mode_evaluated=pin.chat_mode_evaluated,
                stopped=pin.stopped,
            )
            if pin.stopped:  # half an answer is not checked, and no reviewer is asked about it
                return _ProvenanceOutcome(
                    record_id=record_id,
                    provenance_block=_format_stopped_card(
                        prov, is_local=_is_local(pin.turn_provider, pin.turn_model)
                    ),
                    review=None,
                    prompt_version=prov_version,
                )
            signals = compute_confidence_signals(prov)
            # PR 5.1 — quiet UI on clean answers, loud on flagged ones. The card ALWAYS
            # renders (so the provenance id and active model are visible on every answer):
            # a compact neutral line on clean answers, a full ⚠ block when a signal fires.
            if signals.any():
                # PR 6 — when heuristic flags fire AND a reviewer is available, run the LLM
                # reviewer to add depth. ~$0.001 + ~1-2s per flagged answer (free + local
                # under Ollama). Clean answers skip the call. ADR-011 (U1c): the reviewer
                # follows the effective generation provider unless REVIEWER_PROVIDER is
                # explicitly pinned in the environment (resolve_reviewer's own rule).
                from doc_assistant.providers.llm import (
                    get_reviewer_client,
                    resolve_reviewer,
                    reviewer_available,
                )

                reviewer_provider, reviewer_model = resolve_reviewer(
                    pin.turn_provider, pin.turn_model
                )
                if reviewer_available(reviewer_provider):
                    try:
                        review = review_answer(
                            prov, get_reviewer_client(pin.turn_provider, pin.turn_model)
                        )
                        persist_review(
                            record_id,
                            review,
                            reviewer_kind=reviewer_kind(reviewer_provider),
                            model_name=reviewer_model,
                        )
                    except Exception as e:
                        log.warning("reviewer_failed", error=str(e))
                        review = ReviewResult(error=f"reviewer setup failed: {e}")
            provenance_block = _format_provenance_card(
                prov,
                signals,
                review=review,
                is_local=_is_local(pin.turn_provider, pin.turn_model),
                source_strip_rendered=pin.source_strip_rendered,
            )
        except Exception as e:
            # Never let provenance failure break the answer, but never let it pass unlogged.
            log.warning("provenance_capture_failed", error=str(e))
            provenance_block = f"\n\n_⚠ Provenance capture failed: {e}_"
        return _ProvenanceOutcome(
            record_id=record_id,
            provenance_block=provenance_block,
            review=review,
            prompt_version=prov_version,
        )

    def _handle_rag(
        self,
        session: Session,
        text: str,
        overrides: RagOverrides | None = None,
        scope_folder_ids: list[str] | None = None,
        *,
        concept_id: str | None = None,
        typed: str | None = None,
        stop: StopSignal | None = None,
    ) -> Iterator[TurnEvent]:
        """One RAG turn. ``text`` is the question; ``typed`` is what the person typed when it
        differs (a scoped command, A7b), kept as the record's ``original_query`` and shown as the
        export's question, while ``query`` and the history hold the question alone."""
        rag = self.rag
        history = session.history
        counter = session.counter
        user_question = text

        # --- ADR-011: snapshot the generation instrument for the whole turn. A live provider
        # switch (RAGPipeline.set_chat_model) can land mid-turn; the answer must stream on —
        # and every recorded label (model_name, usage, reviewer resolution) must name — the
        # SAME instrument, so read the trio once here and never through ``rag`` again. ---
        turn_llm = rag.llm
        turn_provider = rag.provider
        turn_model = rag.model

        # --- ADR-010: resolve effective per-turn knobs (None = locked default; never a
        # module-global assignment — request-scoped so concurrent turns can't leak). ---
        knobs = _resolve_turn_knobs(overrides)
        evidence_only = knobs.synthesis_mode == "human"

        # --- A7: the conversation's chat mode, read once for the turn; its framing builds the
        # answer prompt, and the turn's template hash is taken over what it actually used. A mode
        # that cannot be read falls back to the default rather than failing the turn. ---
        try:
            mode = chat_modes.conversation_mode(session.session_id)
        except Exception as e:
            log.warning("chat_mode_unreadable", error=str(e))
            mode = chat_modes.DEFAULT_MODE
        answer_prompt = mode.answer_prompt()

        # --- ADR-025 F2: resolve the retrieval scope ONCE for the turn. Membership lives in
        # SQLite and is editable at any moment, so the hash set is read here and then frozen —
        # the answer, the chip, and the provenance record all describe the same set. An unknown
        # or empty folder yields an empty scope and an honest zero-source turn; it never falls
        # back to the whole library (spec S3). ---
        scope, scope_view = _resolve_scope(scope_folder_ids, concept_id)

        pre_in, pre_out = counter.input_tokens, counter.output_tokens
        counter.claude_model = turn_model if turn_provider == "anthropic" else None
        pre_cost, pre_unpriced = counter.cost_usd, counter.unpriced_calls
        turn_start = time.monotonic()

        # --- A5 (docs/specs/context-handling.md): every call is fitted to the turn's window. ---
        window = context.window_for(turn_provider)
        reserve = _reply_reserve(turn_provider, turn_model)
        rewrite_fit: context.RewriteFit | None = None
        # Row 40: evidence only calls no model, so a follow-up is searched as typed.
        if history and not evidence_only:
            rewrite_fit = context.fit_history(
                history,
                fixed_tokens=context.estimate_tokens(
                    REWRITE_PROMPT.format(history="", question=user_question)
                ),
                window=window,
                reserve=reserve,
            )
        if rewrite_fit is not None and not rewrite_fit.skipped and rewrite_fit.messages:
            yield Step("Understanding context", "Reading the question", phase="reading")
            standalone = rag.rewrite(user_question, rewrite_fit.messages, counter=counter)
        else:
            standalone = user_question
        if stop is not None and stop.stopped:
            yield Result(self._stopped_before_answer(session, standalone, scope_view))
            return

        yield Step(
            "Searching documents",
            f"Searching for: {standalone}",
            phase="searching",
            scope_documents=scope_view.doc_count if scope_view is not None else None,
        )
        scored = rag.retrieve_with_scores(
            standalone,
            top_k=knobs.top_k,
            # Row 40: evidence only forces multi-query off, whatever its setting.
            use_multi_query=(
                False if evidence_only else (overrides.use_multi_query if overrides else None)
            ),
            scope=scope,
        )
        if stop is not None and stop.stopped:
            yield Result(self._stopped_before_answer(session, standalone, scope_view))
            return
        docs = [doc for doc, _ in scored]
        little = self._library_has_little(standalone, scored, scope)

        # A5: the answer call carries the best-ranked passages that fit; a passage it cannot carry
        # leaves the sources too, so the answer never cites what its model did not see.
        answer_fit: context.AnswerFit | None = None
        if scored and not evidence_only:
            answer_fit = context.fit_passages(
                docs,
                fixed_tokens=context.estimate_tokens(
                    answer_prompt.format(context="", question=standalone)
                ),
                window=window,
                reserve=reserve,
                fenced_tokens=lambda d, n: context.estimate_tokens(fence_passage(d, n)),
            )
            if answer_fit.passages_dropped or answer_fit.top_passage_clipped:
                scored = [(d, scored[i][1]) for i, d in enumerate(answer_fit.docs)]
                docs = list(answer_fit.docs)
        # After the fit: the documents named here are the ones the answer is written from.
        found_documents = _found_documents(scored)
        yield Step(
            "Searching documents",
            f"Found {len(scored)} relevant passages",
            phase="found",
            scope_documents=scope_view.doc_count if scope_view is not None else None,
            passages=len(scored),
            documents=found_documents,
            little=little,
        )
        # A8a: how many carried exchanges the rewrite call held, recorded beside A5's counts.
        carried = chat_setup.carried_held(
            session.carried_messages,
            len(history),
            rewrite_fit.history_used if rewrite_fit is not None and not rewrite_fit.skipped else 0,
        )
        context_record = (
            context.ContextRecord.of(
                window,
                rewrite_fit,
                answer_fit,
                carried,
                [asdict(d) for d in found_documents] if little else None,
            )
            if rewrite_fit is not None or answer_fit is not None
            else None
        )
        context_note = context.note(context_record) if context_record is not None else None

        # Feature 4c: a retrieved figure chunk (chunk_type='figure') carries the Figure
        # sidecar id — resolve its cropped PNG so a renderer can show it inline. Batch the
        # path lookup (one DB read for the turn).
        fig_ids = [
            fid
            for doc in docs
            if doc.metadata.get("chunk_type") == "figure"
            and (fid := doc.metadata.get("figure_id"))
        ]
        fig_paths = load_figure_image_paths(fig_ids) if fig_ids else {}

        sources = _build_source_views(scored, fig_paths)
        # ADR-027 D3: the always-on source-evaluation strip (per-source coverage/year + freshness);
        # markers_enabled= is U1b's per-turn override over the D2 answer-surface marker chips only.
        source_eval = self._attach_source_evaluation(
            sources, scored, markers_enabled=knobs.markers_enabled
        )
        retrieved_chunks = _build_retrieved_chunks(
            scored, reviewer_evidence_chars=knobs.reviewer_evidence_chars
        )

        # --- synthesis_mode=human (locked default or a per-turn override): evidence only;
        # skip the interpretation call ---
        if evidence_only:
            yield Result(
                self._human_result(
                    session,
                    user_question=user_question,
                    standalone=standalone,
                    scored=scored,
                    fig_paths=fig_paths,
                    sources=sources,
                    retrieved_chunks=retrieved_chunks,
                    turn_start=turn_start,
                    eff_top_k=knobs.top_k,
                    overrides_note=knobs.overrides_note,
                    scope=scope_view,
                    source_eval=source_eval,
                    markers_enabled=knobs.markers_enabled,
                    had_history=bool(history),
                    typed=typed,
                )
            )
            return

        # KI-74: nothing retrieved, so there is nothing to answer from and no model is asked.
        if not scored:
            yield Result(
                self._no_sources_result(
                    session,
                    user_question=user_question,
                    standalone=standalone,
                    turn_start=turn_start,
                    eff_top_k=knobs.top_k,
                    overrides_note=knobs.overrides_note,
                    scope=scope_view,
                    markers_enabled=knobs.markers_enabled,
                    typed=typed,
                )
            )
            return

        full_answer = ""
        pre_answer_in = counter.input_tokens
        for tok in rag.stream_answer(
            standalone, docs, counter=counter, llm=turn_llm, prompt=answer_prompt, stop=stop
        ):
            full_answer += tok
            yield Token(tok)
        # Read once: from here on the answer is either whole or stopped.
        stopped = stop is not None and stop.stopped
        if stopped and not full_answer.strip():
            yield Result(self._stopped_before_answer(session, standalone, scope_view))
            return
        if not stopped:
            # The answer has its last word, and the turn is not over: say what the wait is.
            yield Step("Checking claims", "Checking the claims", phase="checking")
        prompt_cut = (
            providers.prompt_cut_note(
                counter.input_tokens - pre_answer_in,
                len(
                    answer_prompt.format(context=format_docs_for_prompt(docs), question=standalone)
                ),
            )
            if providers.is_compatible(turn_provider) and not stopped
            else None
        )

        turn_in = counter.input_tokens - pre_in
        turn_out = counter.output_tokens - pre_out
        # Priced only on Claude: every other provider bills at rates Provenote does not know
        # (ADR-060), and so does a Claude model newer than its price list. The line then says who
        # bills instead of a guess.
        turn_cost = (
            counter.cost_usd - pre_cost
            if turn_provider == "anthropic" and counter.unpriced_calls == pre_unpriced
            else None
        )
        latency_ms = (time.monotonic() - turn_start) * 1000.0

        # --- Provenance capture + reviewer (sidecar; never blocks the answer — E1.2) ---
        embedding_model = get_active_model_name()
        model_name = getattr(turn_llm, "model", None) or getattr(turn_llm, "model_name", None)
        prov_out = self._capture_provenance_and_review(
            _ProvenanceInputs(
                standalone=standalone,
                original_query=_original_query(user_question, standalone, typed),
                full_answer=full_answer,
                retrieved_chunks=retrieved_chunks,
                model_name=model_name,
                embedding_model=embedding_model,
                top_k=knobs.top_k,
                # A call cut short never reports its tokens: not recorded, rather than zero.
                token_input=None if stopped else turn_in,
                token_output=None if stopped else turn_out,
                latency_ms=latency_ms,
                session_id=session.session_id,
                scope_view=scope_view,
                turn_provider=turn_provider,
                turn_model=turn_model,
                markers_enabled=knobs.markers_enabled,
                # The strip renders iff we have both a summary and sources to list (Turn.svelte's
                # own condition). When it does, it already shows the per-source relevance scores,
                # so the card drops its duplicate copy of them.
                source_strip_rendered=source_eval is not None and bool(sources),
                context=context_record.as_dict() if context_record is not None else None,
                template_hash=turn_template_hash(answer_prompt),
                chat_mode=mode.name,
                chat_mode_evaluated=mode.evaluated,
                stopped=stopped,
            )
        )
        record_id = prov_out.record_id
        review = prov_out.review
        provenance_block = (
            prov_out.provenance_block + knobs.overrides_note + _scope_note(scope_view)
        )

        sources_block = _sources_block(sources)
        usage_block = (
            ""
            if stopped
            else self._usage_block(
                full_answer,
                turn_in,
                turn_out,
                counter,
                provider=turn_provider,
                model=turn_model,
                turn_cost=turn_cost,
            )
        )

        # --- Chunk 2a: segment + eager-persist claims; surface flagged ones ---
        claim_review_block = ""
        flagged_claims: list[ClaimView] = []
        turn_claims: list[TurnClaim] = []
        if record_id is not None and not stopped:
            claim_review_block, flagged_claims, turn_claims = _build_claims_block(
                record_id, full_answer, retrieved_chunks
            )

        # Post-hoc citation audit — quiet unless the model cited badly (out-of-range
        # numbers or malformed forms the [n] parser silently drops). Surface, don't rewrite.
        citation = audit_citations(full_answer, len(docs))
        citation_block = (
            "" if citation.clean else f"\n\n---\n⚠ **Citation check:** {citation.note()}"
        )
        if prompt_cut is not None:  # ADR-060 choice 7: a server that read under half the prompt
            citation_block += f"\n\n---\n⚠ **Prompt cut?** {prompt_cut}"
        if context_note is not None:  # A5: what gave way to fit the window, from the record
            citation_block += f"\n\n---\n**Fitted to the window:** {context_note}"

        # --- Export: stash this turn + append the per-turn debug log event ---
        reviewer_summary = None
        if review is not None and not review.error:
            reviewer_summary = (
                f"faithfulness {review.faithfulness}/5 · citation {review.citation_density}/5 · "
                f"hedging {review.hedging_adequacy}/5"
            )
        self._append_export_turn(
            session,
            export.ExportTurn(
                question=typed or user_question,
                answer=full_answer,
                standalone_query=standalone,
                sources=_export_sources(scored, fig_paths),
                reviewer_summary=reviewer_summary,
                failure_tag=(review.failure_tag if review is not None else None),
                citation_note=citation.note(),
                token_input=None if stopped else turn_in,
                token_output=None if stopped else turn_out,
                latency_ms=latency_ms,
                model_name=model_name,
                embedding_model=embedding_model,
                record_id=record_id,
                stopped=stopped,
            ),
        )

        history.append({"role": "user", "content": user_question})
        history.append({"role": "assistant", "content": full_answer})

        yield Result(
            TurnResult(
                answer=full_answer,
                mode="ai",
                sources=sources,
                flagged_claims=flagged_claims,
                usage=UsageView(
                    turn_input=turn_in,
                    turn_output=turn_out,
                    session_total=counter.total(),
                    cost_usd=turn_cost,
                    is_local=_is_local(turn_provider, turn_model),
                    billing=_billing_chip(turn_provider, turn_model, priced=turn_cost is not None),
                ),
                standalone_query=standalone,
                record_id=record_id,
                provenance_card_md=provenance_block,
                claim_review_md=claim_review_block,
                sources_md=sources_block,
                usage_md=usage_block,
                citation_note_md=citation_block,
                scope=scope_view,
                source_eval=source_eval,
                # A link planted by a passage that addresses an AI is not a source's link.
                source_links=sourced_links(
                    doc.page_content for doc in docs if not addressed_to_ai(doc.page_content)
                ),
                claims=turn_claims,
                context=context_record.as_dict() if context_record is not None else None,
                chat_mode=mode.name,
                prompt_version=prov_out.prompt_version,
                stopped=stopped,
                only_citations=only_citations(full_answer),
            )
        )

    def _library_has_little(
        self,
        question: str,
        scored: list[tuple[Document, float]],
        scope: frozenset[str] | None,
    ) -> bool:
        """Whether the documents searched do not seem to cover ``question``, from the passages this
        turn already found (no second search). Only the firm outcome counts: *little* means the
        check cannot tell, and it is common on questions the library does answer. A check that
        fails costs its line, never the answer."""
        if not scored:
            return False  # the answer says so itself (`_no_sources_result`)
        try:
            verdict = in_library.judge(question, scored, self.rag.library_holds, scope=scope)
        except Exception as e:
            log.warning("in_library_check_failed", error=str(e))
            return False
        return verdict.outcome == "not_found"

    def _stopped_before_answer(
        self, session: Session, standalone: str, scope: ScopeView | None
    ) -> TurnResult:
        """A turn stopped before its first word: there is no answer, so nothing is recorded and a
        follow-up has nothing to remember."""
        return TurnResult(
            answer="",
            mode="ai",
            sources=[],
            flagged_claims=[],
            usage=UsageView(0, 0, session.counter.total(), None, _is_local(self.rag.provider)),
            standalone_query=standalone,
            record_id=None,
            provenance_card_md="",
            claim_review_md="",
            sources_md="",
            usage_md="",
            citation_note_md="",
            scope=scope,
            stopped=True,
        )

    def _human_result(
        self,
        session: Session,
        *,
        user_question: str,
        standalone: str,
        scored: list[tuple[Document, float]],
        fig_paths: dict[str, str],
        sources: list[SourceView],
        retrieved_chunks: list[RetrievedChunk],
        turn_start: float,
        eff_top_k: int = TOP_K,
        overrides_note: str = "",
        scope: ScopeView | None = None,
        source_eval: SourceEvalSummary | None = None,
        markers_enabled: bool | None = None,
        had_history: bool = False,
        typed: str | None = None,
    ) -> TurnResult:
        """``synthesis_mode=human`` (locked default or a per-turn ADR-010 override) —
        evidence only; no model call at all (row 40: no rewrite, no multi-query, no answer).
        Records provenance silently (no card shown), stashes the export turn, updates history.
        ``had_history``: the turn followed earlier ones, so the answer says it searched the
        question as typed."""
        human_answer = "(human synthesis mode — evidence only; no AI interpretation)"
        try:
            record_answer(
                query=standalone,
                original_query=_original_query(user_question, standalone, typed),
                answer=human_answer,
                retrieved_chunks=retrieved_chunks,
                embedding_model=get_active_model_name(),
                top_k=eff_top_k,
                use_parent_child=USE_PARENT_CHILD,
                latency_ms=(time.monotonic() - turn_start) * 1000.0,
                session_id=session.session_id,
                retrieval_scope=_scope_dict(scope),
                epistemics_markers_enabled=markers_enabled,
            )
        except Exception as e:  # provenance is a sidecar, never blocks, but never silently
            log.warning("evidence_record_failed", error=str(e))
        self._append_export_turn(
            session,
            export.ExportTurn(
                question=typed or user_question,
                answer=human_answer,
                standalone_query=standalone,
                sources=_export_sources(scored, fig_paths),
                embedding_model=get_active_model_name(),
            ),
        )
        session.history.append({"role": "user", "content": user_question})
        session.history.append({"role": "assistant", "content": "(human mode: evidence only)"})
        return TurnResult(
            route="evidence",
            answer=(
                "**Human synthesis mode.** Evidence only; the interpretation is yours.\n\n"
                + render_evidence_markdown(retrieved_chunks)
                + (f"\n\n{EVIDENCE_AS_TYPED_NOTE}" if had_history else "")
                + overrides_note
                # Human mode renders no provenance card, so the scope note rides the answer —
                # otherwise a scoped evidence-only turn would state its scope nowhere.
                + _scope_note(scope)
            ),
            mode="human",
            sources=sources,
            flagged_claims=[],
            usage=UsageView(0, 0, session.counter.total(), None, _is_local(self.rag.provider)),
            standalone_query=standalone,
            record_id=None,
            provenance_card_md="",
            claim_review_md="",
            sources_md="",
            usage_md="",
            citation_note_md="",
            scope=scope,
            source_eval=source_eval,
        )

    def _no_sources_result(
        self,
        session: Session,
        *,
        user_question: str,
        standalone: str,
        turn_start: float,
        eff_top_k: int,
        overrides_note: str,
        scope: ScopeView | None,
        markers_enabled: bool | None,
        typed: str | None = None,
    ) -> TurnResult:
        """A turn that retrieved nothing: an honest sentence, with no model asked to write it.

        Recorded like any turn, because the history sidebar is a read over those records. Kept out
        of ``session.history``: nothing was answered, so a follow-up has nothing to be rewritten
        against, and a second question at 0 documents must not need a model either.
        """
        answer = _no_sources_answer(
            scope, corpus_empty=scope is None and self.rag.chunk_count() == 0
        )
        try:
            record_answer(
                query=standalone,
                original_query=_original_query(user_question, standalone, typed),
                answer=answer,
                retrieved_chunks=[],
                embedding_model=get_active_model_name(),
                top_k=eff_top_k,
                use_parent_child=USE_PARENT_CHILD,
                latency_ms=(time.monotonic() - turn_start) * 1000.0,
                session_id=session.session_id,
                retrieval_scope=_scope_dict(scope),
                epistemics_markers_enabled=markers_enabled,
            )
        except Exception as e:  # provenance is a sidecar, never blocks, but never silently
            log.warning("no_sources_record_failed", error=str(e))
        self._append_export_turn(
            session,
            export.ExportTurn(
                question=typed or user_question,
                answer=answer,
                standalone_query=standalone,
                sources=[],
                embedding_model=get_active_model_name(),
            ),
        )
        return TurnResult(
            route="no_sources",
            answer=answer + overrides_note,
            mode="ai",
            sources=[],
            flagged_claims=[],
            # A real zero on any provider: this turn called nothing, so it is not "not reported".
            usage=UsageView(0, 0, session.counter.total(), 0.0, False),
            standalone_query=standalone,
            record_id=None,
            provenance_card_md="**Provenance.** Nothing was retrieved, so no model was asked.",
            claim_review_md="",
            sources_md="",
            usage_md="",
            citation_note_md="",
            scope=scope,
        )

    def _usage_block(
        self,
        full_answer: str,
        turn_in: int,
        turn_out: int,
        counter: TokenCounter,
        *,
        provider: str,
        model: str,
        turn_cost: float | None,
    ) -> str:
        reported = turn_in + turn_out
        if _is_local(provider, model):
            # Local models report no token usage to the LangChain callback, so the real
            # counts are zero — showing "0 tokens / $0.0000" reads as broken. Be honest:
            # no metered cost, with a rough output estimate from text. ``provider``/``model``
            # are the caller's turn snapshot (ADR-011) — never read live off ``self.rag``,
            # which a mid-turn switch may already have moved.
            est_out = max(0, len(full_answer) // 4)
            counts = (
                f"{turn_in:,} in + {turn_out:,} out tokens, as the server reported."
                if reported
                else f"provider reports no usage. (~{est_out:,} output tokens, estimated.)"
            )
            return (
                f"\n\n---\n**Local model** (`{provider}/{model}`): no metered token cost; {counts}"
            )
        if provider != "anthropic":
            # ADR-060: where the text went and who bills, never a price Provenote does not know.
            facts = providers.describe(provider, model)
            counts = (
                f"{turn_in:,} in + {turn_out:,} out tokens, as the server reported"
                if reported
                else "the server reported no token counts"
            )
            return (
                f"\n\n---\n"
                f"**{facts.route.short}.** {facts.billing.chip} (`{provider}/{model}`; "
                f"{counts}.)"
            )
        this_turn = (
            f"~${turn_cost:.4f}"
            if turn_cost is not None
            else f"Provenote does not know the price of {model}"
        )
        left_out = "; calls it has no price for are left out" if counter.unpriced_calls else ""
        return (
            f"\n\n---\n"
            f"**This turn:** {turn_in:,} in + {turn_out:,} out "
            f"= {reported:,} tokens ({this_turn})  \n"
            f"**Session total:** {counter.total():,} tokens "
            f"(~${counter.cost_usd:.4f} on Claude{left_out})"
        )

    def _append_export_turn(self, session: Session, turn: export.ExportTurn) -> None:
        """Stash a turn in the session transcript and append its event to the session log."""
        session.export_turns.append(turn)
        try:
            export.append_log_event(session.session_id, export.log_event(turn))
        except Exception as e:  # the log is a sidecar, never breaks a turn, but never silently
            log.warning("session_log_not_written", error=str(e))
