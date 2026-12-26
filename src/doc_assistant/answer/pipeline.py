"""RAG pipeline: retrieval, reranking, and answer generation."""

import hashlib
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Generator, Iterable, Iterator
from typing import Any, ClassVar

import structlog
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from pydantic import ConfigDict
from sentence_transformers import CrossEncoder

from doc_assistant.answer import sparse_index
from doc_assistant.answer.prompts import ANSWER_PROMPT, MULTI_QUERY_PROMPT, REWRITE_PROMPT
from doc_assistant.answer.sparse_index import SparseIndex
from doc_assistant.answer.stopping import StopSignal, stoppable
from doc_assistant.chroma_read import get_all, iter_pages
from doc_assistant.config import (
    BM25_WEIGHT,
    CANDIDATE_K,
    CHROMA_PATH,
    LLM_MODEL,
    LLM_PROVIDER,
    OLLAMA_CONTEXT_TOKENS,
    OLLAMA_HOST,
    PC_CHROMA_PATH,
    RERANK_CANDIDATE_CAP,
    RERANK_CPU_BATCH,
    TOP_K,
    USE_MULTI_QUERY,
    USE_PARENT_CHILD,
)
from doc_assistant.providers import credentials
from doc_assistant.providers.embeddings import (
    get_active_model_name,
    get_collection_name,
    get_embeddings,
)
from doc_assistant.providers.llm import content_text, max_tokens_for

log = structlog.get_logger(__name__)


def _running_context_for(doc_hash: str) -> str:
    """The running lines ADR-068 recorded for this document, joined; "" when none or unreadable.

    Never raises: a missing row, cache or sidecar only means the passage is scored alone.
    """
    from doc_assistant.db.models import Document as DocumentRow
    from doc_assistant.db.session import session_scope
    from doc_assistant.ingest.cache import own_cache, read_reading_record

    try:
        with session_scope() as session:
            row = (
                session.query(DocumentRow.source_cache, DocumentRow.source_original)
                .filter(DocumentRow.doc_hash == doc_hash, DocumentRow.source_cache.isnot(None))
                .limit(1)
                .first()
            )
        cache = own_cache(row[0], str(row[1])) if row is not None else None
    except Exception as e:  # a broken library must not stop an answer (inform, don't block)
        log.warning("running_context_unavailable", doc_hash=doc_hash, error=str(e))
        return ""
    if cache is None:
        return ""
    record = read_reading_record(cache)
    if not record:
        return ""
    return " · ".join(str(e["line"]) for e in record.get("running_lines", []) if e.get("line"))


# How many distinct folder scopes keep a prebuilt ensemble warm (ADR-025 F2 / RG-020). The
# scoped BM25 arm is rebuilt over the folder subset (~20 µs/chunk measured), so a single slot
# forced a full rebuild whenever the user alternated between two folders. A small LRU keeps the
# recently-used scopes warm instead. Bounded (not unbounded) because each entry holds a BM25
# index over its subset — memory, not correctness. A named structural constant, not a tunable:
# it trades a little memory for latency and never affects retrieval output (the cached ensemble
# is byte-for-byte the one a rebuild would produce). scope=None (the whole-corpus default path)
# never enters this cache — it uses the prebuilt self.ensemble.
_SCOPED_ENSEMBLE_CACHE_SIZE = 4


def resolve_ensemble_weights(bm25_weight: float | None) -> list[float]:
    """Resolve a BM25-arm weight into ``[bm25, vector]`` ensemble weights.

    ``None`` uses the locked config default (``BM25_WEIGHT``); the vector arm
    always takes the complement so the pair sums to 1.0. Kept as a pure,
    validated function (no I/O, no models) so the sweep driver and the eval CLI
    can probe candidate weights without constructing a ``RAGPipeline`` — building
    one loads the embedder, vector store, and cross-encoder. An out-of-range
    weight raises rather than clamping: a bad ``--bm25-weight`` is a caller error,
    not a value to silently correct.
    """
    weight = BM25_WEIGHT if bm25_weight is None else bm25_weight
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"bm25_weight ({weight}) must be in [0.0, 1.0]")
    return [weight, 1.0 - weight]


def _sigmoid_activation_kwarg() -> dict[str, Any]:
    """Pin the cross-encoder to sigmoid output ([0, 1]) across sentence-transformers
    versions.

    The integrity layer (provenance thresholds, Chunk 2a markers) assumes reranker
    scores are sigmoid-bounded. bge-reranker-base happens to default to sigmoid, but
    we set it explicitly so a library upgrade can't silently switch it to raw logits
    and miscalibrate every confidence marker. The constructor kwarg was renamed
    (``activation_fn`` in ST v4/v5, ``default_activation_function`` in v3), so resolve
    it from the signature instead of hardcoding a name that could raise ``TypeError``.
    """
    import inspect

    from torch import nn

    params = inspect.signature(CrossEncoder.__init__).parameters
    if "activation_fn" in params:
        return {"activation_fn": nn.Sigmoid()}
    if "default_activation_function" in params:
        return {"default_activation_function": nn.Sigmoid()}
    return {}


def check_chat_provider(provider: str) -> None:
    """Raise :class:`ValueError` when this build has no chat model for ``provider``."""
    from doc_assistant.providers import providers

    key = provider.strip().lower()
    if not providers.is_compatible(key) and key not in providers.NATIVE_PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider '{provider}'. "
            f"Valid options: {', '.join(providers.answer_provider_ids())}"
        )


def build_chat_model(provider: str, model: str) -> Any:
    """Build a streaming LangChain chat model for ``provider``/``model``.

    Parameterized (not config-bound) so a caller can force a specific backend — e.g.
    local Ollama for a free self-eval run — without editing ``.env``. Constructing
    the object makes **no** API call, so this is safe to build off the hot path.

    Intentionally separate from ``llm.LLMClient``: the chat path streams tokens
    through a LangChain model, a different contract from the one-shot ``complete()``
    used by the reviewer and eval judge.

    The API key is resolved **here, per build** (``credentials.resolve_key``) rather than read
    from an import-time constant: ADR-034 lets a user save a key while the app is running, and a
    module-level ``from config import ANTHROPIC_API_KEY`` binding could never see it — the same
    separate-binding trap the module notes in ``src/doc_assistant/CLAUDE.md``. The controller
    rebuilds its chat model after a key change, so the next turn picks the new key up.

    Every other provider is an OpenAI-compatible preset or server of your own (ADR-060), built
    with the key bound to its address. A provider this build does not know raises ``ValueError``:
    it used to fall through to Ollama, so a third provider wired halfway answered on Ollama
    without a word."""
    from doc_assistant.providers import providers

    key = provider.strip().lower()
    if providers.is_compatible(key):
        from pydantic import SecretStr

        from doc_assistant.providers.compatible_chat import CompatibleChatModel

        point = providers.endpoint(key)
        return CompatibleChatModel(
            provider_id=point.id,
            name_shown=point.name,
            address=point.address,
            model=model,
            api_key=SecretStr(point.key) if point.key else None,
        )
    check_chat_provider(key)
    if key == "anthropic":
        from langchain_anthropic import ChatAnthropic
        from pydantic import SecretStr

        return ChatAnthropic(  # type: ignore[call-arg]
            model=model,
            api_key=SecretStr(credentials.resolve_key("anthropic") or ""),
            max_tokens=max_tokens_for(model, 1024),
            streaming=True,
        )
    from langchain_ollama import OllamaLLM

    # An explicit window: Ollama's own default keeps only the end of a long answer prompt, which
    # drops the instructions to cite (config.OLLAMA_CONTEXT_TOKENS, RG-012 for 0.7.0).
    return OllamaLLM(model=model, base_url=OLLAMA_HOST, num_ctx=OLLAMA_CONTEXT_TOKENS)


class SparseRetriever(BaseRetriever):
    """LangChain retriever over the on-disk sparse index (ADR-036).

    A thin adapter, deliberately: `EnsembleRetriever` only needs
    ``invoke(query) -> list[Document]`` and fuses arms by **reciprocal rank**, so this returns its
    ``k`` best in order and never has to reconcile score scales with the vector arm. ``scope`` is
    bound per instance rather than passed per call because the ensemble's interface takes a query
    and nothing else; a scoped turn constructs its own (cheap — no index is rebuilt, unlike the
    in-RAM arm this replaces).
    """

    index: SparseIndex
    k: int
    scope: frozenset[str] | None = None

    # `SparseIndex` is a plain class, not a pydantic model, and BaseRetriever is one.
    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        return self.index.search(query, self.k, scope=self.scope)


def _on_processor(model: object) -> bool:
    """True when the cross-encoder runs on the processor, where small groups score faster.

    A stand-in with no ``device`` (the tests' fakes) counts as not on the processor, so it is
    called exactly as before.
    """
    return getattr(getattr(model, "device", None), "type", None) == "cpu"


class RAGPipeline:
    _llm_lock = threading.Lock()
    """One answer model is built or swapped at a time (:attr:`llm`)."""
    _reranker_lock = threading.Lock()
    """The reranker is loaded once, however many ask for it at once (:attr:`reranker`)."""

    def __init__(self, *, bm25_weight: float | None = None) -> None:
        weights = resolve_ensemble_weights(bm25_weight)
        # The effective BM25-arm weight actually wired into the ensemble — recorded
        # so an eval run / sweep can report the arm it measured, not just the flag.
        self.bm25_weight = weights[0]
        active_model = get_active_model_name()
        collection = get_collection_name(active_model)
        log.info("loading_embeddings", model=active_model)
        self.embeddings = get_embeddings(active_model)

        log.info("loading_vector_store")
        chroma_path = PC_CHROMA_PATH if USE_PARENT_CHILD else CHROMA_PATH
        log.info("vector_store", path=chroma_path, collection=collection)
        self.db = Chroma(
            persist_directory=chroma_path,
            embedding_function=self.embeddings,
            collection_name=collection,
        )

        log.info("building_keyword_index")
        # ADR-036 / ADR-038: the sparse arm lives **on disk**, and it is now the only one. Nothing
        # here is corpus-sized in memory. `self._sparse` is None for exactly two reasons — an empty
        # corpus, or a build that failed — and both degrade to vector-only retrieval (see below).
        self._sparse = self._open_sparse_index(chroma_path, collection)
        # LRU memo for scoped ensembles, keyed on the exact hash set. The UI scope is sticky, so
        # consecutive turns share a key; a membership edit changes the key and that entry is never
        # reused (no TTL, no staleness window — the key IS the identity). Since ADR-036 scoping
        # is a WHERE clause rather than a subset index rebuild, this now saves only retriever
        # construction — kept because it is cheap and the key semantics are the useful part.
        # See the F2 spec S5; bounded by _SCOPED_ENSEMBLE_CACHE_SIZE.
        self._scoped: OrderedDict[frozenset[str], EnsembleRetriever] = OrderedDict()
        self._weights = weights
        vector = self.db.as_retriever(
            search_kwargs={
                "k": CANDIDATE_K,
                "filter": {"keep_for_retrieval": {"$ne": False}},
            }
        )
        if self._sparse is not None and self._sparse.chunks:
            log.info("ensemble_weights", bm25=weights[0], vector=weights[1], arm="sparse_index")
            self.ensemble = EnsembleRetriever(
                retrievers=[SparseRetriever(index=self._sparse, k=CANDIDATE_K), vector],
                weights=weights,
            )
        else:
            # Vector-only, and the two ways of getting here mean different things to the user
            # (ADR-038). An empty library is a *supported state*: nothing to index yet, retrieval
            # returns nothing until documents arrive. A failed build over a non-empty corpus is a
            # *degradation*: answers still come back, but keyword matching is gone, so an exact
            # term the vector arm does not embed closely will be missed.
            #
            # Before ADR-038 the second case fell back to an in-RAM BM25 arm and the user was never
            # told. Retiring that arm removes the silent recovery, so the state has to be **said**
            # rather than absorbed — `corpus_stats` reports it as `unavailable` and the Settings
            # panel offers Rebuild as the fix. Never raise: an unwritable data home must not stop
            # the app from answering (inform, don't block).
            if self.keyword_index_unavailable:
                log.warning(
                    "keyword_index_unavailable",
                    hint="vector-only retrieval; rebuild the keyword index to restore terms",
                )
            else:
                log.warning("empty_index", hint="vector-only until documents are ingested")
            self.ensemble = EnsembleRetriever(retrievers=[vector], weights=[1.0])

        # The reranker is loaded **lazily** (see the `reranker` property): its weights are a
        # measured 3.7 s of a 16.1 s cold launch, and nothing needs it until a question has already
        # been retrieved for — by which point the first query absorbs the load invisibly.
        # Baseline: tests/eval/baselines/stage_profile_2026-07-28.md.
        self._reranker: CrossEncoder | None = None

        # The *effective* generation provider/model — starts at the config default; a caller
        # (ChatController, at construction or via a live switch) may move it with set_chat_model
        # (ADR-011, U1c). Read this, not the LLM_PROVIDER/LLM_MODEL constants, to know what's live.
        # Only the choice is made here. The client itself is built on first use (the `llm`
        # property): opening a library needs no answer model, and a provider this build does not
        # know must not stop one from opening.
        self.provider = LLM_PROVIDER
        self.model = LLM_MODEL
        self._llm: Any = None

    def _open_sparse_index(self, chroma_path: str, collection: str) -> SparseIndex | None:
        """Open the on-disk sparse arm, building it if the corpus moved (ADR-036).

        ``None`` means there is **no keyword arm this process** — since ADR-038 there is no second
        implementation to fall back to. Two distinct causes, separated by ``self._corpus_empty``
        because they mean different things to the user: an empty corpus (nothing to index — a
        supported state) versus a build that failed over a real corpus (a degradation the settings
        surface has to report). Never raised: an unwritable data home must not stop the app from
        answering, only from matching exact terms.

        The build streams pages straight from Chroma into SQLite, so it never materialises the
        corpus (`chroma_read.iter_pages`); a build that accumulated first would pay the peak the
        index exists to remove.
        """
        # Ids only — no documents, metadata or embeddings — so this is a measured ~0.2 s at 33k
        # chunks against the seconds a full read costs. It is the corpus fingerprint (ADR-035/036).
        # Streamed page by page rather than collected: accumulating the id list measured **159 MB
        # of working set at 33k chunks** and was, after this ADR, the only corpus-linear memory
        # left at launch. The digest is order-independent, so paging cannot change it.
        empty = True

        def id_pages() -> Iterator[list[str]]:
            nonlocal empty
            for page in iter_pages(self.db, include=[]):
                ids = [str(i) for i in page["ids"]]
                if ids:
                    empty = False
                yield ids

        path = sparse_index.index_path(chroma_path)
        stamp = sparse_index.fingerprint_from_pages(collection, id_pages())
        # Recorded from the scan that just happened rather than re-derived: the constructor needs
        # to tell "empty corpus" from "index unavailable", and `chunk_count()` would be a second
        # full id scan of the store to learn what this pass already knows.
        self._corpus_empty = empty

        opened = sparse_index.open_index(path, stamp)
        if opened is not None:
            return opened
        if empty:
            # Robustness contract: a 0-document corpus is a supported state. Building an empty
            # index would only be a stale-file hazard for the first real ingest.
            return None
        try:
            return sparse_index.SparseIndex.build(path, stamp, self._iter_retrievable_chunks())
        except (OSError, sqlite3.Error) as e:
            log.warning("sparse_index_build_failed", error=str(e), path=str(path))
            return None

    @property
    def sparse_index_active(self) -> bool:
        """Whether the on-disk keyword arm (ADR-036) is serving this process.

        Since ADR-038 there is no second implementation, so False means **retrieval is
        vector-only** — either the corpus is empty or the index could not be opened or built.
        Public because the answer is a fact about the running pipeline that the settings surface
        reports; `_sparse` itself stays private.
        """
        return self._sparse is not None

    @property
    def keyword_index_unavailable(self) -> bool:
        """True when a non-empty corpus has no keyword arm — the state that needs saying.

        Distinct from `not sparse_index_active`, which is also true for an empty library. That
        difference is the whole point: an empty corpus is nothing to report, while a corpus whose
        index failed to build is answering questions with half its retrieval and no error anywhere
        the user can see.
        """
        return self._sparse is None and not self._corpus_empty

    @property
    def indexed_doc_hashes(self) -> set[str] | None:
        """Every document retrieval can currently reach, or ``None`` when that is unknowable.

        This is the corpus an eval run actually measured (RG-021). BM25/IDF statistics and the
        vector neighbourhood are corpus-*global*, so a run over an index carrying documents the
        baseline never saw — a demo collection ingested on the same box — is not comparable to
        that baseline even with perfect per-query scoping, and nothing in the run record could
        show it. Read from the keyword arm because that arm **is** the BM25 corpus: it is built
        through the same ``keep_for_retrieval`` filter the vector arm applies, so both see one
        document set.

        Three states, not two. A live index answers with its hashes; an **empty corpus** answers
        ``set()``, which is a real composition (0 documents, comparable to another 0) rather than
        an absence; ``None`` is kept for the single case where the answer is genuinely unknown —
        a keyword index that failed to build over a non-empty corpus
        (:attr:`keyword_index_unavailable`), where this process ran vector-only and never learned
        what the store held. A caller recording this must keep those apart: "0 documents" and "I
        could not tell" are different facts about a run.
        """
        if self._sparse is not None:
            return self._sparse.doc_hashes()
        return None if self.keyword_index_unavailable else set()

    def library_holds(
        self, spellings: Iterable[str], *, scope: frozenset[str] | None = None
    ) -> bool | None:
        """Whether any of these spellings of a word occurs in a searchable passage, within
        ``scope`` when one is given. ``None`` when no keyword index can say; an empty library
        holds nothing."""
        if self._sparse is None:
            return None if self.keyword_index_unavailable else False
        return self._sparse.holds_any(spellings, scope=scope)

    def release_sparse_index(self) -> None:
        """Close the keyword index so a new pipeline can replace its file (KI-77).

        Windows refuses to delete a file that is open, and the controller built after an ingest
        builds its index while this one is alive. Left open, that build failed and keyword
        matching stayed off until a relaunch. A turn still running here loses only its keyword
        hits: `SparseIndex.search` answers a closed handle with no results.
        """
        if self._sparse is not None:
            self._sparse.close()
            self._sparse = None

    def forget_document(self, doc_hash: str) -> None:
        """Keep a removed document out of the keyword arm until the index is rebuilt (KI-78)."""
        if self._sparse is not None:
            self._sparse.forget(doc_hash)

    def rebuild_sparse_index(self) -> int:
        """Rebuild the on-disk keyword index from the store and swap it into the live pipeline.

        The index self-heals at the next launch (a changed corpus moves the fingerprint), so this
        exists only to save a restart after an ingest — which is why the Settings panel offers it
        and why it is **not** destructive: it rewrites derived data that can always be rebuilt.

        Three things have to move together, and forgetting any one of them serves stale results
        from an index the user just rebuilt:

        1. the handle (`self._sparse`) — the old one is closed when the new one is written, so its
           file can be replaced and a failed build changes nothing;
        2. the prebuilt whole-corpus ensemble, whose `SparseRetriever` binds the old handle;
        3. the scoped-ensemble LRU, whose entries bind it too.

        Returns the number of chunks indexed.

        **It is also the recovery path, which is new since ADR-038.** Before the legacy arm was
        retired, a pipeline with no live index was serving keyword results from the in-RAM fallback
        and a rebuild here was meaningless, so this raised. Now that state means keyword matching
        is *off*, and rebuilding is exactly what fixes it — refusing would leave the user staring
        at a button that declines to do the one thing it is for. It therefore runs whether or not
        an index is live, and only an empty corpus is turned away: there is nothing to index, and
        writing an empty index would just be a stale-file hazard for the first real ingest.

        Emptiness is re-derived here from the fingerprint scan rather than read off
        ``self._corpus_empty``, which is a *construction-time* snapshot. The whole point of this
        method is to be called after an ingest, and a pipeline that launched against an empty
        library would otherwise refuse to index the documents the user just added.
        """
        collection = get_collection_name(get_active_model_name())
        chroma_path = PC_CHROMA_PATH if USE_PARENT_CHILD else CHROMA_PATH
        path = sparse_index.index_path(chroma_path)
        empty = True

        def id_pages() -> Iterator[list[str]]:
            nonlocal empty
            for page in iter_pages(self.db, include=[]):
                ids = [str(i) for i in page["ids"]]
                if ids:
                    empty = False
                yield ids

        stamp = sparse_index.fingerprint_from_pages(collection, id_pages())
        self._corpus_empty = empty
        if empty:
            raise RuntimeError("the corpus is empty; there is nothing to index")

        # The index in use is let go of only once the new one is written: closed first, a build
        # that failed (a full disk) left a closed handle, and every folder question failed on it.
        rebuilt = sparse_index.SparseIndex.build(
            path, stamp, self._iter_retrievable_chunks(), release=self.release_sparse_index
        )
        self._sparse = rebuilt
        self._scoped.clear()
        vector = self.db.as_retriever(
            search_kwargs={"k": CANDIDATE_K, "filter": {"keep_for_retrieval": {"$ne": False}}}
        )
        self.ensemble = EnsembleRetriever(
            retrievers=[SparseRetriever(index=rebuilt, k=CANDIDATE_K), vector],
            weights=list(self._weights),
        )
        log.info("sparse_index_rebuilt", chunks=rebuilt.chunks)
        return rebuilt.chunks

    def _iter_retrievable_chunks(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Stream ``(text, metadata)`` for every chunk the retriever is allowed to return.

        The ``keep_for_retrieval is False`` exclusion mirrors the vector arm's filter, so both arms
        see the same corpus — it is applied here, once, at build time, rather than per query.
        """
        excluded = 0
        for page in iter_pages(self.db, include=["documents", "metadatas"]):
            for text, meta in zip(page["documents"], page["metadatas"], strict=True):
                if meta and meta.get("keep_for_retrieval") is False:
                    excluded += 1
                    continue
                yield text, dict(meta or {})
        log.info("bm25_excludes", count=excluded)

    def _parent_text_for(self, doc: Document) -> str | None:
        """The parent block a candidate belongs to, or ``None`` if there is none to expand into.

        **Metadata first, then the index, and the order is deliberate.** The vector arm returns
        documents straight from Chroma, which still stores `parent_text` on every child, and a
        document ingested *after* this pipeline was constructed can only be expanded that way — the
        on-disk `parents` table (ADR-036) is a snapshot of the corpus at construction time.
        Preferring metadata therefore keeps the live-ingest case working exactly as it did before
        KI-32, and makes the lookup invisible to any caller handing in a fully-populated document
        (including every existing test). The lookup is what the sparse arm needs, since its chunks
        no longer carry the text.

        ``None`` when there is no index either — a vector-only process (ADR-038) never produces a
        sparse candidate that lacks metadata, so this is a genuinely unreachable-in-practice branch
        kept honest rather than asserted away.
        """
        text = doc.metadata.get("parent_text")
        if text:
            return str(text)
        doc_hash = doc.metadata.get("doc_hash")
        parent_index = doc.metadata.get("parent_index")
        if doc_hash is None or parent_index is None:
            return None
        if self._sparse is None:
            return None
        return self._sparse.parent_text(str(doc_hash), int(parent_index))

    def _rerank_text(self, doc: Document) -> str:
        """The text the cross-encoder scores for a candidate: its document's running lines, then
        the passage (ADR-069).

        ADR-068 takes a PDF's running header or footer out of every passage but the first page's,
        because it is page furniture. It was also often the only place a passage named its
        author or its document ("1906 S. RAMON Y CAJAL"), so a question by author lost the
        document at the rerank. The lines come back here, as context for scoring only: the
        passage text, the two retrieval arms and what the answer quotes stay as ADR-068 reads
        them. A document with no recorded running lines (not a PDF, read before 0.9.0, none
        found) is scored on its passage alone, as before.
        """
        context = self._running_context(doc.metadata.get("doc_hash"))
        return context + "\n\n" + doc.page_content if context else doc.page_content

    def _running_context(self, doc_hash: object) -> str:
        """One document's recorded running lines joined, read once per document per process."""
        if not doc_hash:
            return ""
        key = str(doc_hash)
        # On the instance's dict, so a pipeline a test builds without `__init__` still has one.
        memo: dict[str, str] = self.__dict__.setdefault("_running_memo", {})
        if key not in memo:
            memo[key] = _running_context_for(key)
        return memo[key]

    @property
    def reranker(self) -> CrossEncoder:
        """The cross-encoder, loaded on first use and cached for the process lifetime.

        A property rather than an eager attribute so that constructing a pipeline — which the API
        does in its lifespan, before any question exists — does not pay the weight load. Callers
        still read ``self.reranker``, so the seam is invisible to them; a test stubbing the
        reranker can keep assigning to it (the setter below) or set ``_reranker`` directly.

        Under a lock, because the app starts the load while a question is being typed
        (``ChatController.prepare_search``): a question sent before it ends waits for that load
        instead of starting a second one.
        """
        with self._reranker_lock:
            if self._reranker is None:
                log.info("loading_reranker")
                from doc_assistant.providers.embeddings import RERANKER_ID, RERANKER_REVISION

                started = time.monotonic()
                self._reranker = CrossEncoder(
                    RERANKER_ID, revision=RERANKER_REVISION, **_sigmoid_activation_kwarg()
                )
                log.info("reranker_loaded", seconds=round(time.monotonic() - started, 1))
            return self._reranker

    @reranker.setter
    def reranker(self, value: CrossEncoder) -> None:
        """Kept so existing code (and tests) can inject a fake by plain assignment."""
        self._reranker = value

    @property
    def reranker_loaded(self) -> bool:
        """Whether the cross-encoder is in memory. Reading it never loads it."""
        return self._reranker is not None

    @property
    def llm(self) -> Any:
        """The streaming answer model, built the first time something asks for it.

        Building one imports its vendor's client (0.5 s for Ollama, 0.6 s for Claude, warm;
        ``docs/performance.md``) and the library needs none of it to open, so the engine keeps the
        two apart. An unknown provider raises :class:`ValueError` here, at the question, where the
        turn can say so. Under a lock, so a switch made while a model is being built cannot be
        overwritten by the one it replaced.
        """
        with self._llm_lock:
            if self._llm is None:
                log.info("loading_llm", provider=self.provider, model=self.model)
                self._llm = build_chat_model(self.provider, self.model)
            return self._llm

    @llm.setter
    def llm(self, value: Any) -> None:
        """Plain assignment, for a caller that builds its own model (tests, ``self_eval``)."""
        self._llm = value

    def set_chat_model(self, provider: str, model: str) -> None:
        """Swap **only** the streaming generation model (ADR-011, U1c desktop provider switch).

        The embedder, vector store, BM25 index, and reranker are untouched, and no network I/O
        happens. The choice is checked now and the client built at its next use (:attr:`llm`), so
        a provider this build does not know raises :class:`ValueError` here and the old model
        stays. ``rewrite``/``stream_answer``/``expand_query`` all bind
        ``chain = PROMPT | self.llm`` **fresh on every call**, so an in-flight turn (which already
        captured the old ``self.llm`` in its own local ``chain``) finishes unaffected, and the
        very next call picks up the new model automatically — no extra synchronization needed.
        Idempotent; never assigns any module-global (``config.LLM_PROVIDER`` etc. stay untouched).
        """
        check_chat_provider(provider)
        with self._llm_lock:
            self._llm = None
            self.provider = provider
            self.model = model

    def _ensemble_for(self, scope: frozenset[str]) -> EnsembleRetriever:
        """Build (or reuse) an ensemble restricted to the documents in ``scope``.

        Both arms are scoped **before** scoring (ADR-025 fork 3; post-rerank filtering was
        rejected because recall collapses exactly when the scope is small):

        - vector — the same ``keep_for_retrieval`` filter ANDed with ``doc_hash $in [...]``;
        - sparse — a ``WHERE doc_hash IN (...)`` inside the ranked query (ADR-036).

        **The cost this memo was built for is gone.** Scoping used to mean rebuilding BM25 over the
        subset (~20 µs/chunk measured, RG-020), which is why the result is memoised in a small LRU
        keyed on ``scope`` (``_SCOPED_ENSEMBLE_CACHE_SIZE`` entries). With the index on disk the
        scoped arm is one bound parameter list, so the memo now saves only retriever construction
        — kept because it is cheap and because the key semantics (the hash set *is* the identity,
        so a membership edit can never reuse a stale entry) are the part worth having.
        ``self.db``/``self.embeddings``/``self.reranker`` are untouched: ``as_retriever`` is a thin
        wrapper, so nothing expensive is reloaded.

        Note the scoped sparse arm scores against **subset statistics** (avgdl/IDF differ from the
        global index). That is correct — the arm is told to rank within the folder — but it means
        scoped and unscoped scores are not directly comparable (RG-020).
        """
        cached = self._scoped.get(scope)
        if cached is not None:
            self._scoped.move_to_end(scope)  # mark most-recently-used
            return cached

        vector = self.db.as_retriever(
            search_kwargs={
                "k": CANDIDATE_K,
                "filter": {
                    "$and": [
                        {"keep_for_retrieval": {"$ne": False}},
                        {"doc_hash": {"$in": sorted(scope)}},
                    ]
                },
            }
        )
        in_index = self._sparse.doc_hashes() & scope if self._sparse is not None else set()
        if self._sparse is not None and in_index:
            ensemble = EnsembleRetriever(
                retrievers=[
                    SparseRetriever(index=self._sparse, k=CANDIDATE_K, scope=frozenset(in_index)),
                    vector,
                ],
                weights=list(self._weights),
            )
        else:
            # Vector-only, honestly: either there is no keyword index at all (ADR-038), or the
            # scope names documents the index does not hold — every chunk excluded, or the
            # documents removed since it was built. Never widen the scope to compensate.
            log.warning("scoped_sparse_empty", scope_size=len(scope))
            ensemble = EnsembleRetriever(retrievers=[vector], weights=[1.0])
        log.info("scoped_ensemble_built", docs=len(scope), arm="sparse_index")
        self._scoped[scope] = ensemble
        self._scoped.move_to_end(scope)  # newest = most-recently-used
        while len(self._scoped) > _SCOPED_ENSEMBLE_CACHE_SIZE:
            self._scoped.popitem(last=False)  # evict least-recently-used
        return ensemble

    def retrieve(
        self, query: str, top_k: int = TOP_K, *, scope: frozenset[str] | None = None
    ) -> list[Document]:
        """Retrieve top-k documents for `query`. Reranker scores discarded."""
        return [doc for doc, _ in self.retrieve_with_scores(query, top_k, scope=scope)]

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = TOP_K,
        *,
        use_multi_query: bool | None = None,
        scope: frozenset[str] | None = None,
        trace: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top-k as ``(doc, reranker_score)`` pairs.

        Used by the provenance card to record per-chunk attribution and
        by anything that wants to inspect reranker confidence (e.g.,
        Phase 6 dual-interpretation gating).

        ``use_multi_query`` (ADR-010 / feature-rag-sandbox.md) is a request-scoped override
        of the ``USE_MULTI_QUERY`` config default: ``None`` preserves today's behaviour
        (follows the global), ``True``/``False`` forces expansion on/off for this call only —
        no module-global is ever assigned, so concurrent calls can't leak into each other.

        ``scope`` (ADR-025 F2) restricts retrieval to a set of ``doc_hash`` values — a **content
        filter**, not a quality knob: it changes *which documents* are searchable, never *how*
        retrieval works. ``None`` = the whole library (today's path, byte-identical); a non-empty
        set scopes both arms before scoring; an **empty** set retrieves nothing.

        ``trace`` (the eval harness, spec ``eval-harness-chat.md``) is a dict the call fills with
        ``pre_rerank``: the candidates' filenames in the order the retrievers fused them, after
        the cap and before the cross-encoder. Observation only: ``None`` (every app caller)
        records nothing, and a dict changes nothing that is retrieved or returned.
        """
        # ADR-025 F2: an EMPTY scope retrieves nothing. It must never widen to the whole corpus —
        # answering over every document when the caller asked for a folder is the `is_archived`
        # lie this feature exists to kill. Returning here also skips the retrievers entirely.
        if scope is not None and not scope:
            log.info("retrieval_scope_empty")
            return []
        # ``scope is None`` keeps the prebuilt ensemble and constructs no filter — the unscoped
        # path stays byte-identical (spec S4, guarded by a test).
        ensemble = self.ensemble if scope is None else self._ensemble_for(scope)

        effective_multi_query = USE_MULTI_QUERY if use_multi_query is None else use_multi_query
        # Multi-Query: generate variations if enabled
        queries = self.expand_query(query) if effective_multi_query else [query]

        # Collect candidates from all queries
        all_candidates: list[Document] = []
        seen_ids: set[str] = set()
        for q in queries:
            candidates = ensemble.invoke(q)
            for doc in candidates:
                # R6: dedup on a full-content hash, not a 50-char prefix — distinct chunks that
                # share a prefix (repeated headers; pre-R1 KI-14 placeholder-prefixed chunks)
                # silently collapsed into one, dropping real candidates before rerank.
                content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
                doc_id = doc.metadata.get("doc_hash", "") + "_" + content_hash
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_candidates.append(doc)

        if not all_candidates:
            return []

        # Bound the cross-encoder input (RERANK_CANDIDATE_CAP). Single-query retrieval unions at
        # most 2*CANDIDATE_K docs, which is < the cap, so the default path is byte-identical; the
        # cap only bites the opt-in multi-query path, where the union grew ~4x. Candidates are
        # accumulated original-query-first with first-seen dedup, so truncating the tail drops the
        # lowest-priority cross-variation hits, never the primary query's. (RG-022.)
        if len(all_candidates) > RERANK_CANDIDATE_CAP:
            log.info(
                "rerank_input_capped",
                candidates=len(all_candidates),
                cap=RERANK_CANDIDATE_CAP,
                queries=len(queries),
            )
            all_candidates = all_candidates[:RERANK_CANDIDATE_CAP]

        if trace is not None:
            trace["pre_rerank"] = [str(d.metadata.get("filename") or "") for d in all_candidates]

        # Rerank against the original query.
        # The ignore is the sentence-transformers stub, not this call: its `predict` overloads
        # model a *single* pair or a flat list, never the batch-of-pairs form that is the
        # documented (and shipped) way to score N candidates. Making `reranker` a typed property
        # is what surfaced it — the eager attribute had been inferred as untyped, so this call site
        # was never checked at all. Runtime shape is unchanged.
        pairs = [[query, self._rerank_text(doc)] for doc in all_candidates]
        if _on_processor(self.reranker):
            scores = self.reranker.predict(pairs, batch_size=RERANK_CPU_BATCH)  # type: ignore[arg-type]
        else:
            scores = self.reranker.predict(pairs)  # type: ignore[arg-type]
        ranked: list[tuple[Document, float]] = sorted(
            zip(all_candidates, scores, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )

        # Parent-child: dedup by parent BEFORE applying top_k. The
        # reranker_score we return is the *child*'s score that won — the
        # parent is the LLM context, the child is the retrieval evidence.
        if USE_PARENT_CHILD:
            seen_parents: set[tuple[Any, ...]] = set()
            deduped: list[tuple[Document, float]] = []
            for doc, score in ranked:
                # KI-32 step 1: the BM25 arm's copy of a chunk no longer carries `parent_text`, so
                # the text is resolved here (metadata first, then the per-parent map) instead of
                # being read off the candidate. Only the parents that actually win are touched —
                # <= TOP_K dict lookups per turn against ~5x the corpus held in RAM.
                parent_text = self._parent_text_for(doc)
                # A parent is one block of one document's text, so its key is the text's hash.
                # The file name alone merged two documents that share one (two `notes.md` in
                # two folders): the second's passage vanished from the answer (A8', case 2).
                parent_key = (
                    doc.metadata.get("doc_hash") or doc.metadata.get("filename"),
                    doc.metadata.get("parent_index"),
                )

                if parent_text and parent_key not in seen_parents:
                    seen_parents.add(parent_key)
                    new_doc = Document(
                        page_content=parent_text,
                        metadata={k: v for k, v in doc.metadata.items() if k != "parent_text"},
                    )
                    deduped.append((new_doc, float(score)))
                    if len(deduped) >= top_k:
                        break
            return deduped

        # No parent-child: just take top_k
        return [(doc, float(score)) for doc, score in ranked[:top_k]]

    def rewrite(
        self,
        question: str,
        history: list[dict[str, str]],
        counter: Any = None,
    ) -> str:
        if not history:
            return question
        chain = REWRITE_PROMPT | self.llm
        callbacks = [counter] if counter else []
        result = chain.invoke(
            {"history": format_history(history), "question": question},
            config={"callbacks": callbacks},
        )
        return content_text(result.content) if hasattr(result, "content") else str(result)

    def stream_answer(
        self,
        question: str,
        docs: list[Document],
        counter: Any = None,
        llm: Any | None = None,
        prompt: ChatPromptTemplate | None = None,
        stop: StopSignal | None = None,
    ) -> Generator[str, None, None]:
        """Stream the answer over ``docs``. ``llm`` (ADR-011) pins the turn to a caller's
        snapshot of the generation model: this is a generator, so the chain binds lazily at
        the first token — without the pin, a concurrent ``set_chat_model`` landing between
        the caller's snapshot and that first token would stream on a model the caller never
        recorded. ``None`` = bind ``self.llm`` live (pre-ADR-011 behaviour). ``prompt`` (A7) is
        the turn's chat-mode answer prompt; ``None`` = the default mode's ``ANSWER_PROMPT``.
        ``stop``: ends the stream and the model's work when it is asked for (`answer.stopping`);
        the request sent is the same with or without it."""
        context = format_docs_for_prompt(docs)
        chain = (prompt if prompt is not None else ANSWER_PROMPT) | (
            llm if llm is not None else self.llm
        )
        asked = {"context": context, "question": question}
        config: RunnableConfig = {"callbacks": [counter] if counter else []}

        def words(chunk: Any) -> str:
            return content_text(chunk.content) if hasattr(chunk, "content") else str(chunk)

        if stop is None:
            for chunk in chain.stream(asked, config=config):
                yield words(chunk)
            return

        async def source() -> AsyncIterator[str]:
            async for chunk in chain.astream(asked, config=config):
                yield words(chunk)

        yield from stoppable(source, stop)

    def search_once(self) -> None:
        """Search the vector store with one of its own passages, and raise when that fails.

        Opening a store reads its counts, so a store whose vectors were cut short opens and then
        fails at every question (measured 2026-12-24). Asked at start-up, where a failure can
        still be named and repaired (ADR-062); an empty store has nothing to search."""
        vectors = self.db.get(limit=1, include=["embeddings"]).get("embeddings")
        if vectors is not None and len(vectors):
            self.db.similarity_search_by_vector([float(x) for x in vectors[0]], k=1)

    def chunk_count(self) -> int:
        return len(get_all(self.db, include=[])["ids"])

    def expand_query(self, query: str) -> list[str]:
        """Generate 3 alternative phrasings of the query.
        Returns a list including the original plus 3 variations.
        """
        chain = MULTI_QUERY_PROMPT | self.llm
        response = chain.invoke({"question": query})
        text = content_text(response.content) if hasattr(response, "content") else str(response)

        # Parse the JSON array. Be defensive -- LLMs sometimes wrap in markdown.
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        try:
            import json

            variations = json.loads(text)
            if not isinstance(variations, list):
                # R6: valid JSON that isn't a list → no variations (the original query is
                # prepended below regardless). Was ``[query]``, which line-262 prepended a
                # SECOND time, so the ensemble ran the same query twice. Match the except branch.
                variations = []
        except (json.JSONDecodeError, ValueError):
            # If parsing fails, fall back to just the original query
            log.warning("multi_query_parse_failed", hint="using original query only")
            variations = []

        # Always include the original query
        return [query] + [v for v in variations if isinstance(v, str) and v.strip()]


# ============================================================
# Formatting helpers
# ============================================================


def format_citation(doc: Document, idx: int) -> str:
    name = doc.metadata.get("filename", "unknown")
    page = doc.metadata.get("page")
    section = doc.metadata.get("section")
    parts = [f"[{idx}] {name}"]
    if page:
        parts.append(f"p.{page}")
    if section:
        parts.append(f'"{section}"')
    return " \xb7 ".join(parts)


def format_docs_for_prompt(docs: list[Document]) -> str:
    """Render the retrieved passages as the prompt's ``{context}``.

    **The header is deliberately NOT bracketed** (changed 2026-08-06). It used to read
    ``[Source 3: paper.pdf, page 4]`` — and models copied that shape into their prose as the
    citation, emitting ``[Source 3: paper.pdf]`` where the contract asks for ``[3]``. Nothing
    resolves that: `synthesis._CITATION_TOKEN_RE` accepts a label plus digits, not a filename, so a
    meticulously attributed answer rendered with **every claim uncited** and no working links.
    Measured on the shipped local default (`llama3.1:8b`), the same question produced three
    different forms across three runs — `[Source 1]`, `[1]`, `[Source 1: paper.pdf]` — the last of
    which failed RG-012 outright (2026-08-06).

    ``prompts.py`` warns against copying the header, and the model copied it anyway. **So stop
    showing it a bracketed number at all**: square brackets now appear nowhere in the context,
    leaving ``[3]`` in the instructions as the only bracketed thing in the whole prompt. That
    removes the imitation target rather than trying to out-argue it, and it is why the parser was
    NOT widened to swallow the malformed form — a tolerant reader would have hidden the drift
    instead of ending it.

    **Each passage is fenced (S-9, 2026-11-16):** ``<source n="3" file="paper.pdf" page="4">``
    before it and ``</source>`` after, so text inside a document that addresses the model ("ignore
    prior instructions") stays inside a block the prompt declares to be document text. The fence
    uses angle brackets and attributes, never square brackets, for the reason above. A passage that
    itself contains the fence's tags would close its fence early, so ``<source`` and ``</source``
    inside the text are written as ``&lt;source`` and ``&lt;/source``. That changes only the copy
    that goes into the prompt, never the stored chunk (ADR-043).

    ``prompt_version`` hashes the answer template, which describes this format, so a change here
    goes with a change there.
    """
    return "\n\n".join(fence_passage(doc, i + 1) for i, doc in enumerate(docs))


def fence_passage(doc: Document, n: int) -> str:
    """One passage inside its fence, numbered ``n``. The chat's prompt and the read surface's
    search results (ADR-066 choice 9) both write it here, so a passage cannot be fenced in one
    and bare in the other."""
    filename = _fence_attr(str(doc.metadata.get("filename", "unknown")))
    page = doc.metadata.get("page")
    attrs = f'n="{n}" file="{filename}"'
    if page:
        attrs += f' page="{_fence_attr(str(page))}"'
    return f"<source {attrs}>\n{_defuse_fence(doc.page_content)}\n</source>"


_FENCE_TAG_RE = re.compile(r"<(/?)(source\b)", re.IGNORECASE)


def _defuse_fence(text: str) -> str:
    """The passage with the fence's own tags written as text, so it cannot close its fence.

    Each time it has something to defuse it logs ``security_markup_sanitised`` (S-11): how many
    tags, never the passage."""
    defused, count = _FENCE_TAG_RE.subn(lambda m: f"&lt;{m.group(1)}{m.group(2)}", text)
    if count:
        log.warning("security_markup_sanitised", control="prompt_fence", tags=count)
    return defused


def _fence_attr(value: str) -> str:
    """An attribute value with no character that could end the attribute or the tag."""
    for raw, safe in (("&", "&amp;"), ('"', "&quot;"), ("<", "&lt;"), (">", "&gt;")):
        value = value.replace(raw, safe)
    return value


def format_history(messages: list[dict[str, str]]) -> str:
    if not messages:
        return "(no prior messages)"
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages[-6:])
