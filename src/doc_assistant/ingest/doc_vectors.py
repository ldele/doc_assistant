"""Doc-level vector enrichment (Phase 4, close-out).

Reads chunk embeddings from the baseline Chroma store, mean-pools per
document to a single L2-normalised vector, then computes directed top-K
cosine-similarity edges above a score threshold.

The pipeline is intentionally split:

    Chroma -> (doc_id, chunk_vec), one at a time
            -> compute_doc_vectors -> {doc_id: doc_vec}
            -> compute_similarity_edges -> [SimilarityEdge, ...]
            -> caller persists rows (scripts/compute_doc_vectors.py)

Design notes
------------
* Pure-numpy core. No DB writes. Keeps the module testable without
  Chroma or SQLite.
* Edges are stored directed. The cosine relation is symmetric, but the
  top-K trim makes the persisted edge set asymmetric and gives a stable
  "most similar to A" UX. Consumers wanting symmetric edges can union
  the two directions.
* `embedding_model` is tagged on every persisted edge so future
  Phase 5 / Feature 1 swaps don't collide with existing rows.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import structlog
from sqlalchemy import select

from doc_assistant.chroma_read import iter_pages
from doc_assistant.config import CHROMA_PATH
from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope
from doc_assistant.providers.embeddings import get_active_model_name, get_collection_name

log = structlog.get_logger(__name__)


# ============================================================
# Constants
# ============================================================

# Persisted tag for `DocSimilarity.embedding_model` rows. Defaults to the
# active model's registry key; PR 1 wrote the literal HF id ("bge-base-en-v1.5"),
# so existing rows under that tag stay queryable via the kwarg on
# `library.similar_docs(embedding_model=...)`.
EMBEDDING_MODEL_NAME = get_active_model_name()
DEFAULT_TOP_K = 10
DEFAULT_THRESHOLD = 0.5


# ============================================================
# Dataclasses
# ============================================================


@dataclass
class SimilarityEdge:
    """A directed similarity edge between two documents."""

    source_doc_id: str
    target_doc_id: str
    score: float


# ============================================================
# Pure-numpy core
# ============================================================


class _RunningMean:
    """The mean of a document's chunk vectors, L2-normalised, added one vector at a time.

    Sums in float32 in the order given, which is what ``np.mean(axis=0)`` does over the stacked
    vectors, so the result is the same to the last bit without holding them (KI-18)."""

    def __init__(self, first: np.ndarray) -> None:
        self._total = np.array(first, dtype=np.float32)
        if self._total.ndim != 1:
            raise ValueError(f"expected one vector per chunk, got shape {self._total.shape}")
        self._count = 1

    def add(self, vector: np.ndarray) -> None:
        self._total += np.asarray(vector, dtype=np.float32)
        self._count += 1

    def normalised(self) -> np.ndarray:
        """A 1-D float32 array of length one.

        BGE chunk embeddings are pre-normalised, but the arithmetic mean is not. Re-normalising
        lets downstream cosine similarity be computed via dot product. A zero-norm mean
        (degenerate) is returned as-is."""
        mean = self._total / self._count
        norm = float(np.linalg.norm(mean))
        return np.asarray(mean if norm == 0.0 else mean / norm, dtype=np.float32)


def compute_doc_vectors(
    chunk_embeddings: Iterable[tuple[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """One mean-pooled vector per document from ``(doc_id, chunk_vector)`` pairs, in the order the
    documents first appear. A document's chunks may come in any order."""
    means: dict[str, _RunningMean] = {}
    for doc_id, vector in chunk_embeddings:
        if doc_id in means:
            means[doc_id].add(vector)
        else:
            means[doc_id] = _RunningMean(vector)
    return {doc_id: mean.normalised() for doc_id, mean in means.items()}


def compute_similarity_edges(
    doc_vectors: dict[str, np.ndarray],
    *,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[SimilarityEdge]:
    """Directed top-K cosine-similarity edges per source above ``threshold``.

    With N docs this is O(N^2) in memory and similarity and O(N^2 log N) in sort
    (measured to 10,000 documents: docs/performance.md, section 3). Comparing block by
    block would hold less at once, but a matrix product split another way may round the
    last digit of a score differently, so the stored edges would change.
    """
    if len(doc_vectors) < 2:
        return []

    doc_ids = list(doc_vectors.keys())
    matrix = np.stack([doc_vectors[d] for d in doc_ids]).astype(np.float32)
    sims = matrix @ matrix.T
    np.fill_diagonal(sims, -1.0)

    edges: list[SimilarityEdge] = []
    for i, source in enumerate(doc_ids):
        row = sims[i]
        order = np.argsort(-row)
        for j in order[:top_k]:
            score = float(row[j])
            if score < threshold:
                break
            edges.append(
                SimilarityEdge(
                    source_doc_id=source,
                    target_doc_id=doc_ids[j],
                    score=score,
                )
            )
    return edges


# ============================================================
# Chroma adapter — kept thin so the core stays testable
# ============================================================


def _hash_to_doc_id_map() -> dict[str, str]:
    """Return a {doc_hash: Document.id} mapping for all non-archived docs."""
    with session_scope() as session:
        rows = session.execute(
            select(Document.doc_hash, Document.id).where(Document.is_archived.is_(False))
        ).all()
        return {h: did for h, did in rows}


def load_chunk_embeddings() -> Iterator[tuple[str, np.ndarray]]:
    """Every chunk embedding in the baseline Chroma store, with its Document.id.

    One page of the store in memory at a time (KI-18).

    Prefers the explicit ``document_id`` chunk metadata when present;
    falls back to resolving ``doc_hash`` through the SQLite store for
    chunks that pre-date the metadata field. Chunks that resolve to
    neither are dropped with a warning — and so are chunks whose
    ``document_id`` names no library document: a vector left behind by a
    removed document would otherwise reach ``doc_similarities`` and fail
    its foreign key, rolling back the whole edge set (2026-09-18, one
    stale chunk from a deleted test document).
    """
    try:
        import chromadb
    except ImportError as e:  # pragma: no cover - dep present in dev env
        raise RuntimeError("chromadb is required to read embeddings") from e

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection_name = get_collection_name()
    try:
        coll = client.get_collection(collection_name)
    except Exception:
        log.warning(
            "collection_missing",
            collection=collection_name,
            path=CHROMA_PATH,
            hint="run ingest first",
        )
        return

    hash_to_id = _hash_to_doc_id_map()
    with session_scope() as session:
        known_ids = {str(i) for i in session.execute(select(Document.id)).scalars()}
    found_any = False
    dropped_no_id = 0
    dropped_unknown: dict[str, int] = {}

    for page in iter_pages(coll, include=["embeddings", "metadatas"]):
        raw = page.get("embeddings")
        embeddings = raw if raw is not None else []
        metadatas = page.get("metadatas") or []
        # Loud, not `strict=False`: the two once came back at different lengths and the surplus was
        # dropped without a word, so edges rested on the first 5,000 chunks (KI-31).
        if len(embeddings) != len(metadatas):
            raise RuntimeError(
                f"embeddings/metadatas length mismatch reading {collection_name}: "
                f"{len(embeddings)} vs {len(metadatas)} — the paged read dropped rows"
            )
        for vec, meta in zip(embeddings, metadatas, strict=True):
            found_any = True
            meta = meta or {}
            doc_id_raw = meta.get("document_id")
            doc_id: str | None = str(doc_id_raw) if doc_id_raw else None
            if not doc_id:
                doc_hash_raw = meta.get("doc_hash")
                if doc_hash_raw:
                    doc_id = hash_to_id.get(str(doc_hash_raw))
            if not doc_id:
                dropped_no_id += 1
                continue
            if doc_id not in known_ids:
                dropped_unknown[doc_id] = dropped_unknown.get(doc_id, 0) + 1
                continue
            yield doc_id, np.asarray(vec, dtype=np.float32)

    if not found_any:
        log.warning("collection_no_embeddings")
    if dropped_no_id:
        log.warning("dropped_chunks_no_doc_id", count=dropped_no_id)
    if dropped_unknown:
        log.warning(
            "dropped_chunks_unknown_document",
            documents=len(dropped_unknown),
            chunks=sum(dropped_unknown.values()),
            document_ids=sorted(dropped_unknown),
        )
