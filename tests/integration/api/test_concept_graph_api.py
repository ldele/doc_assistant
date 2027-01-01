"""Integration tests for the concept-graph read model (PR-G1 — ADR-017, feature-concept-graph.md).

Covers the loader (round-trip, absent, corrupt), the gap sidecar read, the staleness verdict, the
per-concept presence read, and the four routes (graph 200/404, presence, rebuild 202/409 + status).

Temp file-backed SQLite + a temp skeleton dir; no LLM, no network, no real build. The rebuild route
is driven through the ``rebuild_graph_fn`` seam (cpc §13) so no real 7s Node-A run is triggered.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant.db.models import (
    Base,
    Concept,
    ConceptAlias,
    ConceptPresenceRow,
    Document,
    GapRow,
)
from doc_assistant.db.session import session_scope
from doc_assistant.knowledge.concept_graph_view import (
    form_changes,
    load_concept_presence,
    load_graph_view,
)
from doc_assistant.knowledge.concept_skeleton import (
    Community,
    ConceptNode,
    ConceptSkeleton,
    SkeletonEdge,
    forms_fingerprints,
    load_skeleton,
    skeleton_to_dict,
)

_A = "11111111-1111-4111-8111-111111111111"
_B = "22222222-2222-4222-8222-222222222222"


class _FakeController:
    def chunk_count(self) -> int:
        return 0


def _skeleton() -> ConceptSkeleton:
    """A 2-node / 1-edge toy skeleton — the smallest thing with a real edge + community."""
    return ConceptSkeleton(
        nodes=(
            ConceptNode(id=_A, label="Embeddings", doc_ids=("d1", "d2"), degree=1, community=0),
            ConceptNode(id=_B, label="BM25", doc_ids=("d1",), degree=1, community=0),
        ),
        edges=(
            SkeletonEdge(
                source_concept_id=_A,
                target_concept_id=_B,
                provenance=frozenset({"cooccurrence", "similarity"}),
                weight=2.5,
                n_cooccurrence_chunks=4,
            ),
        ),
        communities=(Community(id=0, label="Embeddings", node_ids=(_A, _B), size=2),),
        meta={"graph_version": "cafef00d", "n_concepts": 2, "n_edges": 1},
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Temp DB + a temp skeleton dir, so nothing touches the real corpus."""
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", echo=False, future=True)
    Base.metadata.create_all(engine)
    orig_engine, orig_factory = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True, expire_on_commit=False
    )
    skel_dir = tmp_path / "skeleton"
    skel_dir.mkdir()
    monkeypatch.setattr("doc_assistant.config.CONCEPT_SKELETON_DIR", skel_dir)
    try:
        yield tmp_path
    finally:
        session_mod._engine = orig_engine
        session_mod._SessionLocal = orig_factory
        engine.dispose()


def _write_skeleton_json(env: Path, skeleton: ConceptSkeleton) -> None:
    (env / "skeleton" / "skeleton.json").write_text(
        json.dumps(skeleton_to_dict(skeleton)), encoding="utf-8"
    )


def _seed_concepts(*ids_labels: tuple[str, str]) -> None:
    with session_scope() as s:
        s.add_all(
            Concept(id=i, label=lab, source="manual", graph_include=True) for i, lab in ids_labels
        )


def _seed_documents(*document_ids: str) -> None:
    """The documents the toy skeleton cites. Staleness now compares against the live corpus too,
    so a skeleton whose `doc_ids` point at nothing is *correctly* stale — seeding them is what
    makes "not stale" mean what it says in the tests below."""
    with session_scope() as s:
        s.add_all(
            Document(
                id=i,
                filename=f"{i}.pdf",
                source_original=f"/tmp/{i}.pdf",
                doc_hash=i,
                format="pdf",
            )
            for i in document_ids
        )


def _seed_presence(concept_id: str, document_id: str, chunk_keys: list[str], n: int) -> None:
    """``concept_presence`` FKs both ``concepts.id`` and ``documents.id``, so the referents must
    exist first — the schema enforcing that is correct, not an obstacle to route around.

    The referent is committed in its **own** session: these models carry no ``relationship()``, so
    a single flush does not reliably order the parent insert before the child and the FK trips.
    """
    with session_scope() as s:
        s.add(
            Document(
                id=document_id,
                filename=f"{document_id}.pdf",
                source_original=f"/tmp/{document_id}.pdf",
                doc_hash=document_id,
                format="pdf",
            )
        )
    with session_scope() as s:
        s.add(
            ConceptPresenceRow(
                concept_id=concept_id,
                document_id=document_id,
                chunk_keys_json=json.dumps(chunk_keys),
                n_mentions=n,
                graph_version="cafef00d",
            )
        )


# ---------- load_skeleton ----------


def test_load_skeleton_round_trips(env: Path) -> None:
    """The loader is the exact inverse of the writer — the artifact survives a round-trip."""
    _write_skeleton_json(env, _skeleton())
    loaded = load_skeleton()
    assert loaded is not None
    assert skeleton_to_dict(loaded) == skeleton_to_dict(_skeleton())


def test_load_skeleton_absent_is_none_not_an_error(env: Path) -> None:
    """A fresh clone has no skeleton.json (it is gitignored + regenerable). That is the NORMAL
    first run, so the loader returns None rather than raising."""
    assert load_skeleton() is None


def test_load_skeleton_corrupt_raises(env: Path) -> None:
    """A present-but-unparseable artifact is NOT 'never built' — silently returning None would
    invite a rebuild that masks a real problem."""
    (env / "skeleton" / "skeleton.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable"):
        load_skeleton()


# ---------- the view + staleness ----------


def test_graph_view_none_when_never_built(env: Path) -> None:
    assert load_graph_view() is None


def test_graph_view_assembles_skeleton_gaps_and_staleness(env: Path) -> None:
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2")
    with session_scope() as s:
        s.add(
            GapRow(
                concept_id=_B,
                tier="t1",
                determinism="deterministic",
                kind="single_source",
                evidence_json=json.dumps(["d1"]),
                status="surfaced",
                graph_version="cafef00d",
            )
        )
    view = load_graph_view()
    assert view is not None
    assert len(view.skeleton.nodes) == 2
    assert len(view.gaps) == 1
    assert view.gaps[0].kind == "single_source"
    assert view.gaps[0].evidence.fact_ids == ("d1",)
    assert view.staleness.stale is False


def test_graph_view_empty_gap_sidecar_is_legitimate(env: Path) -> None:
    """A present skeleton with no gaps means build_gaps hasn't run (or found nothing) — not a
    broken graph."""
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    view = load_graph_view()
    assert view is not None
    assert view.gaps == ()


def test_staleness_fires_when_a_concept_was_curated_since_the_build(env: Path) -> None:
    """The load-bearing staleness case: the Manage-keywords view writes Concept rows live, so a
    new family makes the graph lag immediately."""
    _write_skeleton_json(env, _skeleton())
    _seed_concepts(
        (_A, "Embeddings"), (_B, "BM25"), ("33333333-3333-4333-8333-333333333333", "RAG")
    )
    view = load_graph_view()
    assert view is not None
    assert view.staleness.stale is True
    assert view.staleness.n_concepts_in_db == 3
    assert view.staleness.n_concepts_in_skeleton == 2
    assert view.staleness.added_labels == ("RAG",)
    assert view.staleness.removed_ids == ()


def test_staleness_fires_when_a_cited_document_is_no_longer_in_the_library(env: Path) -> None:
    """The third kind of staleness, and the one that reached users as a bare UUID.

    The other two watch the vocabulary, which the user edits constantly. This watches the corpus
    the graph was built *over*: a document whose identity moved (every pre-ADR-047 re-extraction
    minted a new id) leaves a reference nothing can resolve. Measured on the reference library the
    day this was added: **10 of 10** cited ids dead, across all 198 nodes — and the view rendered
    the id in the title slot because it had no way to know.
    """
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1")  # d2 is gone

    view = load_graph_view()
    assert view is not None
    assert view.staleness.stale is True
    assert view.staleness.missing_document_ids == ("d2",)
    # Coverage counts only what the library still holds: the dead id is staleness, not coverage
    # (ROADMAP 54 — this assertion said 2 until 2026-09-17, pinning the numerator bug).
    assert view.staleness.n_documents_in_skeleton == 1
    # The vocabulary is untouched — the two kinds must not be conflated.
    assert view.staleness.added_labels == () and view.staleness.removed_ids == ()


def test_a_document_added_since_the_build_is_not_staleness(env: Path) -> None:
    """Deliberately asymmetric with the vocabulary rule. A document the graph has not seen is true
    of every build the moment it finishes; a document it *cites* and cannot resolve is a broken
    reference. Only the second is worth telling the user about."""
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2", "d3-added-later")

    view = load_graph_view()
    assert view is not None
    assert view.staleness.missing_document_ids == ()
    assert view.staleness.stale is False


def test_the_view_reports_library_size_so_coverage_can_be_stated(env: Path) -> None:
    """Coverage, not a backlog. The graph holds documents that mention a concept in its
    vocabulary, so the documents it does *not* cite are largely ones a rebuild would not add —
    30 of 98 on the reference library, with 68 mentioning none of the 13 included concepts. The
    view therefore reports both sizes and lets the client state the fraction; it does not offer a
    count of "documents not yet in the graph", which would point at a button that changes nothing.
    """
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2", "uncited-1", "uncited-2", "uncited-3")

    view = load_graph_view()
    assert view is not None
    assert view.staleness.n_documents_in_skeleton == 2
    assert view.staleness.n_documents_in_library == 5
    # Uncited documents are not staleness — nothing is broken and nothing is pending.
    assert view.staleness.missing_document_ids == ()
    assert view.staleness.stale is False


def test_coverage_counts_over_the_library_the_user_sees(env: Path) -> None:
    """ROADMAP 54 / REVIEW 2026-09-16 C-5. Numerator and denominator are asserted against the
    library's own count, not against this file's fixture: the graph cites a deleted document and
    an archived one, and neither may count as coverage — the deleted one could push "covers N of
    M" to N >= M, which hides the line altogether."""
    from doc_assistant.library.documents import count_documents

    _write_skeleton_json(env, _skeleton())  # cites d1 and d2
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d2", "other")
    with session_scope() as s:
        s.get(Document, "d2").is_archived = True  # type: ignore[union-attr]
    # d1 was deleted; d2 is archived — resolvable, so not stale, but not shown either.

    view = load_graph_view()
    assert view is not None
    assert view.staleness.missing_document_ids == ("d1",)
    assert view.staleness.n_documents_in_library == count_documents() == 1
    assert view.staleness.n_documents_in_skeleton == 0
    assert view.staleness.n_documents_in_skeleton <= view.staleness.n_documents_in_library


def test_staleness_fires_when_a_concept_was_deleted_since_the_build(env: Path) -> None:
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"))  # _B deleted since
    view = load_graph_view()
    assert view is not None
    assert view.staleness.stale is True
    assert view.staleness.removed_ids == (_B,)


def _skeleton_with_forms(forms: dict[str, list[str]]) -> ConceptSkeleton:
    """The toy skeleton, as a build would record what each concept was counted through."""
    skeleton = _skeleton()
    labels = [(n.id, n.label) for n in skeleton.nodes]
    return dataclasses.replace(
        skeleton, meta={**skeleton.meta, "forms": forms_fingerprints(labels, forms, {})}
    )


def test_staleness_fires_when_a_form_was_marked_broad_since_the_build(env: Path) -> None:
    """ADR-054: the same concepts, counted through different forms. No node or edge shows it until
    the rebuild, so the view has to say which concepts it is behind on."""
    _write_skeleton_json(env, _skeleton_with_forms({_A: ["vectors"]}))
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2")
    with session_scope() as s:
        s.add(ConceptAlias(concept_id=_A, alias="vectors"))
    view = load_graph_view()
    assert view is not None
    assert (view.staleness.stale, view.staleness.forms_changed_ids) == (False, ())

    with session_scope() as s:
        s.execute(update(ConceptAlias).values(breadth="broad"))
    view = load_graph_view()
    assert view is not None
    assert (view.staleness.stale, view.staleness.forms_changed_ids) == (True, (_A,))
    assert view.staleness.added_labels == () and view.staleness.removed_ids == ()
    body = _client().get("/api/concepts/graph").json()
    assert body["staleness"]["forms_changed_ids"] == [_A]
    # This graph recorded a fingerprint and not the forms: the concept is named, the form is not.
    assert body["staleness"]["form_changes"] == []

    # Marking it exact is the reading an unmarked form already had: nothing changed.
    with session_scope() as s:
        s.execute(update(ConceptAlias).values(breadth="exact"))
    view = load_graph_view()
    assert view is not None
    assert (view.staleness.stale, view.staleness.forms_changed_ids) == (False, ())


def test_staleness_sees_a_form_added_and_a_rename(env: Path) -> None:
    _write_skeleton_json(env, _skeleton_with_forms({}))
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2")
    with session_scope() as s:
        s.add(ConceptAlias(concept_id=_A, alias="vectors"))
        s.execute(update(Concept).where(Concept.id == _B).values(label="Okapi BM25"))
    view = load_graph_view()
    assert view is not None
    assert view.staleness.forms_changed_ids == (_A, _B)


@pytest.mark.parametrize(
    ("built", "live", "expected"),
    [
        ({}, {"exact": ["cre line"]}, [("added", "cre line")]),
        ({}, {"broad": ["Cre line"]}, [("added_broad", "Cre line")]),
        ({"exact": ["cre line"]}, {}, [("removed", "cre line")]),
        ({"broad": ["cre line"]}, {}, [("removed", "cre line")]),
        ({"exact": ["cre line"]}, {"broad": ["cre line"]}, [("now_broad", "cre line")]),
        ({"broad": ["cre line"]}, {"exact": ["cre line"]}, [("now_exact", "cre line")]),
        ({}, {"name": "Cre recombinase"}, [("renamed", "Cre recombinase")]),
        # The old name kept as a form, or a form taken as the name: the rename tells it.
        (
            {},
            {"name": "Cre recombinase", "exact": ["cre"]},
            [("renamed", "Cre recombinase")],
        ),
        ({"exact": ["recombinase"]}, {"name": "recombinase"}, [("renamed", "recombinase")]),
        # The old name marked broad: its documents no longer count, which a rename does not say.
        (
            {},
            {"name": "recombinase", "broad": ["cre"]},
            [("renamed", "recombinase"), ("now_broad", "cre")],
        ),
        ({"exact": ["KD"]}, {"exact": ["kd ", "KD"]}, []),
    ],
)
def test_what_changed_about_a_concepts_forms(
    built: dict[str, object], live: dict[str, object], expected: list[tuple[str, str]]
) -> None:
    """KI-68: the notice names the form and what happened to it."""
    changes = form_changes({"name": "Cre", **built}, {"name": "Cre", **live})
    assert [(c.change, c.form) for c in changes] == expected


def test_the_view_says_when_the_gap_list_was_made_from_another_graph(env: Path) -> None:
    """ROADMAP 91: only the computed rows are compared. A suggestion keeps its old version across
    a rebuild by design, so it never makes the list look behind."""
    _write_skeleton_json(env, _skeleton())  # graph_version cafef00d
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2")

    def add(determinism: str, version: str) -> None:
        with session_scope() as s:
            s.add(
                GapRow(
                    concept_id=_B,
                    tier="t1",
                    determinism=determinism,
                    kind="single_source",
                    graph_version=version,
                )
            )

    add("stochastic", "older")
    add("deterministic", "cafef00d")
    body = _client().get("/api/concepts/graph").json()
    assert body["n_gaps_from_another_graph"] == 0
    add("deterministic", "older")
    body = _client().get("/api/concepts/graph").json()
    assert body["n_gaps_from_another_graph"] == 1
    assert body["staleness"]["stale"] is False  # the graph itself is current


def test_a_graph_built_before_forms_were_recorded_claims_no_change(env: Path) -> None:
    """Nothing to compare is not "changed": an older skeleton.json names no concept and is not
    called stale. It does say it has no record, so the view can offer the rebuild that starts
    one — otherwise a form marked on such a graph would show nothing and offer nothing."""
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2")
    with session_scope() as s:
        s.add(ConceptAlias(concept_id=_A, alias="vectors", breadth="broad"))
    view = load_graph_view()
    assert view is not None
    assert (view.staleness.stale, view.staleness.forms_changed_ids) == (False, ())
    assert view.staleness.forms_recorded is False
    assert _client().get("/api/concepts/graph").json()["staleness"]["forms_recorded"] is False

    _write_skeleton_json(env, _skeleton_with_forms({}))
    view = load_graph_view()
    assert view is not None and view.staleness.forms_recorded is True


# ---------- presence ----------


def test_concept_presence_returns_docs_and_chunk_keys(env: Path) -> None:
    _seed_concepts((_A, "Embeddings"))
    _seed_presence(_A, "d1", ["d1:p0", "d1:p3"], 7)
    rows = load_concept_presence(_A)
    assert len(rows) == 1
    assert rows[0].document_id == "d1"
    assert rows[0].chunk_keys == ("d1:p0", "d1:p3")
    assert rows[0].n_mentions == 7


def test_concept_presence_unknown_concept_is_empty(env: Path) -> None:
    assert load_concept_presence("nope") == []


# ---------- routes ----------


def _client(**kw: object) -> TestClient:
    return TestClient(create_app(controller=_FakeController(), **kw))  # type: ignore[arg-type]


def test_route_graph_200_shape(env: Path) -> None:
    _write_skeleton_json(env, _skeleton())
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2")
    r = _client().get("/api/concepts/graph")
    assert r.status_code == 200
    body = r.json()
    assert body["graph_version"] == "cafef00d"
    assert len(body["nodes"]) == 2
    assert len(body["edges"]) == 1
    assert len(body["communities"]) == 1
    assert body["staleness"]["stale"] is False
    # One id space: edge endpoints are concept UUIDs that resolve against node ids (KI-15).
    node_ids = {n["id"] for n in body["nodes"]}
    edge = body["edges"][0]
    assert {edge["source"], edge["target"]} <= node_ids
    assert edge["provenance"] == ["cooccurrence", "similarity"]
    assert edge["relation"] is None  # Node B never run — no stance on the wire


def test_route_graph_carries_the_written_form_beside_the_label(env: Path) -> None:
    """ADR-053 decision 3: a node the library writes in a case says how; the label stays stored."""
    skeleton = _skeleton()
    din = dataclasses.replace(skeleton.nodes[1], label="din", written="dIN")
    _write_skeleton_json(env, dataclasses.replace(skeleton, nodes=(skeleton.nodes[0], din)))
    _seed_concepts((_A, "Embeddings"), (_B, "din"))
    _seed_documents("d1", "d2")
    body = _client().get("/api/concepts/graph").json()
    by_id = {n["id"]: n for n in body["nodes"]}
    assert (by_id[_B]["label"], by_id[_B]["written"]) == ("din", "dIN")
    assert by_id[_A]["written"] is None


def test_route_graph_carries_the_broad_documents_beside_presence(env: Path) -> None:
    """ADR-054: a node says which documents only a broad form reaches, apart from `doc_ids`. A
    node with none answers with empty lists, so a client needs no null check."""
    skeleton = _skeleton()
    kd = dataclasses.replace(
        skeleton.nodes[1],
        label="knowledge distillation",
        broad_doc_ids=("d2",),
        broad_forms=("distillation",),
    )
    _write_skeleton_json(env, dataclasses.replace(skeleton, nodes=(skeleton.nodes[0], kd)))
    _seed_concepts((_A, "Embeddings"), (_B, "knowledge distillation"))
    _seed_documents("d1", "d2")
    by_id = {n["id"]: n for n in _client().get("/api/concepts/graph").json()["nodes"]}
    assert by_id[_B]["broad_doc_ids"] == ["d2"] and by_id[_B]["broad_forms"] == ["distillation"]
    assert by_id[_B]["doc_ids"] == ["d1"]  # presence is untouched by what sits beside it
    assert (by_id[_A]["broad_doc_ids"], by_id[_A]["broad_forms"]) == ([], [])


def test_route_graph_404_when_never_built(env: Path) -> None:
    """The empty state is a 404 with a rebuild hint — not a 500, and not a fake empty graph."""
    r = _client().get("/api/concepts/graph")
    assert r.status_code == 404
    assert "not built yet" in r.json()["detail"]


def test_route_presence(env: Path) -> None:
    _seed_concepts((_A, "Embeddings"))
    _seed_presence(_A, "d1", ["d1:p0"], 2)
    r = _client().get(f"/api/concepts/{_A}/presence")
    assert r.status_code == 200
    assert r.json() == [{"document_id": "d1", "chunk_keys": ["d1:p0"], "n_mentions": 2}]


def test_route_rebuild_202_and_status_reports_done(env: Path) -> None:
    """202 + poll, mirroring /api/ingest. The seam means no real Node-A build runs."""
    client = _client(rebuild_graph_fn=lambda: "newversion")
    r = client.post("/api/concepts/graph/rebuild")
    assert r.status_code == 202
    assert r.json()["state"] in {"running", "done"}
    # The worker is a daemon thread; poll the status route until it settles.
    for _ in range(200):
        body = client.get("/api/concepts/graph/rebuild/status").json()
        if body["state"] == "done":
            break
    assert body["state"] == "done"
    assert body["graph_version"] == "newversion"


def test_route_rebuild_reports_error_without_killing_the_thread(env: Path) -> None:
    def _boom() -> str:
        raise RuntimeError("node A exploded")

    client = _client(rebuild_graph_fn=_boom)
    assert client.post("/api/concepts/graph/rebuild").status_code == 202
    for _ in range(200):
        body = client.get("/api/concepts/graph/rebuild/status").json()
        if body["state"] == "error":
            break
    assert body["state"] == "error"
    assert "node A exploded" in body["message"]


def test_rebuild_refreshes_gaps_and_drops_stale_ones(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E0.3 / KI-21: the in-app rebuild chains ``build_gaps`` after the skeleton build, so
    ``load_graph_view`` never serves gaps computed against the previous skeleton. A stale
    deterministic gap and an orphaned stochastic gap (E0.2) are both cleared, and the served gap
    count equals a fresh recompute — no stale/orphan inflation. Fails today: the rebuild ran only
    ``build_concept_skeleton``, so both stale rows would survive."""
    from apps.api.main import _default_rebuild_graph

    from doc_assistant.knowledge import concept_skeleton as csm
    from doc_assistant.knowledge.concept_skeleton import load_skeleton
    from doc_assistant.knowledge.gaps import build_gaps, derive_min_degree

    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    with session_scope() as s:  # concept_presence FKs documents.id — the referent must exist
        s.add(
            Document(
                id="d1",
                filename="d1.pdf",
                source_original="/tmp/d1.pdf",
                doc_hash="d1",
                format="pdf",
            )
        )
    # Both concepts co-occur in two chunks of one document -> a real, deterministic skeleton edge
    # (no Chroma: the presence loader is stubbed).
    chunks = [
        ("d1:p0", "d1", "embeddings and bm25 are combined here"),
        ("d1:p1", "d1", "more on embeddings versus bm25 today"),
    ]
    monkeypatch.setattr(csm, "load_presence_inputs", lambda document_ids=None: chunks)
    monkeypatch.setattr(csm, "load_doc_graphs", lambda: ([], []))
    monkeypatch.setattr(csm, "load_doc_years", lambda: {})

    with session_scope() as s:
        s.add_all(
            [
                GapRow(  # a gap from a previous skeleton the rebuild must replace
                    concept_id="stale-ghost",
                    tier="t1",
                    determinism="deterministic",
                    kind="isolated",
                    status="surfaced",
                    graph_version="old",
                ),
                GapRow(  # a stochastic orphan (anchor not in the vocabulary) — E0.2 reaps it
                    concept_id="orphan-ghost",
                    tier="t2a",
                    determinism="stochastic",
                    kind="thin_area",
                    status="promoted",
                    graph_version="old",
                ),
            ]
        )

    _default_rebuild_graph()

    view = load_graph_view()
    assert view is not None
    skeleton = load_skeleton()
    assert skeleton is not None
    fresh = build_gaps(apply=False, min_degree=derive_min_degree(skeleton))
    assert len(view.gaps) == len(fresh.gaps)  # no stale/orphan inflation
    served = {g.concept_id for g in view.gaps}
    assert "stale-ghost" not in served  # deterministic rebuild replaced it
    assert "orphan-ghost" not in served  # reconcile chained into the rebuild


def test_route_rebuild_409_while_one_is_running(env: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def _slow() -> str:
        started.set()
        release.wait(timeout=5)
        return "v2"

    client = _client(rebuild_graph_fn=_slow)
    assert client.post("/api/concepts/graph/rebuild").status_code == 202
    assert started.wait(timeout=5)
    try:
        r = client.post("/api/concepts/graph/rebuild")
        assert r.status_code == 409
        assert "already running" in r.json()["detail"]
    finally:
        release.set()


# ---------- the gap list + triage routes (E5) ----------


def _seed_gap(concept_id: str, kind: str, *, determinism: str = "deterministic") -> None:
    with session_scope() as s:
        s.add(
            GapRow(
                concept_id=concept_id,
                tier="t1",
                determinism=determinism,
                kind=kind,
                evidence_json=json.dumps(["d1"]),
                status="surfaced",
                graph_version="cafef00d",
            )
        )


def test_gap_list_route_resolves_labels_and_status(env: Path) -> None:
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_gap(_B, "single_source")
    r = _client().get("/api/concepts/gaps")
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 1
    assert body[0]["concept_id"] == _B
    assert body[0]["label"] == "BM25"  # resolved server-side
    assert body[0]["kind"] == "single_source"
    assert body[0]["status"] == "surfaced"  # effective (no override yet)


def test_gap_list_route_carries_the_name_as_the_library_writes_it(env: Path) -> None:
    """ADR-054: the gap list shows `Cre` for the stored `cre`, through the same helper as the
    vocabulary search and Manage keywords. A concept without a cased written form shows its
    label."""
    from doc_assistant.db.models import ConceptWrittenForm

    _seed_concepts((_A, "cre"), (_B, "beta"))
    with session_scope() as s:
        s.add(ConceptWrittenForm(concept_id=_A, form="cre", written="Cre"))
        s.add(ConceptWrittenForm(concept_id=_B, form="beta", written="beta"))
    _seed_gap(_A, "single_source")
    _seed_gap(_B, "isolated")
    by_id = {g["concept_id"]: g for g in _client().get("/api/concepts/gaps").json()}
    assert (by_id[_A]["label"], by_id[_A]["written"]) == ("cre", "Cre")
    assert (by_id[_B]["label"], by_id[_B]["written"]) == ("beta", None)


def test_gap_list_route_empty_when_no_gaps_built(env: Path) -> None:
    # 0-doc / pre-build: an empty list, never a 404/500 (the honest degrade).
    r = _client().get("/api/concepts/gaps")
    assert r.status_code == 200
    assert r.json() == []


def test_triage_route_persists_and_reflects_in_the_list(env: Path) -> None:
    _seed_concepts((_B, "BM25"))
    _seed_gap(_B, "single_source")
    client = _client()

    r = client.post(
        "/api/concepts/gaps/triage",
        json={"concept_id": _B, "kind": "single_source", "status": "dismissed"},
    )
    assert r.status_code == 200 and r.json() == {"ok": True}
    # The list now serves the effective (overridden) status.
    item = client.get("/api/concepts/gaps").json()[0]
    assert item["status"] == "dismissed"

    # Reset clears the override → back to the detector's default.
    client.post(
        "/api/concepts/gaps/triage",
        json={"concept_id": _B, "kind": "single_source", "status": "surfaced"},
    )
    assert client.get("/api/concepts/gaps").json()[0]["status"] == "surfaced"


def test_triage_route_rejects_an_unknown_status(env: Path) -> None:
    r = _client().post(
        "/api/concepts/gaps/triage",
        json={"concept_id": _B, "kind": "single_source", "status": "bogus"},
    )
    assert r.status_code == 422  # the Literal enum rejects it at the wire boundary


def test_the_view_says_which_documents_the_graph_has_not_seen(env: Path) -> None:
    """Counted against what the build read, and not ``stale``: nothing on the graph is wrong."""
    _seed_concepts((_A, "Embeddings"), (_B, "BM25"))
    _seed_documents("d1", "d2", "d3")
    skeleton = _skeleton()

    def seen(documents_read: object) -> tuple[int, int, bool]:
        skeleton.meta["documents_read"] = documents_read
        _write_skeleton_json(env, skeleton)
        view = load_graph_view()
        assert view is not None and view.staleness.stale is False
        s = view.staleness
        return s.n_documents_added, s.n_documents_changed, s.documents_recorded

    assert seen({"d1": "d1", "d2": "d2", "d3": "d3"}) == (0, 0, True)
    assert seen({"d1": "d1", "d2": "an older reading"}) == (1, 1, True)
    assert seen({}) == (3, 0, True)  # built on an empty library
    assert seen(None) == (0, 0, False)  # built before this was recorded: nothing to compare
