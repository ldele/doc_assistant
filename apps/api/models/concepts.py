"""Concept-graph wire models (PR-G1 — ADR-017 / docs/specs/feature-concept-graph.md).

The read model for one render of the graph view — nodes, edges, Louvain communities, detected
gaps and the staleness report — plus the gap-list surface (E5) and its triage body.

Wire id space: concept **UUIDs** everywhere — `ConceptGraphNodePayload.id`,
`ConceptGraphEdgePayload.source`/`target`, `GapPayload.concept_id` and
`ConceptCommunityPayload.node_ids` are all `Concept.id`. `label` rides **only** on the node;
the client joins by id. Mixing ids and labels across this boundary is the bug that caused
KI-15, so the one id space is a contract, not a convention.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from doc_assistant.knowledge.concept_graph_view import (
        GapListItem,
        GraphStaleness,
        GraphView,
    )
    from doc_assistant.knowledge.concept_skeleton import (
        Community,
        ConceptNode,
        ConceptPresence,
        SkeletonEdge,
    )
    from doc_assistant.knowledge.gaps import Gap


class ReferenceMentionsPayload(BaseModel):
    """How often one document's reference list names a concept (ROADMAP 95)."""

    document_id: str
    n_mentions: int


class ConceptGraphNodePayload(BaseModel):
    """One concept node. `degree` and `community` are precomputed layout signal.

    `written` is how the library writes the label when it writes it in a case (`dIN`, `Cre`) —
    derived at build time, shown instead of `label`, never a rewrite of it (ADR-053 decision 3).
    `None` for a lower-case written form, or a skeleton built before written forms existed.

    `doc_ids` is presence: the documents an **exact** form occurs in (ADR-054). `broad_doc_ids`
    are the documents only a form the user marked *broad* reaches, and `broad_forms` names those
    forms. A client shows them beside the document count and never adds them to it.

    `reference_mentions` are the documents whose reference list names the concept, `doc_ids` or
    not. A cited title is not the document's own text: shown apart, never added in."""

    id: str
    label: str
    doc_ids: list[str]
    degree: int
    community: int
    written: str | None = None
    broad_doc_ids: list[str] = []
    broad_forms: list[str] = []
    reference_mentions: list[ReferenceMentionsPayload] = []

    @classmethod
    def from_node(cls, n: ConceptNode) -> ConceptGraphNodePayload:
        return cls(
            id=n.id,
            label=n.label,
            doc_ids=list(n.doc_ids),
            degree=n.degree,
            community=n.community,
            written=n.written,
            broad_doc_ids=list(n.broad_doc_ids),
            broad_forms=list(n.broad_forms),
            reference_mentions=[
                ReferenceMentionsPayload(document_id=doc, n_mentions=count)
                for doc, count in n.reference_mentions
            ],
        )


class ConceptGraphEdgePayload(BaseModel):
    """An undirected concept-concept edge, typed by its provenance set.

    `relation` is the Node-B annotation: set on an edge once that pass has run (it has, on most
    edges of the working library), `None` otherwise. It is experimental (KI-33) — a renderer
    must not imply agreement/disagreement from it.
    """

    source: str
    target: str
    provenance: list[str]
    weight: float
    n_cooccurrence_chunks: int
    relation: str | None = None

    @classmethod
    def from_edge(cls, e: SkeletonEdge) -> ConceptGraphEdgePayload:
        return cls(
            source=e.source_concept_id,
            target=e.target_concept_id,
            provenance=sorted(e.provenance),
            weight=e.weight,
            n_cooccurrence_chunks=e.n_cooccurrence_chunks,
            relation=e.relation,
        )


class ConceptCommunityPayload(BaseModel):
    """A Louvain community. `id` is POSITIONAL, not identity — it renumbers when the
    vocabulary changes, so a client must never persist a preference against it."""

    id: int
    label: str
    node_ids: list[str]
    size: int

    @classmethod
    def from_community(cls, c: Community) -> ConceptCommunityPayload:
        return cls(id=c.id, label=c.label, node_ids=list(c.node_ids), size=c.size)


class GapPayload(BaseModel):
    """One detected corpus gap (ADR-004), anchored to a concept.

    `rating` is `None` for every deterministic gap (a raw graph fact carries no confidence).
    `status` is the row's own value; per ADR-017 C1 a user's triage lives in its own override
    sidecar (deterministic rows are delete-and-replace), so it is not yet resolved here.
    """

    concept_id: str
    tier: str
    determinism: str
    kind: str
    fact_ids: list[str]
    rating: float | None = None
    status: str

    @classmethod
    def from_gap(cls, g: Gap) -> GapPayload:
        return cls(
            concept_id=g.concept_id,
            tier=g.tier,
            determinism=g.determinism,
            kind=g.kind,
            fact_ids=list(g.evidence.fact_ids),
            rating=g.rating,
            status=g.status,
        )


class GapListItemPayload(BaseModel):
    """One gap for the first-class gap-list surface (ROADMAP E5) — a gap with its concept `label`
    resolved server-side and the **effective** `status` (a user triage override wins; ADR-017 C1).
    Distinct from `GapPayload`, which rides in the graph payload and joins labels by node id.
    `written` is the label as the library writes it when it writes it in a case — shown instead of
    `label` (ADR-054)."""

    concept_id: str
    label: str
    written: str | None = None
    kind: str
    tier: str
    determinism: str
    fact_ids: list[str]
    rating: float | None
    status: str  # effective: surfaced | promoted | dismissed

    @classmethod
    def from_item(cls, item: GapListItem) -> GapListItemPayload:
        g = item.gap
        return cls(
            concept_id=g.concept_id,
            label=item.label,
            written=item.written,
            kind=g.kind,
            tier=g.tier,
            determinism=g.determinism,
            fact_ids=list(g.evidence.fact_ids),
            rating=g.rating,
            status=g.status,
        )


class GapTriageRequest(BaseModel):
    """POST body to triage one gap (ADR-017 C1, E5). `status` is the user's verdict; `surfaced`
    resets it to the detector's default (deletes the override). Keyed on `(concept_id, kind)` — the
    stable identity that survives the deterministic gaps' delete-and-rebuild."""

    concept_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    status: Literal["surfaced", "promoted", "dismissed"]


class FormChangePayload(BaseModel):
    """One change to a concept's name or forms since the build (KI-68). `form` is the form, or for
    `renamed` the concept's name now (the node keeps the one the graph was built with)."""

    change: Literal["renamed", "added", "added_broad", "removed", "now_broad", "now_exact"]
    form: str


class ConceptFormChangesPayload(BaseModel):
    """What changed about one concept's forms since the build."""

    concept_id: str
    changes: list[FormChangePayload]


class GraphStalenessPayload(BaseModel):
    """How far the built graph has drifted from the live vocabulary.

    The skeleton is a build artifact and the Manage-keywords view writes `Concept` rows live,
    so drift is structural, not a defect: the UI reports it and offers a rebuild.
    """

    stale: bool
    n_concepts_in_db: int
    n_concepts_in_skeleton: int
    added_labels: list[str]
    removed_ids: list[str]
    #: Documents the graph cites that the library can no longer resolve — the corpus half of
    #: staleness, as opposed to the vocabulary half above.
    missing_document_ids: list[str] = []
    n_documents_in_skeleton: int = 0
    #: The library's size, so the client can state coverage rather than guess at it.
    n_documents_in_library: int = 0
    #: Concepts whose name or forms changed since the build (ADR-054) — their counts are the old
    #: forms' counts until a rebuild.
    forms_changed_ids: list[str] = []
    #: False for a graph built before forms were recorded: it cannot tell whether they changed.
    forms_recorded: bool = True
    #: What changed about each of `forms_changed_ids`; a graph built before the forms themselves
    #: were recorded names the concept there and has no entry here.
    form_changes: list[ConceptFormChangesPayload] = []
    #: False for a graph built when a mention in a reference list still counted as presence.
    reference_lists_apart: bool = True
    #: False for a graph that counted only the forms given; a rebuild counts every form (ADR-059).
    every_form_counted: bool = True
    n_documents_added: int = 0
    n_documents_changed: int = 0
    documents_recorded: bool = True

    @classmethod
    def from_staleness(cls, s: GraphStaleness) -> GraphStalenessPayload:
        return cls(
            stale=s.stale,
            n_concepts_in_db=s.n_concepts_in_db,
            n_concepts_in_skeleton=s.n_concepts_in_skeleton,
            added_labels=list(s.added_labels),
            removed_ids=list(s.removed_ids),
            missing_document_ids=list(s.missing_document_ids),
            n_documents_in_skeleton=s.n_documents_in_skeleton,
            n_documents_in_library=s.n_documents_in_library,
            forms_changed_ids=list(s.forms_changed_ids),
            forms_recorded=s.forms_recorded,
            form_changes=[
                ConceptFormChangesPayload(
                    concept_id=cid,
                    changes=[FormChangePayload(change=c.change, form=c.form) for c in changes],
                )
                for cid, changes in s.form_changes
            ],
            reference_lists_apart=s.reference_lists_apart,
            every_form_counted=s.every_form_counted,
            n_documents_added=s.n_documents_added,
            n_documents_changed=s.n_documents_changed,
            documents_recorded=s.documents_recorded,
        )


class ConceptGraphPayload(BaseModel):
    """The whole read model for one render of the concept-graph view.

    `n_gaps_from_another_graph`: computed gaps made from another graph than this one (ROADMAP 91);
    above 0 the client says the gap list is behind. Suggested gaps are never counted."""

    graph_version: str
    nodes: list[ConceptGraphNodePayload]
    edges: list[ConceptGraphEdgePayload]
    communities: list[ConceptCommunityPayload]
    gaps: list[GapPayload]
    staleness: GraphStalenessPayload
    n_gaps_from_another_graph: int = 0

    @classmethod
    def from_view(cls, v: GraphView) -> ConceptGraphPayload:
        return cls(
            graph_version=str(v.skeleton.meta.get("graph_version", "")),
            nodes=[ConceptGraphNodePayload.from_node(n) for n in v.skeleton.nodes],
            edges=[ConceptGraphEdgePayload.from_edge(e) for e in v.skeleton.edges],
            communities=[
                ConceptCommunityPayload.from_community(c) for c in v.skeleton.communities
            ],
            gaps=[GapPayload.from_gap(g) for g in v.gaps],
            staleness=GraphStalenessPayload.from_staleness(v.staleness),
            n_gaps_from_another_graph=v.n_gaps_from_another_graph,
        )


class ConceptPresencePayload(BaseModel):
    """Where one concept appears in one document.

    `chunk_keys` are ADR-4 composite `"{document_id}:p{parent_index}"` — the navigation
    payload that takes the ego view from a concept down to the chunks that mention it.
    """

    document_id: str
    chunk_keys: list[str]
    n_mentions: int

    @classmethod
    def from_presence(cls, p: ConceptPresence) -> ConceptPresencePayload:
        return cls(
            document_id=p.document_id,
            chunk_keys=list(p.chunk_keys),
            n_mentions=p.n_mentions,
        )
