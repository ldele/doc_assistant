"""Taxonomy read model (ADR-028 increment 2a) — the field forest + coverage a UI renders.

Read-only assembly over the curated taxonomy (`concept_hierarchy` + `document_field`): the
domain-node forest, each field's directly-attached concepts/documents, and the **set-semantics
rollup** (ADR-028 D6) — a field's coverage is the *distinct* set of concepts/documents for which it
is an ancestor (itself or any narrower descendant), deduped by id. No fractional counts, no forced
primary parent.

Pure read (own `session_scope`), zero-LLM, zero-network. The write seam is `knowledge/taxonomy.py`;
the HTTP shell is `apps/api/routers/taxonomy.py`. Currently every rollup is 0 (nothing is attached
yet — the honest zero-state), which is a legitimate value, not a missing artifact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import networkx as nx
from sqlalchemy import func, select, tuple_
from sqlalchemy.orm import Session, aliased

from doc_assistant.db.models import Concept, ConceptHierarchy, Document, DocumentField
from doc_assistant.db.session import session_scope
from doc_assistant.knowledge.taxonomy import load_taxonomy, presence_nodes, unplaced_concepts
from doc_assistant.knowledge.written_forms import shown_labels


@dataclass(frozen=True)
class TaxonomyField:
    """One field node (a ``kind="domain"`` concept) with its structure + coverage counts.

    The ``*_direct``/``*_rollup`` counts are **origin-inclusive**: an auto-proposed link (ADR-028
    D8) is genuinely attached, pending review, so hiding it would under-report what the tree shows.
    The ``*_proposed`` counts break out the machine-proposed share of the *direct* members so a
    consumer can subtract; a rollup-level breakdown is deliberately not built until something
    consumes it — the coverage-based gap detectors, which stay gated behind RG-015 and should
    require curated links precisely because auto-propose precision is unmeasured.
    """

    id: str
    label: str
    parent_ids: tuple[str, ...]  # broader fields (this ``--in_field-->`` them)
    child_ids: tuple[str, ...]  # narrower fields (they ``--in_field-->`` this)
    n_concepts_direct: int  # concepts attached straight to this field
    n_documents_direct: int  # documents attached straight to this field
    n_concepts_rollup: int  # distinct concepts under this field or any narrower descendant
    n_documents_rollup: int  # distinct documents under this field or any narrower descendant
    n_concepts_proposed: int = 0  # of n_concepts_direct, how many are origin="proposed"
    n_documents_proposed: int = 0  # of n_documents_direct, how many are origin="proposed"


@dataclass(frozen=True)
class TaxonomyView:
    """The whole field forest + corpus-level totals."""

    fields: tuple[TaxonomyField, ...]
    roots: tuple[str, ...]  # field ids with no broader (in_field) parent — the divisions
    #: The header's three numbers, each counted over the set it describes (ROADMAP 54). Concepts
    #: are the **graph vocabulary** — what the Attach picker offers and auto-propose places — not
    #: every keyword family: at 357 families and 13 graph concepts the old count said "344 not yet
    #: placed", a number no button in the app could change.
    n_concepts_total: int  # graph concepts (kind="concept", graph_include)
    n_documents_total: int  # documents the library shows (non-archived) — the denominator
    n_unassigned_concepts: int  # graph concepts with no in_field edge yet = auto-propose's input


@dataclass(frozen=True)
class FieldMember:
    """One directly-attached member of a field: a concept or a document, plus its link origin.

    ``origin`` is ``"curated"`` (a user edit or the seed) or ``"proposed"`` (ADR-028 D8 auto-fill
    awaiting accept-or-delete). It travels to the UI so a machine guess is never presented as the
    user's own placement. ``written`` is a concept's label as the library writes it when it writes
    it in a case — shown instead of ``label`` (ADR-054); always ``None`` for a document.
    """

    id: str
    label: str
    origin: str
    written: str | None = None


@dataclass(frozen=True)
class FieldDetail:
    """One field's directly-attached members (for a drill-in), plus its rollup counts."""

    id: str
    label: str
    concepts: tuple[FieldMember, ...]  # direct concept members
    documents: tuple[FieldMember, ...]  # direct document members (title-or-filename as label)
    n_concepts_rollup: int
    n_documents_rollup: int


def _kind(graph: nx.DiGraph, node: str) -> str:
    kind = graph.nodes[node].get("kind")
    return str(kind) if kind is not None else ""


def _field_doc_map(session) -> dict[str, dict[str, str]]:  # type: ignore[no-untyped-def]
    """field_id -> {directly-attached document id: link origin} (from ``document_field``)."""
    out: dict[str, dict[str, str]] = {}
    for concept_id, document_id, origin in session.execute(
        select(DocumentField.concept_id, DocumentField.document_id, DocumentField.origin)
    ).all():
        out.setdefault(concept_id, {})[document_id] = origin
    return out


def load_taxonomy_view() -> TaxonomyView:
    """Assemble the field forest with direct + rolled-up concept/document coverage."""
    with session_scope() as session:
        graph = load_taxonomy(session)
        field_docs = _field_doc_map(session)
        n_documents_total = int(
            session.execute(
                select(func.count()).select_from(Document).where(Document.is_archived.is_(False))
            ).scalar_one()
        )
        n_graph_concepts = sum(1 for c in presence_nodes(session) if c.graph_include)
        n_unplaced = len(unplaced_concepts(session))

    domains = [n for n in graph.nodes if _kind(graph, n) == "domain"]

    # in_field-only view for the field↔field structure (parents/children) and root detection.
    in_field = nx.DiGraph()
    in_field.add_nodes_from(graph.nodes(data=True))
    for src, tgt, data in graph.edges(data=True):
        if data.get("type") == "in_field":
            in_field.add_edge(src, tgt)

    def direct_concepts(field: str) -> dict[str, str]:
        # concepts C with C --in_field--> field (C is a predecessor of `field` in in_field),
        # mapped to the link's origin so the proposed share is countable (ADR-028 D8).
        return {
            p: str(graph.edges[p, field].get("origin", "curated"))
            for p in in_field.predecessors(field)
            if _kind(graph, p) == "concept"
        }

    fields: list[TaxonomyField] = []
    roots: list[str] = []
    for field in domains:
        parents = tuple(
            sorted(s for s in in_field.successors(field) if _kind(graph, s) == "domain")
        )
        children = tuple(
            sorted(p for p in in_field.predecessors(field) if _kind(graph, p) == "domain")
        )
        if not parents:
            roots.append(field)

        # Rollup: ancestors(field) in the FULL hierarchy graph = every node that can reach `field`
        # (its narrower descendants + their concepts) — set-union, deduped by id (ADR-028 D6).
        under = nx.ancestors(graph, field) | {field}
        concepts_rollup = {n for n in under if _kind(graph, n) == "concept"}
        domains_under = {n for n in under if _kind(graph, n) == "domain"}
        docs_rollup: set[str] = set()
        for d in domains_under:
            docs_rollup |= set(field_docs.get(d, {}))

        concept_origins = direct_concepts(field)
        doc_origins = field_docs.get(field, {})
        fields.append(
            TaxonomyField(
                id=field,
                label=str(graph.nodes[field].get("label", "")),
                parent_ids=parents,
                child_ids=children,
                n_concepts_direct=len(concept_origins),
                n_documents_direct=len(doc_origins),
                n_concepts_rollup=len(concepts_rollup),
                n_documents_rollup=len(docs_rollup),
                n_concepts_proposed=sum(1 for o in concept_origins.values() if o == "proposed"),
                n_documents_proposed=sum(1 for o in doc_origins.values() if o == "proposed"),
            )
        )

    fields.sort(key=lambda f: f.label.casefold())
    roots.sort(key=lambda fid: str(graph.nodes[fid].get("label", "")).casefold())

    return TaxonomyView(
        fields=tuple(fields),
        roots=tuple(roots),
        n_concepts_total=n_graph_concepts,
        n_documents_total=n_documents_total,
        n_unassigned_concepts=n_unplaced,
    )


def load_field_detail(field_id: str) -> FieldDetail | None:
    """One field's directly-attached concepts + documents + rollup counts; ``None`` if not a field.

    ``None`` distinguishes "not a domain node" (a wrong id, or a concept id) from "a real but empty
    field" (which returns a detail with empty member lists) — the UI needs the two apart."""
    with session_scope() as session:
        graph = load_taxonomy(session)
        if field_id not in graph.nodes or _kind(graph, field_id) != "domain":
            return None
        field_docs = _field_doc_map(session)

        in_field = nx.DiGraph()
        in_field.add_nodes_from(graph.nodes(data=True))
        for src, tgt, data in graph.edges(data=True):
            if data.get("type") == "in_field":
                in_field.add_edge(src, tgt)

        direct_concept_ids = sorted(
            p for p in in_field.predecessors(field_id) if _kind(graph, p) == "concept"
        )
        concept_labels = {
            cid: str(graph.nodes[cid].get("label", "")) for cid in direct_concept_ids
        }
        shown = shown_labels(list(concept_labels.items()), session=session)
        concepts = tuple(
            FieldMember(
                id=cid,
                label=concept_labels[cid],
                origin=str(graph.edges[cid, field_id].get("origin", "curated")),
                written=shown.get(cid),
            )
            for cid in direct_concept_ids
        )

        doc_origins = field_docs.get(field_id, {})
        doc_ids = sorted(doc_origins)
        titles: dict[str, str] = {}
        if doc_ids:
            for did, title, filename in session.execute(
                select(Document.id, Document.title, Document.filename).where(
                    Document.id.in_(doc_ids)
                )
            ).all():
                titles[did] = title or filename
        documents = tuple(
            FieldMember(id=did, label=titles.get(did, did), origin=doc_origins[did])
            for did in doc_ids
        )

        under = nx.ancestors(graph, field_id) | {field_id}
        concepts_rollup = {n for n in under if _kind(graph, n) == "concept"}
        domains_under = {n for n in under if _kind(graph, n) == "domain"}
        docs_rollup: set[str] = set()
        for d in domains_under:
            docs_rollup |= set(field_docs.get(d, {}))

    return FieldDetail(
        id=field_id,
        label=str(graph.nodes[field_id].get("label", "")),
        concepts=concepts,
        documents=documents,
        n_concepts_rollup=len(concepts_rollup),
        n_documents_rollup=len(docs_rollup),
    )


@dataclass(frozen=True)
class ProposedEdge:
    """One ``origin="proposed"`` link awaiting accept-or-delete (ADR-028 D8).

    Both proposal tables in one shape, because they are one review unit for the person reading
    them. ``source_kind`` says which: ``"concept"``/``"domain"`` is a ``concept_hierarchy`` edge
    (accept with the curated hierarchy write, reject with the hierarchy delete), ``"document"`` is
    a ``document_field`` link (the document attach/detach pair). An ``is_a`` proposal hangs under
    no field, so without this list a concept→concept proposal would be invisible to the app; the
    others also show up under their field in :func:`load_field_detail`, and a count that left them
    out would contradict what that pane shows.

    ``source_written`` / ``target_written`` are a concept end's label as the library writes it
    when it writes it in a case — shown instead of the label (ADR-054); ``None`` for a field or a
    document.
    """

    source_id: str
    source_label: str
    source_kind: str
    target_id: str
    target_label: str
    type: str
    source_written: str | None = None
    target_written: str | None = None


@dataclass(frozen=True)
class ProposalCounts:
    """How many proposals of each kind await review, over the whole library, not one page."""

    is_a: int = 0
    in_field: int = 0  # concepts placed in a field
    documents: int = 0  # documents placed in a field


@dataclass(frozen=True)
class ProposalPage:
    """One page of the review list. ``next_cursor`` is ``None`` on the last page."""

    proposals: tuple[ProposedEdge, ...]
    counts: ProposalCounts
    next_cursor: str | None


# The review list's three kinds, in the order it shows them.
_PROPOSED_IS_A, _PROPOSED_IN_FIELD, _PROPOSED_DOCUMENT = range(3)


def _read_cursor(cursor: str | None) -> tuple[int, tuple[str, str, str] | None]:
    """``(kind, (label, source, target))`` to continue after; from the start for ``None``."""
    if cursor is None:
        return _PROPOSED_IS_A, None
    try:
        kind, label, source_id, target_id = json.loads(cursor)
    except (ValueError, TypeError) as e:
        raise ValueError(f"unreadable proposal cursor {cursor!r}") from e
    texts = (label, source_id, target_id)
    if kind not in range(3) or not all(isinstance(t, str) for t in texts):
        raise ValueError(f"unreadable proposal cursor {cursor!r}")
    return int(kind), texts


def _proposed_edges(
    session: Session, edge_kind: int, after: tuple[str, str, str] | None, limit: int
) -> list[tuple[str, ProposedEdge]]:
    source, target = aliased(Concept), aliased(Concept)
    key = func.lower(source.label)
    is_a = ConceptHierarchy.type == "is_a"
    statement = (
        select(
            key,
            ConceptHierarchy.source_id,
            source.label,
            source.kind,
            ConceptHierarchy.target_id,
            target.label,
            target.kind,
            ConceptHierarchy.type,
        )
        .join(source, source.id == ConceptHierarchy.source_id)
        .join(target, target.id == ConceptHierarchy.target_id)
        .where(ConceptHierarchy.origin == "proposed")
        .where(is_a if edge_kind == _PROPOSED_IS_A else ~is_a)
        .order_by(key, ConceptHierarchy.source_id, ConceptHierarchy.target_id)
        .limit(limit)
    )
    if after is not None:
        position = tuple_(key, ConceptHierarchy.source_id, ConceptHierarchy.target_id)
        statement = statement.where(position > after)
    rows = session.execute(statement).all()
    # Only a concept end has a written form: a field's label is the taxonomy's own text.
    ends = {(str(r[1]), str(r[2])) for r in rows if str(r[3]) == "concept"} | {
        (str(r[4]), str(r[5])) for r in rows if str(r[6]) == "concept"
    }
    shown = shown_labels(sorted(ends), session=session)
    return [
        (
            str(r[0]),
            ProposedEdge(
                source_id=str(r[1]),
                source_label=str(r[2]),
                source_kind=str(r[3]),
                target_id=str(r[4]),
                target_label=str(r[5]),
                type=str(r[7]),
                source_written=shown.get(str(r[1])),
                target_written=shown.get(str(r[4])),
            ),
        )
        for r in rows
    ]


def _proposed_documents(
    session: Session, after: tuple[str, str, str] | None, limit: int
) -> list[tuple[str, ProposedEdge]]:
    label = func.coalesce(func.nullif(Document.title, ""), Document.filename)
    key = func.lower(label)
    statement = (
        select(key, DocumentField.document_id, label, DocumentField.concept_id, Concept.label)
        .join(Document, Document.id == DocumentField.document_id)
        .join(Concept, Concept.id == DocumentField.concept_id)
        .where(DocumentField.origin == "proposed")
        .order_by(key, DocumentField.document_id, DocumentField.concept_id)
        .limit(limit)
    )
    if after is not None:
        position = tuple_(key, DocumentField.document_id, DocumentField.concept_id)
        statement = statement.where(position > after)
    return [
        (
            str(r[0]),
            ProposedEdge(
                source_id=str(r[1]),
                source_label=str(r[2]),
                source_kind="document",
                target_id=str(r[3]),
                target_label=str(r[4]),
                type="in_field",
            ),
        )
        for r in session.execute(statement).all()
    ]


def _count_proposals(session: Session) -> ProposalCounts:
    by_type: dict[str, int] = {
        str(edge_type): int(n)
        for edge_type, n in session.execute(
            select(ConceptHierarchy.type, func.count())
            .where(ConceptHierarchy.origin == "proposed")
            .group_by(ConceptHierarchy.type)
        ).all()
    }
    documents = session.execute(
        select(func.count()).select_from(DocumentField).where(DocumentField.origin == "proposed")
    ).scalar_one()
    is_a = by_type.pop("is_a", 0)
    return ProposalCounts(is_a=is_a, in_field=sum(by_type.values()), documents=int(documents))


def load_proposal_page(*, limit: int, cursor: str | None = None) -> ProposalPage:
    """One page of the proposed links: ``is_a`` first, then concepts in a field, then documents,
    each by name.

    Paged because the propose pass writes one link per unplaced document (KI-81). ``cursor`` is
    the ``next_cursor`` of the page before and names a **position**, not a row or an offset: the
    rows before it are accepted and rejected while the list is read, and an offset would then skip
    as many as had gone. Raises ``ValueError`` on a cursor this did not write.

    Empty is the ordinary state — nothing has been proposed, or everything has been reviewed. A
    row whose endpoint has since been deleted cannot occur (both tables' foreign keys cascade).
    """
    kind, after = _read_cursor(cursor)
    rows: list[tuple[int, str, ProposedEdge]] = []
    with session_scope() as session:
        counts = _count_proposals(session)
        for current in range(kind, 3):
            wanted = limit + 1 - len(rows)  # one more than the page: is there a next one?
            if wanted <= 0:
                break
            if current == _PROPOSED_DOCUMENT:
                found = _proposed_documents(session, after, wanted)
            else:
                found = _proposed_edges(session, current, after, wanted)
            rows += [(current, key, edge) for key, edge in found]
            after = None
    next_cursor = None
    if len(rows) > limit:
        rows = rows[:limit]
        last_kind, key, edge = rows[-1]
        next_cursor = json.dumps([last_kind, key, edge.source_id, edge.target_id])
    return ProposalPage(
        proposals=tuple(edge for _, _, edge in rows), counts=counts, next_cursor=next_cursor
    )
