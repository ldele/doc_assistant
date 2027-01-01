"""Keyword families (feature-tag-families.md, PR-1/PR-2).

A family is a curated Concept whose ConceptAlias rows carry the member keyword names (ADR-015);
a keyword belongs to at most one family, so assigning it moves it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, union_all
from sqlalchemy.orm import selectinload

from doc_assistant.db.session import session_scope

if TYPE_CHECKING:
    from doc_assistant.knowledge.keyword_families import FamilyProposal


# ============================================================
# Keyword families (feature-tag-families.md — PR-1)
# ============================================================
# A family = a curated Concept whose ConceptAlias rows carry member Keyword names
# (ADR-015). Reuses the existing concept vocabulary — no new schema. A keyword
# belongs to at most one family; assigning it to a second family moves it.


@dataclass
class KeywordFamily:
    """A canonical tag + its member keyword names, with a union doc_count.

    ``aliases`` excludes the canonical label itself (mirrors ``GlossaryEntry``).
    ``doc_count`` is the number of documents carrying *any* member keyword (canonical or
    alias), matched case-insensitively against ``Keyword.name``.
    ``graph_include`` is the ADR-018 curation flag: whether the concept behind this family is
    part of the graph vocabulary. A NULL column reads as ``False`` — opt-in is the polarity that
    makes re-flooding the graph structurally impossible, so an unset flag must never read as in.
    Since ADR-054 it is also what makes the row a *concept* (taken on by the user) rather than a
    *term*.

    ``broad`` and ``exact`` are the members the user has classified (ADR-054): a *broad* form also
    matches other things and is counted beside presence, an *exact* one always means the concept.
    A member in neither list is unclassified, which reads as exact. ``written`` is how the library
    writes the canonical when it writes it in a case (``Cre`` for ``cre``) — what to show instead.
    """

    id: str
    canonical: str
    aliases: list[str] = field(default_factory=list)
    doc_count: int = 0
    graph_include: bool = False
    broad: list[str] = field(default_factory=list)
    exact: list[str] = field(default_factory=list)
    written: str | None = None


def _family_doc_count(session: Any, names: list[str]) -> int:
    """Union of documents carrying any of ``names``, the app's or the person's (ADR-078),
    case-insensitive."""
    from doc_assistant.db.models import Keyword, Tag, document_keywords, document_tags

    if not names:
        return 0
    lowered = {n.casefold() for n in names}
    found = (
        select(document_keywords.c.document_id)
        .join(Keyword, Keyword.id == document_keywords.c.keyword_id)
        .where(func.lower(Keyword.name).in_(lowered))
    )
    own = (
        select(document_tags.c.document_id)
        .join(Tag, Tag.id == document_tags.c.tag_id)
        .where(func.lower(Tag.name).in_(lowered))
    )
    return int(session.scalar(select(func.count()).select_from(found.union(own).subquery())) or 0)


def _documents_by_keyword(session: Any) -> dict[str, set[str]]:
    """Each keyword's documents, by its name in lower case as SQL gives it: what
    :func:`_family_doc_count` asks for one family, read once for all of them."""
    from doc_assistant.db.models import Keyword, Tag, document_keywords, document_tags

    links = union_all(
        select(func.lower(Keyword.name), document_keywords.c.document_id).join(
            document_keywords, document_keywords.c.keyword_id == Keyword.id
        ),
        select(func.lower(Tag.name), document_tags.c.document_id).join(
            document_tags, document_tags.c.tag_id == Tag.id
        ),
    )
    documents: dict[str, set[str]] = {}
    for name, document_id in session.execute(links):
        documents.setdefault(name, set()).add(document_id)
    return documents


def _build_family(
    session: Any,
    concept: Any,
    shown: dict[str, str] | None = None,
    documents: dict[str, set[str]] | None = None,
) -> KeywordFamily:
    """One family from its row. ``shown`` (the display lookup) and ``documents``
    (:func:`_documents_by_keyword`) are what a list call read once for every row; a single-row
    caller leaves them out and they are looked up here."""
    from doc_assistant.db.models import BREADTH_BROAD, BREADTH_EXACT

    members = [a for a in concept.aliases if a.alias != concept.label]
    aliases = sorted(a.alias for a in members)
    names = [concept.label, *aliases]
    if documents is None:
        doc_count = _family_doc_count(session, names)
    else:
        doc_count = len(set().union(*(documents.get(n.casefold(), ()) for n in names)))
    if shown is None:
        from doc_assistant.knowledge.written_forms import shown_labels

        shown = shown_labels([(str(concept.id), concept.label)], session=session)
    return KeywordFamily(
        id=str(concept.id),
        canonical=concept.label,
        aliases=aliases,
        doc_count=doc_count,
        graph_include=bool(concept.graph_include),
        broad=sorted(a.alias for a in members if a.breadth == BREADTH_BROAD),
        exact=sorted(a.alias for a in members if a.breadth == BREADTH_EXACT),
        written=shown.get(str(concept.id)),
    )


def list_keyword_families() -> list[KeywordFamily]:
    """All curated concepts as keyword families, each with its union doc_count.

    Excludes ``kind="domain"`` taxonomy field nodes (ADR-028 D4) — an abstract ANZSRC field is not
    a keyword family, and the seeded ~236 of them would otherwise flood the Library filter."""
    from doc_assistant.db.models import Concept
    from doc_assistant.knowledge.taxonomy import presence_query
    from doc_assistant.knowledge.written_forms import shown_labels

    with session_scope() as session:
        rows = session.execute(presence_query().options(selectinload(Concept.aliases)))
        concepts = rows.scalars().all()
        shown = shown_labels([(str(c.id), c.label) for c in concepts], session=session)
        documents = _documents_by_keyword(session)
        families = [_build_family(session, c, shown, documents) for c in concepts]
    families.sort(key=lambda f: f.canonical.casefold())
    return families


def get_keyword_family(concept_id: str) -> KeywordFamily | None:
    """One keyword family by id, or None if unknown.

    ``kind="domain"`` taxonomy field nodes (ADR-028 D4) are **not** families and answer None here,
    matching :func:`list_keyword_families`, which excludes them. The two disagreed until
    2026-08-30: the list hid the 236 ANZSRC fields while a lookup by id happily returned one as
    a family, so
    every family write reachable by id — rename, add/remove member, and the new graph-vocabulary
    toggle — would operate on a taxonomy node. That last one is the reason this got fixed rather
    than noted: ``concept_skeleton.load_concepts`` filters on ``graph_include`` **alone**, so a
    flagged field node would enter the graph vocabulary, and presence-assuming code must read only
    ``kind="concept"`` (``db/models.py``). Unreachable through the UI, which lists families; the
    API takes an id.
    """
    from doc_assistant.knowledge.taxonomy import presence_node

    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return None
        return _build_family(session, concept)


def create_keyword_family(canonical: str, members: list[str] | None = None) -> KeywordFamily:
    """Create a keyword family (a curated Concept) with initial member keywords.

    Idempotent by canonical label (matches ``add_concept``'s get-or-create). Any member
    keyword already belonging to another family is moved (a keyword belongs to at most one
    family — ADR-015).

    Families are **not** graph vocabulary (``graph_include=False``, ADR-018): grouping keywords
    is library organisation, not a claim that the concept belongs on the map. This is what stops
    the families feature from re-flooding the graph as it grows.
    """
    from doc_assistant.knowledge.concept_skeleton import add_concept

    canonical = canonical.strip()
    if not canonical:
        raise ValueError("canonical must not be blank")
    concept_id = add_concept(label=canonical, graph_include=False)
    # The canonical is a member too (an implicit one — `_build_family`). "New family" takes it as
    # unchecked free text, so without this a keyword already claimed elsewhere ended up in two
    # families and `familyCanonicalMap` resolved it order-dependently (PR-2.5 D3). Routing it
    # through `add_family_member` reuses the move-on-reassign guard rather than restating it: the
    # call detaches the name from any other family and, being the label, adds no self-alias.
    add_family_member(concept_id, canonical)
    for member in members or []:
        add_family_member(concept_id, member)
    family = get_keyword_family(concept_id)
    if family is None:  # pragma: no cover - add_concept above guarantees the row exists
        raise RuntimeError(f"keyword family {concept_id!r} vanished immediately after creation")
    return family


class KeywordFamilyExists(ValueError):
    """Another family already uses this canonical label (the API shell maps it to 409)."""


def rename_keyword_family(concept_id: str, new_canonical: str) -> KeywordFamily | None:
    """Rename a family's canonical label. Returns None if the family is unknown.

    Two guards, both PR-2.5 defects that shipped in PR-1:

    * **D1 — the label must stay unique.** ``Concept.label`` has no unique constraint and
      ``rename_concept`` defers the check to callers, so a rename onto an existing canonical
      created duplicate rows — after which ``add_concept``'s get-or-create raises
      ``MultipleResultsFound`` for that label **forever**, breaking the create route *and*
      ``promote_keyword`` repo-wide, with no way back through the UI. Compared case-insensitively
      because the client's ``familyCanonicalMap`` lowercases its keys, so two families differing
      only by case would collide there anyway. Raises :class:`KeywordFamilyExists` (a
      ``ValueError``, so existing 400 handlers still catch it).
    * **D2 — the old canonical stays a member.** The label is only an *implicit* member
      (``create_keyword_family`` seeds no alias for it), so re-pointing it dropped the original
      keyword out of the family, where it reappeared as the standalone chip the feature exists to
      remove — and ``doc_count`` silently fell. Carrying it into the alias set keeps the family
      covering the same documents, which is the whole invariant of a rename.
    """
    from doc_assistant.db.models import Concept, ConceptAlias
    from doc_assistant.knowledge.concept_skeleton import rename_concept
    from doc_assistant.knowledge.taxonomy import presence_node

    new_canonical = new_canonical.strip()
    if not new_canonical:
        raise ValueError("new_canonical must not be blank")

    with session_scope() as session:
        clash = (
            session.execute(
                select(Concept).where(
                    func.lower(Concept.label) == new_canonical.casefold(),
                    Concept.id != concept_id,
                    Concept.kind == "concept",  # a family rename can't clash with a taxonomy field
                )
            )
            .scalars()
            .first()
        )
        if clash is not None:
            raise KeywordFamilyExists(f"a keyword family named {new_canonical!r} already exists")

        concept = presence_node(session, concept_id)
        if concept is None:
            return None
        old_label = concept.label
        keeps_old = old_label.casefold() != new_canonical.casefold() and not any(
            a.alias.casefold() == old_label.casefold() for a in concept.aliases
        )
        if keeps_old:
            concept.aliases.append(ConceptAlias(alias=old_label))
        session.flush()

    if not rename_concept(concept_id, new_canonical):
        return None
    return get_keyword_family(concept_id)


def set_family_graph_include(concept_id: str, include: bool) -> KeywordFamily | None:
    """Put this family's concept on the graph, or take it off. None if the family is unknown.

    **This is the in-app half of ADR-018's curation**, which that ADR left as an explicit
    follow-up ("Curation has no UI yet... Its natural home is the Manage-keywords view"). The
    home matters for more than tidiness: ADR-017 A1 says the graph never writes the vocabulary,
    so the write has to live on the library side of that line, which is exactly where this is.

    **Nothing about the built graph changes here.** The skeleton is a derived sidecar
    (Enrichment-Layer Pattern), so a toggle moves the *vocabulary* and the graph stays as built
    until it is rebuilt. That gap is not silent: ``concept_graph_view._staleness`` re-reads
    ``load_concepts()`` on every render and reports the difference, so the graph view already
    says "N concepts behind your vocabulary" and offers the rebuild. Do not add a rebuild here —
    a write path that triggers a multi-second derived rebuild is the coupling the pattern exists
    to prevent.

    Idempotent: setting the value it already has is a no-op that still returns the family.
    """
    from doc_assistant.knowledge.taxonomy import presence_node

    with session_scope() as session:
        concept = presence_node(session, concept_id)
        # Resolved through the kind guard rather than left to `get_keyword_family` below, because
        # this one writes: reaching the read guard would mean the write had already landed.
        if concept is None:
            return None
        concept.graph_include = include
        session.flush()
    return get_keyword_family(concept_id)


def add_family_member(concept_id: str, keyword_name: str) -> KeywordFamily | None:
    """Assign a keyword to a family. Returns None if the family is unknown.

    A keyword belongs to at most one family: if it's already an alias of another family,
    it's removed from there first (moved, not duplicated). Idempotent — assigning an
    already-member keyword is a no-op. (Does not check whether ``keyword_name`` collides
    with *another* family's canonical label — an edge case left to the Manage view.)
    """
    from doc_assistant.db.models import ConceptAlias
    from doc_assistant.knowledge.taxonomy import presence_node

    keyword_name = keyword_name.strip()
    if not keyword_name:
        raise ValueError("keyword_name must not be blank")
    lowered = keyword_name.casefold()
    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return None
        others = (
            session.execute(
                select(ConceptAlias).where(
                    func.lower(ConceptAlias.alias) == lowered,
                    ConceptAlias.concept_id != concept_id,
                )
            )
            .scalars()
            .all()
        )
        for other in others:
            session.delete(other)
        already_member = concept.label.casefold() == lowered or any(
            a.alias.casefold() == lowered for a in concept.aliases
        )
        if not already_member:
            concept.aliases.append(ConceptAlias(alias=keyword_name))
        session.flush()
        return _build_family(session, concept)


def remove_family_member(concept_id: str, keyword_name: str) -> KeywordFamily | None:
    """Remove a keyword from a family's alias set. Returns None if the family is unknown.

    A no-op if ``keyword_name`` isn't a member alias (idempotent) — the canonical label
    itself can't be "removed" this way; rename or delete the family instead.
    """
    from doc_assistant.knowledge.taxonomy import presence_node

    lowered = keyword_name.strip().casefold()
    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return None
        row = next((a for a in concept.aliases if a.alias.casefold() == lowered), None)
        if row is not None:
            concept.aliases.remove(row)
        session.flush()
        return _build_family(session, concept)


def set_family_member_breadth(
    concept_id: str, keyword_name: str, breadth: str | None
) -> KeywordFamily | None:
    """Mark one member *exact* or *broad*, or clear the mark. None if the family is unknown.

    The write behind ADR-054's per-form control. An exact form always means the concept and counts
    as presence; a broad one also matches other things and is counted beside it; ``None`` clears
    the mark, which reads as exact. Nothing about the built graph changes here: like the graph
    flag, the mark moves the vocabulary and the graph follows at its next rebuild.

    Raises ``ValueError`` for an unknown breadth, and for a name that is not a member — the
    canonical label included: a concept's name is always exact, so it carries no mark to set.
    """
    from doc_assistant.db.models import BREADTHS
    from doc_assistant.knowledge.taxonomy import presence_node

    if breadth is not None and breadth not in BREADTHS:
        raise ValueError(f"breadth must be one of {BREADTHS} or null, not {breadth!r}")
    lowered = keyword_name.strip().casefold()
    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return None
        row = next(
            (
                a
                for a in concept.aliases
                if a.alias.casefold() == lowered and a.alias != concept.label
            ),
            None,
        )
        if row is None:
            raise ValueError(f"{keyword_name!r} is not a member of this family")
        row.breadth = breadth
        session.flush()
        return _build_family(session, concept)


@dataclass
class FamilyDeletion:
    """What deleting one family would remove — the facts its confirmation states (ADR-054).

    Deleting the row cascades to everything keyed on it. ``aliases``, the chosen definition with
    its ``definition_candidates`` (the user's own text among them), ``placements`` in the field
    tree and gap ``triage`` verdicts are curated: once gone they are gone. ``presence_documents``
    is derived and only says how much of the graph rests on the row today.
    """

    id: str
    canonical: str
    written: str | None
    is_concept: bool
    aliases: int
    has_definition: bool
    definition_candidates: int
    placements: int
    triage: int
    presence_documents: int


def describe_family_deletion(concept_id: str) -> FamilyDeletion | None:
    """What :func:`delete_keyword_family` would remove for this family. None if it is unknown.

    Read-only. The Manage keywords view asks before it deletes and says what would be lost; a
    term with nothing attached answers with zeros, so the confirmation can say that too."""
    from doc_assistant.db.models import (
        ConceptDefinition,
        ConceptHierarchy,
        ConceptPresenceRow,
        GapTriage,
    )
    from doc_assistant.knowledge.taxonomy import presence_node
    from doc_assistant.knowledge.written_forms import shown_labels

    with session_scope() as session:
        concept = presence_node(session, concept_id)
        if concept is None:
            return None

        def count(stmt: Any) -> int:
            return int(session.execute(stmt).scalar() or 0)

        shown = shown_labels([(str(concept.id), concept.label)], session=session)
        return FamilyDeletion(
            id=str(concept.id),
            canonical=concept.label,
            written=shown.get(str(concept.id)),
            is_concept=bool(concept.graph_include),
            aliases=sum(1 for a in concept.aliases if a.alias != concept.label),
            has_definition=bool(concept.definition and concept.definition.strip()),
            definition_candidates=count(
                select(func.count())
                .select_from(ConceptDefinition)
                .where(ConceptDefinition.concept_id == concept_id)
            ),
            placements=count(
                select(func.count())
                .select_from(ConceptHierarchy)
                .where(
                    (ConceptHierarchy.source_id == concept_id)
                    | (ConceptHierarchy.target_id == concept_id)
                )
            ),
            triage=count(
                select(func.count())
                .select_from(GapTriage)
                .where(GapTriage.concept_id == concept_id)
            ),
            presence_documents=count(
                select(func.count(func.distinct(ConceptPresenceRow.document_id))).where(
                    ConceptPresenceRow.concept_id == concept_id
                )
            ),
        )


def delete_keyword_family(concept_id: str) -> bool:
    """Delete a family. Returns True if it existed.

    Irreversible, and it cascades: :func:`describe_family_deletion` says what goes with the row,
    and the Manage keywords view shows that before it calls this."""
    from doc_assistant.knowledge.concept_skeleton import delete_concept

    return delete_concept(concept_id)


def _all_keyword_names() -> list[str]:
    """Every keyword of the library, sorted, the person's own among them, each word once. One taken
    off every paper it was on (ADR-078) is no longer a keyword."""
    from doc_assistant.db.models import Keyword, RemovedKeyword
    from doc_assistant.library.keyword_edits import spellings, word_key

    with session_scope() as session:
        spelled = spellings(session)
        removed = set(session.scalars(select(RemovedKeyword.word_key)))
        found = session.execute(select(Keyword.name, Keyword.documents.any())).all()
        names = {n for n, used in found if used or word_key(n) not in removed}
        return sorted({n for n in names if word_key(n) not in spelled} | set(spelled.values()))


def detect_family_candidates(
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    *,
    embedding_threshold: float | None = None,
) -> list[FamilyProposal]:
    """Run the zero-LLM detection tiers (PR-2) over every un-familied keyword.

    A keyword already a family's canonical or alias is excluded before detection runs — nothing
    here writes to the DB or promotes a proposal; reviewing + accepting one is done through the
    existing family CRUD above. ``embed_fn`` (see ``keyword_families.detect_family_proposals``)
    is optional — omit it for a Tier-1-only (morphological) pass. ``embedding_threshold`` defaults
    to ``keyword_families.DEFAULT_EMBEDDING_THRESHOLD`` when omitted.
    """
    from doc_assistant.knowledge.keyword_families import (
        DEFAULT_EMBEDDING_THRESHOLD,
        detect_family_proposals,
    )

    names = _all_keyword_names()
    familied: set[str] = set()
    for f in list_keyword_families():
        familied.add(f.canonical.casefold())
        familied.update(a.casefold() for a in f.aliases)
    candidates = [n for n in names if n.casefold() not in familied]
    return detect_family_proposals(
        candidates,
        embed_fn=embed_fn,
        embedding_threshold=(
            embedding_threshold if embedding_threshold is not None else DEFAULT_EMBEDDING_THRESHOLD
        ),
    )
