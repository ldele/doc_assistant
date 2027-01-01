"""One concept's mentions across the library, read when asked (ADR-059, choices 4 and 5).

``mentions`` decides what each place is; this module picks the documents and the concepts to judge
it against, and shapes the answer for the *Mentions* view. Nothing is stored.

**The cost follows the word, not the library.** The keyword index names the documents that use one
of the concept's forms, and they are read a page of documents at a time, the ones that use it most
first. The index does not know a concept a document holds only as extraction damage (*N E U R O N*
and nowhere *neuron*); the graph build reads every document and does, so the documents it counted
are read as well. Before a graph is built, such a document is missed.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import structlog

from doc_assistant.knowledge.concept_skeleton import load_presence_inputs
from doc_assistant.knowledge.definitions import chunks_mentioning
from doc_assistant.knowledge.library_text import Passage, by_document
from doc_assistant.knowledge.mentions import (
    DocumentMention,
    MentionConcept,
    content_stems,
    find_mentions,
)
from doc_assistant.knowledge.term_signals import is_short_form

log = structlog.get_logger(__name__)

#: Documents read for one page of the view.
DOCUMENTS_A_PAGE = 20
#: Places returned for one document. The counts are always of all of them.
PLACES_A_DOCUMENT = 60
#: Characters of text given on each side of a place.
CONTEXT = 90


@dataclass(frozen=True)
class MentionPlace:
    """One place, with the text around it as the document has it."""

    chunk_key: str
    role: str
    how: str
    before: str
    text: str
    after: str
    detail: str = ""
    other_label: str | None = None  # the concept a part or another meaning belongs to


@dataclass(frozen=True)
class DocumentMentions:
    document_id: str
    counted: int
    proposed: int
    apart: int
    places: tuple[MentionPlace, ...]


@dataclass(frozen=True)
class ConceptMentions:
    """One page of documents, and what was found in them."""

    concept_id: str
    label: str
    documents: tuple[DocumentMentions, ...]
    found: tuple[tuple[str, str, int], ...]  # (role, how, places) over these documents
    offset: int
    documents_using: int  # documents the index or the graph names, this page's included
    index_missing: bool = False


def load_meanings() -> dict[str, tuple[str, tuple[tuple[str, str], ...]]]:
    """``{concept_id: (definition, is_a links)}`` of the concepts on the graph: what tells two
    concepts that share a word apart. The graph build reads it too, so that its counts and this
    view's are made by the same evidence."""
    from sqlalchemy import select

    from doc_assistant.db.models import Concept, ConceptHierarchy
    from doc_assistant.db.session import session_scope

    links: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with session_scope() as session:
        means = {
            str(i): str(d or "")
            for i, d in session.execute(
                select(Concept.id, Concept.definition).where(Concept.graph_include.is_(True))
            )
        }
        for source, target in session.execute(
            select(ConceptHierarchy.source_id, ConceptHierarchy.target_id).where(
                ConceptHierarchy.type == "is_a", ConceptHierarchy.origin == "curated"
            )
        ):
            links[str(source)].append(("is_a", str(target)))
    return {cid: (definition, tuple(links.get(cid, ()))) for cid, definition in means.items()}


def load_mention_concepts() -> list[MentionConcept]:
    """Every concept on the graph with its exact forms, spelling, definition and ``is_a`` links.

    A broad form is left out: it also means other things, which is what *broad* says (ADR-054)."""
    from doc_assistant.knowledge.concept_skeleton import load_concepts
    from doc_assistant.knowledge.written_forms import load_written_forms

    concepts, aliases = load_concepts()
    spellings: dict[str, dict[str, str]] = defaultdict(dict)
    for (concept_id, form), spelling in load_written_forms([cid for cid, _ in concepts]).items():
        spellings[concept_id][form] = spelling
    meanings = load_meanings()
    return [
        MentionConcept(
            id=cid,
            label=label,
            forms=tuple(aliases.get(cid, ())),
            written=spellings.get(cid, {}),
            means=meanings.get(cid, ("", ()))[0],
            links=meanings.get(cid, ("", ()))[1],
        )
        for cid, label in concepts
    ]


def judged_beside(
    concept: MentionConcept, vocabulary: Sequence[MentionConcept]
) -> list[MentionConcept]:
    """``concept`` and the concepts that can change what its mentions are: those that share a word
    with it, and all of them when it is written as a short form another may own."""
    names = (concept.label, *concept.forms)
    if any(is_short_form(name) for name in names):
        return [concept, *(c for c in vocabulary if c.id != concept.id)]
    mine = {w for name in names for w in content_stems(name)}
    return [
        concept,
        *(
            c
            for c in vocabulary
            if c.id != concept.id
            and any(mine & set(content_stems(name)) for name in (c.label, *c.forms))
        ),
    ]


def index_names(concept: MentionConcept) -> list[str]:
    """What to ask the keyword index for. It matches the last word by its beginning, which finds
    a plural in *-s*; *queries* does not begin with *query*, so that one is asked for too. So is
    the name written as one word: the finder reads *reranking* as *re-ranking*, and the index
    holds them as different words."""
    names = [concept.label, *concept.forms]
    names += [one for n in names if (one := re.sub(r"[\s\-\u2010-\u2015]+", "", n)) != n]
    return [*names, *(f"{n[:-1]}ies" for n in names if n[-1:].casefold() == "y" and len(n) > 3)]


def _counted_by_the_graph(concept_id: str) -> set[str]:
    """The documents the last graph build found the concept in, less the ones since archived."""
    from sqlalchemy import select

    from doc_assistant.db.models import ConceptPresenceRow, Document
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        return {
            str(document_id)
            for document_id in session.execute(
                select(ConceptPresenceRow.document_id)
                .join(Document, Document.id == ConceptPresenceRow.document_id)
                .where(
                    ConceptPresenceRow.concept_id == concept_id, Document.is_archived.is_(False)
                )
            ).scalars()
        }


def _place(passage: Passage, mention: DocumentMention, labels: dict[str, str]) -> MentionPlace:
    key, _document_id, text = passage
    return MentionPlace(
        chunk_key=key,
        role=mention.role,
        how=mention.how,
        before=text[max(0, mention.start - CONTEXT) : mention.start],
        text=text[mention.start : mention.end],
        after=text[mention.end : mention.end + CONTEXT],
        detail=mention.detail,
        other_label=labels.get(mention.other_id or ""),
    )


def concept_mentions(
    concept_id: str, *, offset: int = 0, index_file: Path | None = None
) -> ConceptMentions | None:
    """The mentions of one concept in the ``offset``-th page of the documents that use it, or
    ``None`` for an id that is not a concept on the graph."""
    vocabulary = load_mention_concepts()
    concept = next((c for c in vocabulary if c.id == concept_id), None)
    if concept is None:
        return None
    passages = chunks_mentioning(index_names(concept), index_file=index_file)
    if passages is None:
        return ConceptMentions(concept_id, concept.label, (), (), offset, 0, index_missing=True)
    unnamed = _counted_by_the_graph(concept_id) - {document_id for _k, document_id, _t in passages}
    if unnamed:
        passages = [*passages, *load_presence_inputs(sorted(unnamed))]
    beside = judged_beside(concept, vocabulary)
    labels = {c.id: c.label for c in vocabulary}

    # Every matching document's text is in hand; only this page of them is judged. The ones with
    # the most passages using the word first, ties by id, so a page is the same on every read.
    first_words = [n.casefold().split()[0][:4] for n in index_names(concept) if n.strip()]
    rows = [sorted(ps, key=lambda p: int(p[0].rsplit(":p", 1)[1])) for ps in by_document(passages)]
    rows.sort(
        key=lambda ps: (
            -sum(any(w in text.casefold() for w in first_words) for _k, _d, text in ps),
            ps[0][1],
        )
    )
    documents: list[DocumentMentions] = []
    totals: Counter[tuple[str, str]] = Counter()
    for ps in rows[offset : offset + DOCUMENTS_A_PAGE]:
        found = find_mentions(beside, [text for _k, _d, text in ps], only=concept.id)
        roles = Counter(m.role for m in found)
        totals.update((m.role, m.how) for m in found)
        if found:
            # What counts first: a view that stops at PLACES_A_DOCUMENT must not show only doubts.
            order = {"counts": 0, "proposes": 1, "apart": 2}
            shown = sorted(found, key=lambda m: (order[m.role], m.passage, m.start))
            documents.append(
                DocumentMentions(
                    document_id=ps[0][1],
                    counted=roles["counts"],
                    proposed=roles["proposes"],
                    apart=roles["apart"],
                    places=tuple(
                        _place(ps[m.passage], m, labels) for m in shown[:PLACES_A_DOCUMENT]
                    ),
                )
            )
    documents.sort(key=lambda d: (-d.counted, -d.proposed, d.document_id))
    log.info("concept_mentions_read", documents=len(documents), using=len(rows), offset=offset)
    return ConceptMentions(
        concept_id=concept_id,
        label=concept.label,
        documents=tuple(documents),
        found=tuple((role, how, n) for (role, how), n in sorted(totals.items())),
        offset=offset,
        documents_using=len(rows),
    )
