"""How the library writes each concept's surface forms — case included (ADR-053 decision 3).

``Concept.label`` is curated and stored lower-cased, which loses a distinction the text keeps:
``dIN`` (an interneuron) and ``Din`` (the join in "vitamin Din"), ``Cre`` (Cre recombinase) and
``CRE`` (cAMP response element) are different words. This module derives, from the prose, the
spelling the library uses for each surface form, and keeps it **beside** the label — never a
rewrite of it (ADR-043). Matching reads it through ``concept_skeleton.form_matcher``, so presence,
gaps, definitions and epistemics all apply one rule; the Graph tab can show it.

**The vote.** A form's whole-word, case-insensitive occurrences in **body prose**
(``definitions.document_sentences``: the bibliography cut, headings, tables and lists dropped) that
are **not at the start of a sentence** — a capital there says nothing about the word. Each document
votes for the spelling it uses most (a tie goes to lower case); the written form is the spelling
most documents vote for, a tie broken by uses overall, then by lower case. Documents vote rather
than occurrences because one paper that repeats a dataset's name a hundred times (``PERSONA``) must
not outvote a library that uses the word ``persona``. Measured on the working library before it
was built (``tests/eval/baselines/written_forms_2026-09-30.md``).

Zero LLM, zero network. The only writer is the full skeleton build
(``concept_skeleton.build_concept_skeleton`` on apply), which scans every chunk already.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from doc_assistant.knowledge.concept_skeleton import (
    form_probe,
    form_source,
    is_cased,
    same_form,
    surface_forms,
    tidy_spelling,
)
from doc_assistant.knowledge.form_index import FormIndex
from doc_assistant.knowledge.library_text import by_document

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

log = structlog.get_logger(__name__)

_ALNUM = re.compile(r"[A-Za-z0-9]")

#: Concept ids per ``IN`` clause in :func:`load_written_forms`. A structural bound on SQL
#: parameters per statement, so a vocabulary of any size reads in batches; not tuned on a corpus.
_ID_BATCH = 500


@dataclass(frozen=True)
class WrittenForm:
    """The spelling the library uses for one surface form, and the evidence for it."""

    concept_id: str
    form: str  # casefolded, as ``concept_skeleton.surface_forms`` gives it
    written: str
    uses: int  # mid-sentence uses in body prose
    documents: int  # documents with at least one such use
    variants: dict[str, int] = field(default_factory=dict)  # spelling -> uses
    votes: dict[str, int] = field(default_factory=dict)  # spelling -> documents voting for it

    @property
    def cased(self) -> bool:
        """Whether matching this form depends on case (``concept_skeleton.is_cased``)."""
        return is_cased(self.written)


def _favourite(counts: Counter[str]) -> str:
    """The most used spelling; a tie goes to the lower-case one, then alphabetically."""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0] != kv[0].lower(), kv[0]))[0][0]


def derive_written_forms(
    concepts: Sequence[tuple[str, str]],
    aliases: Mapping[str, list[str]],
    chunks: Iterable[tuple[str, str, str]],
) -> list[WrittenForm]:
    """The written form of every surface form that the body prose uses mid-sentence. Pure.

    ``concepts`` = ``(concept_id, label)``; ``aliases`` maps ``concept_id`` → aliases; ``chunks``
    = ``(chunk_key, document_id, text)``. A form with no mid-sentence use has no written form, and
    matches case-folded — an empty library yields ``[]`` (the robustness contract). A spelling is
    voted on one line (``concept_skeleton.tidy_spelling``): ``SSp-bfd`` broken as "SSp- bfd" by
    the extraction is still ``SSp-bfd``.
    """
    from doc_assistant.knowledge.definitions import mentioning_sentences

    forms = [
        (concept_id, form)
        for concept_id, label in concepts
        for form in surface_forms(label, list(aliases.get(concept_id, [])))
    ]
    index = FormIndex([form for _, form in forms])
    tallies: dict[int, _Tally] = {}
    # One document at a time: its sentences are let go before the next is read (KI-18).
    for passages in by_document(chunks):
        in_document: dict[int, Counter[str]] = {}
        for _chunk_key, span, low, possible in mentioning_sentences(passages, index):
            for position in possible:
                tally = tallies.get(position)
                if tally is None:
                    tally = tallies[position] = _Tally(forms[position][1])
                if tally.probe not in low:
                    continue
                for m in tally.pattern.finditer(span):
                    if _ALNUM.search(span, 0, m.start()):  # not the sentence's first word
                        uses = in_document.setdefault(position, Counter())
                        uses[tidy_spelling(m.group(0))] += 1
        for position, uses in in_document.items():
            tallies[position].add(uses)
    return [
        tallies[position].written_form(concept_id, form)
        for position, (concept_id, form) in enumerate(forms)
        if position in tallies and tallies[position].documents
    ]


class _Tally:
    """One form's uses over the documents read so far, and the pattern that finds them."""

    def __init__(self, form: str) -> None:
        self.probe = form_probe(form)
        self.pattern = re.compile(
            rf"(?<![A-Za-z0-9]){form_source(form)}(?![A-Za-z0-9])", re.IGNORECASE
        )
        self.documents = 0
        self._variants: Counter[str] = Counter()
        self._votes: Counter[str] = Counter()

    def add(self, uses: Counter[str]) -> None:
        """Count one document's uses, and its one vote."""
        self.documents += 1
        self._variants.update(uses)
        self._votes[_favourite(uses)] += 1

    def written_form(self, concept_id: str, form: str) -> WrittenForm:
        votes, variants = self._votes, self._variants
        written = sorted(votes, key=lambda s: (-votes[s], -variants[s], s != s.lower(), s))[0]
        return WrittenForm(
            concept_id=concept_id,
            form=form,
            written=written,
            uses=sum(variants.values()),
            documents=self.documents,
            variants=dict(variants.most_common()),
            votes=dict(votes.most_common()),
        )


def spelling_map(forms: Iterable[WrittenForm]) -> dict[tuple[str, str], str]:
    """``(concept_id, form)`` → written spelling, the shape ``match_presence`` takes."""
    return {(f.concept_id, f.form): f.written for f in forms}


def cased_label(label: str, written: str | None) -> str | None:
    """How to show ``label`` when the library writes it in a case, else ``None``.

    ``None`` when the written form is lower case, missing, or no longer a spelling of the label
    (the label was edited since the last build) — the caller shows the label as stored. A written
    form that joins the label's words otherwise (``SSp-bfd`` for `ssp bfd`) is shown as written."""
    if not written or not same_form(written, label.strip().casefold()):
        return None
    return written if is_cased(written) else None


# ============================================================
# Impure boundary — the vocabulary in, the table out and back
# ============================================================


def load_vocabulary() -> tuple[list[tuple[str, str]], dict[str, list[str]]]:
    """Every text-bearing concept and its aliases — the whole vocabulary, not just the graph's.

    Definitions and the vocabulary search reach concepts off the graph, so the written forms cover
    them all. Read through the taxonomy's kind guard (``presence_query``, ADR-028 D4)."""
    from sqlalchemy import select

    from doc_assistant.db.models import ConceptAlias
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.taxonomy import presence_query

    concepts: list[tuple[str, str]] = []
    aliases: dict[str, list[str]] = defaultdict(list)
    with session_scope() as session:
        for row in session.execute(presence_query()).scalars():
            concepts.append((str(row.id), str(row.label)))
        ids = {cid for cid, _ in concepts}
        for arow in session.execute(select(ConceptAlias)).scalars():
            if str(arow.concept_id) in ids:
                aliases[str(arow.concept_id)].append(str(arow.alias))
    concepts.sort()
    return concepts, dict(aliases)


def replace_written_forms(forms: Sequence[WrittenForm]) -> int:
    """Replace the whole ``concept_written_forms`` table with ``forms``; return the row count.

    Whole-table, like the other derived skeleton tables: a form the library stopped using, or a
    concept since deleted, leaves nothing behind. Never touches ``concepts`` (ADR-043)."""
    from sqlalchemy import delete

    from doc_assistant.db.models import ConceptWrittenForm
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        session.execute(delete(ConceptWrittenForm))
        session.add_all(
            ConceptWrittenForm(
                concept_id=f.concept_id,
                form=f.form,
                written=f.written,
                uses=f.uses,
                documents=f.documents,
                variants_json=json.dumps(f.variants, ensure_ascii=False),
                votes_json=json.dumps(f.votes, ensure_ascii=False),
            )
            for f in forms
        )
    log.info("written_forms_replaced", rows=len(forms), cased=sum(1 for f in forms if f.cased))
    return len(forms)


def load_written_forms(
    concept_ids: Iterable[str] | None = None, *, session: Session | None = None
) -> dict[tuple[str, str], str]:
    """``(concept_id, form)`` → written spelling, from the last full build (``{}`` before one).

    ``session`` reads through a session the caller already holds, so a lookup made in the middle
    of a write does not open a second connection."""
    from sqlalchemy import select

    from doc_assistant.db.models import ConceptWrittenForm
    from doc_assistant.db.session import session_scope

    base = select(
        ConceptWrittenForm.concept_id, ConceptWrittenForm.form, ConceptWrittenForm.written
    )
    if concept_ids is None:
        statements = [base]
    else:
        ids = list(concept_ids)
        statements = [
            base.where(ConceptWrittenForm.concept_id.in_(ids[start : start + _ID_BATCH]))
            for start in range(0, len(ids), _ID_BATCH)
        ]

    def read(reader: Session) -> dict[tuple[str, str], str]:
        return {
            (str(c), str(f)): str(w)
            for stmt in statements
            for c, f, w in reader.execute(stmt).all()
        }

    if session is not None:
        return read(session)
    with session_scope() as own:
        return read(own)


def label_spellings(
    concepts: Sequence[tuple[str, str]], *, session: Session | None = None
) -> dict[str, str]:
    """``concept_id`` → the written spelling of its **label** form, for label-only matchers
    (definitions, epistemics). Concepts without one are absent."""
    stored = load_written_forms([cid for cid, _ in concepts], session=session)
    out: dict[str, str] = {}
    for concept_id, label in concepts:
        written = stored.get((concept_id, label.strip().casefold()))
        if written:
            out[concept_id] = written
    return out


def shown_labels(
    concepts: Sequence[tuple[str, str]], *, session: Session | None = None
) -> dict[str, str]:
    """``concept_id`` → how to **show** its label, for the rows the library writes in a case.

    The one place a payload asks how a concept's name is displayed (ADR-054: the name on every
    screen): the vocabulary search, the gap list, the taxonomy view and Manage keywords read it
    here, so they agree with the graph's nodes. A concept absent from the result is shown as its
    stored label — its written form is lower case, it has none, or no graph has been built since
    written forms existed."""
    spellings = label_spellings(concepts, session=session)
    out: dict[str, str] = {}
    for concept_id, label in concepts:
        shown = cased_label(label, spellings.get(concept_id))
        if shown:
            out[concept_id] = shown
    return out
