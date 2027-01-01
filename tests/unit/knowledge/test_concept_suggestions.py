"""Suggested concepts (``knowledge/concept_suggestions.py``, ADR-080): what is offered and in what
order, and that an answer is the user's — kept over a rebuild, and taken back without loss."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import select

from doc_assistant.db.models import Concept, ConceptAlias, ConceptSuggestionAnswer, Document
from doc_assistant.db.session import session_scope
from doc_assistant.knowledge import concept_suggestions as cs

# ---------- the pure half ----------

_TEXT = {
    "a": "We study dense retrieval for search. Experimental results are good. "
    "We use maximum inner product search (MIPS) to find them.",
    "b": "A model for dense retrieval is trained. Experimental results are mixed.",
}
_PASSAGES = [(f"{d}:p0", d, text) for d, text in _TEXT.items()]
_OWN = {"a": "ColBERT: Efficient and Effective Passage Search", "b": "Learning to Search"}
_CITED = [
    "Dense retrieval of passages",
    "A survey of dense retrieval",
    "Attention is all you need",
]


def _labels(found: list[cs.Suggestion]) -> list[str]:
    return [s.label for s in found]


def test_an_empty_library_has_nothing_to_suggest() -> None:
    assert cs.suggest([], {}, []) == []


def test_a_phrase_papers_share_and_titles_name_is_offered() -> None:
    found = {s.label: s for s in cs.suggest(_PASSAGES, _OWN, _CITED)}
    dense = found["dense retrieval"]
    assert dense.sources == ("shared",) and dense.document_ids == ("a", "b") and dense.titles == 2
    assert any("dense retrieval" in e.sentence for e in dense.evidence)
    # Both papers write it, and no title does.
    assert "experimental results" not in {name.casefold() for name in found}


def test_a_phrase_with_a_short_form_is_offered_from_one_paper() -> None:
    found = {s.label: s for s in cs.suggest(_PASSAGES, _OWN, _CITED)}
    spelled = found["maximum inner product search"]
    assert spelled.sources == ("spelled_out",) and spelled.short_forms == ("MIPS",)


def test_the_name_a_paper_gives_its_work() -> None:
    assert cs.paper_name("ColBERT: Efficient and Effective Passage Search") == "ColBERT"
    assert cs.paper_name("Attention is all you need") is None
    assert cs.paper_name("ORDER MATTERS: SEQUENCE TO SEQUENCE FOR SETS") is None


def test_a_plural_is_the_same_phrase() -> None:
    assert cs.phrase_key("neural networks") == cs.phrase_key("Neural network")
    assert cs.phrase_key("fine-tuning") == cs.phrase_key("fine tuning")


def test_what_papers_are_about_comes_before_what_they_all_do() -> None:
    def s(label: str, documents: int, titles: int) -> cs.Suggestion:
        return cs.Suggestion(
            key=label,
            label=label,
            sources=("shared",),
            document_ids=tuple(f"d{i}" for i in range(documents)),
            titles=titles,
            short_forms=(),
            evidence=(),
        )

    rows = [
        s("learning rate", 20, 4),
        s("question answering", 7, 35),
        s("retrieval", 19, 45),
        s("one paper", 1, 0),
    ]
    assert _labels(sorted(rows, key=cs._reading_order)) == [
        "question answering",
        "learning rate",
        "retrieval",  # a single word, after the phrases
        "one paper",
    ]


# ---------- the library's half ----------


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    monkeypatch.setattr(
        "doc_assistant.knowledge.concept_skeleton.load_presence_inputs", lambda: _PASSAGES
    )
    monkeypatch.setattr(cs, "_load_titles", lambda: (_OWN, _CITED))
    with session_scope() as s:
        for d, title in _OWN.items():
            s.add(
                Document(
                    id=d,
                    filename=f"{d}.pdf",
                    source_original=d,
                    doc_hash=d,
                    format="pdf",
                    title=title,
                )
            )
    yield
    engine.dispose()


def _concepts() -> dict[str, bool]:
    with session_scope() as s:
        return {c.label: bool(c.graph_include) for c in s.execute(select(Concept)).scalars()}


KEY = cs.phrase_key("dense retrieval")


def test_a_dry_run_writes_nothing(library: None) -> None:
    assert cs.build_concept_suggestions(apply=False).suggestions
    listing = cs.load_suggestions()
    assert listing.built_at is None and listing.waiting == [] and listing.answered == []


def test_a_build_offers_and_never_writes_the_vocabulary(library: None) -> None:
    first = cs.build_concept_suggestions(apply=True)
    again = cs.build_concept_suggestions(apply=True)
    assert first.suggestions == again.suggestions
    listing = cs.load_suggestions()
    assert listing.built_at is not None
    assert listing.waiting == first.suggestions  # what is stored reads back whole
    assert _concepts() == {}


def test_taking_one_on_makes_the_concept_and_outlives_a_rebuild(library: None) -> None:
    cs.build_concept_suggestions(apply=True)
    assert cs.answer_suggestion(KEY, "taken") is not None
    assert _concepts() == {"dense retrieval": True}
    cs.build_concept_suggestions(apply=True)
    listing = cs.load_suggestions()
    assert KEY not in {s.key for s in listing.waiting}
    assert listing.answered == [(KEY, "dense retrieval", "taken")]


def test_undo_deletes_a_concept_nobody_touched(library: None) -> None:
    cs.build_concept_suggestions(apply=True)
    cs.answer_suggestion(KEY, "taken")
    assert cs.undo_answer(KEY) is True
    assert _concepts() == {}
    assert KEY in {s.key for s in cs.load_suggestions().waiting}
    assert cs.undo_answer(KEY) is False  # nothing left to take back


def test_undo_keeps_a_concept_somebody_added_to(library: None) -> None:
    cs.build_concept_suggestions(apply=True)
    concept_id = cs.answer_suggestion(KEY, "taken")
    assert concept_id is not None
    with session_scope() as s:
        s.add(ConceptAlias(concept_id=concept_id, alias="neural retrieval"))
    cs.undo_answer(KEY)
    assert _concepts() == {"dense retrieval": False}  # a term again, with its form


def test_a_term_is_promoted_and_goes_back_to_a_term(library: None) -> None:
    with session_scope() as s:
        s.add(Concept(id="t", label="Dense Retrieval", kind="concept", graph_include=False))
    cs.build_concept_suggestions(apply=True)
    offered = next(s for s in cs.load_suggestions().waiting if s.key == KEY)
    assert offered.term_id == "t"
    assert cs.answer_suggestion(KEY, "taken") == "t"
    assert _concepts() == {"Dense Retrieval": True}
    cs.undo_answer(KEY)
    assert _concepts() == {"Dense Retrieval": False}


def test_what_is_a_concept_already_is_not_offered(library: None) -> None:
    with session_scope() as s:
        s.add(Concept(id="c", label="dense retrieval", kind="concept", graph_include=True))
    cs.build_concept_suggestions(apply=True)
    assert KEY not in {s.key for s in cs.load_suggestions().waiting}


def test_not_a_concept_is_remembered_and_writes_no_concept(library: None) -> None:
    cs.build_concept_suggestions(apply=True)
    assert cs.answer_suggestion(KEY, "not_concept") is None
    assert _concepts() == {}
    cs.build_concept_suggestions(apply=True)
    assert KEY not in {s.key for s in cs.load_suggestions().waiting}


def test_a_deleted_documents_suggestions_go_with_it(library: None) -> None:
    cs.build_concept_suggestions(apply=True)
    with session_scope() as s:
        s.delete(s.get(Document, "a"))
    waiting = {s.label: s for s in cs.load_suggestions().waiting}
    assert waiting["dense retrieval"].document_ids == ("b",)
    assert all(e.document_id == "b" for e in waiting["dense retrieval"].evidence)
    assert "maximum inner product search" not in waiting


def test_an_unknown_key_is_refused(library: None) -> None:
    with pytest.raises(cs.UnknownSuggestionError):
        cs.answer_suggestion("nope", "taken")
    with session_scope() as s:
        assert s.execute(select(ConceptSuggestionAnswer)).first() is None
