"""*Is it in my library?* (`read_surface.in_library`): three outcomes from two signals.

Its rule was measured on questions with known answers (`tests/eval/baselines/
in_library_2026-12-24.md`); these tests pin the rule's shape, offline.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document as Chunk

from doc_assistant import read_surface as rs
from doc_assistant.db.models import Document, Folder
from doc_assistant.db.session import session_scope
from doc_assistant.read_surface import in_library
from doc_assistant.read_surface.in_library import judge, subject_words, word_forms


class _Words:
    """A library that holds these words and no others."""

    def __init__(self, *words: str, unknown: bool = False) -> None:
        self.words, self.unknown = set(words), unknown
        self.scopes: list[frozenset[str] | None] = []

    def __call__(
        self, spellings: Iterable[str], *, scope: frozenset[str] | None = None
    ) -> bool | None:
        self.scopes.append(scope)
        return None if self.unknown else bool(self.words & set(spellings))


def _found(text: str, score: float, **meta: Any) -> tuple[Chunk, float]:
    return (Chunk(page_content=text, metadata=meta), score)


# --- the words of a question ---------------------------------------------------------------- #


def test_only_the_words_that_name_the_subject_are_kept() -> None:
    assert subject_words("Could you talk to me about different RAG pipelines ?") == [
        "rag",
        "pipelines",
    ]
    assert subject_words("What is a cross-encoder reranker?") == ["cross", "encoder", "reranker"]
    assert subject_words("What is it?") == []


def test_a_plural_and_the_other_sides_spelling_are_the_same_word() -> None:
    assert "transformer" in word_forms("transformers")
    assert "networks" in word_forms("network")
    assert "optimization" in word_forms("optimisation")
    assert "optimising" in word_forms("optimizing")
    assert "grading" not in word_forms("grades")


# --- the three outcomes --------------------------------------------------------------------- #

_QUESTION = "How does YOLO detect objects in a picture?"
_ABOUT = "We detect objects in a picture with one network."
_APART = "The learning rate is halved every epoch."


@pytest.mark.parametrize(
    ("text", "score", "held", "outcome", "missing"),
    [
        (_ABOUT, 0.9, ("yolo", "detect", "objects", "picture"), "found", []),
        # A high score alone: the reranker likes a passage of a library without the subject.
        (_APART, 0.9, ("detect", "objects"), "little", ["YOLO", "picture"]),
        # A low score alone: the paper says it in other words.
        (_APART, 0.05, ("yolo", "detect", "objects", "picture"), "little", []),
        (_APART, 0.05, ("detect", "objects", "picture"), "not_found", ["YOLO"]),
        # One word is nowhere, but the passage holds most of the question: a mistyped name.
        (_ABOUT, 0.05, ("detect", "objects", "picture"), "little", []),
    ],
)
def test_the_two_signals_agree_or_the_outcome_is_little(
    text: str, score: float, held: tuple[str, ...], outcome: str, missing: list[str]
) -> None:
    verdict = judge(_QUESTION, [_found(text, score)], _Words(*held))
    assert (verdict.outcome, verdict.missing) == (outcome, missing)


@pytest.mark.parametrize(
    "question",
    [
        "Qu'est-ce que l'apprentissage r\u00e9siduel ?",
        "Wie funktioniert ein Aufmerksamkeitsmechanismus?",
        "\u6ce8\u610f\u673a\u5236",
    ],
)
def test_another_language_is_never_not_found(question: str) -> None:
    """Its words are missing from an English library whatever the subject."""
    assert judge(question, [_found(_APART, 0.01)], _Words()).outcome == "little"


def test_without_a_keyword_index_nothing_is_not_found() -> None:
    verdict = judge(_QUESTION, [_found(_APART, 0.01)], _Words(unknown=True))
    assert verdict.outcome == "little"


def test_ordinary_words_a_small_library_lacks_do_not_count() -> None:
    question = "Please tell me what happens to the gradients"
    assert judge(question, [_found(_APART, 0.05)], _Words("gradients")).outcome == "little"


def test_a_hyphenated_word_is_known_whole() -> None:
    words = _Words("cross-encoder", "cross")
    assert judge("cross-encoder", [_found(_APART, 0.05)], words).outcome == "little"
    assert judge("encoder", [_found(_APART, 0.05)], words).outcome == "not_found"


def test_nothing_retrieved_is_not_found() -> None:
    assert judge("BM25", [], _Words("bm25")).outcome == "not_found"


# --- the tool ------------------------------------------------------------------------------- #


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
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
    yield
    engine.dispose()


def _add(name: str, folder: str | None = None) -> tuple[str, str | None]:
    with session_scope() as session:
        doc = Document(
            filename=name,
            source_original=f"C:/{name}",
            doc_hash=f"h-{name}",
            format="pdf",
            title=f"Title of {name}",
        )
        session.add(doc)
        if folder is not None:
            doc.folders.append(Folder(name=folder))
        session.flush()
        return str(doc.id), str(doc.folders[0].id) if folder is not None else None


class _Retrieve:
    def __init__(self, *found: tuple[Chunk, float]) -> None:
        self.found = list(found)
        self.scopes: list[frozenset[str] | None] = []

    def __call__(
        self, question: str, top_k: int, *, scope: frozenset[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        self.scopes.append(scope)
        return self.found[:top_k]


def test_an_empty_library_is_answered_without_a_search(library: None) -> None:
    retrieve = _Retrieve(_found(_ABOUT, 0.9))
    check = rs.check_library(retrieve, _Words(), "BM25")
    assert (check.outcome, check.documents, check.missing_words) == ("not_found", [], [])
    assert check.meaning == "The library holds no documents yet."
    assert retrieve.scopes == []


def test_the_nearest_documents_come_with_their_passages(library: None) -> None:
    one, _ = _add("one.pdf")
    two, _ = _add("two.pdf")
    retrieve = _Retrieve(
        _found(_APART, 0.4, document_id=two, filename="two.pdf", parent_index=0),
        _found(_APART, 0.3, document_id=one, filename="one.pdf", parent_index=0),
        _found(_APART, 0.2, document_id=two, filename="two.pdf", parent_index=1),
    )
    check = rs.check_library(retrieve, _Words("detect"), _QUESTION)
    assert check.outcome == "not_found" and "YOLO" in check.missing_words
    assert [(d.title, len(d.passages)) for d in check.documents] == [
        ("Title of two.pdf", 2),
        ("Title of one.pdf", 1),
    ]
    assert check.count == 2
    assert all("<source" in p.fenced for d in check.documents for p in d.passages)


def test_found_shows_only_the_passages_that_are_likely(library: None) -> None:
    one, _ = _add("one.pdf")
    retrieve = _Retrieve(
        _found(_ABOUT, 0.9, document_id=one, parent_index=0),
        _found(_APART, 0.01, document_id=one, parent_index=1),
    )
    check = rs.check_library(retrieve, _Words("yolo", "detect", "objects", "picture"), _QUESTION)
    assert check.outcome == "found"
    assert [p.score for d in check.documents for p in d.passages] == [0.9]


def test_a_folder_is_checked_alone(library: None) -> None:
    _, folder_id = _add("one.pdf", folder="Vision")
    retrieve, words = _Retrieve(_found(_APART, 0.01)), _Words()
    rs.check_library(retrieve, words, "YOLO", folder_id=folder_id)
    assert retrieve.scopes == [frozenset({"h-one.pdf"})]
    assert words.scopes == [frozenset({"h-one.pdf"})]
    unknown = rs.check_library(retrieve, words, "YOLO", folder_id="nope")
    assert unknown.meaning == "No folder has this id." and unknown.documents == []


def test_the_likely_mark_is_the_scores_midpoint() -> None:
    assert in_library.LIKELY == 0.5, "a sigmoid's midpoint, never a value fitted to a library"


def test_a_pasted_text_is_not_looked_up_word_by_word() -> None:
    """One look-up a word, and in a folder each reads passages: 147 words took 4.8 s."""
    asked: list[object] = []

    def holds(spellings: Any, *, scope: Any = None) -> bool:
        asked.append(spellings)
        return False

    pasted = "what is " + " ".join(f"zq{chr(97 + i)}x" for i in range(26))
    assert judge(pasted, [_found("other words", 0.01)], holds).outcome == "little"
    assert asked == []
