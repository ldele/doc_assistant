"""The line above an answer the library does not seem to cover (`read_surface.in_library`).

It comes with the search's own step, is kept in the turn's record so a reopened chat shows it,
costs no second search, and withholds nothing: the answer is written either way.
"""

from __future__ import annotations

import types
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from doc_assistant import app_settings
from doc_assistant.chat_controller import ChatController, Result, Session, Step
from doc_assistant.services import conversations

_ANSWER = "The passages do not say [1]."


class _Rag:
    def __init__(self, score: float, held: Iterable[str] | None) -> None:
        self.score, self.held = score, held
        self.searches = 0
        self.llm = types.SimpleNamespace(model="fake-model")
        self.provider, self.model = "ollama", "fake"

    def chunk_count(self) -> int:
        return 2

    def rewrite(self, question: str, history: Any, counter: object = None) -> str:
        return question

    def retrieve_with_scores(self, query: str, top_k: int = 10, **kw: object) -> list[Any]:
        self.searches += 1
        meta = {"document_id": "d1", "filename": "a.pdf", "chunk_index": 0}
        return [(Document(page_content="The rate is halved.", metadata=meta), self.score)]

    def library_holds(self, spellings: Iterable[str], *, scope: Any = None) -> bool:
        if self.held is None:
            raise RuntimeError("the index went away")
        return bool(set(self.held) & set(spellings))

    def stream_answer(self, question: str, docs: list[Document], **kw: object) -> Iterator[str]:
        yield _ANSWER


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    engine = create_engine(f"sqlite:///{tmp_path / 'line.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    yield tmp_path
    engine.dispose()


def _ask(rag: _Rag, session_id: str = "s") -> tuple[Step, Any]:
    events = list(
        ChatController(rag=rag).handle_message(  # type: ignore[arg-type]
            Session(session_id=session_id), "How does YOLO detect objects?"
        )
    )
    found = next(e for e in events if isinstance(e, Step) and e.phase == "found")
    return found, next(e.result for e in events if isinstance(e, Result))


def test_an_uncovered_question_says_so_and_is_still_answered(temp_db: Path) -> None:
    rag = _Rag(0.02, held=["detect"])
    found, result = _ask(rag)
    assert found.little is True and [d.document_id for d in found.documents] == ["d1"]
    assert result.answer == _ANSWER
    nearest = [{"document_id": "d1", "filename": "a.pdf", "passages": 1}]
    assert result.context["nearest"] == nearest
    assert rag.searches == 1, "the check reads the passages the turn already found"

    detail = conversations.get_conversation("s")
    assert detail is not None and detail.turns[0].context is not None
    assert detail.turns[0].context["nearest"] == nearest


@pytest.mark.parametrize(
    ("score", "held"),
    [
        (0.02, ["yolo", "detect", "objects"]),  # *little*: no telling, so nothing is said
        (0.9, ["detect"]),
        (0.02, None),  # a check that fails costs its line, never the answer
    ],
)
def test_nothing_is_said_when_the_check_cannot_tell(
    temp_db: Path, score: float, held: list[str] | None
) -> None:
    found, result = _ask(_Rag(score, held))
    assert found.little is False
    assert result.answer == _ANSWER
    assert "nearest" not in result.context
