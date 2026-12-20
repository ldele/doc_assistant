"""*Stop*: what a stopped turn keeps, and that every place showing it says it was stopped.

The decision is `docs/specs/chat-interface-pass.md` § "Stop". Deterministic: the real pipeline's
answer stream over a fake model, a temp SQLite, no network, no paid call.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableGenerator
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from doc_assistant import chat_controller
from doc_assistant.answer.pipeline import RAGPipeline
from doc_assistant.answer.stopping import StopSignal
from doc_assistant.chat_controller import ChatController, Result, Session, Step, Token
from doc_assistant.db import session as session_mod
from doc_assistant.db.models import AnswerClaim, AnswerRecord, Base
from doc_assistant.db.session import session_scope
from doc_assistant.read_surface import conversations as surface
from doc_assistant.services import chat_setup, conversations

WORDS = ["Release ", "falls ", "with ", "age ", "[1]. ", "Density ", "drops ", "too."]


@pytest.fixture(autouse=True)
def _reviewer_must_not_run(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: list[str] = []
    monkeypatch.setattr("doc_assistant.providers.llm.reviewer_available", lambda p=None: True)
    monkeypatch.setattr(
        "doc_assistant.providers.llm.get_reviewer_client",
        lambda *a, **k: asked.append("reviewer"),
    )
    return asked


@pytest.fixture(autouse=True)
def _temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(chat_controller.app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    engine = create_engine(f"sqlite:///{tmp_path / 'stop.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(session_mod, "_SessionLocal", sessionmaker(bind=engine, future=True))
    yield
    engine.dispose()


class _Rag:
    """The pipeline's real ``stream_answer`` over a fake model that writes a word at a time."""

    provider, model = "anthropic", "claude-haiku-4-5-20251001"

    def __init__(self) -> None:
        async def write(_: AsyncIterator[Any]) -> AsyncIterator[AIMessageChunk]:
            for word in WORDS:
                yield AIMessageChunk(content=word)
                await asyncio.sleep(0.01)

        self.llm = RunnableGenerator(write)
        self.on_search = lambda: None
        self.rewritten_from: list[list[dict[str, str]]] = []

    def chunk_count(self) -> int:
        return 1

    def rewrite(self, question: str, history: list[dict[str, str]], counter: object = None) -> str:
        self.rewritten_from.append(list(history))
        return question

    def retrieve_with_scores(self, query: str, top_k: int = 10, **kw: object) -> list[Any]:
        self.on_search()
        return [(Document(page_content="A passage.", metadata={"filename": "a.pdf"}), 0.01)]

    def stream_answer(self, *a: Any, **kw: Any) -> Iterator[str]:
        return RAGPipeline.stream_answer(self, *a, **kw)  # type: ignore[arg-type]


def _ask(
    controller: ChatController, session: Session, after: int | None, text: str = "q"
) -> list[Any]:
    """One turn, stopped once ``after`` words are in (``None`` = left to finish)."""
    stop, events, words = StopSignal(), list[Any](), 0
    for event in controller.handle_message(session, text, stop=stop):
        events.append(event)
        words += isinstance(event, Token)
        if words == after:
            stop.stop()
    return events


def _result(events: list[Any]) -> Any:
    (result,) = [e.result for e in events if isinstance(e, Result)]
    return result


def test_a_stopped_answer_is_kept_marked_and_not_checked(_reviewer_must_not_run) -> None:
    events = _ask(ChatController(rag=_Rag()), Session(session_id="c1"), after=3)
    result = _result(events)
    assert result.stopped and result.answer == "Release falls with "
    assert [s.n for s in result.sources] == [1]
    assert result.claims == [] and result.flagged_claims == []
    assert "not checked" in result.provenance_card_md
    assert "may still bill" in result.provenance_card_md  # a provider that bills
    assert [e.phase for e in events if isinstance(e, Step)] == ["searching", "found"]
    assert _reviewer_must_not_run == []  # its one weak passage would call the reviewer otherwise
    with session_scope() as s:
        row = s.execute(select(AnswerRecord)).scalar_one()
        assert row.stopped is True and row.answer == "Release falls with "
        assert row.token_input is None and row.token_output is None  # unknown, not zero
        assert s.execute(select(AnswerClaim)).first() is None


def test_an_answer_left_to_finish_is_not_stopped() -> None:
    result = _result(_ask(ChatController(rag=_Rag()), Session(session_id="c1"), after=None))
    assert not result.stopped and result.answer == "".join(WORDS) and result.claims


def test_every_place_that_shows_a_stopped_answer_says_so() -> None:
    controller, session = ChatController(rag=_Rag()), Session(session_id="c1")
    _ask(controller, session, after=3)
    _ask(controller, session, after=None, text="q2")
    client = TestClient(create_app(controller=controller))
    turns = client.get("/api/conversations/c1").json()["turns"]
    assert [t["stopped"] for t in turns] == [True, False]
    (record,) = [surface.get_conversation("c1")]
    assert record is not None and [t.stopped for t in record.turns] == [True, False]
    for dev in (False, True):
        assert conversations.export_all_conversations(dev=dev).markdown.count("_Stopped") == 1


def test_a_follow_up_remembers_the_words_it_was_given() -> None:
    rag = _Rag()
    controller, session = ChatController(rag=rag), Session(session_id="c1")
    _ask(controller, session, after=3)
    _ask(controller, session, after=None, text="and then?")
    assert rag.rewritten_from[0][-1]["content"] == "Release falls with "
    # The same memory when the chat is reopened and continued from its records.
    assert chat_setup.carried_exchanges("c1").messages[1]["content"] == "Release falls with"


@pytest.mark.parametrize("when", ["before the search", "during the search", "before a word"])
def test_stopped_before_the_first_word_leaves_nothing(when: str) -> None:
    rag, session, stop = _Rag(), Session(session_id="c1"), StopSignal()
    controller = ChatController(rag=rag)
    if when == "before the search":
        stop.stop()
    elif when == "during the search":
        rag.on_search = stop.stop
    events = []
    for event in controller.handle_message(session, "q", stop=stop):
        events.append(event)
        if isinstance(event, Step) and event.phase == "found":
            stop.stop()
    result = _result(events)
    assert result.stopped and result.answer == "" and result.record_id is None
    assert not [e for e in events if isinstance(e, Token)]
    assert session.history == [] and session.export_turns == []
    with session_scope() as s:
        assert s.execute(select(AnswerRecord)).first() is None


def test_a_session_stops_only_the_turn_that_is_running() -> None:
    session = Session(session_id="c1")
    assert session.stop_turn() is False
    first = session.begin_turn()
    session.end_turn(first)
    second = session.begin_turn()
    session.end_turn(first)  # a late close of the first turn leaves the second alone
    assert session.stop_turn() is True
    assert second.stopped and not first.stopped
