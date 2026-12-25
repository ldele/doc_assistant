"""The model that ranks passages starts loading while a question is typed, and is loaded once."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from doc_assistant.answer import pipeline
from doc_assistant.answer.pipeline import RAGPipeline
from doc_assistant.chat_controller import ChatController

WAIT = 10.0


class _Encoder:
    """Stands in for the cross-encoder: its load waits until the test lets it end."""

    loads = 0
    may_end = threading.Event()
    failures = 0

    def __init__(self, *_: object, **__: object) -> None:
        type(self).loads += 1
        assert type(self).may_end.wait(WAIT)
        if type(self).failures:
            type(self).failures -= 1
            raise OSError("no such file")


@pytest.fixture
def encoder(monkeypatch: pytest.MonkeyPatch) -> type[_Encoder]:
    _Encoder.loads, _Encoder.failures, _Encoder.may_end = 0, 0, threading.Event()
    monkeypatch.setattr(pipeline, "CrossEncoder", _Encoder)
    return _Encoder


def _controller(chunks: int = 7) -> ChatController:
    rag: Any = RAGPipeline.__new__(RAGPipeline)
    rag._reranker = None
    rag.chunk_count = lambda: chunks
    return ChatController(rag=rag)


def _loaded(controller: ChatController) -> bool:
    end = time.monotonic() + WAIT
    while not controller.rag.reranker_loaded and time.monotonic() < end:
        time.sleep(0.01)
    return controller.rag.reranker_loaded


def test_it_returns_before_the_load_ends_and_starts_it_once(encoder: type[_Encoder]) -> None:
    controller = _controller()
    assert controller.prepare_search() is True
    assert not controller.rag.reranker_loaded
    assert controller.prepare_search() is False  # under way
    encoder.may_end.set()
    assert _loaded(controller)
    assert controller.prepare_search() is False  # in memory
    assert encoder.loads == 1


def test_a_question_sent_during_the_load_waits_for_it(encoder: type[_Encoder]) -> None:
    controller = _controller()
    controller.prepare_search()
    got: list[object] = []
    question = threading.Thread(target=lambda: got.append(controller.rag.reranker))
    question.start()
    time.sleep(0.05)
    assert got == []
    encoder.may_end.set()
    question.join(WAIT)
    assert got == [controller.rag.reranker]
    assert encoder.loads == 1


def test_an_empty_library_loads_nothing(encoder: type[_Encoder]) -> None:
    assert _controller(chunks=0).prepare_search() is False
    assert encoder.loads == 0


def test_a_failed_load_is_tried_again(encoder: type[_Encoder]) -> None:
    encoder.failures = 1
    encoder.may_end.set()
    controller = _controller()
    controller.prepare_search()
    preparing = controller._preparing
    assert preparing is not None
    preparing.join(WAIT)
    assert not controller.rag.reranker_loaded
    assert controller.rag.reranker is not None  # the question's own load
    assert encoder.loads == 2
