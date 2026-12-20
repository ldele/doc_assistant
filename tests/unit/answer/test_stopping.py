"""Stopping a stream: it ends at once, the model's side of it is closed, and nothing is lost.

No model and no network: the stream is an async generator that waits where a model would.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator

import pytest

from doc_assistant.answer.stopping import StopSignal, stoppable

WAIT = 5.0  # far over what any of this takes; only a hang reaches it


def test_a_stream_that_is_not_stopped_yields_everything() -> None:
    async def source() -> AsyncIterator[str]:
        for word in ("one ", "two ", "three"):
            yield word

    assert "".join(stoppable(source, StopSignal())) == "one two three"


def test_a_stop_before_the_first_word_ends_the_wait_and_closes_the_stream() -> None:
    waiting, closed = threading.Event(), threading.Event()

    async def source() -> AsyncIterator[str]:
        try:
            waiting.set()
            await asyncio.sleep(3600)  # a model reading its passages
            yield "never"
        finally:
            closed.set()

    stop, seen = StopSignal(), list[str]()
    reader = threading.Thread(target=lambda: seen.extend(stoppable(source, stop)), daemon=True)
    reader.start()
    assert waiting.wait(WAIT)
    stop.stop()
    reader.join(WAIT)
    assert not reader.is_alive()
    assert closed.wait(WAIT), "the model's stream was left open"
    assert seen == []


def test_a_stop_between_words_keeps_the_words_before_it() -> None:
    closed = threading.Event()

    async def source() -> AsyncIterator[str]:
        try:
            for n in range(10_000):
                yield f"w{n} "
                await asyncio.sleep(0.001)
        finally:
            closed.set()

    stop, seen = StopSignal(), list[str]()
    for word in stoppable(source, stop):
        seen.append(word)
        if len(seen) == 5:
            stop.stop()
    assert seen == [f"w{n} " for n in range(5)]
    assert closed.wait(WAIT)


def test_an_error_in_the_stream_is_raised_as_it_was() -> None:
    async def source() -> AsyncIterator[str]:
        yield "half "
        raise ConnectionError("the server went away")

    words = stoppable(source, StopSignal())
    assert next(words) == "half "
    with pytest.raises(ConnectionError, match="went away"):
        next(words)


def test_an_early_stop_is_not_missed_and_a_second_one_does_nothing() -> None:
    stop, calls = StopSignal(), list[int]()
    stop.on_stop(lambda: calls.append(1))
    stop.stop()
    stop.stop()
    assert calls == [1]
    stop.on_stop(lambda: calls.append(2))  # asked for already: called now
    assert calls == [1, 2]

    async def source() -> AsyncIterator[str]:
        yield "late"

    assert list(stoppable(source, stop)) == []


def test_streams_share_one_loop() -> None:
    """The model clients keep connections open between turns, and each belongs to its loop."""
    loops: list[asyncio.AbstractEventLoop] = []

    async def source() -> AsyncIterator[str]:
        loops.append(asyncio.get_running_loop())
        yield "x"

    for _ in range(2):
        list(stoppable(source, StopSignal()))
    assert loops[0] is loops[1]


def test_a_compatible_server_is_closed_at_its_next_word(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its client is a blocking one (ADR-060), so a stop reaches it one word later."""
    from langchain_core.documents import Document

    from doc_assistant.answer.pipeline import RAGPipeline
    from doc_assistant.providers import compatible_chat

    closed, sent = threading.Event(), list[int]()

    def endless(*_: object) -> Iterator[str]:
        try:
            for n in range(10_000):
                sent.append(n)
                yield f"w{n} "
                time.sleep(0.01)
        finally:
            closed.set()

    monkeypatch.setattr(compatible_chat, "stream_chat", endless)
    llm = compatible_chat.CompatibleChatModel(
        provider_id="x", name_shown="X", address="http://127.0.0.1:9/v1", model="m"
    )
    stop, seen = StopSignal(), list[str]()
    passages = [Document(page_content="A passage.")]
    for word in RAGPipeline.stream_answer(None, "q", passages, llm=llm, stop=stop):  # type: ignore[arg-type]
        seen.append(word)
        if len(seen) == 3:
            stop.stop()
    assert seen == ["w0 ", "w1 ", "w2 "]
    assert closed.wait(WAIT), "the server's stream was left open"
    assert len(sent) < 50
