"""Stopping a turn while its answer is being written.

A model's stream blocks its reader until the next word, and before the first one that wait can be
half a minute on a local model. So a stop cannot be a flag the reader looks at between words:
:func:`stoppable` reads the stream as an async task, and a stop cancels that task, which closes the
connection to the model at once. The model then stops working, and stops billing, whether or not it
had written anything yet.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import AsyncIterator, Callable, Iterator


class StopSignal:
    """One turn's stop, set at most once, from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stopped = False
        self._callbacks: list[Callable[[], object]] = []

    @property
    def stopped(self) -> bool:
        return self._stopped

    def stop(self) -> None:
        """Ask the turn to end. A second call does nothing."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback()

    def on_stop(self, callback: Callable[[], object]) -> None:
        """Call ``callback`` at the stop, or now if it was already asked for."""
        with self._lock:
            if not self._stopped:
                self._callbacks.append(callback)
                return
        callback()


class _Loop:
    """The event loop every stoppable stream runs on, started at the first one.

    One loop for the process, not one per turn: the model clients keep their connections open
    between turns, and a connection belongs to the loop that opened it.
    """

    _lock = threading.Lock()
    _loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def get(cls) -> asyncio.AbstractEventLoop:
        with cls._lock:
            if cls._loop is None:
                cls._loop = asyncio.new_event_loop()
                threading.Thread(
                    target=cls._loop.run_forever, name="answer-streams", daemon=True
                ).start()
            return cls._loop


def stoppable(source: Callable[[], AsyncIterator[str]], stop: StopSignal) -> Iterator[str]:
    """Yield what ``source()`` yields, ending at once when ``stop`` is asked for.

    An error in the stream is raised here as it was; one caused by the stop is not. Closing this
    generator early cancels the stream as a stop does.
    """
    items: queue.SimpleQueue[str | Exception | None] = queue.SimpleQueue()  # None = the end

    async def read() -> None:
        try:
            async for item in source():
                items.put(item)
        except Exception as e:
            items.put(e)
            return
        items.put(None)

    task = asyncio.run_coroutine_threadsafe(read(), _Loop.get())
    stop.on_stop(task.cancel)
    stop.on_stop(lambda: items.put(None))
    try:
        while True:
            item = items.get()
            if item is None or stop.stopped:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        task.cancel()
