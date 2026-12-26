"""`ServerErrorCorsMiddleware`: a 500 only before a response starts; the error always re-raises.

The window-facing half (the 500 names the window's origin) is in `test_api_window_origins.py`.
"""

from __future__ import annotations

import asyncio

import pytest
from apps.api.server_errors import ServerErrorCorsMiddleware
from pydantic import BaseModel
from starlette.types import Message, Receive, Scope, Send


class _Key(BaseModel):
    key: str
    verify: bool


async def _raises_before_sending(scope: Scope, receive: Receive, send: Send) -> None:
    raise RuntimeError("before")


async def _raises_mid_stream(scope: Scope, receive: Receive, send: Send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"data: token\n\n", "more_body": True})
    raise RuntimeError("mid-stream")


async def _receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


async def _run(app: object) -> list[Message]:
    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {"type": "http", "method": "GET", "path": "/x", "headers": []}
    with pytest.raises(RuntimeError):
        await ServerErrorCorsMiddleware(app)(scope, _receive, send)  # type: ignore[arg-type]
    return sent


def test_an_error_before_sending_answers_500_then_reraises() -> None:
    sent = asyncio.run(_run(_raises_before_sending))
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert [m["status"] for m in starts] == [500]


def test_an_error_mid_stream_sends_no_second_response() -> None:
    sent = asyncio.run(_run(_raises_mid_stream))
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert [m["status"] for m in starts] == [200]


def test_a_body_that_does_not_fit_is_refused_without_repeating_it() -> None:
    """The window shows this answer, and a malformed *save this key* holds the key."""
    from apps.api.guards import add_guards
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    add_guards(app)

    @app.post("/key")
    def save(body: _Key) -> None: ...

    client = TestClient(app, headers={"host": "127.0.0.1"})
    for sent in ({"key": "made-up-key-1"}, {"key": ["made-up-key-1"], "verify": "no"}):
        answer = client.post("/key", json=sent)
        assert answer.status_code == 422
        assert answer.json()["detail"][0]["loc"][0] == "body"
        assert "made-up-key-1" not in answer.text
