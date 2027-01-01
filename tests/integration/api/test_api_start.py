"""The engine answers first and opens the library behind that (ADR-062, choices 8 and 1).

What these hold: the light front serves provider setup and the update check while the library is
opening, refuses everything else with one sentence, hands over to the whole app once, and stays up
with the reason when the library cannot be opened. ``load`` stands in for the real opening, so no
model, database or network is touched; one test reads a fresh process for what the front imports.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from apps.api.main import create_app
from apps.api.start import EngineFront, Opening, open_library
from fastapi import FastAPI
from fastapi.testclient import TestClient

from doc_assistant import app_settings, config
from doc_assistant.providers import credentials, llm


class _Controller:
    """A controller that records what the hand-over asks of it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def chunk_count(self) -> int:
        return 7

    def refresh_chat_model(self) -> tuple[str, str]:
        self.calls.append("refresh")
        return app_settings.effective_llm()

    def prepare_chat_model(self) -> None:
        self.calls.append("prepare:" + "/".join(app_settings.effective_llm()))

    def reconfigure(self, provider: str, model: str) -> None:
        self.calls.append(f"reconfigure:{provider}/{model}")
        app_settings.set_llm_selection(provider, model)


class _Start:
    """A front whose library opens when the test says so."""

    def __init__(self) -> None:
        self.may_open = threading.Event()
        self.controller = _Controller()
        self.error: Exception | None = None
        self.front = EngineFront(load=self._load)

    def _load(self, opening: Opening) -> FastAPI:
        opening.at("opening your library", "database")
        assert self.may_open.wait(timeout=20)
        if self.error is not None:
            raise self.error
        return create_app(controller=self.controller)  # type: ignore[arg-type]


def _until(check: object, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():  # type: ignore[operator]
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Start]:
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(credentials, "CREDENTIALS_PATH", tmp_path / "credentials.json")
    monkeypatch.setattr(llm, "ollama_probe", lambda: (True, ("llama3.1:8b",), None))
    monkeypatch.setattr("doc_assistant.library.count_documents", lambda: 2)
    made = _Start()
    yield made
    made.may_open.set()  # never leave the opening thread waiting


def test_health_names_the_stage_and_is_not_a_200_until_the_library_is_open(start: _Start) -> None:
    with TestClient(start.front) as client:
        _until(lambda: start.front.opening.stage == "opening your library")
        waiting = client.get("/api/health")
        assert waiting.status_code == 503
        body = waiting.json()
        assert (body["status"], body["stage"]) == ("starting", "opening your library")
        assert body["seconds"] >= 0
        assert body["version"]

        start.may_open.set()
        _until(lambda: client.get("/api/health").status_code == 200)
        opened = client.get("/api/health").json()
        assert (opened["document_count"], opened["chunk_count"]) == (2, 7)


def test_health_answers_when_the_documents_cannot_be_counted(
    start: _Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable() -> int:
        raise RuntimeError("no such table: documents")

    monkeypatch.setattr("doc_assistant.library.count_documents", unreadable)
    start.may_open.set()
    with TestClient(start.front) as client:
        _until(lambda: client.get("/api/health").status_code == 200)
        assert client.get("/api/health").json()["document_count"] is None


def test_provider_setup_works_while_the_library_is_opening(start: _Start) -> None:
    with TestClient(start.front) as client:
        state = client.post("/api/setup/probe").json()
        ollama = next(p for p in state["providers"] if p["id"] == "ollama")
        assert ollama["reachable"] is True

        documents = next(s for s in state["steps"] if s["id"] == "documents")
        assert documents["status"] == "Opening"
        assert documents["waiting"] is True
        assert "Nothing indexed" not in documents["detail"]  # nobody has looked yet

        chosen = client.post(
            "/api/setup/answering", json={"provider": "ollama", "model": "llama3.1:8b"}
        )
        assert chosen.status_code == 200
        assert chosen.json()["active_model"] == "llama3.1:8b"
        assert app_settings.get_llm_selection() == ("ollama", "llama3.1:8b")
        assert client.get("/api/updates").status_code == 200


def test_a_choice_made_while_opening_reaches_the_model_the_library_opens_with(
    start: _Start,
) -> None:
    with TestClient(start.front) as client:
        client.post("/api/setup/answering", json={"provider": "ollama", "model": "chosen:1b"})
        start.may_open.set()
        _until(lambda: start.controller.calls)
        assert start.controller.calls == ["prepare:ollama/chosen:1b"]

        # From here the same route goes through the controller, which swaps the live model.
        client.post("/api/setup/answering", json={"provider": "ollama", "model": "later:1b"})
        assert start.controller.calls[-1] == "reconfigure:ollama/later:1b"


@pytest.mark.parametrize("opening", [True, False], ids=["opening", "open"])
def test_a_choice_that_cannot_answer_is_refused_and_not_kept(start: _Start, opening: bool) -> None:
    with TestClient(start.front) as client:
        if not opening:
            start.may_open.set()
            _until(lambda: client.get("/api/health").status_code == 200)
        refused = client.post("/api/setup/answering", json={"provider": "nope", "model": "m"})
        assert refused.status_code == 400
        assert "unknown provider" in refused.json()["detail"]
        assert app_settings.get_llm_selection() == (None, None)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/library"),
        ("GET", "/api/settings"),
        ("POST", "/api/chat"),
        ("POST", "/api/ingest"),
        ("DELETE", "/api/library/documents/x"),
    ],
)
def test_a_library_route_says_the_library_is_opening(
    start: _Start, method: str, path: str
) -> None:
    with TestClient(start.front) as client:
        answer = client.request(method, path)
        assert answer.status_code == 503
        assert answer.json() == {"detail": "Your library is still opening."}


def test_a_library_that_cannot_be_opened_leaves_the_engine_up_with_the_reason(
    start: _Start,
) -> None:
    cause = ValueError("file is not a database")
    start.error = RuntimeError("database migration failed at startup")
    start.error.__cause__ = cause
    start.may_open.set()
    sentence = "This library's database could not be opened (file is not a database)."
    with TestClient(start.front) as client:
        _until(lambda: client.get("/api/health").json()["status"] == "repair")
        health = client.get("/api/health")
        assert health.status_code == 503
        assert health.json()["part"] == "database"
        assert health.json()["reason"] == sentence
        assert client.get("/api/library").json() == {"detail": sentence}

        state = client.post("/api/setup/probe").json()
        documents = next(s for s in state["steps"] if s["id"] == "documents")
        assert (documents["status"], documents["detail"]) == ("Not open", sentence)
        assert documents["waiting"] is False
        assert client.get("/api/updates").status_code == 200


def test_a_failed_migration_never_reaches_the_index_or_a_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E0.5a through the real opening: the schema fails first, and no controller is built.

    In a folder of its own: in the one the run shares, an empty ``library.db`` that another test
    left beside an index is refused before the schema is reached."""
    monkeypatch.setattr(config, "DATA_PATH", tmp_path)
    built: list[str] = []

    def _boom() -> list[str]:
        raise RuntimeError("column add failed: disk I/O error")

    monkeypatch.setattr("apps.api.main.init_db", _boom)
    monkeypatch.setattr(
        "apps.api.main.app.state.controller_factory", lambda: built.append("controller")
    )
    opening = Opening()
    with pytest.raises(RuntimeError, match="refusing to serve a stale schema") as failed:
        open_library(opening)
    opening.fail(failed.value)
    assert built == []
    assert opening.part == "database"
    assert opening.fault is not None
    assert "disk I/O error" in opening.fault


def test_the_guards_hold_before_the_library_is_open(
    start: _Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOC_API_TOKEN", "t" * 32)
    guarded = EngineFront(load=start._load)
    with TestClient(guarded) as client:
        assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400
        assert client.post("/api/setup/probe").status_code == 401
        seen = client.get("/api/health", headers={"Origin": "http://tauri.localhost"})
        assert seen.headers["access-control-allow-origin"] == "http://tauri.localhost"


def test_the_front_imports_none_of_the_search_stack() -> None:
    """A fresh process: pytest itself has long imported torch. This is the whole speed of it."""
    code = (
        "import sys, apps.api.start\n"
        "heavy = ('torch', 'chromadb', 'langchain', 'langchain_core', 'sentence_transformers',\n"
        "         'transformers', 'anthropic', 'pymupdf')\n"
        "print(','.join(m for m in heavy if m in sys.modules))\n"
    )
    root = Path(__file__).resolve().parents[3]
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )
    assert done.stdout.strip().splitlines()[-1:] in ([], [""]), done.stdout
