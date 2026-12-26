"""The start that repairs, the start that opens nothing, and what the window reads (ADR-062)."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from apps.api import start as start_module
from apps.api.main import app as whole_app
from apps.api.main import create_app
from apps.api.opening import Opening
from apps.api.routers import repair as repair_router
from apps.api.start import EngineFront, open_library
from fastapi import FastAPI
from fastapi.testclient import TestClient

from doc_assistant import app_settings, config
from doc_assistant.db import migrations
from doc_assistant.db.errors import LibraryMissingError
from doc_assistant.library import documents
from doc_assistant.providers import credentials
from doc_assistant.services import index_probe


def _until(check: Callable[[], object], timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A library folder of this test's own, which the engine works on."""
    folder = tmp_path / "library"
    folder.mkdir()
    monkeypatch.setattr(config, "DATA_PATH", folder)
    monkeypatch.setattr(config, "chroma_base_for", lambda path: Path(path))
    monkeypatch.setattr(migrations, "SQLITE_PATH", str(folder / "library.db"))
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", folder / "settings.json")
    monkeypatch.setattr(credentials, "CREDENTIALS_PATH", folder / "credentials.json")
    monkeypatch.setattr(index_probe, "probe", lambda stores: index_probe.Probe("sound"))
    yield folder


def _database(home: Path) -> None:
    db = sqlite3.connect(home / "library.db")
    db.execute("CREATE TABLE documents (id TEXT)")
    db.commit()
    db.close()


class _Controller:
    def __init__(self) -> None:
        self.rag = SimpleNamespace(indexed_doc_hashes=set())

    def chunk_count(self) -> int:
        return 0

    def refresh_chat_model(self) -> tuple[str, str]:
        return app_settings.effective_llm()


def _must_not_open(opening: Opening) -> FastAPI:
    raise AssertionError("the library was opened")


# --- a start that opens nothing ---


def test_a_safe_start_opens_nothing_and_offers_the_repair_of_what_it_found(home: Path) -> None:
    (home / "library.db").write_text("no database", encoding="utf-8")
    front = EngineFront(load=_must_not_open)
    front.opening.safe = True
    with TestClient(front) as client:
        _until(lambda: client.get("/api/health").json()["status"] == "repair")
        health = client.get("/api/health").json()
        assert health["fault"] == "damaged"
        assert "started without opening it" in health["reason"]
        assert "database is damaged" in health["reason"]
        state = client.get("/api/repair").json()
        assert [r["action"] for r in state["repairs"]] == ["rebuild-library", "new-library"]
        assert state["repairs"][0]["moves"] == [str(home / "library.db")]
        assert state["unindexed"] is None


def test_a_safe_start_on_a_sound_library_offers_no_repair(home: Path) -> None:
    _database(home)
    front = EngineFront(load=_must_not_open)
    front.opening.safe = True
    with TestClient(front) as client:
        _until(lambda: client.get("/api/health").json()["status"] == "repair")
        health = client.get("/api/health").json()
        assert health["fault"] is None
        assert "may open the next time" in health["reason"]
        assert client.get("/api/repair").json()["repairs"] == []


# --- a library that has to exist ---


def test_a_remembered_library_that_has_gone_is_missing_and_nothing_is_made(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home.rmdir()
    monkeypatch.setattr(config, "LIBRARY_MUST_EXIST", True)

    def load(opening: Opening) -> FastAPI:
        opening.at("opening your library", "database")
        migrations.init_db()
        raise AssertionError("a new library was made")

    with TestClient(EngineFront(load=load)) as client:
        _until(lambda: client.get("/api/health").json()["status"] == "repair")
        health = client.get("/api/health").json()
        assert (health["fault"], health["reason"]) == (
            "missing",
            f"The library at {home} was not found.",
        )
        # Saving anything would make the folder, and an empty library in it next time.
        saved = client.post(
            "/api/setup/answering", json={"provider": "ollama", "model": "llama3.1:8b"}
        )
        assert saved.status_code == 503
        assert client.get("/api/setup").status_code == 200
        assert client.get("/api/repair").json()["repairs"] == []
    assert not home.exists()


def test_a_repair_may_make_the_library_that_had_to_exist(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "LIBRARY_MUST_EXIST", True)
    with pytest.raises(LibraryMissingError):
        migrations.init_db()
    made: list[bool] = []
    monkeypatch.setattr(migrations, "get_engine", lambda: made.append(True) or 1 / 0)
    with pytest.raises(ZeroDivisionError):  # past the check, at the work itself
        migrations.init_db(create=True)
    assert made


# --- a start that repairs ---


def _open_with(
    monkeypatch: pytest.MonkeyPatch, opening: Opening
) -> tuple[list[dict[str, Any]], FastAPI]:
    """Run the real opening with a database step that records how it was called."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("apps.api.main.init_db", lambda: [])
    monkeypatch.setattr(whole_app.state, "controller_factory", _Controller)
    monkeypatch.setattr(whole_app.state, "controller", None, raising=False)
    monkeypatch.setattr(start_module, "_update_tables", lambda **kw: calls.append(kw))
    return calls, open_library(opening)


def test_the_repair_runs_before_the_library_is_opened(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / "library.db").write_text("no database", encoding="utf-8")
    opening = Opening(asked="rebuild-library")
    calls, _ = _open_with(monkeypatch, opening)
    assert opening.outcome is not None
    assert opening.outcome.refused is None
    # At once, while nothing else is loaded: an app closed here must not find its library gone.
    assert calls == [{"create": True}]
    assert not (home / "library.db").exists()
    assert next((home / "repair").rglob("library.db")).read_text(encoding="utf-8") == "no database"


def test_a_repair_that_is_not_needed_opens_the_library_as_it_is(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _database(home)
    opening = Opening(asked="new-library")
    calls, _ = _open_with(monkeypatch, opening)
    assert opening.outcome is not None
    assert opening.outcome.refused is not None
    assert calls == [{}]
    assert (home / "library.db").is_file()


def test_an_emptied_database_beside_a_library_is_not_taken_for_a_new_one(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / "library.db").write_bytes(b"")
    (home / "chroma").mkdir()
    opening = Opening()
    with pytest.raises(Exception, match="empty") as failed:
        _open_with(monkeypatch, opening)
    opening.fail(failed.value)
    assert opening.kind == "damaged"


def test_an_index_that_opens_and_cannot_be_searched_is_a_fault_at_start(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _database(home)
    (home / "chroma").mkdir()
    monkeypatch.setattr(
        index_probe, "probe", lambda stores: index_probe.Probe("damaged", "Error finding id")
    )

    class _Broken(_Controller):
        def search_once(self) -> None:
            raise RuntimeError("Error executing plan")

    monkeypatch.setattr("apps.api.main.init_db", lambda: [])
    monkeypatch.setattr(whole_app.state, "controller_factory", _Broken)
    opening = Opening()
    with pytest.raises(RuntimeError) as failed:
        open_library(opening)
    opening.fail(failed.value)
    assert opening.kind == "index_damaged"
    assert opening.fault == ("This library's search index could not be opened (Error finding id).")


def test_an_index_failure_with_a_sound_index_offers_nothing(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model that reads the passages could not load, say: the index is not at fault."""
    _database(home)
    opening = Opening()
    opening.at("opening your library", "search index")
    opening.fail(OSError("the embedding model is not on this machine"))
    assert opening.kind is None
    assert opening.fault is not None
    assert "embedding model" in opening.fault


def test_the_words_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOC_SAFE_START", "1")
    monkeypatch.setenv("DOC_REPAIR", "rebuild-index")
    assert (Opening().safe, Opening().asked) == (True, "rebuild-index")
    monkeypatch.setenv("DOC_REPAIR", "wipe")
    monkeypatch.delenv("DOC_SAFE_START")
    assert (Opening().safe, Opening().asked) == (False, None)


# --- the routes over an open library ---


def test_checking_an_open_library_says_what_it_found(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _database(home)
    monkeypatch.setattr(repair_router, "_unindexed", lambda app: ([], 0))
    with TestClient(create_app(controller=_Controller())) as client:  # type: ignore[arg-type]
        assert client.get("/api/repair").json()["checked"] is None
        assert client.post("/api/repair/check").json()["checked"] == "No damage found."
        (home / "library.db").write_bytes((home / "library.db").read_bytes()[:4096])
        found = client.post("/api/repair/check").json()
        assert found["fault"] == "damaged"
        assert [r["action"] for r in found["repairs"]] == ["rebuild-library", "new-library"]


def test_only_what_a_repair_left_can_be_shown(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    aside = home / "repair" / "2026-11-05-1013"
    aside.mkdir(parents=True)
    (aside / "library.db").write_bytes(b"x" * 10)
    shown: list[Path] = []
    monkeypatch.setattr(documents, "_reveal_in_file_manager", shown.append)
    with TestClient(create_app(controller=_Controller())) as client:  # type: ignore[arg-type]
        assert client.get("/api/repair").json()["set_aside"] == [{"path": str(aside), "bytes": 10}]
        assert client.post("/api/repair/show", json={"path": str(home)}).status_code == 404
        assert client.post("/api/repair/show", json={"path": str(aside)}).status_code == 200
    assert shown == [aside]


def test_health_tells_this_launch_from_another(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(controller=_Controller())  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert client.get("/api/health").json()["this_launch"] is None
        monkeypatch.setenv("DOC_API_TOKEN", "t" * 32)
        assert client.get("/api/health").json()["this_launch"] is False
        ours = client.get("/api/health", headers={"X-Doc-Api-Token": "t" * 32})
        assert ours.json()["this_launch"] is True


# --- the documents search cannot reach ---


def test_the_documents_a_rebuilt_index_lacks_are_queued_from_every_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db.models import Base, Document
    from doc_assistant.db.session import session_scope

    engine = create_engine(f"sqlite:///{tmp_path / 'l.db'}")
    Base.metadata.create_all(engine)
    monkeypatch.setattr("doc_assistant.db.session._SessionLocal", sessionmaker(bind=engine))
    # Only a file inside the library's folders is read again (S-7).
    monkeypatch.setattr("doc_assistant.config.DOCS_PATH", tmp_path)
    here = []
    for name in ("one/a.pdf", "two/b.pdf", "two/c.pdf"):
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"x")
        here.append(file)
    rows = [(here[0], 3), (here[1], 5), (here[2], 0), (tmp_path / "gone.pdf", 2)]
    with session_scope() as session:
        for n, (file, chunks) in enumerate(rows):
            session.add(
                Document(
                    filename=file.name,
                    doc_hash=f"h{n}",
                    source_original=str(file),
                    chunk_count=chunks,
                    format="pdf",
                )
            )
    queued: list[Path] = []
    monkeypatch.setattr(
        repair_router, "ingest_queue", lambda app: SimpleNamespace(add_files=queued.extend)
    )
    controller = _Controller()
    with TestClient(create_app(controller=controller)) as client:  # type: ignore[arg-type]
        state = client.get("/api/repair").json()
        assert (state["unindexed"], state["unindexed_gone"]) == (2, 1)
        assert client.post("/api/repair/index").json() == {"queued": 2}
        assert queued == here[:2]
        controller.rag.indexed_doc_hashes = {"h0", "h1", "h3"}
        assert client.get("/api/repair").json()["unindexed"] == 0
    engine.dispose()
