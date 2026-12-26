"""Suite-wide setup: the tests run on a data directory of their own.

**The data directory.** Everything the application keeps lives under one data home
(``config.DATA_PATH``): the library database, the vector stores, the extraction cache, the
session logs, the settings, the graph sidecars. On a developer's machine that is the working
library in ``data/``. This file points the whole run at a fresh, empty directory instead, by
setting ``DOC_DATA_DIR`` before ``doc_assistant.config`` is first imported. A test that reaches a
store without redirecting it lands on an empty one, as it does on a fresh checkout, whatever the
machine holds. A subprocess a test starts inherits the variable, so it lands there too.

It is not left to each test because none of this fails a test. On 2026-10-01 a full run applied a
schema migration to a working library (two route tests enter the app's lifespan, whose first act
is ``init_db()``), and every run left extraction-cache files and session logs under ``data/`` and
opened the working vector store (KI-60).

The directory is made under ``.pytest-data/`` in the repository and not in the system temp
directory, for one reason: ``config`` moves the vector stores to ``%PROGRAMDATA%`` when the data
path is not ASCII (KI-11), and the temp path of a Windows account with an accented name is not.
In the repository the path is ASCII whenever the checkout is, so everything a run creates stays
in one directory, which is removed when the run ends.

It **fails closed**. If ``doc_assistant.config`` was imported before this file could set the
variable, the run stops here rather than test against the working library.

Two smaller jobs follow, both about machine state leaking into a verdict. Each test gets its own
credential file: ADR-034 lets a user save an API key in the app, and a key saved by one test must
not flip the next test's assertion about a keyless provider. And Starlette's ``TestClient`` is let
through the API's host guard (security S-5): it sends ``Host: testserver``, which the guard
refuses by design. ``test_api_host_guard.py`` sets its own list to test the guard itself. A
launch token set in the shell (S-6) is removed for the same reason.

One job is about speed. A test database built on an empty SQLite file gets a copy of the library
schema built once per process, instead of building all of it again (``_create_all_from_template``;
``DOC_TESTS_REAL_CREATE_ALL=1`` turns it off).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import sys
import time
import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import MetaData
from sqlalchemy.engine import Engine

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Where each run's data directory is made. Gitignored.
DATA_HOME_ROOT = REPO_ROOT / ".pytest-data"

#: A run directory this old was left by a run that never finished (killed, or a store still open
#: at exit on Windows). The next run removes it. A day, so a session paused in a debugger is safe.
STALE_AFTER_SECONDS = 24 * 60 * 60

#: ``<pid>:<path>`` of the data directory this process made, so loading this file a second time in
#: one interpreter reuses it. A child process sees another pid and makes its own if it runs pytest.
_OWNER_VAR = "DOC_TESTS_DATA_HOME"

#: Set to anything to keep the run's data directory and print its path, to see what the tests
#: wrote: ``DOC_TESTS_KEEP_DATA_HOME=1 pytest tests/integration/test_x.py``. Remove it afterwards.
KEEP_VAR = "DOC_TESTS_KEEP_DATA_HOME"


def sweep_stale(root: Path, now: float) -> None:
    """Remove the run directories under ``root`` that are older than ``STALE_AFTER_SECONDS``."""
    for leftover in root.glob("run-*"):
        try:
            stale = now - leftover.stat().st_mtime > STALE_AFTER_SECONDS
        except OSError:
            continue
        if stale:
            shutil.rmtree(leftover, ignore_errors=True)


def _data_home() -> Path:
    """This run's empty data directory, with ``DOC_DATA_DIR`` pointing at it."""
    pid, _, made = os.environ.get(_OWNER_VAR, "").partition(":")
    if pid == str(os.getpid()) and made and Path(made).is_dir():
        return Path(made)
    DATA_HOME_ROOT.mkdir(exist_ok=True)
    sweep_stale(DATA_HOME_ROOT, time.time())
    home = DATA_HOME_ROOT / f"run-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    home.mkdir()
    # Assigned, not defaulted: a developer who exports DOC_DATA_DIR to run the app against a
    # library elsewhere must not hand that library to the tests.
    os.environ["DOC_DATA_DIR"] = str(home)
    os.environ[_OWNER_VAR] = f"{os.getpid()}:{home}"
    return home


def _remove_data_home() -> None:
    """Remove this run's data directory. Best effort: on Windows a file still held open cannot
    be deleted, and what remains is swept by a later run once it is a day old."""
    shutil.rmtree(DATA_HOME, ignore_errors=True)
    with contextlib.suppress(OSError):
        DATA_HOME_ROOT.rmdir()  # succeeds only when no other run has a directory in it


DATA_HOME = _data_home()

# Imported only now, on purpose: `config` resolves the data directory when it is first imported.
from doc_assistant import config as app_config  # noqa: E402
from doc_assistant.providers import credentials  # noqa: E402

if DATA_HOME.resolve() != app_config.DATA_PATH:
    _remove_data_home()
    raise RuntimeError(
        "tests/conftest.py could not give the suite its own data directory: "
        f"doc_assistant.config was imported before it and resolved {app_config.DATA_PATH}. "
        "Nothing was run. Find what imports doc_assistant ahead of the tests' conftest "
        "(a plugin, a conftest above tests/, a sitecustomize) and remove it."
    )


#: Set to anything to build every test database with the real ``create_all``, not the copy below.
REAL_SCHEMA_VAR = "DOC_TESTS_REAL_CREATE_ALL"


def _schema_template() -> Path:
    """This process's library schema, built once by the real ``create_all``: a file in the data
    home, so each xdist worker (its own process, its own data home) builds its own."""
    template = DATA_HOME / "schema-template.db"
    if not template.exists():
        from sqlalchemy import create_engine

        engine = create_engine(f"sqlite:///{template}", future=True)
        _real_create_all(_library_metadata(), engine)
        engine.dispose()
    return template


def _library_metadata() -> MetaData:
    from doc_assistant.db.models import Base

    return Base.metadata


def _is_empty_sqlite_file(bind: object) -> bool:
    if not isinstance(bind, Engine) or bind.dialect.name != "sqlite":
        return False
    if bind.url.database in (None, "", ":memory:"):
        return False
    with bind.connect() as conn:
        return conn.exec_driver_sql("SELECT count(*) FROM sqlite_master").scalar() == 0


def _create_all_from_template(
    self: MetaData, bind: object = None, tables: object = None, checkfirst: bool = True
) -> None:
    """``create_all`` for the suite: the library schema on an empty SQLite file is copied in.

    The suite built the full schema from nothing about 1,400 times a run, half a second each on
    Windows: three quarters of its time (measured 2026-12-04). On an empty database the real call
    can only produce the template's exact contents, so this copies them with SQLite's backup API
    instead (milliseconds). Anything else — another metadata, a subset of tables, an in-memory
    database, a database already holding tables, as the migration tests build — gets the real
    call. ``test_suite_schema_template.py`` checks the copy against a real build."""
    if (
        self is _library_metadata()
        and tables is None
        and not os.environ.get(REAL_SCHEMA_VAR, "").strip()
        and _is_empty_sqlite_file(bind)
    ):
        assert isinstance(bind, Engine)
        source = sqlite3.connect(_schema_template())
        raw = bind.raw_connection()
        try:
            source.backup(raw.driver_connection)  # type: ignore[arg-type]
        finally:
            raw.close()
            source.close()
        return
    _real_create_all(self, bind, tables=tables, checkfirst=checkfirst)  # type: ignore[arg-type]


# Kept on the class, so loading this file twice in one interpreter never wraps the wrapper.
_real_create_all = MetaData.__dict__.get("_suite_real_create_all", MetaData.create_all)
MetaData._suite_real_create_all = _real_create_all  # type: ignore[attr-defined]
MetaData.create_all = _create_all_from_template  # type: ignore[assignment,method-assign]


def _release_open_stores() -> None:
    """Close what the run left open under the data directory, so Windows lets its files go.

    The default database engine holds ``library.db``; the vector stores are Chroma's."""
    session_mod = sys.modules.get("doc_assistant.db.session")
    if session_mod is not None:
        session_mod.get_engine().dispose()
    _close_vector_stores()


def _close_vector_stores() -> None:
    """Stop every Chroma store this process has open.

    A client is kept alive by chromadb's own cache of systems, and its ``chroma.sqlite3`` stays
    locked until the system is stopped — dropping the client is not enough (measured on chromadb
    1.5.9). The cache is a private attribute, read defensively: if it moves, the stores stay open,
    as they did before, and a later run sweeps their files."""
    shared = sys.modules.get("chromadb.api.shared_system_client")
    if shared is not None:
        client = shared.SharedSystemClient
        for system in list(getattr(client, "_identifier_to_system", {}).values()):
            with contextlib.suppress(Exception):
                system.stop()
        client.clear_system_cache()


def pytest_report_header(config: pytest.Config) -> str:
    """Say where the run's data lives, in the header of every non-quiet run."""
    return f"data directory: {DATA_HOME} (the suite's own, removed when the run ends)"


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the run's data directory once the session is over, unless asked to keep it."""
    _release_open_stores()
    if os.environ.get(KEEP_VAR, "").strip():
        sys.stderr.write(f"\ntests' data directory kept ({KEEP_VAR}): {DATA_HOME}\n")
        return
    _remove_data_home()


#: How many files one test may leave open. No test of the suite comes near it (a full run,
#: 2026-12-26), and Windows' C library stops a process at 512.
LEFT_OPEN_LIMIT = 50


def _files_open() -> int:
    """About how many files this process holds open: the system hands out the lowest free number,
    so the number a new file gets is a count of those before it. Costs one open."""
    number = os.open(os.devnull, os.O_RDONLY)
    os.close(number)
    return number


_files_open_before = _files_open()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None]:
    """Close the vector stores a test opened, then fail it if it leaves many files open.

    An indexing test opens two stores, and each lived until the process ended, with about one
    thread per processor core: 687 threads after one file of tests (measured 2026-12-26).

    On 2026-12-26 one of two runs on GitHub's Windows machine reached *Too many open files* in one
    process, and nine tests that had nothing to do with it failed. Which test filled it could not
    be told from the log, and it does not happen on the dev machine. Each growth is reported once:
    the count it leaves is where the next test starts."""
    global _files_open_before
    try:
        yield
    finally:
        _close_vector_stores()
        now, before = _files_open(), _files_open_before
        _files_open_before = now
    if now - before > LEFT_OPEN_LIMIT:
        pytest.fail(f"left about {now - before} files open ({now} in this process)", pytrace=False)


@pytest.fixture(autouse=True)
def _isolate_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the credential store at a per-test temp file, so no test sees another's key."""
    monkeypatch.setattr(credentials, "CREDENTIALS_PATH", tmp_path / "credentials.json")


@pytest.fixture(autouse=True)
def _ci_provider_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test sees the provider settings CI sees, whatever the developer's ``.env`` holds.

    CI has no ``.env``: no Anthropic key, and a reviewer that follows the chat provider. A local
    ``.env`` with a key and ``REVIEWER_PROVIDER`` set made a whole-turn test build a real Anthropic
    client and call it on a flagged answer (a billed call from the suite), and made the same test
    pass here and fail on CI (2026-11-04). A test that needs either sets its own."""
    monkeypatch.setattr(app_config, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(app_config, "REVIEWER_PROVIDER_PINNED", False)


@pytest.fixture(autouse=True)
def _forget_server_answers() -> None:
    """Model lists and Ollama's remote hosts live in memory (ADR-060): one test's must not be
    another's. Imported here, not at the top, so the data-home guard above still runs first."""
    from doc_assistant.providers import llm, providers

    providers._LISTS.clear()
    llm._OLLAMA_REMOTE.clear()


@pytest.fixture(autouse=True)
def _allow_the_test_client_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve ``Host: testserver`` (the TestClient's) alongside the loopback defaults (S-5)."""
    monkeypatch.setenv("DOC_API_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver")


@pytest.fixture(autouse=True)
def _no_launch_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``DOC_API_TOKEN`` in the shell would 401 every write in the suite (S-6).

    ``test_api_launch_token.py`` sets its own."""
    monkeypatch.delenv("DOC_API_TOKEN", raising=False)
