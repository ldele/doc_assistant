"""What keeps a library closed, and what a repair moves (ADR-062, choices 3 and 4).

Every library here is made and damaged on disk: a real SQLite file, a real vector store read by a
real child process. The promise under test is that no repair deletes or overwrites a file (counted
by content before and after) and that one which cannot finish changes nothing.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import pytest

from doc_assistant import config
from doc_assistant.services import index_probe, library_fault, library_repair
from doc_assistant.services.library_fault import LibraryPaths, check_database, check_index
from doc_assistant.services.library_repair import Action, carry_out, plan, previews, set_aside

NOW = datetime(2026, 11, 5, 10, 13)
STAMP = "2026-11-05-1013"
windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="only Windows refuses to rename an open file"
)


@pytest.fixture(scope="module")
def store_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One small vector store with its vectors written out, made by the store library itself. The
    folder is the suite's own, whose path is plain ASCII (KI-11)."""
    import chromadb

    from tests.conftest import DATA_HOME

    folder = DATA_HOME / f"store-{os.getpid()}"
    client = chromadb.PersistentClient(path=str(folder))
    collection = client.create_collection("langchain", metadata={"hnsw:sync_threshold": 20})
    collection.add(
        ids=[str(i) for i in range(60)],
        embeddings=[[float(i), 1.0, 2.0, float(i % 7)] for i in range(60)],
        documents=[f"passage {i}" for i in range(60)],
    )
    del collection
    client.close() if hasattr(client, "close") else None
    return folder


@pytest.fixture
def base_dir(request: pytest.FixtureRequest) -> Iterator[Path]:
    """A plain-ASCII place for a library: pytest's own temp folder may have an accent."""
    from tests.conftest import DATA_HOME

    folder = DATA_HOME / f"repair-{abs(hash(request.node.name)) % 10**8}"
    folder.mkdir(parents=True)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def make_library(home: Path, store: Path) -> LibraryPaths:
    paths = LibraryPaths.of(home)
    for sub in ("sources", "cache", "skeleton"):
        (home / sub).mkdir(parents=True)
    (home / "sources" / "a paper.pdf").write_bytes(b"%PDF the paper")
    (home / "cache" / "a paper.md").write_text("the text", encoding="utf-8")
    (home / "skeleton" / "skeleton.json").write_text("{}", encoding="utf-8")
    (home / "settings.json").write_text('{"mcp_enabled": true}', encoding="utf-8")
    (home / "credentials.json").write_text("{}", encoding="utf-8")
    for name in library_fault.STORES:
        shutil.copytree(store, paths.base / name)
    for db in (paths.database, paths.base / config.SPARSE_INDEX_FILENAME):
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE documents (id TEXT, body TEXT)")
        con.executemany(
            "INSERT INTO documents VALUES (?, ?)", [(str(i), "x" * 400) for i in range(200)]
        )
        con.commit()
        con.close()
    return paths


@pytest.fixture
def library(base_dir: Path, store_template: Path) -> LibraryPaths:
    return make_library(base_dir / "library", store_template)


def contents(*roots: Path) -> Counter[str]:
    """Every file under ``roots``, by content. A repair's own note is not one of the library's."""
    return Counter(
        hashlib.sha256(p.read_bytes()).hexdigest()
        for root in roots
        for p in root.rglob("*")
        if p.is_file() and p.name != library_repair._NOTE
    )


def places(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def fine() -> None:
    """The update of the tables, when it works."""


def run(
    action: Action, paths: LibraryPaths, update: Callable[[], object] = fine
) -> library_repair.RepairOutcome:
    return carry_out(action, paths, update_tables=update, now=NOW)


def spoil_database(paths: LibraryPaths) -> None:
    paths.database.write_text("this is no database", encoding="utf-8")


def spoil_index(paths: LibraryPaths) -> None:
    (paths.base / "chroma_pc" / "chroma.sqlite3").write_text("no store either", encoding="utf-8")


# --- sorting the fault ---


def test_a_sound_library_has_no_fault(library: LibraryPaths) -> None:
    assert check_database(library) is None
    assert check_index(library) is None


def test_a_folder_without_a_library_is_missing(base_dir: Path) -> None:
    found = check_database(LibraryPaths.of(base_dir / "gone"))
    assert found is not None
    assert found.fault == "missing"
    assert not (base_dir / "gone").exists()


@pytest.mark.parametrize("damage", ["text", "cut short", "emptied", "spoiled inside"])
def test_a_spoiled_database_is_damaged(library: LibraryPaths, damage: str) -> None:
    raw = library.database.read_bytes()
    library.database.write_bytes(
        {
            "text": b"this is no database" * 40,
            "cut short": raw[: len(raw) // 2],
            "emptied": b"",
            "spoiled inside": raw[:8192] + b"\xff" * 8192 + raw[16384:],
        }[damage]
    )
    found = check_database(library)
    assert found is not None
    assert found.fault == "damaged"


def test_a_locked_database_is_in_use(library: LibraryPaths) -> None:
    other = sqlite3.connect(library.database, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        found = check_database(library)
    finally:
        other.close()
    assert found is not None
    assert found.fault == "in_use"


def test_a_database_that_cannot_be_opened_is_unreadable() -> None:
    error = RuntimeError("database migration failed at startup")
    error.__cause__ = PermissionError(13, "Permission denied")
    assert library_fault.sort_error(error) == "unreadable"
    disk = sqlite3.OperationalError("disk I/O error")
    disk.sqlite_errorcode = 522  # an extended code: a short read
    assert library_fault.sort_error(disk) == "unreadable"


def test_an_error_that_says_nothing_is_not_sorted() -> None:
    assert library_fault.sort_error(ValueError("file is not a database")) is None
    full = sqlite3.OperationalError("database or disk is full")
    full.sqlite_errorcode = 13
    assert library_fault.sort_error(full) is None
    assert library_repair.offered(None) == []


def test_a_wrapped_driver_error_is_found(library: LibraryPaths) -> None:
    from sqlalchemy import create_engine, text

    spoil_database(library)
    engine = create_engine(f"sqlite:///{library.database}")
    with pytest.raises(Exception) as failed, engine.connect() as con:
        con.execute(text("SELECT 1 FROM documents"))
    engine.dispose()
    assert library_fault.sort_error(failed.value) == "damaged"


def test_only_damage_offers_a_repair(library: LibraryPaths) -> None:
    for fault in ("missing", "in_use", "unreadable", None):
        assert previews(fault, library) == []  # type: ignore[arg-type]
    assert [p.action for p in previews("damaged", library)] == ["rebuild-library", "new-library"]
    assert [p.action for p in previews("index_damaged", library)] == ["rebuild-index"]


@pytest.mark.parametrize("damage", ["database", "header", "vectors"])
def test_a_spoiled_store_is_index_damage(library: LibraryPaths, damage: str) -> None:
    store = library.base / "chroma_pc"
    if damage == "database":
        spoil_index(library)
    else:
        name = {"header": "header.bin", "vectors": "data_level0.bin"}[damage]
        file = next(store.glob(f"*/{name}"))
        if damage == "header":  # this one ends the process that reads it, or fails in it
            file.write_bytes(b"\xff" * file.stat().st_size)
        else:
            file.unlink()
    found = check_index(library)
    assert found is not None
    assert found.fault == "index_damaged"


def test_a_check_that_could_not_run_says_nothing_about_the_index() -> None:
    assert index_probe.read_outcome("", 1).outcome == "unknown"
    assert index_probe.read_outcome("PROBE ready\nPROBE out of memory", 1).outcome == "unknown"
    ended = index_probe.read_outcome("PROBE ready", -1073740940)
    assert ended.outcome == "damaged"
    assert "0xc0000374" in ended.detail


# --- a healthy library that only looks damaged ---


def on_the_network(home: Path) -> Path:
    """The same folder by its network path. Not every Windows shares its drives."""
    path = Path(rf"\\127.0.0.1\{home.drive[0]}$") / home.relative_to(home.anchor)
    if not path.is_dir():
        pytest.skip("this computer's drives cannot be reached by a network path")
    return path


@pytest.mark.skipif(sys.platform != "win32", reason="a network path is Windows' own form")
def test_a_healthy_library_on_a_network_path_is_healthy(library: LibraryPaths) -> None:
    """SQLite refuses an address that names a server, with the code of a plain error, which was
    taken for damage: the repair then set the whole library aside."""
    shared = LibraryPaths.of(on_the_network(library.home))
    assert check_database(shared) is None
    before = places(library.home)
    done = run("rebuild-library", shared)
    assert done.moves == []
    assert done.refused is not None and "can be read" in done.refused
    assert places(library.home) == before


@pytest.mark.skipif(sys.platform != "win32", reason="a network path is Windows' own form")
def test_a_library_being_written_is_seen_on_a_network_path_too(library: LibraryPaths) -> None:
    spoil_index(library)
    shared = LibraryPaths.of(on_the_network(library.home))
    other = sqlite3.connect(library.base / config.SPARSE_INDEX_FILENAME, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        done = run("rebuild-index", shared)
    finally:
        other.close()
    assert done.moves == []
    assert done.refused is not None and "Another program is using" in done.refused


def test_a_folder_name_does_not_end_the_address(tmp_path: Path) -> None:
    from doc_assistant.db.address import sqlite_uri

    folder = tmp_path / "Papers #1 100% (what)"
    folder.mkdir()
    sqlite3.connect(folder / "a.db").execute("CREATE TABLE t (x)").connection.close()
    con = sqlite3.connect(sqlite_uri(folder / "a.db"), uri=True)
    try:
        assert con.execute("SELECT count(*) FROM sqlite_master").fetchone() == (1,)
    finally:
        con.close()


def test_a_question_the_check_could_not_ask_is_not_damage(
    library: LibraryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> str:
        error = sqlite3.OperationalError("invalid uri authority")
        error.sqlite_errorcode = 1
        raise error

    monkeypatch.setattr(library_fault, "_read_sqlite", refuse)
    for found in (check_database(library), check_index(library)):
        assert found is not None
        assert found.fault is None


@pytest.mark.parametrize("name", ["chroma.sqlite3", "data_level0.bin"])
def test_a_read_only_index_is_not_a_damaged_one(library: LibraryPaths, name: str) -> None:
    """A copied or restored library: opening a store writes to it, and what failed for that alone
    was called damage and set aside by the repair."""
    file = next((library.base / "chroma").rglob(name))
    file.chmod(0o444)
    if os.access(file, os.W_OK):
        pytest.skip("this account may write a read-only file")
    before = places(library.home)
    try:
        found = check_index(library)
        done = run("rebuild-index", library)
    finally:
        file.chmod(0o644)
    assert found is not None and found.fault == "unreadable"
    assert done.moves == [] and done.refused is not None and "read-only" in done.refused
    assert places(library.home) == before


def test_an_index_another_program_writes_is_in_use_and_said_soon(
    library: LibraryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_fault, "_WRITE_WAIT_S", 0.1)
    monkeypatch.setattr(index_probe, "probe", lambda stores: pytest.fail("waited for the store"))
    other = sqlite3.connect(library.base / "chroma_pc" / "chroma.sqlite3", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        found = check_index(library)
    finally:
        other.close()
    assert found is not None and found.fault == "in_use"


@windows_only
def test_a_store_file_held_by_another_program_is_in_use(library: LibraryPaths) -> None:
    import ctypes
    from ctypes import wintypes

    file = next((library.base / "chroma").rglob("data_level0.bin"))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel.CreateFileW.restype = wintypes.HANDLE
    held = kernel.CreateFileW(str(file), 0x80000000, 0, None, 3, 0, None)  # shared with nobody
    try:
        found = check_index(library)
    finally:
        kernel.CloseHandle(wintypes.HANDLE(held))
    assert found is not None and found.fault == "in_use"


@pytest.mark.parametrize("code", [5, 8, 10, 13, 1032])
def test_a_store_that_fails_for_its_disk_is_not_a_damaged_one(code: int) -> None:
    said = f"PROBE ready\nPROBE failed: error returned from database: (code: {code}) no"
    assert index_probe.read_outcome(said, 1).outcome == "unknown"
    broken = said.replace(f"(code: {code})", "(code: 11)")
    assert index_probe.read_outcome(broken, 1).outcome == "damaged"


@pytest.mark.parametrize("ends", [False, True])
def test_a_store_that_fails_for_want_of_memory_is_not_a_damaged_one(
    monkeypatch: pytest.MonkeyPatch, ends: bool
) -> None:
    """A healthy index failed to load with 800 MB, in the words of a damaged one."""
    said: list[str] = []

    class _Ended(BaseException):
        """Stands in for a process that is gone: nothing after it is said."""

    def read(_: str) -> None:
        if ends:
            raise _Ended
        raise RuntimeError("Error loading hnsw index")

    monkeypatch.setattr(index_probe, "_say", said.append)
    monkeypatch.setattr(index_probe, "_read", read)
    monkeypatch.setattr(index_probe, "_memory_is_short", lambda stores: True)
    code = index_probe.main(["store"])
    if ends:
        said = said[: said.index("PROBE out of memory") + 1]
    assert index_probe.read_outcome("\n".join(said), code).outcome == "unknown"


def test_memory_is_asked_for_by_the_size_of_the_index(tmp_path: Path) -> None:
    assert not index_probe._memory_is_short([str(tmp_path)])
    with (tmp_path / "data_level0.bin").open("wb") as big:
        big.truncate(1 << 20)
    assert not index_probe._memory_is_short([str(tmp_path)])


# --- what a repair moves ---


def test_rebuilding_the_library_keeps_every_file_and_leaves_the_documents(
    library: LibraryPaths,
) -> None:
    spoil_database(library)
    (library.home / "library.db-wal").write_bytes(b"left by a crash")
    before = contents(library.home)
    done = run("rebuild-library", library)
    assert done.refused is None
    assert done.makes_library
    # Nothing is gone; SQLite may add its own `-shm` beside a `-wal` it reads.
    assert not before - contents(library.home)
    aside = library.home / "repair" / STAMP
    assert {p.name for p in aside.iterdir()} == {
        "library.db",
        "library.db-wal",
        "library.db-shm",
        "chroma",
        "chroma_pc",
        "sparse_index.sqlite3",
        "skeleton",
        "where-these-were.txt",
    }
    assert {p.name for p in library.home.iterdir()} == {
        "sources",
        "cache",
        "settings.json",
        "credentials.json",
        "repair",
    }
    assert done.moves[-1].source == library.database  # last, so a power cut leaves it damaged
    assert str(library.database) in (aside / "where-these-were.txt").read_text(encoding="utf-8")


def test_rebuilding_the_index_keeps_the_database(library: LibraryPaths) -> None:
    spoil_index(library)
    before = contents(library.home)
    database = library.database.read_bytes()
    done = run("rebuild-index", library)
    assert done.refused is None
    assert not done.makes_library
    assert library.database.read_bytes() == database
    assert not (library.home / "chroma").exists()
    assert not (library.home / "chroma_pc").exists()
    assert contents(library.home) == before


def test_a_new_library_sets_the_whole_folder_beside_itself(library: LibraryPaths) -> None:
    spoil_database(library)
    before, names = contents(library.home), places(library.home)
    done = run("new-library", library)
    moved = library.home.with_name(f"library.repair-{STAMP}")
    assert done.moves[-1].target == moved
    assert not library.home.exists()
    assert contents(moved) == before
    assert places(moved) == names


def test_a_new_library_on_an_accented_path_takes_its_stores_along(
    base_dir: Path, store_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KI-11: those stores live elsewhere, under a name made from the path. Left there, the new
    library at the same path would read the old one's passages."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PROGRAMDATA", str(base_dir / "programdata"))
    paths = make_library(base_dir / "ma bibliothèque été", store_template)
    assert paths.base != paths.home
    spoil_database(paths)
    before = contents(paths.home, paths.base)
    done = run("new-library", paths)
    assert done.refused is None
    assert not paths.base.exists()
    moved = LibraryPaths.of(done.moves[-1].target)
    assert moved.base.is_dir()  # where the app would look if it were opened again
    assert contents(moved.home, moved.base) == before


def test_rebuilding_on_an_accented_path_moves_each_part_on_its_own_drive(
    base_dir: Path, store_template: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PROGRAMDATA", str(base_dir / "programdata"))
    paths = make_library(base_dir / "ma bibliothèque été", store_template)
    spoil_database(paths)
    before = contents(paths.home, paths.base)
    done = run("rebuild-library", paths)
    assert done.refused is None
    assert contents(paths.home, paths.base) == before
    assert (paths.base / "repair" / STAMP / "chroma_pc").is_dir()
    assert (paths.home / "repair" / STAMP / "library.db").is_file()


def test_reset_settings_touches_neither_the_library_nor_the_keys(library: LibraryPaths) -> None:
    before = contents(library.home)
    done = run("reset-settings", library)
    assert [m.target.name for m in done.moves] == [f"settings.json.bak-{STAMP}"]
    assert (library.home / "credentials.json").is_file()
    assert contents(library.home) == before
    again = run("reset-settings", library)
    assert again.moves == []
    assert again.refused is not None


# --- names taken, asked twice, half way, in use ---


def test_a_name_already_taken_gets_a_suffix(library: LibraryPaths) -> None:
    spoil_database(library)
    taken = library.home / "repair" / STAMP
    taken.mkdir(parents=True)
    (taken / "library.db").write_text("an earlier one", encoding="utf-8")
    beside = library.home.with_name(f"library.repair-{STAMP}")
    beside.mkdir()
    assert plan("new-library", library, STAMP)[-1].target.name == f"library.repair-{STAMP}-2"
    done = run("rebuild-library", library)
    assert done.moves[-1].target.parent.name == f"{STAMP}-2"
    assert (taken / "library.db").read_text(encoding="utf-8") == "an earlier one"


def test_a_repair_asked_twice_moves_nothing_the_second_time(library: LibraryPaths) -> None:
    spoil_index(library)
    assert run("rebuild-index", library).refused is None
    after = places(library.home)
    again = run("rebuild-index", library)
    assert again.moves == []
    assert again.refused is not None
    assert "can be read" in again.refused
    assert places(library.home) == after


@pytest.mark.parametrize("action", ["rebuild-index", "rebuild-library", "new-library"])
def test_a_library_that_opens_is_not_repaired(library: LibraryPaths, action: Action) -> None:
    before = places(library.home)
    done = run(action, library)
    assert done.moves == []
    assert done.refused is not None
    assert places(library.home) == before


def test_a_failed_update_of_the_tables_is_damage_too(library: LibraryPaths) -> None:
    def fails() -> None:
        con = sqlite3.connect(library.database)
        try:
            con.execute("ALTER TABLE documents ADD COLUMN body TEXT")
        finally:
            con.close()

    assert run("rebuild-library", library, fails).refused is None


def test_an_update_that_fails_for_another_reason_refuses(library: LibraryPaths) -> None:
    def fails() -> None:
        raise ValueError("something nobody foresaw")

    done = run("new-library", library, fails)
    assert done.moves == []
    assert done.refused is not None
    assert "nobody foresaw" in done.refused


def test_a_rename_that_fails_half_way_puts_everything_back(
    library: LibraryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    spoil_database(library)
    before, names = contents(library.home), places(library.home)
    real = os.rename

    def rename(source: Path, target: Path) -> None:
        if Path(source).name == "library.db" and Path(target) != Path(source):
            raise PermissionError(13, "Access is denied")
        real(source, target)

    monkeypatch.setattr(os, "rename", rename)
    done = run("rebuild-library", library)
    assert done.moves == []
    assert done.refused is not None
    assert "library.db" in done.refused
    assert "Nothing was changed" in done.refused
    assert contents(library.home) == before
    assert places(library.home) == names  # not even an empty folder is left


def test_what_cannot_be_put_back_is_said(
    library: LibraryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    spoil_database(library)
    before = contents(library.home)
    real = os.rename

    def rename(source: Path, target: Path) -> None:
        if Path(source).name == "library.db" and Path(target) != Path(source):
            raise PermissionError(13, "Access is denied")
        if Path(target).name == "chroma" and Path(target).parent == library.home:
            raise PermissionError(13, "Access is denied")
        real(source, target)

    monkeypatch.setattr(os, "rename", rename)
    done = run("rebuild-library", library)
    assert done.refused is not None
    assert "Not everything could be put back: chroma is now in" in done.refused
    assert contents(library.home) == before


@windows_only
@pytest.mark.parametrize("action", ["rebuild-library", "new-library"])
def test_a_file_held_open_refuses_and_is_named(library: LibraryPaths, action: Action) -> None:
    spoil_database(library)
    names = places(library.home)
    held = next((library.base / "chroma_pc").glob("*/data_level0.bin"))
    with held.open("rb"):
        done = run(action, library)
    assert done.moves == []
    assert done.refused is not None
    assert str(held) in done.refused
    assert places(library.home) == names


def test_a_library_another_program_is_writing_is_refused(library: LibraryPaths) -> None:
    spoil_index(library)
    names = places(library.home)
    other = sqlite3.connect(library.base / config.SPARSE_INDEX_FILENAME, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        done = run("rebuild-index", library)
    finally:
        other.close()
    assert done.moves == []
    assert done.refused is not None
    assert "Another program is using" in done.refused
    assert places(library.home) - names <= {"sparse_index.sqlite3-journal"}


def test_a_word_that_is_no_repair_does_nothing() -> None:
    assert library_repair.parse_action("delete-everything") is None
    assert library_repair.parse_action("  ") is None
    assert library_repair.parse_action("rebuild-index") == "rebuild-index"


# --- what is said ---


def test_what_was_set_aside_is_listed_with_its_size(library: LibraryPaths) -> None:
    assert set_aside(library) == []
    spoil_index(library)
    run("rebuild-index", library)
    run("reset-settings", library)
    found = set_aside(library)
    assert {Path(s.path).name for s in found} == {STAMP, f"settings.json.bak-{STAMP}"}
    assert all(s.bytes > 0 for s in found)


def test_a_preview_moves_nothing_and_names_every_part(library: LibraryPaths) -> None:
    before = places(library.home)
    shown = library_repair.preview("rebuild-library", library, NOW)
    assert str(library.database) in shown.moves
    assert shown.target == str(library.home / "repair" / STAMP)
    assert places(library.home) == before
