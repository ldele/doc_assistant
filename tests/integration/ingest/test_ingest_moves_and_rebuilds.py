"""What a run does when files, folders and stores are not where it left them (ROADMAP 70).

* ``--rebuild`` while the app holds the stores open kept every old passage and ended well.
* ``--rebuild`` with the library folder gone removed every document.
* A file moved or renamed outside the app lost its folders and tags on a command-line run.
* A file replaced by one with an older date was never read again.

Offline: a fake embedder, temporary data folders and a temporary SQLite.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import app_settings, config, ingest
from doc_assistant.answer import sparse_index
from doc_assistant.db.models import Base, SourceFile
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import __main__ as cli
from doc_assistant.ingest import cleanup, figures, registry
from doc_assistant.ingest.cache import get_cache_path, is_cache_fresh, load_or_extract
from doc_assistant.ingest.rebuild import RebuildRefusedError

_PROSE = "# A paper\n\n" + "Some words about retrieval and the ranking of passages. " * 20
_DAY = 86_400


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The library folder of an empty, isolated library."""
    docs = tmp_path / "sources"
    docs.mkdir()
    monkeypatch.setattr(config, "DOCS_PATH", docs)
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "PC_CHROMA_PATH", str(tmp_path / "chroma_pc"))
    monkeypatch.setattr(figures, "FIGURE_DIR", tmp_path / "figures")
    monkeypatch.setattr(app_settings, "get_source_dir", lambda: docs)
    # The command line lowers its whole process, which here is the test suite's.
    monkeypatch.setattr(cli, "lower_process_priority", lambda: None)
    monkeypatch.setattr(
        ingest, "get_embeddings", lambda name=None: DeterministicFakeEmbedding(size=8)
    )
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    saved = session_mod._engine, session_mod._SessionLocal
    session_mod._engine = engine
    session_mod._SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)
    try:
        yield docs
    finally:
        _close_the_app()
        session_mod._engine, session_mod._SessionLocal = saved
        engine.dispose()


def _close_the_app() -> None:
    """Let go of the stores, as a program that ends does. Chroma keeps one system per folder for
    the whole process, and a folder it holds cannot be renamed on Windows."""
    from chromadb.api.client import SharedSystemClient

    for system in list(getattr(SharedSystemClient, "_identifier_to_system", {}).values()):
        with contextlib.suppress(Exception):
            system.stop()
    SharedSystemClient.clear_system_cache()


def _store(path: str) -> Chroma:
    return Chroma(
        persist_directory=path,
        embedding_function=DeterministicFakeEmbedding(size=8),
        collection_name=ingest.get_collection_name(ingest.get_active_model_name()),
    )


def _write(path: Path, words: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_PROSE + words, encoding="utf-8")
    return path


def _ids() -> dict[str, str]:
    with session_scope() as session:
        rows = session.execute(select(DBDocument.source_original, DBDocument.id)).all()
    return {Path(str(source)).name: str(doc_id) for source, doc_id in rows}


def _paths_in_stores() -> set[str]:
    found: set[str] = set()
    for path in (config.CHROMA_PATH, config.PC_CHROMA_PATH):
        metas = _store(path).get(include=["metadatas"])["metadatas"]
        found |= {str(m["source_original"]) for m in metas if m}
    return found


def _file_under(name: str, doc_id: str) -> str:
    from doc_assistant.library import add_documents_to_folder, create_folder

    folder = create_folder(name)
    add_documents_to_folder(folder.id, [doc_id])
    return folder.id


def _in_folder(folder_id: str) -> list[str]:
    from doc_assistant.library import folder_document_ids

    return list(folder_document_ids(folder_id))


# --- `--rebuild` with the stores held open ------------------------------------------------- #


def test_a_rebuild_that_cannot_clear_the_stores_says_so_and_changes_nothing(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second store is the one held, so the first has been moved and has to come back."""
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    before = _store(config.PC_CHROMA_PATH).get()["ids"]
    _close_the_app()
    real = Path.rename

    def held(self: Path, target: str | Path) -> Path:
        if self == Path(config.PC_CHROMA_PATH):
            raise PermissionError(13, "being used by another process", str(self))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", held)
    with pytest.raises(RebuildRefusedError, match="Close the app"):
        ingest.main(force_rebuild=True, workers=1)

    assert sorted(before) == sorted(_store(config.PC_CHROMA_PATH).get()["ids"])
    assert _store(config.CHROMA_PATH).get()["ids"]


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows holds an open file's folder")
def test_a_rebuild_with_the_stores_open_is_refused(library: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    open_store = _store(config.CHROMA_PATH)
    before = open_store.get()["ids"]

    with pytest.raises(RebuildRefusedError):
        ingest.main(force_rebuild=True, workers=1)
    assert open_store.get()["ids"] == before
    assert open_store.similarity_search("retrieval", k=1), "the open index still answers"


def test_a_rebuild_replaces_every_passage(library: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    before = set(_store(config.PC_CHROMA_PATH).get()["ids"])
    _close_the_app()

    assert ingest.main(force_rebuild=True, workers=1)["added"] == 1
    after = set(_store(config.PC_CHROMA_PATH).get()["ids"])
    assert after and not after & before
    left = {p.name for p in library.parent.iterdir()}
    assert not {n for n in left if n.startswith("chroma") and n not in ("chroma", "chroma_pc")}


def test_the_command_line_ends_with_an_error_when_a_rebuild_is_refused(
    library: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuses(**_: object) -> dict[str, int]:
        raise RebuildRefusedError("Close the app, then run it again.")

    monkeypatch.setattr(cli, "main", refuses)
    monkeypatch.setattr(sys, "argv", ["ingest", "--rebuild"])
    with pytest.raises(SystemExit) as ended:
        cli._cli()
    assert ended.value.code == 1
    assert "Close the app" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("stats", "code"),
    [
        ({"added": 0, "skipped": 0, "error": 2}, 1),
        ({"added": 1, "skipped": 0, "error": 1}, None),
        ({"added": 0, "skipped": 0, "error": 0}, None),  # an empty library is not a failure
    ],
)
def test_the_command_line_ends_with_an_error_when_every_file_failed(
    library: Path, monkeypatch: pytest.MonkeyPatch, stats: dict[str, int], code: int | None
) -> None:
    monkeypatch.setattr(cli, "main", lambda **_: stats)
    monkeypatch.setattr(sys, "argv", ["ingest"])
    if code is None:
        cli._cli()
        return
    with pytest.raises(SystemExit) as ended:
        cli._cli()
    assert ended.value.code == code


def test_the_command_line_goes_behind_the_users_work_before_it_reads(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "lower_process_priority", lambda: calls.append("lowered"))
    monkeypatch.setattr(cli, "main", lambda **_: calls.append("read") or {"added": 1})
    monkeypatch.setattr(sys, "argv", ["ingest"])
    cli._cli()
    assert calls == ["lowered", "read"]


def test_a_run_limits_the_layout_model_before_it_reads(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed app reads in this process, so the limit has to be set here too."""
    calls: list[str] = []
    monkeypatch.setattr(ingest, "limit_layout_threads", lambda: calls.append("limited"))
    monkeypatch.setattr(ingest, "load_or_extract", lambda p: calls.append(p.name) or _PROSE)
    assert ingest.main(workers=1)["added"] == 0
    assert calls == [], "an empty library loads no reader"
    (library / "a.md").write_text(_PROSE, encoding="utf-8")
    assert ingest.main(workers=1)["added"] == 1
    assert calls[:2] == ["limited", "a.md"]


@pytest.mark.parametrize("rebuild", [False, True])
def test_a_run_over_an_empty_folder_limits_the_model_for_papers_from_elsewhere(
    library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuild: bool
) -> None:
    """The walk finds nothing, but the clean-up and a rebuild read a paper added from elsewhere."""
    _add_from(tmp_path / "papers", "mine.md")
    _close_the_app()

    calls: list[str] = []
    monkeypatch.setattr(ingest, "limit_layout_threads", lambda: calls.append("limited"))
    for reader in (ingest, cleanup):
        monkeypatch.setattr(
            reader, "load_or_extract", lambda p: calls.append(p.name) or load_or_extract(p)
        )
    ingest.main(force_rebuild=rebuild, workers=1)
    assert calls[:2] == ["limited", "mine.md"]


def test_the_command_line_names_a_path_that_is_not_there(
    library: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["ingest", "--path", "nowhere"])
    with pytest.raises(SystemExit) as ended:
        cli._cli()
    assert ended.value.code == 2
    assert "nowhere" in capsys.readouterr().err


# --- `--rebuild` and documents that are not in the library folder --------------------------- #


def test_a_rebuild_without_its_library_folder_is_refused(library: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    _close_the_app()
    away = library.rename(library.parent / "unplugged")

    with pytest.raises(RebuildRefusedError, match="library folder"):
        ingest.main(force_rebuild=True, workers=1)
    assert set(_ids()) == {"a.md"}
    assert _store(config.PC_CHROMA_PATH).get()["ids"]
    away.rename(library)


def _add_from(folder: Path, name: str) -> Path:
    """A document indexed from its own folder, outside the library's."""
    source = _write(folder / name, name)
    with session_scope() as session:
        registry.register_root(session, folder)
    ingest.main(files=[source], workers=1)
    return source


def test_a_rebuild_reads_the_documents_added_from_elsewhere(library: Path, tmp_path: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    _add_from(tmp_path / "papers", "mine.md")
    _close_the_app()

    ingest.main(force_rebuild=True, workers=1)
    assert {Path(p).name for p in _paths_in_stores()} == {"a.md", "mine.md"}


@pytest.mark.parametrize("rebuild", [True, False])
def test_a_folder_that_is_away_costs_no_document(
    library: Path, tmp_path: Path, rebuild: bool
) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    _add_from(tmp_path / "papers", "mine.md")
    mine = _ids()["mine.md"]
    folder = _file_under("Reading", mine)
    _close_the_app()
    (tmp_path / "papers").rename(tmp_path / "unplugged")

    ingest.main(force_rebuild=rebuild, workers=1)
    assert _ids()["mine.md"] == mine
    assert _in_folder(folder) == [mine]


def test_a_dry_run_of_a_rebuild_counts_what_it_would_read(library: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    _write(library / "b.md", "two")
    plan = ingest.main(force_rebuild=True, dry_run=True)
    assert (plan["would_add"], plan["would_reembed"], plan["skip_unchanged"]) == (1, 1, 0)


def test_a_rebuild_does_not_change_the_measured_speed(library: Path) -> None:
    """Its text comes from the cache, so its seconds say nothing about reading a new file."""
    from doc_assistant.ingest.estimate import measured_speed, record_speed

    _write(library / "a.md", "one")
    ingest.main(workers=1)
    record_speed(120.0, 4)
    _close_the_app()
    ingest.main(force_rebuild=True, workers=1)
    assert measured_speed() == (30.0, 4)


# --- files moved or renamed outside the app ------------------------------------------------- #


def test_moved_files_keep_their_folders_on_a_command_line_run(library: Path) -> None:
    _write(library / "a.md", "one")
    _write(library / "b.md", "two")
    ingest.main(workers=1)
    with session_scope() as session:
        registry.scan_sources(session, library)
    a, b = _ids()["a.md"], _ids()["b.md"]
    folder = _file_under("Reading", a)
    passages = sorted(_store(config.PC_CHROMA_PATH).get()["ids"])
    (library / "2024").mkdir()
    moved = (library / "a.md").rename(library / "2024" / "renamed.md")

    ingest.main(workers=1)

    assert _ids() == {"renamed.md": a, "b.md": b}
    assert _in_folder(folder) == [a]
    assert _paths_in_stores() == {str(moved.resolve()), str((library / "b.md").resolve())}
    assert sorted(_store(config.PC_CHROMA_PATH).get()["ids"]) == passages, "nothing embedded again"
    with session_scope() as session:
        views = registry.scan_sources(session, library)
        assert {(v.rel_path, v.status) for v in views} == {
            ("2024/renamed.md", "ingested"),
            ("b.md", "ingested"),
        }


def test_a_moved_and_a_deleted_file_are_told_apart(library: Path) -> None:
    _write(library / "a.md", "one")
    _write(library / "b.md", "two")
    ingest.main(workers=1)
    a = _ids()["a.md"]
    (library / "a.md").rename(library / "c.md")
    (library / "b.md").unlink()
    _write(library / "d.md", "a new file")

    ingest.main(workers=1)
    now = _ids()
    assert set(now) == {"c.md", "d.md"}
    assert now["c.md"] == a


def test_a_copy_of_a_file_that_is_still_there_moves_nothing(library: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    before = _ids()
    _write(library / "copy.md", "one")
    ingest.main(workers=1)
    assert _ids() == before


def test_a_file_moved_since_an_upgrade_is_known_by_its_bytes(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new version reads the file differently, so its text no longer says which one it is."""
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    a = _ids()["a.md"]
    (library / "a.md").rename(library / "b.md")
    from doc_assistant.ingest import cache

    real = cache.extract_to_markdown
    monkeypatch.setattr(
        cache, "extract_to_markdown", lambda *args, **kw: real(*args, **kw) + "\n\nMore."
    )
    monkeypatch.setattr(cache, "document_fingerprint", lambda original: "the next version")

    ingest.main(workers=1)
    assert _ids() == {"b.md": a}
    texts = _store(config.CHROMA_PATH).get(include=["documents"])["documents"]
    assert any(t.endswith("More.") for t in texts)


def test_a_run_from_the_app_finds_a_moved_file_too(library: Path) -> None:
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    a = _ids()["a.md"]
    moved = (library / "a.md").rename(library / "b.md")
    ingest.main(files=[moved], workers=1)
    assert _ids() == {"b.md": a}
    assert _paths_in_stores() == {str(moved)}


def test_the_keyword_index_names_the_file_where_it_is_now(library: Path) -> None:
    """Its passages are the same, so nothing would ever make it be built again."""
    _write(library / "a.md", "one")
    ingest.main(workers=1)
    store = _store(config.PC_CHROMA_PATH).get(include=["documents", "metadatas"])
    path = sparse_index.index_path(config.PC_CHROMA_PATH)
    pages = zip(store["documents"], store["metadatas"], strict=True)
    held = sparse_index.SparseIndex.build(path, "stamp", iter(pages))
    (library / "a.md").rename(library / "b.md")

    ingest.main(workers=1)
    hit = held.search("retrieval", 1)[0]
    held.close()
    assert hit.metadata["filename"] == "b.md"


# --- a file replaced by another ------------------------------------------------------------- #


def test_a_replacement_with_an_older_date_is_read(library: Path) -> None:
    source = _write(library / "a.md", "one")
    ingest.main(workers=1)
    a = _ids()["a.md"]
    then = source.stat().st_mtime - 30 * _DAY
    _write(source, "the corrected version, longer than the first")
    os.utime(source, (then, then))

    assert not is_cache_fresh(source, get_cache_path(source))
    assert ingest.main(workers=1)["added"] == 1
    assert _ids() == {"a.md": a}
    assert "corrected version" in load_or_extract(source)


def test_a_replacement_of_the_same_size_and_an_older_date_is_read(library: Path) -> None:
    source = _write(library / "a.md", "one")
    load_or_extract(source)
    then = source.stat().st_mtime - 30 * _DAY
    _write(source, "two")
    os.utime(source, (then, then))
    assert load_or_extract(source).rstrip().endswith("two")


def test_a_file_that_only_changed_its_date_is_not_read_again(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write(library / "a.md", "one")
    text = load_or_extract(source)
    later = source.stat().st_mtime + 30 * _DAY
    os.utime(source, (later, later))
    from doc_assistant.ingest import cache

    monkeypatch.setattr(cache, "extract_into", lambda *a, **k: pytest.fail("read again"))
    assert load_or_extract(source) == text
    assert is_cache_fresh(source, get_cache_path(source))


def test_a_text_cached_before_dates_were_kept_is_covered_from_its_next_use(library: Path) -> None:
    from doc_assistant.ingest.cache import source_record_path

    source = _write(library / "a.md", "one")
    load_or_extract(source)
    record = source_record_path(get_cache_path(source))
    record.unlink()
    assert is_cache_fresh(source, get_cache_path(source)), "an upgrade reads nothing again"

    load_or_extract(source)
    then = source.stat().st_mtime - 30 * _DAY
    _write(source, "the corrected version")
    os.utime(source, (then, then))
    assert "corrected version" in load_or_extract(source)


def test_a_changed_file_is_hashed_again(library: Path) -> None:
    """The recorded bytes are what tells a duplicate apart when a file is added."""
    source = _write(library / "a.md", "one")
    with session_scope() as session:
        registry.scan_sources(session, library)
        session.execute(select(SourceFile)).scalar_one().source_sha256 = "of the first file"
    _write(source, "another file under the same name")
    with session_scope() as session:
        registry.scan_sources(session, library)
        assert session.execute(select(SourceFile)).scalar_one().source_sha256 is None
