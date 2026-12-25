"""Integration tests for selective ingestion (feature-selective-ingestion.md, S1).

All offline, tmp-dir, no corpus, no network, no real embeddings (cpc §13). A tmp SQLite (like
`test_api_library.py`) plus tmp source/cache dirs let us exercise the stat-only registry, the
selection resolution, the dry-run plan, and the HTTP wiring without loading a model or opening
Chroma. Ingested state is *simulated* (a `Document` row + a fresh cache file), never really run.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from apps.api.main import create_app
from fastapi.testclient import TestClient

from doc_assistant.db.models import Document
from doc_assistant.db.session import session_scope


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(session_mod, "_SessionLocal", factory)
    yield
    engine.dispose()


@pytest.fixture
def sources_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, temp_db: None) -> Path:
    """Tmp source + cache dirs wired into config, and a source dir the API resolves to."""
    from doc_assistant import app_settings, config

    src = tmp_path / "sources"
    src.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(config, "DOCS_PATH", src)
    monkeypatch.setattr(config, "CACHE_PATH", cache)
    monkeypatch.setattr(app_settings, "get_source_dir", lambda: src)
    return src


def _status(views: list, rel: str) -> str:
    return next(v.status for v in views if v.rel_path == rel)


def _mark_ingested(file: Path) -> None:
    """Simulate a completed ingest: a `Document` row + a cache file newer than the source."""
    from doc_assistant.ingest.cache import get_cache_path, write_cache

    with session_scope() as s:
        s.add(
            Document(
                filename=file.name,
                source_original=str(file),
                doc_hash=f"h-{file.name}",
                format="pdf",
            )
        )
    cache = get_cache_path(file)
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_cache(cache, "cached", source=file)
    sm = file.stat().st_mtime
    os.utime(cache, (sm + 100, sm + 100))  # cache newer than source → fresh


def _touch_newer_than_cache(file: Path) -> None:
    from doc_assistant.ingest.cache import get_cache_path

    cm = get_cache_path(file).stat().st_mtime
    os.utime(file, (cm + 100, cm + 100))  # source newer than cache → changed


def _read_by_an_older_version(file: Path) -> None:
    """The file stays as it was; only the record of what read it is another extractor's."""
    from doc_assistant.ingest.cache import _fingerprint_path, get_cache_path

    _fingerprint_path(get_cache_path(file)).write_text("an-older-extractor", encoding="utf-8")


# --- registry scan lifecycle ------------------------------------------------------------


def test_scan_lifecycle_new_ingested_changed_missing(sources_env: Path) -> None:
    from doc_assistant.ingest import registry

    src = sources_env
    a = src / "a.pdf"
    a.write_text("hello")

    with session_scope() as s:
        assert _status(registry.scan_sources(s, src), "a.pdf") == "new"

    _mark_ingested(a)
    with session_scope() as s:
        assert _status(registry.scan_sources(s, src), "a.pdf") == "ingested"

    _touch_newer_than_cache(a)
    with session_scope() as s:
        assert _status(registry.scan_sources(s, src), "a.pdf") == "changed"

    a.unlink()
    with session_scope() as s:
        # the row survives the file's disappearance and derives `missing`
        assert _status(registry.scan_sources(s, src), "a.pdf") == "missing"


def test_an_upgrade_does_not_say_the_files_changed(sources_env: Path) -> None:
    """The walk, 2026-12-22: *changed* also meant "read by an older version", so an upgrade listed
    every PDF as changed with none of them touched. Both are still read again by a run."""
    from doc_assistant.ingest import estimate, registry
    from doc_assistant.ingest.cache import get_cache_path

    src = sources_env
    for name in ("edited.pdf", "both.pdf", "older.pdf", "lost-text.pdf"):
        (src / name).write_text(name)
        _mark_ingested(src / name)
    _touch_newer_than_cache(src / "edited.pdf")
    _touch_newer_than_cache(src / "both.pdf")
    _read_by_an_older_version(src / "both.pdf")
    _read_by_an_older_version(src / "older.pdf")
    get_cache_path(src / "lost-text.pdf").unlink()

    with session_scope() as s:
        scanned = registry.scan_sources(s, src)
        statuses = {v.rel_path: v.status for v in scanned}
        stored = {v.rel_path: v.status for v in registry.stored_sources(s)}
        one = registry.view_for(s, src, "older.pdf")
        plan = estimate.plan_library(s, src)
        dry_run = registry.plan_files(s, sorted(src.glob("*.pdf")))
    assert statuses == {
        "edited.pdf": "changed",
        "both.pdf": "changed",
        "older.pdf": "outdated",
        "lost-text.pdf": "outdated",
    }
    assert stored == statuses and one is not None and one.status == "outdated"
    assert (plan.changed, plan.outdated, plan.unchanged) == (2, 2, 0)
    assert plan.outdated_bytes == len("older.pdf") + len("lost-text.pdf")
    assert plan.to_read(only_new=False) == 4 and plan.to_read(only_new=True) == 0
    assert dry_run == {"would_add": 0, "would_reembed": 4, "skip_unchanged": 0}


def test_scan_is_stat_only_and_persists_rows(sources_env: Path) -> None:
    from doc_assistant.db.models import SourceFile
    from doc_assistant.ingest import registry

    src = sources_env
    (src / "a.pdf").write_text("x")
    (src / "b.pdf").write_text("y")
    with session_scope() as s:
        views = registry.scan_sources(s, src)
    assert {v.rel_path for v in views} == {"a.pdf", "b.pdf"}
    # rows were committed, and doc_type is dormant (always null)
    with session_scope() as s:
        rows = s.query(SourceFile).all()
        assert {r.rel_path for r in rows} == {"a.pdf", "b.pdf"}
        assert all(r.doc_type is None and r.excluded is False for r in rows)


# --- resolve_selection ------------------------------------------------------------------


def test_resolve_selection_excludes_then_explicit_overrides(sources_env: Path) -> None:
    from doc_assistant.ingest import registry

    src = sources_env
    (src / "a.pdf").write_text("x")
    (src / "b.pdf").write_text("y")
    with session_scope() as s:
        registry.scan_sources(s, src)
        registry.set_source_meta(s, "a.pdf", excluded=True)

    with session_scope() as s:  # implicit walk skips the excluded file
        assert {p.name for p in registry.resolve_selection(s, src, None)} == {"b.pdf"}

    with session_scope() as s:  # an explicit pick overrides the exclusion
        assert {p.name for p in registry.resolve_selection(s, src, ["a.pdf"])} == {"a.pdf"}


def test_resolve_selection_rejects_bad_paths(sources_env: Path) -> None:
    from doc_assistant.ingest import registry

    src = sources_env
    (src / "a.pdf").write_text("x")
    with session_scope() as s, pytest.raises(registry.InvalidSelection) as ei:
        registry.resolve_selection(s, src, ["../evil.pdf", "ghost.pdf"])
    assert "../evil.pdf" in ei.value.offenders["traversal"]
    assert "ghost.pdf" in ei.value.offenders["unknown"]


# --- dry run: reports the plan, never loads embeddings ----------------------------------


def test_main_dry_run_reports_plan_without_embeddings(
    sources_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import doc_assistant.ingest as ingest_pkg

    src = sources_env
    (src / "a.pdf").write_text("x")
    (src / "b.pdf").write_text("y")

    def _trap(*_a: object, **_k: object) -> object:
        raise AssertionError("get_embeddings must not be called during a dry run")

    monkeypatch.setattr(ingest_pkg, "get_embeddings", _trap)
    plan = ingest_pkg.main(dry_run=True)
    assert plan == {"would_add": 2, "would_reembed": 0, "skip_unchanged": 0, "excluded": 0}


def test_main_dry_run_counts_excluded(sources_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import doc_assistant.ingest as ingest_pkg
    from doc_assistant.ingest import registry

    src = sources_env
    (src / "a.pdf").write_text("x")
    (src / "b.pdf").write_text("y")
    with session_scope() as s:
        registry.scan_sources(s, src)
        registry.set_source_meta(s, "a.pdf", excluded=True)

    def _trap(*_a: object, **_k: object) -> object:
        raise AssertionError("no embeddings in a dry run")

    monkeypatch.setattr(ingest_pkg, "get_embeddings", _trap)
    plan = ingest_pkg.main(dry_run=True)
    assert plan["excluded"] == 1
    assert plan["would_add"] == 1  # only b.pdf remains


# --- API flow ---------------------------------------------------------------------------


class _FakeController:
    def chunk_count(self) -> int:
        return 0

    def release_keyword_index(self) -> None:
        pass


def _poll_status(client: TestClient, *, state: str, tries: int = 60) -> dict:
    import time

    for _ in range(tries):
        st = client.get("/api/ingest/status").json()
        if st["state"] == state:
            return st
        time.sleep(0.05)
    return client.get("/api/ingest/status").json()


def test_api_sources_scan_patch_and_selective_ingest(sources_env: Path) -> None:
    src = sources_env
    (src / "a.pdf").write_text("x")
    (src / "b.pdf").write_text("y")
    seen: dict[str, object] = {}

    def fake_ingest(
        *,
        scope: str | None = None,
        files: list[Path] | None = None,
        on_progress: Callable[[int, int, str | None], None] | None = None,
        run: object = None,
    ) -> dict[str, int]:
        seen["scope"] = scope
        seen["files"] = files
        return {"added": 1, "skipped": 0, "error": 0}

    app = create_app(
        controller=_FakeController(),  # type: ignore[arg-type]
        ingest_fn=fake_ingest,
        controller_factory=_FakeController,
    )
    client = TestClient(app)

    # GET walks nothing (S-17): before a scan the registry is empty
    assert client.get("/api/sources").json() == []
    # The scan (a POST) registers the dir → both files new, doc_type null, not excluded
    rows = client.post("/api/sources/scan").json()
    assert client.get("/api/sources").json() == rows, "GET lists what the scan registered"
    assert {r["rel_path"]: r["status"] for r in rows} == {"a.pdf": "new", "b.pdf": "new"}
    assert all(r["doc_type"] is None and r["excluded"] is False for r in rows)

    # PATCH excludes a; the echoed view reflects it
    r = client.patch("/api/sources", json={"rel_path": "a.pdf", "excluded": True})
    assert r.status_code == 200 and r.json()["excluded"] is True

    # PATCH an unknown rel_path → 404
    assert (
        client.patch("/api/sources", json={"rel_path": "ghost.pdf", "excluded": True}).status_code
        == 404
    )

    # POST /api/ingest {paths:[b]} → the worker gets an explicit files= selection (not scope)
    assert client.post("/api/ingest", json={"paths": ["b.pdf"]}).status_code == 202
    assert _poll_status(client, state="done")["state"] == "done"
    assert seen["scope"] is None
    got = seen["files"]
    assert isinstance(got, list) and [p.name for p in got] == ["b.pdf"]

    # POST with a traversal path → 400 (nothing starts)
    assert client.post("/api/ingest", json={"paths": ["../evil.pdf"]}).status_code == 400


def test_api_ingest_no_body_still_works(sources_env: Path) -> None:
    """No-body POST keeps the whole-dir behavior — the scope path, not a selection."""
    src = sources_env
    (src / "a.pdf").write_text("x")
    seen: dict[str, object] = {}

    def fake_ingest(
        *,
        scope: str | None = None,
        files: list[Path] | None = None,
        on_progress: Callable[[int, int, str | None], None] | None = None,
        run: object = None,
    ) -> dict[str, int]:
        seen["scope"] = scope
        seen["files"] = files
        return {"added": 1, "skipped": 0, "error": 0}

    app = create_app(
        controller=_FakeController(),  # type: ignore[arg-type]
        ingest_fn=fake_ingest,
        controller_factory=_FakeController,
    )
    client = TestClient(app)
    assert client.post("/api/ingest").status_code == 202
    _poll_status(client, state="done")
    assert seen["files"] is None and seen["scope"] == str(src.resolve())


# --- The Re-index confirmation: counts, a measured estimate, only new files --------------------


@pytest.fixture
def speed_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A settings file of the test's own, so a recorded speed never leaks between tests."""
    from doc_assistant import app_settings

    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")


def test_the_plan_counts_what_a_reindex_reads_and_estimates_only_once_measured(
    sources_env: Path, speed_settings: None
) -> None:
    from doc_assistant.ingest import estimate

    src = sources_env
    for name in ("new1.pdf", "new2.pdf", "same.pdf", "edited.pdf", "skip.pdf"):
        (src / name).write_text(name)
    _mark_ingested(src / "same.pdf")
    _mark_ingested(src / "edited.pdf")
    _touch_newer_than_cache(src / "edited.pdf")
    with session_scope() as s:
        estimate.plan_library(s, src)  # registers the rows, so one can be excluded
    from doc_assistant.ingest import registry

    with session_scope() as s:
        registry.set_source_meta(s, "skip.pdf", excluded=True)
        plan = estimate.plan_library(s, src)

    assert (plan.new, plan.changed, plan.unchanged, plan.excluded) == (2, 1, 1, 1)
    assert plan.new_bytes == len("new1.pdf") + len("new2.pdf")
    # Nothing measured on this computer yet: no number, rather than someone else's.
    assert plan.seconds(only_new=False) is None and plan.measured_documents == 0

    estimate.record_speed(30.0, 3)  # a run indexed 3 documents in 30 s of work
    with session_scope() as s:
        plan = estimate.plan_library(s, src)
    assert plan.seconds_per_document == 10.0 and plan.measured_documents == 3
    assert plan.seconds(only_new=False) == 30.0  # 2 new + 1 changed
    assert plan.seconds(only_new=True) == 20.0


def test_a_run_that_indexed_nothing_keeps_the_last_measurement(speed_settings: None) -> None:
    from doc_assistant.ingest import estimate

    estimate.record_speed(12.0, 4)
    estimate.record_speed(0.5, 0)  # everything was unchanged: nothing to learn from
    assert estimate.measured_speed() == (3.0, 4)


def test_a_document_with_no_passages_is_not_a_speed_measurement(speed_settings: None) -> None:
    """KI-109: a retry that held two scans with no text recorded 0.0 s per document."""
    from doc_assistant.ingest import estimate

    assert estimate.measures_speed("added", 12)
    assert not estimate.measures_speed("added", 0)
    assert not estimate.measures_speed("skipped", 12)
    assert not estimate.measures_speed("error", 0)
    estimate.record_speed(12.0, 4)
    estimate.record_speed(0.01, 0)  # the run's two scans measured nothing
    assert estimate.measured_speed() == (3.0, 4)


def test_the_plan_route_and_only_new_files(sources_env: Path, speed_settings: None) -> None:
    src = sources_env
    for name in ("fresh.pdf", "same.pdf", "edited.pdf", "older.pdf"):
        (src / name).write_text(name)
    _mark_ingested(src / "same.pdf")
    _mark_ingested(src / "edited.pdf")
    _touch_newer_than_cache(src / "edited.pdf")
    _mark_ingested(src / "older.pdf")
    _read_by_an_older_version(src / "older.pdf")
    seen: dict[str, object] = {}

    def fake_ingest(
        *,
        scope: str | None = None,
        files: list[Path] | None = None,
        on_progress: Callable[[int, int, str | None], None] | None = None,
        run: object = None,
    ) -> dict[str, int]:
        seen["scope"], seen["files"] = scope, files
        return {"added": 1, "skipped": 0, "error": 0}

    client = TestClient(
        create_app(
            controller=_FakeController(),  # type: ignore[arg-type]
            ingest_fn=fake_ingest,
            controller_factory=_FakeController,
        )
    )
    client.post("/api/sources/scan")  # the plan counts the registry the last scan left (S-17)
    plan = client.get("/api/ingest/plan").json()
    assert (plan["new"], plan["changed"], plan["outdated"], plan["unchanged"]) == (1, 1, 1, 1)
    assert plan["seconds_all"] is None and plan["measured_documents"] == 0

    # Only new files: the never-indexed one alone; the edited one keeps its current version.
    assert client.post("/api/ingest", json={"only_new": True}).status_code == 202
    _poll_status(client, state="done")
    assert [p.name for p in seen["files"]] == ["fresh.pdf"]  # type: ignore[attr-defined]
    assert seen["scope"] is None

    assert client.post("/api/ingest", json={"only_new": True, "paths": ["a"]}).status_code == 400
