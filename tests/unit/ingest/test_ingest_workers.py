"""The ingest politeness budget (`ingest.workers`).

The budget answers "how much of this machine may Provenote use while indexing" — a question
engineering cannot answer for the user, because it depends on what else they are doing. It is
**output-neutral** (worker count changes duration, never results), which is the test ADR-037 used
to decide whether a knob is safe to expose, and it is resolved **per run** so a server can pass its
own number rather than inheriting a desktop preference.

A budget counts processes, so what one process may take is bounded here too: the page-layout model
gets one thread, and a process that only indexes runs below normal priority (2026-12-27: before
that, one reader used 14 of 28 logical processors).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from doc_assistant.ingest import workers as workers_module
from doc_assistant.ingest.workers import (
    BUDGETS,
    DEFAULT_BUDGET,
    LAYOUT_THREADS,
    limit_layout_threads,
    lower_process_priority,
    resolve_workers,
    warm_extraction_cache,
)


@pytest.fixture(autouse=True)
def _no_env_override(monkeypatch):
    monkeypatch.delenv("DOC_INGEST_WORKERS", raising=False)
    monkeypatch.delenv("DOC_INGEST_PARALLEL_FROZEN", raising=False)


# ============================================================
# Resolving the budget
# ============================================================


def test_off_is_exactly_one_worker():
    """`off` must be the old serial path, not "a small number of workers"."""
    assert resolve_workers("off", cpu_count=28) == 1


def test_the_default_is_polite():
    """The whole point of the control. It must never be most of the machine."""
    assert DEFAULT_BUDGET == "light"
    assert resolve_workers(None, cpu_count=28) == 2


def test_no_budget_ever_takes_the_whole_machine():
    """Even `full` leaves half the cores — the machine belongs to its user."""
    for budget in BUDGETS:
        assert resolve_workers(budget, cpu_count=28) <= 14


def test_budgets_are_ordered():
    """At **every** core count, not just a generous one.

    This assertion used to be pinned to `cpu_count=32`, which is exactly where the ladder was
    still monotonic: `cores // 4` gave `balanced` one worker at 4 cores and `cores // 2` gave
    `full` one at 2, both *below* `light`'s two, so moving up a rung on an ordinary laptop
    silently bought serial extraction. A ladder is a claim about the whole range, and pinning it
    to one point tested the claim where it could not fail.
    """
    for cores in range(1, 65):
        order = [resolve_workers(b, cpu_count=cores) for b in ("off", "light", "balanced", "full")]
        assert order == sorted(order), f"cpu_count={cores}: {order}"


def test_a_small_machine_never_gets_a_silly_number():
    """A 2-core laptop must not be told to run 8 extractors."""
    for budget in BUDGETS:
        assert 1 <= resolve_workers(budget, cpu_count=2) <= 2


def test_no_budget_is_ever_below_the_default():
    """`light` is the floor for everything above it — the inversion, stated directly.

    Ranges are what let the original small-machine test walk past this: `1 <= n <= 2` passes for
    both the right answer and the wrong one. This compares the rungs to each other instead.
    """
    for cores in range(1, 65):
        floor = resolve_workers("light", cpu_count=cores)
        for budget in ("balanced", "full"):
            got = resolve_workers(budget, cpu_count=cores)
            assert got >= floor, f"{budget} gave {got} < light's {floor} at cpu_count={cores}"


def test_a_single_core_machine_is_always_serial():
    for budget in BUDGETS:
        assert resolve_workers(budget, cpu_count=1) == 1


def test_an_explicit_integer_is_honoured():
    """A server knows its own capacity; it should not have to pick a named tier."""
    assert resolve_workers(6, cpu_count=28) == 6
    assert resolve_workers(0, cpu_count=28) == 1, "never zero — that would mean no work"


def test_an_unknown_budget_falls_back_instead_of_raising():
    """A stale settings file must not stop an ingest."""
    assert resolve_workers("turbo", cpu_count=28) == resolve_workers(DEFAULT_BUDGET, cpu_count=28)


def test_the_env_override_wins(monkeypatch):
    """The seam a container uses to say "you have two cores" without a settings file."""
    monkeypatch.setenv("DOC_INGEST_WORKERS", "3")
    assert resolve_workers("full", cpu_count=28) == 3


def test_an_unparsable_override_is_ignored_not_fatal(monkeypatch):
    monkeypatch.setenv("DOC_INGEST_WORKERS", "lots")
    assert resolve_workers("off", cpu_count=28) == 1


# ============================================================
# The warm-up itself
# ============================================================


def test_one_worker_does_nothing_at_all(tmp_path):
    """`off` must not merely be slow-parallel — it must not start a pool.

    The serial loop behind this does the identical work, so a budget of 1 has to be a true no-op
    or the run would extract everything twice.
    """
    result = warm_extraction_cache([tmp_path / "a.pdf", tmp_path / "b.pdf"], workers=1)
    assert result == {"extracted": 0, "failed": 0, "workers": 1}


def test_a_single_document_does_not_pay_for_a_pool(tmp_path):
    """Spawning a process to do one document costs more than doing it."""
    assert warm_extraction_cache([tmp_path / "only.pdf"], workers=8)["workers"] == 1


def test_a_frozen_build_stays_serial(monkeypatch, tmp_path):
    """⚠ The fork-bomb guard.

    Windows spawns rather than forks, so a child re-imports `__main__` — and in a PyInstaller
    bundle that is the whole application, so each worker would start another API server instead of
    extracting a PDF. `freeze_support()` at the entry point is the fix, but until a packaged build
    has been observed doing this correctly the safe answer is to decline.
    """
    monkeypatch.setattr("sys.frozen", True, raising=False)
    result = warm_extraction_cache([tmp_path / f"{i}.pdf" for i in range(4)], workers=4)
    assert result["workers"] == 1, "a frozen build must not spawn a pool"


class _StubPool:
    """A `ProcessPoolExecutor` stand-in: no child process, so the test cannot race one.

    ``break_at`` makes the n-th ``submit`` (0-based) raise ``BrokenProcessPool``, the way a real
    pool does once a child has died while jobs are still being handed out (KI-92).
    """

    def __init__(
        self, *, max_workers, mp_context=None, initializer=None, break_at=None, seen=None
    ):
        self.break_at = break_at
        self.calls = 0
        if seen is not None:
            seen["constructed"] = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, arg):
        from concurrent.futures import Future
        from concurrent.futures.process import BrokenProcessPool

        if self.break_at is not None and self.calls >= self.break_at:
            raise BrokenProcessPool("A child process terminated abruptly")
        self.calls += 1
        f: Future = Future()
        f.set_result((arg, None))
        return f


def test_the_frozen_guard_can_be_lifted_deliberately(monkeypatch, tmp_path):
    """So verifying it in a packaged build does not need a code change.

    The pool is a stub: with `sys.frozen` faked in an ordinary interpreter, every real child is
    started with `--multiprocessing-fork`, which only a frozen entry point understands, so all of
    them die at once and this test flaked on whichever line saw the break first (KI-92).
    """
    seen: dict[str, object] = {}
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setenv("DOC_INGEST_PARALLEL_FROZEN", "1")
    monkeypatch.setattr(
        "doc_assistant.ingest.workers.ProcessPoolExecutor",
        lambda **kw: _StubPool(**kw, seen=seen),
    )
    result = warm_extraction_cache([tmp_path / f"{i}.pdf" for i in range(3)], workers=2)
    assert seen.get("constructed"), "the variable must lift the guard and start a pool"
    assert result == {"extracted": 3, "failed": 0, "workers": 2}


@pytest.mark.parametrize("break_at", [0, 1, 2])
def test_a_pool_that_breaks_while_jobs_are_submitted_is_not_fatal(monkeypatch, tmp_path, break_at):
    """⚠ KI-92: the warm-up is optional, so a broken pool must leave ingest as slow as serial,
    never stopped. A child killed while jobs are still being handed out makes the next `submit`
    raise; that used to escape into the ingest run (CI, `workers.py:174`)."""
    monkeypatch.setattr(
        "doc_assistant.ingest.workers.ProcessPoolExecutor",
        lambda **kw: _StubPool(**kw, break_at=break_at),
    )
    result = warm_extraction_cache([tmp_path / f"{i}.pdf" for i in range(3)], workers=2)
    assert result == {"extracted": 0, "failed": 3, "workers": 2}


def test_the_pool_spawns_and_never_forks(monkeypatch, tmp_path):
    """⚠ A fork copies whatever lock another thread holds, and the caller is multi-threaded.

    Linux's default start method is fork; CI hung three hours on it (2026-10-17). Windows always
    spawned, so pinning spawn makes every OS run the path the desktop already runs."""
    seen: dict[str, object] = {}

    class _Pool:
        def __init__(self, *, max_workers, mp_context=None, initializer=None):
            seen["method"] = mp_context.get_start_method() if mp_context else None
            seen["initializer"] = initializer

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, arg):
            from concurrent.futures import Future

            f: Future = Future()
            f.set_result((arg, None))
            return f

    monkeypatch.setattr("doc_assistant.ingest.workers.ProcessPoolExecutor", _Pool)
    result = warm_extraction_cache([tmp_path / "a.pdf", tmp_path / "b.pdf"], workers=2)
    assert seen["method"] == "spawn"
    assert seen["initializer"] is lower_process_priority, "a worker must start behind the user"
    assert result == {"extracted": 2, "failed": 0, "workers": 2}


def test_an_unreadable_file_is_reported_not_raised(tmp_path):
    """One bad PDF must not take down the pool; the serial pass reports it in its own terms."""
    files = [tmp_path / f"{i}.pdf" for i in range(3)]
    for f in files:
        f.write_bytes(b"definitely not a pdf")
    result = warm_extraction_cache(files, workers=2)
    assert result["failed"] == 3
    assert result["extracted"] == 0


# ============================================================
# What one process may take
# ============================================================


def _layout_model():
    """The model PyMuPDF4LLM reads page layouts with, found the way PyMuPDF holds it."""
    import pymupdf
    import pymupdf4llm  # noqa: F401

    return pymupdf._get_layout.__closure__[0].cell_contents


def _unlimited(session):
    """The same model as PyMuPDF opens it: no thread limit."""
    import onnxruntime

    return onnxruntime.InferenceSession(session._model_path, providers=session.get_providers())


def _threads(session) -> int:
    return session.get_session_options().intra_op_num_threads


def test_the_layout_model_is_held_to_one_thread_and_reads_the_same(monkeypatch):
    """⚠ The real model, so a PyMuPDF that moves it fails here and not on a user's machine.

    Left alone it takes a thread per core and keeps them spinning between two pages."""
    import pymupdf

    model = _layout_model()
    monkeypatch.setattr(model, "session", _unlimited(model.session))
    monkeypatch.setattr(model, "feature_extractor", _unlimited(model.feature_extractor))
    assert _threads(model.session) != LAYOUT_THREADS

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "A Heading", fontsize=20)
    page.insert_textbox((72, 120, 500, 400), "Some running text of a paragraph. " * 30)
    before = model.predict(page)

    assert limit_layout_threads() is True
    assert _threads(model.session) == _threads(model.feature_extractor) == LAYOUT_THREADS == 1
    assert before, "the page must have a layout for this to compare anything"
    assert model.predict(page) == before

    held = (model.session, model.feature_extractor)
    assert limit_layout_threads() is True
    assert (model.session, model.feature_extractor) == held, "held already: nothing is reopened"


def test_a_reader_that_keeps_its_model_elsewhere_is_still_used(monkeypatch):
    """Reading then costs more of the machine; it must not fail."""
    import pymupdf
    import pymupdf4llm  # noqa: F401

    monkeypatch.setattr(pymupdf, "_get_layout", lambda page: [])
    assert limit_layout_threads() is False


@pytest.mark.parametrize(("name", "limited"), [("a.pdf", True), ("a.html", False)])
def test_a_worker_limits_the_model_before_it_reads_a_pdf(monkeypatch, name, limited):
    calls: list[str] = []
    monkeypatch.setattr(workers_module, "limit_layout_threads", lambda: calls.append("limit"))
    monkeypatch.setattr(
        "doc_assistant.ingest.cache.load_or_extract", lambda path: calls.append(path.name)
    )
    assert workers_module._extract_one(name) == (name, None)
    assert calls == (["limit", name] if limited else [name])


_PRIORITY = """
import os, sys
from doc_assistant.ingest.workers import lower_process_priority

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetPriorityClass.argtypes = (wintypes.HANDLE,)
    k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    me = k.GetCurrentProcess()
    k.SetPriorityClass(me, int(sys.argv[1]))
    before = k.GetPriorityClass(me)
    lower_process_priority()
    after = k.GetPriorityClass(me)
    k.SetPriorityClass(me, 0x20)
else:
    before = os.nice(0)
    lower_process_priority()
    after = os.nice(0)
print("PRIORITY", before, after)
"""


def _priorities(at: int = 0) -> list[int]:
    """A child's priority before and after it lowers itself, asked of the system: lowering this
    process would slow the rest of the suite. ``at`` is the Windows class it has when it does.

    The child starts and ends at normal priority and is at ``at`` for the check alone. Its import
    takes some 14 s of processor time (the package brings torch), which a busy machine does not
    give an idle process within the timeout: it failed twice on GitHub's Windows runner."""
    out = subprocess.run(
        [sys.executable, "-c", _PRIORITY, str(at)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
        creationflags=0x20 if sys.platform == "win32" else 0,
    ).stdout
    return [int(p) for p in out.split("PRIORITY", 1)[1].split()]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows priority classes")
def test_an_indexing_process_goes_behind_the_users_work():
    """The class is set, since a child has its parent's: this suite may itself run at idle."""
    normal, below_normal = 0x20, 0x4000
    assert _priorities(normal) == [normal, below_normal]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows priority classes")
def test_a_process_started_lower_still_is_not_raised():
    """Windows sets a class, not a step: a run started at idle priority must stay there."""
    idle = 0x40
    assert _priorities(idle) == [idle, idle]


@pytest.mark.skipif(sys.platform == "win32", reason="niceness is not Windows'")
def test_an_indexing_process_is_nicer_elsewhere():
    before, after = _priorities()
    assert after == min(before + 10, 19)


def test_the_engine_is_never_lowered():
    """⚠ PyMuPDF keeps Python's lock while it reads: a starved low-priority reader froze the
    thread answering a question for 5.5 s. Only the command line and the workers are lowered."""
    root = Path(__file__).resolve().parents[3]
    callers = {
        path.relative_to(root).as_posix()
        for top in ("src", "apps/api")
        for path in (root / top).rglob("*.py")
        if "lower_process_priority" in path.read_text(encoding="utf-8")
    }
    assert callers == {
        "src/doc_assistant/ingest/workers.py",
        "src/doc_assistant/ingest/__main__.py",
    }
