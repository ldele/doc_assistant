"""How much of this machine an ingest may use, and the parallel extraction that spends it.

**Extraction is 89% of ingest cost and was entirely serial** (measured 2026-08-25: a cold pass over
97 documents took 61 min, the same run with warm caches 6.5 min). It is also per-document and
independent, which makes it the one stage worth parallelising. Chunking, embedding and the store
writes stay serial on purpose: embedding is GPU-bound and already batched, and two processes
writing one Chroma collection is a corruption risk, not a speed-up.

So this module does exactly one thing — **warm the extraction cache in parallel, then get out of
the way.** The existing serial loop runs afterwards and finds every cache fresh. Nothing
downstream knows this happened, and at a budget of 1 the behaviour is byte-identical to before.

**The budget is a politeness control, not a performance knob.** ADR-037 keeps cost knobs out of the
UI because they are not *output-neutral* — they change what an answer says. This one cannot:
worker count changes how long extraction takes and nothing else. What it trades is the user's
machine while they are trying to use it, which is a question engineering cannot answer on their
behalf. Even ``full`` deliberately leaves half the cores alone.

**A budget counts processes, so each process is held to one core.** The page-layout model that
PyMuPDF4LLM runs took a thread per physical core and kept them all spinning between two calls: one
reader used 14 of 28 logical processors (2026-12-27). :func:`limit_layout_threads` gives the model
one thread, in the workers and in the process that reads serially, and
:func:`lower_process_priority` puts a process that only indexes behind whatever the user is doing.

**Resolved per run, never stored as a global.** The desktop reads a persisted preference; a server
passes its own number per request. Baking it into module state would hand the eventual multi-user
build a single-machine assumption it would then have to unpick.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import structlog

log = structlog.get_logger(__name__)

#: The extraction pool's start method — see ``warm_extraction_cache``.
_SPAWN = multiprocessing.get_context("spawn")

#: Named budgets, as fractions of the machine. Deliberately conservative: the point of the control
#: is that Provenote does not take the whole box while someone is working on it.
#:
#: * ``off``      — one worker. Identical to the pre-2026-08-25 serial path.
#: * ``light``    — two, **the default**: two processes of about one core each.
#: * ``balanced`` — a quarter of the cores, for someone indexing overnight.
#: * ``full``     — half. **Never all of them** on a machine with cores to spare, on purpose: OCR
#:   pages are memory-hungry and the machine still belongs to its user.
#:
#: **The ladder is monotonic, which the fractions alone were not.** Every rung is floored at the
#: one below it, so ``balanced`` and ``full`` can never resolve to fewer workers than ``light`` —
#: `cores // 4` used to hand ``balanced`` a single worker on a 4-core laptop. The floor is what
#: makes the small-machine end of the table degenerate rather than inverted: below 5 cores every
#: budget above ``off`` lands on ``light``'s two, which is the whole box at 2 cores. That is the
#: default's own behaviour (``light`` is ``min(2, cores)``), not an escalation — the honest read
#: is that a 2-core machine has one meaningful choice, ``off`` or not.
#:
#: **The default was chosen on a curve measured before the thread cap** (2026-08-25, 16 documents:
#: 2 workers 1.47x, 4 → 1.68x, 14 → 1.74x), when 2 workers took most of the machine, not 2 cores.
#: ``docs/performance.md`` § Parallel extraction has both measurements.
BUDGETS = ("off", "light", "balanced", "full")
DEFAULT_BUDGET = "light"


#: Threads the page-layout model may use in one process. Structural, not tuned: with one, the model
#: runs on the thread that asked, so a reader is one core and nothing is left spinning.
LAYOUT_THREADS = 1


def limit_layout_threads() -> bool:
    """Hold PyMuPDF4LLM's page-layout model to ``LAYOUT_THREADS`` in this process. True when held.

    PyMuPDF builds the model's two ONNX sessions with no thread limit and offers no setting for it,
    so they are replaced by the same models opened with one. Each is one assignment, so a page
    being read meanwhile keeps the session it has. Called again, it finds them held and does
    nothing. It loads the reader, about 2 s the first time.

    Lives here and not in ``extractors``, whose bytecode is the PDF fingerprint: the text is the
    same either way, so no library should have to be read again for it. Never raises: if a later
    PyMuPDF keeps its model elsewhere, reading costs more of the machine and says so in the log.
    """
    try:
        import onnxruntime
        import pymupdf
        import pymupdf4llm  # noqa: F401  # loading it is what builds the model

        read_layout: Any = pymupdf._get_layout
        held = dict(zip(read_layout.__code__.co_freevars, read_layout.__closure__, strict=True))
        model = held["MODEL"].cell_contents
        for name in ("session", "feature_extractor"):
            session = getattr(model, name)
            if session is None or (
                session.get_session_options().intra_op_num_threads == LAYOUT_THREADS
            ):
                continue
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = LAYOUT_THREADS
            options.inter_op_num_threads = LAYOUT_THREADS
            limited = onnxruntime.InferenceSession(
                session._model_path, options, providers=session.get_providers()
            )
            setattr(model, name, limited)
    except Exception as e:
        log.warning("layout_threads_not_limited", error=f"{type(e).__name__}: {e}")
        return False
    return True


def lower_process_priority() -> None:
    """Put this whole process behind the user's other work. Never raises an error, and leaves a
    process that was started lower still where it is.

    **Only for a process that does nothing but index**: an extraction worker, the command line.
    Never the app's engine, and not its indexing thread alone either. PyMuPDF holds Python's lock
    while it reads, so on a busy machine a low-priority reader is not scheduled *and* keeps the
    lock from the thread answering a question: measured 2026-12-27 on two busy cores, that thread
    froze for 5.5 s, against 0.2 s at normal priority. The engine is bounded by the thread cap.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            idle, below_normal = 0x00000040, 0x00004000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.GetPriorityClass.argtypes = (wintypes.HANDLE,)
            kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            me = kernel32.GetCurrentProcess()
            if kernel32.GetPriorityClass(me) == idle:
                return
            if not kernel32.SetPriorityClass(me, below_normal):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            os.nice(10)
    except Exception as e:
        log.warning("process_priority_not_lowered", error=f"{type(e).__name__}: {e}")


def resolve_workers(budget: str | int | None = None, *, cpu_count: int | None = None) -> int:
    """How many extraction workers this run may use. Always ≥ 1.

    Accepts a named budget, an explicit integer (a server knows its own capacity), or ``None`` for
    the default. An unrecognised name falls back to the default with a warning rather than raising:
    a stale settings file must not stop an ingest.

    ``DOC_INGEST_WORKERS`` overrides everything — the developer/CI escape hatch, and the seam a
    container uses to say "you have two cores" without a settings file.
    """
    override = os.getenv("DOC_INGEST_WORKERS")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            log.warning("ingest_workers_override_unparsable", value=override)

    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 1)

    if isinstance(budget, int):
        return max(1, budget)
    name = (budget or DEFAULT_BUDGET).strip().lower()
    if name not in BUDGETS:
        log.warning("ingest_budget_unknown", value=budget, using=DEFAULT_BUDGET)
        name = DEFAULT_BUDGET

    if name == "off":
        return 1
    light = min(2, cores)
    if name == "light":
        return light
    # ⚠ Each rung is floored at the one below it, and that floor is the fix rather than a
    # nicety. The fractions alone were **not monotonic on a small machine**: `cores // 4` gave
    # `balanced` 1 worker at 4 cores and `cores // 2` gave `full` 1 at 2 cores, while `light`
    # gave 2 — so a user on an ordinary 4-core laptop who moved *up* from the default to make
    # ingest faster silently got serial extraction. A budget is a ceiling on politeness; it must
    # never ask for less work than a politer one.
    if name == "full":
        return max(light, cores // 2)
    return max(light, cores // 4)  # balanced


def _extract_one(path_str: str) -> tuple[str, str | None]:
    """Warm one document's cache in a worker process. Returns ``(path, error or None)``.

    Module-level and picklable because Windows spawns rather than forks. It calls the ordinary
    `load_or_extract`, so a fresh cache is a no-op and the fingerprint rules apply unchanged — this
    is the same work the serial loop would have done, moved earlier.

    Errors are **returned, not raised**: one unreadable PDF must not take down the pool, and the
    serial pass behind this will meet the same file and report it in its own terms.
    """
    from doc_assistant.ingest.cache import load_or_extract

    path = Path(path_str)
    if path.suffix.lower() == ".pdf":
        limit_layout_threads()
    try:
        load_or_extract(path)
    except Exception as e:
        return path_str, f"{type(e).__name__}: {e}"
    return path_str, None


def warm_extraction_cache(
    paths: list[Path], workers: int, should_stop: Callable[[], bool] | None = None
) -> dict[str, int]:
    """Extract ``paths`` into the markdown cache using ``workers`` processes.

    A pure warm-up: it touches the cache and nothing else — no database, no Chroma, no figures. The
    caller's serial loop then runs exactly as it always did and finds the work already done. That
    separation is what keeps this safe to add: if it fails wholesale, ingest is merely as slow as
    it was yesterday.

    Returns ``{"extracted", "failed", "workers"}``. Processes, not threads: PyMuPDF's work is in C
    and the GIL would serialise most of it back.

    ``should_stop`` is asked after each document: once it says yes, documents not yet started are
    cancelled and the ones in flight finish, so a stopped run does not first extract the rest of
    the batch (ROADMAP 31). Nothing is lost: a cancelled document simply has no cache yet.
    """
    if workers <= 1 or len(paths) <= 1:
        return {"extracted": 0, "failed": 0, "workers": 1}

    # ⚠ A frozen build stays serial until someone proves otherwise. Windows spawns rather than
    # forks, so every child re-imports `__main__` — and in a PyInstaller bundle that is the whole
    # application, so each worker would start another API server instead of extracting a PDF.
    # `multiprocessing.freeze_support()` at the entry point is the fix and it is now called there,
    # but it has NOT been verified in a real frozen build, and the failure mode is bad enough
    # (a fork bomb of sidecars) that the safe default is to decline. Delete this branch once a
    # packaged build has been observed extracting in parallel.
    if getattr(sys, "frozen", False) and not os.getenv("DOC_INGEST_PARALLEL_FROZEN"):
        log.info(
            "extraction_warmup_skipped_frozen",
            hint="parallel extraction is unverified in a packaged build; running serially",
        )
        return {"extracted": 0, "failed": 0, "workers": 1}

    workers = min(workers, len(paths))
    log.info("extraction_warmup_start", documents=len(paths), workers=workers)
    done = failed = 0
    # ⚠ Spawn on every OS, never fork. Linux defaults to fork, and the caller is multi-threaded
    # (the API runs ingest on a worker thread beside uvicorn's; the test suite has its own): a fork
    # copies any lock another thread holds at that instant, and the child waits on it forever.
    # CI hung that way for three hours on 2026-10-17 in `test_ingest_rebuild_preserves_library`,
    # after logging Python's own "multi-threaded, use of fork() may lead to deadlocks" warning on
    # every green run before it. Windows always spawned, so this is the behaviour already tested.
    try:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=_SPAWN, initializer=lower_process_priority
        ) as pool:
            futures = {pool.submit(_extract_one, str(p)): p for p in paths}
            for fut in as_completed(futures):
                if should_stop is not None and should_stop():
                    cancelled = sum(1 for f in futures if f.cancel())
                    log.info("extraction_warmup_stopped", cancelled=cancelled)
                    break
                try:
                    _path, error = fut.result()
                except Exception as e:
                    failed += 1
                    log.warning("extraction_warmup_worker_died", error=str(e))
                    continue
                if error:
                    failed += 1
                    log.warning("extraction_warmup_failed", file=Path(_path).name, error=error)
                else:
                    done += 1
    except Exception as e:
        # ⚠ The pool itself failed, not one document (KI-92). A child that dies while jobs are
        # still being handed out breaks the pool, and the next `submit` raises outside the
        # per-result guard above; so can starting a child at all. This step is only a warm-up, so
        # whatever it did not finish is left to the serial pass, which meets the same files.
        failed = len(paths) - done
        log.warning(
            "extraction_warmup_pool_failed", error=f"{type(e).__name__}: {e}", extracted=done
        )
    log.info("extraction_warmup_done", extracted=done, failed=failed, workers=workers)
    return {"extracted": done, "failed": failed, "workers": workers}
