"""Standalone server entrypoint — ``python -m apps.api`` (dev) and the **frozen sidecar**
entry that PyInstaller bundles for the Tauri desktop app (PR-M4).

Runs the FastAPI app under uvicorn on ``127.0.0.1``. Host/port are env-overridable so the
Tauri shell can pick a port; defaults match the dev contract (Vite proxies to ``:8001``). The shell
also sets ``DOC_API_TOKEN``, this launch's token, which ``create_app`` requires on every write
(security S-6, ``apps/api/launch_token``), and ``DOC_PARENT_PID``, its own process id: the server
stops when that process ends (KI-71, ``apps/api/parent_watch``).
It serves ``apps/api/start``: the port answers within a second or two, provider setup and the
update check work from then on, and ``/api/health`` goes from 503 (``starting``, with the stage) to
200 once the search stack is loaded and the library open (the frontend's readiness gate polls it).
"""

from __future__ import annotations

import os
import sys


def _configure_frozen_runtime() -> None:
    """Wire the freeze-only runtime fixes before the app stack is imported.

    Runs at the entrypoint, ahead of ``from apps.api.start import app``, because both
    fixes must take effect before ``huggingface_hub`` / ``httpx`` / the ``anthropic`` SDK
    are imported and read their config:

    * **KI-9** — when PyInstaller-frozen, point ``HF_HOME`` at the bundled model cache
      (``_MEIPASS/hf_cache``) and force offline, so the embedder + reranker load from the
      bundle with no first-run HuggingFace download (and no hard offline failure).
    * **KI-10** — route outbound TLS through the OS/system trust store via ``truststore``,
      so the bundled ``certifi`` set doesn't reject a corporate TLS-MITM proxy's root CA.
      No-op-safe in dev; guarded so a missing/un-importable ``truststore`` never blocks start.
    """
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            os.environ.setdefault("HF_HOME", os.path.join(meipass, "hf_cache"))
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception as e:  # never block startup (e.g. truststore absent in a dev venv)
        # Visible, not silent: a swallowed failure here is a prime suspect for KI-10 (the frozen
        # build still hitting CERTIFICATE_VERIFY_FAILED — if inject_into_ssl fails, certifi is
        # used and the corporate MITM CA is rejected). Pre-logging entrypoint, so write straight
        # to stderr (cf. the sanctioned llm.py stderr write); startup still proceeds.
        msg = f"WARN truststore.inject_into_ssl() failed (OS trust store inactive): {e}\n"
        sys.stderr.write(msg)
        sys.stderr.flush()


# The MCP stdio bridge (A4): a client started this program to talk to the running engine. It needs
# none of the app stack, so it runs before any of it is imported and exits when the client does.
if "--mcp-bridge" in sys.argv[1:]:
    from apps.api.mcp_bridge import run_bridge

    sys.exit(run_bridge())

# The check of the vector stores (ADR-062): the engine starts this program again to read them,
# since a damaged one can end the process that opens it. It serves nothing.
if "--check-index" in sys.argv[1:]:
    from doc_assistant.services.index_probe import main as check_index

    sys.exit(check_index(sys.argv[sys.argv.index("--check-index") + 1 :]))

_configure_frozen_runtime()

import threading  # noqa: E402

import structlog  # noqa: E402
import uvicorn  # noqa: E402

from apps.api.parent_watch import parent_pid_from_env, watch_parent  # noqa: E402
from apps.api.start import app  # noqa: E402

log = structlog.get_logger(__name__)

# How long a graceful stop may take once the shell is gone before the process ends regardless —
# an extraction pool or a stream can hold uvicorn's shutdown open, and nobody is left to wait.
_FORCED_EXIT_AFTER_S = 15.0


def main() -> None:
    host = os.environ.get("DOC_API_HOST", "127.0.0.1")
    port = int(os.environ.get("DOC_API_PORT", "8001"))
    # 127.0.0.1 only — the desktop app talks to its own sidecar; never bind 0.0.0.0.
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="info"))
    parent = parent_pid_from_env()
    if parent is not None:

        def _shell_gone() -> None:
            log.warning("desktop_shell_gone", pid=parent)
            server.should_exit = True
            timer = threading.Timer(_FORCED_EXIT_AFTER_S, os._exit, args=(0,))
            timer.daemon = True
            timer.start()

        watch_parent(parent, _shell_gone)
    server.run()


if __name__ == "__main__":
    # Required before anything can spawn a process pool in a PyInstaller bundle: without it a
    # child re-imports this module as `__main__` and starts a second API server instead of doing
    # the work (`ingest.workers`). Harmless when not frozen.
    import multiprocessing

    multiprocessing.freeze_support()
    main()
