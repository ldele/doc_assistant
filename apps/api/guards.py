"""Who may call this API: the Host guard, the launch token, CORS and the readable 500.

One place, because two apps answer on the port: the small one that answers while the library
opens (``apps/api/start``) and the whole one (``apps/api/main``). A guard one of them lacked would
be open for the first seconds of every launch (ADR-062, choice 8).
"""

from __future__ import annotations

import os

import structlog
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from apps.api.host_guard import LoggedTrustedHostMiddleware
from apps.api.launch_token import LaunchTokenMiddleware, configured_token
from apps.api.server_errors import ServerErrorCorsMiddleware, refused_body

log = structlog.get_logger(__name__)

# Local app only: the frontend speaks to the sidecar over 127.0.0.1. Explicit origins,
# never "*". The Tauri dev server (default :1420) + the packaged window's origin, which Tauri 2
# names per platform: `http://tauri.localhost` on Windows (WebView2), `tauri://localhost` on macOS
# and Linux. Until 0.7.0 only the second was listed, so the installed Windows window could read no
# answer and waited at "still starting" forever (KI-67). Only a page served from port 80 on this
# machine can claim the Windows origin, and a write still needs the launch token (S-6).
ALLOWED_ORIGINS = [
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://tauri.localhost",
    "tauri://localhost",
]

# Security S-5 (docs/security.md S1a): the Host headers the API serves. It listens on loopback,
# but a web page can still reach it by DNS rebinding — a hostile name that resolves to 127.0.0.1 —
# and the browser then sends that name as the Host. Serving only loopback names closes that.
# ``DOC_API_ALLOWED_HOSTS`` (comma-separated) replaces the list when the API is reached by another
# name, a container behind a proxy for instance; ``*`` switches the check off.
_DEFAULT_ALLOWED_HOSTS = ("127.0.0.1", "localhost")


def allowed_hosts() -> list[str]:
    """The Host headers this API serves: ``DOC_API_ALLOWED_HOSTS``, else loopback only.

    Read when the app is built. An empty or blank setting means the default, never "any host"."""
    raw = os.environ.get("DOC_API_ALLOWED_HOSTS", "")
    hosts = [h.strip() for h in raw.split(",") if h.strip()]
    return hosts or list(_DEFAULT_ALLOWED_HOSTS)


def add_guards(app: FastAPI) -> None:
    """Put the four guards on ``app``, outermost last: Host, CORS, launch token, readable 500."""
    # Added first, so it runs innermost: a route's unhandled error becomes a 500 that still
    # carries the CORS headers, which the installed window reads as a 500, not as a network error.
    app.add_middleware(ServerErrorCorsMiddleware)
    app.add_exception_handler(RequestValidationError, refused_body)
    # S-6: added before CORS, so it runs inside it and a 401 still carries the CORS headers.
    token = configured_token()
    if token is not None:
        app.add_middleware(LaunchTokenMiddleware, token=token)
    log.info("launch_token", required=token is not None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Added last, so it runs first: a foreign Host gets 400 before CORS or any route sees it (S-5).
    # S-11: the same guard, logging each refusal as `security_host_refused`.
    app.add_middleware(LoggedTrustedHostMiddleware, allowed_hosts=allowed_hosts())
