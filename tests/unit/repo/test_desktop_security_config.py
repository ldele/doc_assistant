"""Guard the config facts the app's security rests on.

The desktop renders LLM output through ``marked`` into ``{@html}``
(``apps/desktop/src/screens/chat/Markdown.svelte``). Three walls contain it: DOMPurify on that one
sink (S-3), the webview's Content-Security-Policy in ``tauri.conf.json`` — sent by the dev server
too, since Tauri injects it only into the built app — and a capability file that grants the page
almost nothing (one file-open dialog; moving, minimising, maximising, closing and zooming its own
window).
Each is an edit nobody would think of as a security change, and neither ``svelte-check`` nor
``node:test`` reads the JSON or the Vite config — so a loosened policy, an unsanitised sink or a
broadened capability would ship silently.
These tests make that a red CI run.

Threat model and the reasoning: ``docs/security.md``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TAURI_CONF = ROOT / "apps" / "desktop" / "src-tauri" / "tauri.conf.json"
CAPABILITIES = ROOT / "apps" / "desktop" / "src-tauri" / "capabilities" / "default.json"
DESKTOP_SRC = ROOT / "apps" / "desktop" / "src"
VITE_CONFIG = ROOT / "apps" / "desktop" / "vite.config.ts"

# The sidecar's fixed loopback origin. If the port ever moves, this changes with it — on purpose:
# the CSP is the only thing stopping injected markup from talking to anything else.
SIDECAR_ORIGIN = "http://127.0.0.1:8001"


def _csp_directives(csp: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for part in csp.split(";"):
        tokens = part.split()
        if tokens:
            out[tokens[0]] = tokens[1:]
    return out


def test_csp_is_set_and_never_unsafe() -> None:
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    csp = conf["app"]["security"]["csp"]
    assert isinstance(csp, str) and csp.strip(), "CSP is null or empty — nothing contains {@html}"
    assert "'unsafe-inline'" not in csp, "'unsafe-inline' would let injected <script>/onerror= run"
    assert "'unsafe-eval'" not in csp
    directives = _csp_directives(csp)
    assert directives.get("default-src") == ["'self'"], directives.get("default-src")
    # Every network directive that names a host names only the sidecar.
    for name in ("connect-src", "img-src"):
        hosts = [t for t in directives.get(name, []) if t.startswith("http")]
        assert hosts == [SIDECAR_ORIGIN], f"{name} reaches beyond the sidecar: {hosts}"


def test_csp_closes_the_directives_that_do_not_inherit() -> None:
    """S-4. ``default-src`` does not cover form submission, ``<base href>`` or plugin documents, so
    a sanitiser bypass could still post a quoted passage to a remote form, re-root every relative
    URL, or embed an object. The app has no ``<form>``, no ``<base>`` and no ``<object>`` or
    ``<embed>`` — nothing to lose by refusing all three outright."""
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    directives = _csp_directives(conf["app"]["security"]["csp"])
    for name in ("form-action", "base-uri", "object-src"):
        assert directives.get(name) == ["'none'"], f"{name}: {directives.get(name)}"


def test_capabilities_are_exactly_the_documented_set() -> None:
    cap = json.loads(CAPABILITIES.read_text(encoding="utf-8"))
    assert cap["windows"] == ["main"]
    names: set[str] = set()
    sidecars: list[dict[str, object]] = []
    for perm in cap["permissions"]:
        if isinstance(perm, str):
            names.add(perm)
        else:
            names.add(str(perm["identifier"]))
            sidecars.extend(perm.get("allow", []))
    # Add a permission here only together with the docs/security.md row that justifies it.
    # No shell permission since KI-73: the backend is started from Rust by path, which
    # capabilities do not govern, so the window never needed to run anything.
    # The four window commands are the app's own title bar on Windows (ADR-065): they move,
    # minimise, maximise/restore and close the window, and read nothing.
    # The webview one sets the zoom (Ctrl and +, -, 0): it changes how large the page is drawn.
    assert names == {
        "core:default",
        "dialog:allow-open",
        "core:window:allow-start-dragging",
        "core:window:allow-minimize",
        "core:window:allow-toggle-maximize",
        "core:window:allow-close",
        "core:webview:allow-set-webview-zoom",
    }, names
    assert sidecars == [], sidecars


def test_the_window_has_only_the_documented_commands_of_our_own() -> None:
    """Our own commands need no capability, so the list above does not see them. Add one here only
    together with its words in docs/security.md."""
    shell = (TAURI_CONF.parent / "src" / "lib.rs").read_text(encoding="utf-8")
    handlers = re.search(r"generate_handler!\[([^\]]*)\]", shell)
    assert handlers is not None
    # `engine::restart_engine` is `restart_engine` to the window: the module is not in the name.
    commands = {c.strip().split("::")[-1] for c in handlers.group(1).split(",") if c.strip()}
    assert commands == {
        "api_token",
        "check_updates",
        "end_port_holder",
        "engine_state",
        "library_opened",
        "library_state",
        "open_library",
        "open_log_folder",
        "open_reference_page",
        "open_release_page",
        "restart_engine",
    }
    security = (ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    assert [c for c in sorted(commands) if f"`{c}`" not in security] == []


def test_every_reference_page_the_engine_offers_is_one_the_window_opens() -> None:
    """The shell refuses any other address, so a page added on one side alone is a dead button."""
    from doc_assistant.library.citations import web_link

    shell = (TAURI_CONF.parent / "src" / "lib.rs").read_text(encoding="utf-8")
    pages = re.search(r"REFERENCE_PAGES: \[&str; \d+\] = \[([^\]]*)\]", shell)
    assert pages is not None
    opens = re.findall(r'"([^"]+)"', pages.group(1))
    offered = [
        web_link(doi="10.1234/a<b>(c)", arxiv_id=None, title=None)[1],
        web_link(doi=None, arxiv_id="1706.03762", title=None)[1],
        web_link(doi=None, arxiv_id=None, title="Is \u201cthis\u201d a caf\u00e9? #1 & 'more'")[1],
    ]
    assert len(opens) == len(offered)
    for page, url in zip(opens, offered, strict=True):
        assert url is not None and url.startswith(page)
        assert re.fullmatch(r"[A-Za-z0-9\-._~:/?=&%+;()]+", url), url


def test_the_backend_ships_as_a_folder_not_a_one_file_sidecar() -> None:
    """KI-73: a one-file backend unpacked 1.6 GB on every launch. The folder is a bundle
    resource, unpacked once by the installer, and the shell starts it by path (`lib.rs`)."""
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    assert "externalBin" not in conf["bundle"]
    assert conf["bundle"]["resources"] == {"backend/": "backend/"}


def test_the_installer_compresses_file_by_file() -> None:
    """A ~2.5 GB folder cannot go through NSIS SOLID: the 32-bit makensis gathers it uncompressed
    in one block and fails past ~2 GB. The project's template is Tauri's with that one line
    changed; re-taking Tauri's template on an upgrade must not bring `/SOLID` back."""
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    nsis = conf["bundle"]["windows"]["nsis"]
    assert nsis["compression"] == "zlib"
    assert nsis["template"] == "nsis/installer.nsi"
    template = (TAURI_CONF.parent / nsis["template"]).read_text(encoding="utf-8")
    assert 'SetCompressor "{{compression}}"' in template
    assert "/SOLID" not in template.replace("not /SOLID", "")


def test_the_installer_clears_what_an_older_engine_left() -> None:
    """KI-80: 0.6.0's engine outlives its window and holds port 8001, and no later installer lists
    its 1.5 GB file. The hook has to run after the app check, so it ends no engine a window still
    uses, and touch only a TEMP folder it can prove is ours: PyInstaller programs all use `_MEI*`.
    """
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    nsis = conf["bundle"]["windows"]["nsis"]
    assert nsis["installerHooks"] == "nsis/hooks.nsh"
    hooks = (TAURI_CONF.parent / nsis["installerHooks"]).read_text(encoding="utf-8")
    assert "!macro NSIS_HOOK_POSTINSTALL" in hooks
    assert "NSIS_HOOK_PREINSTALL" not in hooks.replace("not PREINSTALL", "")
    assert "taskkill.exe" in hooks and "/IM doc-assistant-api.exe" in hooks
    assert 'Delete "$INSTDIR\\doc-assistant-api.exe"' in hooks
    guard = 'hf_cache\\hub\\models--BAAI--bge-reranker-base\\*.*"'
    assert hooks.index(guard) < hooks.index('RMDir /r "$TEMP\\$1"')
    assert hooks.isascii()


def test_no_remote_ipc_and_no_updater() -> None:
    conf = json.loads(TAURI_CONF.read_text(encoding="utf-8"))
    text = TAURI_CONF.read_text(encoding="utf-8")
    assert "dangerousRemoteDomainIpcAccess" not in text
    assert "remote" not in conf["app"]["security"]
    # ADR-044: the app tells you a new version exists; it never installs one.
    assert "updater" not in json.dumps(conf.get("plugins", {})).lower()


def _code_lines(text: str) -> list[str]:
    """Lines that are not comments — a comment may name ``{@html}`` without being a sink."""
    return [
        line
        for line in text.splitlines()
        if not line.strip().startswith(("//", "*", "/*", "<!--"))
    ]


def test_every_html_sink_renders_sanitised_markup() -> None:
    """S-3. One ``{@html}`` in the app, and it renders DOMPurify output. A second sink, or this one
    losing its sanitiser, is the S2 finding back."""
    sinks: dict[str, list[str]] = {}
    for path in DESKTOP_SRC.rglob("*.svelte"):
        code = "\n".join(_code_lines(path.read_text(encoding="utf-8")))
        found = re.findall(r"\{@html\s+([A-Za-z_]\w*)\s*\}", code)
        if found:
            sinks[path.relative_to(DESKTOP_SRC).as_posix()] = found
    assert sinks == {"screens/chat/Markdown.svelte": ["html"]}, sinks
    source = (DESKTOP_SRC / "screens" / "chat" / "Markdown.svelte").read_text(encoding="utf-8")
    assert re.search(r"const html = \$derived\(DOMPurify\.sanitize\(", source), (
        "the {@html} variable must be DOMPurify output"
    )


def test_the_dev_server_sends_the_production_policy() -> None:
    """S-3. ``tauri dev`` on desktop loads the Vite server directly and Tauri injects the CSP only
    into assets it serves, so without this header the dev loop runs with no policy at all
    (``devCsp`` is read on the same injection path and would not help). The header must be built
    from the production string — see ``src/lib/core/devCsp.ts`` and its tests."""
    config = VITE_CONFIG.read_text(encoding="utf-8")
    assert "'Content-Security-Policy': devCsp(tauriConf.app.security.csp" in config
    assert "src-tauri/tauri.conf.json" in config
