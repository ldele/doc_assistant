"""PR-M4 — build the frozen FastAPI backend for the Tauri desktop app.

PyInstaller-freezes ``apps/api/__main__.py`` into a **folder** (one-dir: the exe and its
``_internal/`` beside it) and copies it to ``apps/desktop/src-tauri/backend/``, which
``tauri.conf.json`` ships as a resource and the shell starts by path (``lib.rs``). It was one
file until 0.7.0, which unpacked 1.6 GB to a temp folder on every launch (KI-73).
``--check`` verifies prerequisites without freezing.

**CPU torch only** in the frozen build — the ``cu130`` wheel SEGFAULTS on a GPU-less box
(KI-3), and the installer must run anywhere. This script refuses to freeze a CUDA torch.
Sync the build venv with ``uv sync --extra cpu --extra dev`` first.

Run from the repo root:  ``uv run --no-sync python -m scripts.build_sidecar --check``
Full build:             ``uv run --no-sync python -m scripts.build_sidecar``
Runbook: ``docs/desktop-packaging.md``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = Path(__file__).resolve().parent / "doc_assistant_api.spec"
BACKEND_DIR = ROOT / "apps" / "desktop" / "src-tauri" / "backend"
SIDECAR_NAME = "doc-assistant-api"


def _exe_suffix() -> str:
    return ".exe" if sys.platform == "win32" else ""


def target_triple() -> str:
    """The Rust host target triple: ``tauri build`` needs ``rustc``, so ``--check`` asks it."""
    out = subprocess.run(["rustc", "-Vv"], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if line.startswith("host:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("could not parse the host triple from `rustc -Vv`")


def check_cpu_torch() -> str:
    """Return the torch version, refusing a CUDA build (KI-3 — cu130 segfaults headless)."""
    import torch

    version = torch.__version__
    if "+cu" in version:
        raise SystemExit(
            f"refusing to freeze with a CUDA torch ({version}) — the cu130 wheel SEGFAULTS on a "
            "GPU-less box (KI-3) and the installer must run anywhere. "
            "Run `uv sync --extra cpu --extra dev` first."
        )
    return version


def check_entry() -> None:
    import importlib

    # The entrypoint imports only the light front (ADR-062): name the whole app too, or a broken
    # import in it would pass here and leave the installed engine unable to open a library.
    importlib.import_module("apps.api.__main__")
    importlib.import_module("apps.api.main")


def backend_exe() -> Path:
    """Where the shell finds the backend once shipped (``lib.rs`` resolves the same name)."""
    return BACKEND_DIR / f"{SIDECAR_NAME}{_exe_suffix()}"


def do_check() -> None:
    triple = target_triple()
    torch_version = check_cpu_torch()
    check_entry()
    print(f"[OK] target triple        : {triple}")
    print(f"[OK] torch (cpu)          : {torch_version}")
    print("[OK] entrypoint imports   : apps.api.__main__, apps.api.main")
    print(f"  -> backend will land at : {backend_exe()}")
    print("Run without --check to freeze (slow; needs PyInstaller + a CPU-synced venv).")


def check_imports_resolve(backend: Path) -> None:
    """Stop when a bundled binary imports a DLL that is neither bundled nor part of Windows: the
    engine would start on this box and die on a clean one (0.8.1's RG-012, ``pe_imports``)."""
    if sys.platform != "win32":
        return
    from scripts.pe_imports import unresolved_imports, windows_provides

    system32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    missing = unresolved_imports(backend, windows_provides(system32))
    if missing:
        lines = [f"  {dll} <- {', '.join(users[:3])}" for dll, users in sorted(missing.items())]
        raise SystemExit(
            "Bundled binaries import DLLs a clean Windows lacks; bundle them in the spec:\n"
            + "\n".join(lines)
        )
    print("[OK] every bundled binary's imports resolve on a clean Windows")


def do_build() -> None:
    target_triple()  # rustc must be present: tauri build needs it next
    check_cpu_torch()
    check_entry()
    print("Running PyInstaller (slow; produces a large folder)...")
    subprocess.run(["pyinstaller", "--noconfirm", str(SPEC)], cwd=ROOT, check=True)
    produced = ROOT / "dist" / SIDECAR_NAME  # one-dir output: the exe + _internal/
    if not (produced / f"{SIDECAR_NAME}{_exe_suffix()}").is_file():
        raise SystemExit(f"PyInstaller did not produce {produced}")
    # Replace, never merge: a file the new build dropped must not survive from the last one.
    if BACKEND_DIR.exists():
        shutil.rmtree(BACKEND_DIR)
    shutil.copytree(produced, BACKEND_DIR)
    print(f"[OK] backend copied to {BACKEND_DIR}")
    check_imports_resolve(BACKEND_DIR)
    print("Next: `npx tauri build` (in apps/desktop) ships it as a bundle resource.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the frozen FastAPI sidecar (PR-M4).")
    parser.add_argument(
        "--check", action="store_true", help="verify prerequisites only (no freeze)"
    )
    args = parser.parse_args()
    (do_check if args.check else do_build)()


if __name__ == "__main__":
    main()
