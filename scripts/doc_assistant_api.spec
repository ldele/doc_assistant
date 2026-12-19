# PyInstaller spec — frozen FastAPI sidecar for the Tauri desktop app (PR-M4).
# Build via: uv run --no-sync python -m scripts.build_sidecar   (runbook: docs/desktop-packaging.md)
#
# STARTING POINT — freezing torch / Chroma / sentence-transformers / pymupdf reliably needs
# a few rounds of hidden-import + data-file fixes on the *target* machine (each ML lib loads
# things by string at runtime). Expect to iterate: run the produced binary, read the
# ModuleNotFoundError / missing-data traceback, add to `hiddenimports` / `datas`, repeat.
#
# one-dir: a folder the installer unpacks once (KI-73), shipped as a Tauri resource and started
# by path from the shell (`lib.rs`). It was one-file until 0.7.0, which unpacked 1.6 GB to a
# temp dir on every launch.

import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

REPO = os.path.abspath(os.path.join(SPECPATH, ".."))  # noqa: F821 (SPECPATH injected by PyInstaller)

datas, binaries, hiddenimports = [], [], []

# Data-/binary-heavy packages whose contents PyInstaller can't infer statically.
for pkg in (
    "torch",
    "chromadb",
    "sentence_transformers",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    # BOTH names are required, and the second is the load-bearing one. `fitz` is only the legacy
    # import shim; the real distribution directory is `pymupdf/`, and it carries data files
    # (`pymupdf/layout/resources/onnx/*.yaml`) that are read at extraction time. Collecting `fitz`
    # alone freezes a build that imports fine and then fails EVERY PDF at runtime with
    # `[Errno 2] ... _MEI*/pymupdf/layout/resources/onnx/layout_rf*.yaml`. Found by RG-012 Tier-2
    # on a clean box (2026-08-05); invisible from source, where site-packages has the file.
    "fitz",  # legacy import alias
    "pymupdf",  # the actual package + its layout/onnx data files
    "pymupdf4llm",
    # 0.9.0: indexing splices tables (`ingest.cache._splice_tables`), so a missing pdfplumber
    # would fail every PDF's table pass at runtime. Collected by name rather than left to the
    # import scan of a function body.
    "pdfplumber",
    "langchain",
    "langchain_core",
    "langchain_community",
    "langchain_chroma",
    "langchain_huggingface",
    "langchain_anthropic",
    "langchain_ollama",
    "langchain_text_splitters",
    "duckdb",
    "rank_bm25",
):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

# The parts of the Visual C++ runtime PyInstaller does not take from System32 by itself, the way
# it takes vcruntime140.dll and msvcp140.dll. torch 2.14's torch_cpu.dll imports
# VCRUNTIME140_THREADS.dll, which a clean Windows does not have: the 0.8.1 clean-machine run's
# engine died at import (WinError 126 on torch\lib\shm.dll). Bundled beside the rest of the
# runtime; without it the freeze stops rather than ship an engine that cannot start.
# `build_sidecar` then checks every bundled binary's imports (scripts/pe_imports.py).
_SYSTEM32 = os.path.join(os.environ.get("SYSTEMROOT", "C:\\Windows"), "System32")
for _dll in ("vcruntime140_threads.dll",):
    _path = os.path.join(_SYSTEM32, _dll)
    if not os.path.isfile(_path):
        raise SystemExit(
            f"{_dll} is not in {_SYSTEM32}: install the Visual C++ 2015-2022 redistributable "
            "on the build box, then freeze again."
        )
    binaries.append((_path, "."))

# Our own packages + uvicorn's string-loaded impls.
hiddenimports += collect_submodules("doc_assistant")
hiddenimports += collect_submodules("apps")
hiddenimports += collect_submodules("truststore")  # KI-10: OS trust store (entrypoint injects it)
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

# KI-9 — bundle the embedder + reranker weights so the frozen build needs NO first-run
# HuggingFace download and works fully offline. Stage a minimal, symlink-free, blob-less
# HF hub cache (refs/main + a dereferenced snapshots/<rev>) into `hf_cache/hub`; the
# entrypoint (apps/api/__main__.py) points HF_HOME there + forces offline. Requires a warm
# HF cache on the BUILD box (run the app / ingest once first). ~1.5 GB — bge-reranker-base
# dominates; this is why the installer is large (productionization: onedir / a Tauri
# resource instead of embedding in the onefile — see docs/desktop-packaging.md / KI-9).
import shutil  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

from huggingface_hub import snapshot_download  # noqa: E402

# The pinned commits of `doc_assistant.providers.embeddings` (S-10); a test holds the two lists
# equal. Public commit ids, which the secret scanner reads as hex keys: hence the pragmas.
_HF_MODELS = (
    ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),  # pragma: allowlist secret
    ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),  # pragma: allowlist secret
)
_STAGE = _Path(REPO) / "build" / "hf_stage"
_HUB = _STAGE / "hf_cache" / "hub"
if _HUB.exists():
    shutil.rmtree(_HUB)
for _repo, _rev in _HF_MODELS:
    try:
        _snap = _Path(snapshot_download(_repo, revision=_rev, local_files_only=True))
    except Exception as _e:  # noqa: BLE001
        raise SystemExit(
            f"KI-9: '{_repo}' is not in the local HF cache ({_e}). Warm it first by running "
            "the app / ingest once on this box, then re-freeze."
        )
    _org, _name = _repo.split("/")
    _model_dir = _HUB / f"models--{_org}--{_name}"
    # copytree with symlinks=False dereferences HF's snapshot→blob symlinks into real files.
    shutil.copytree(_snap, _model_dir / "snapshots" / _snap.name, symlinks=False)
    (_model_dir / "refs").mkdir(parents=True, exist_ok=True)
    (_model_dir / "refs" / "main").write_text(_snap.name)
for _f in _STAGE.rglob("*"):  # preserve the hf_cache/hub/... layout under the bundle root
    if _f.is_file():
        datas.append((str(_f), str(_f.parent.relative_to(_STAGE))))

a = Analysis(
    [os.path.join(REPO, "apps", "api", "__main__.py")],
    pathex=[REPO, os.path.join(REPO, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "pytest", "IPython"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

# One-dir, not one-file (KI-73): a one-file build unpacked its 1.6 GB to a temp folder on every
# launch — 29–52 s of a 38–72 s start. A folder is unpacked once, by the installer; the program
# starts where it lies. The exe holds only the bootloader and scripts; COLLECT lays out the rest
# beside it (`_internal/`), which `build_sidecar.py` ships to `src-tauri/backend/`.
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="doc-assistant-api",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="doc-assistant-api",
)
