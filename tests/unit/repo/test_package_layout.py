"""The backend's modules live in packages, and a new one lands in a package too (ADR-067)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src" / "doc_assistant"
ADR = "docs/decisions/ADR-067-the-backends-flat-modules-move-into-packages.md"

#: The modules below every package (choice 2): `db/` imports the first three, and `chroma_read`
#: imports nothing and belongs to no group.
TOP = {"app_settings", "chroma_read", "config", "logging_config"}

#: Every package, with what it holds. A new one is added here on purpose or not at all.
PACKAGES = {
    "adapters": "what reads another program's library",
    "chat_controller": "one chat turn, start to end",
    "db": "the SQLite store",
    "eval": "the eval harness",
    "ingest": "files to text, passages and metadata",
    "knowledge": "concepts, keywords and what is computed from them",
    "library": "documents, folders and what acts on them",
    "read_surface": "what another program may read",
}

#: The modules ADR-067 moves that have not moved yet; empty once the move is done.
UNPLACED = {
    "bibtex",
    "chat_modes",
    "chat_setup",
    "commands",
    "compare",
    "compatible",
    "compatible_chat",
    "context",
    "conversations",
    "corpus_stats",
    "credentials",
    "demo_corpus",
    "doc_vectors",
    "document_checks",
    "embeddings",
    "export",
    "extractors",
    "fsutil",
    "health",
    "library_home",
    "llm",
    "mcp_server",
    "metadata_enrich",
    "metadata_extractor",
    "pipeline",
    "prompts",
    "provenance",
    "providers",
    "query_router",
    "readiness",
    "record_lookups",
    "reingest",
    "retrieval_scope",
    "reviewer",
    "reviewer_aggregate",
    "self_statements",
    "source_checks",
    "sources_manifest",
    "sparse_index",
    "stored_paths",
    "synthesis",
    "tracking",
    "turn_details",
    "update_check",
}


def test_the_top_of_the_backend_holds_only_its_foundation() -> None:
    found = {p.stem for p in SOURCE.glob("*.py")} - {"__init__"}
    homes = ", ".join(f"{name}/ ({what})" for name, what in PACKAGES.items())
    assert found - TOP - UNPLACED == set(), f"Put a new module in a package: {homes}. See {ADR}."
    assert found >= TOP


def test_every_package_is_a_named_one() -> None:
    found = {p.parent.name for p in SOURCE.glob("*/__init__.py")}
    assert found == set(PACKAGES), f"Name a new package here, with what it holds. See {ADR}."


def test_every_test_folder_is_a_package() -> None:
    """Two folders may hold a test file of the same name only because each is a package."""
    missing = {
        p.parent.relative_to(ROOT).as_posix()
        for tier in ("unit", "integration")
        for p in (ROOT / "tests" / tier).rglob("test_*.py")
        if not (p.parent / "__init__.py").exists()
    }
    assert missing == set()
