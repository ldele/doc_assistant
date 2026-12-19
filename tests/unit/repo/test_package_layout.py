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
    "answer": "what a turn retrieves and sends",
    "chat_controller": "one chat turn, start to end",
    "checks": "the checks the security document names",
    "db": "the SQLite store",
    "eval": "the eval harness",
    "ingest": "files to text, passages and metadata",
    "integrity": "provenance, synthesis mode and the reviewer",
    "knowledge": "concepts, keywords and what is computed from them",
    "library": "documents, folders and what acts on them",
    "providers": "the models the app calls, and their keys",
    "read_surface": "what another program may read",
    "services": "what the app keeps or reports apart from an answer",
}


def test_the_top_of_the_backend_holds_only_its_foundation() -> None:
    found = {p.stem for p in SOURCE.glob("*.py")} - {"__init__"}
    homes = ", ".join(f"{name}/ ({what})" for name, what in PACKAGES.items())
    assert found - TOP == set(), f"Put a new module in a package: {homes}. See {ADR}."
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


def test_a_test_named_for_a_module_sits_in_its_packages_folder() -> None:
    """`test_<m>.py` goes under `tests/<tier>/<package>/` when one package alone holds `<m>`."""
    homes: dict[str, set[str]] = {}
    for module in SOURCE.glob("*/**/*.py"):
        homes.setdefault(module.stem, set()).add(module.relative_to(SOURCE).parts[0])
    wrong = {}
    for tier in ("unit", "integration"):
        for test in (ROOT / "tests" / tier).rglob("test_*.py"):
            owner = homes.get(test.stem.removeprefix("test_"), set())
            if len(owner) == 1 and test.parent.name not in owner | {"repo"}:
                wrong[test.relative_to(ROOT).as_posix()] = next(iter(owner))
    assert wrong == {}
