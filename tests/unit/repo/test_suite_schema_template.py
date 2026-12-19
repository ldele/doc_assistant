"""The suite's copied schema is the schema a real ``create_all`` builds (``tests/conftest.py``).

The suite copies a schema built once into each empty test database. If the copy ever differed
from a real build — a table, an index, a constraint — every test on it would test the wrong
database while passing. These tests build both and compare SQLite's own record of each.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from doc_assistant.db.models import Base

#: ``tests/conftest.py`` ``REAL_SCHEMA_VAR``, spelled out: importing the conftest runs it again.
REAL_SCHEMA_VAR = "DOC_TESTS_REAL_CREATE_ALL"


def _schema(path: Path) -> list[tuple[str, str, str, str | None]]:
    engine = create_engine(f"sqlite:///{path}", future=True)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name")
        ).all()
        version = conn.execute(text("PRAGMA user_version")).scalar()
    engine.dispose()
    return [(str(r[0]), str(r[1]), str(r[2]), r[3]) for r in rows] + [
        ("pragma", "user_version", "", str(version))
    ]


def _build(path: Path) -> None:
    engine = create_engine(f"sqlite:///{path}", future=True)
    Base.metadata.create_all(engine)
    engine.dispose()


def test_the_copied_schema_is_the_one_a_real_build_makes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build(tmp_path / "copied.db")
    monkeypatch.setenv(REAL_SCHEMA_VAR, "1")
    _build(tmp_path / "real.db")

    copied, real = _schema(tmp_path / "copied.db"), _schema(tmp_path / "real.db")
    assert len([r for r in real if r[0] == "table"]) == len(Base.metadata.tables)
    assert copied == real


def test_a_database_already_holding_a_table_gets_the_real_build(tmp_path: Path) -> None:
    # A migration test starts from an older schema: the rest must be added, not copied over it.
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}", future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE kept (id INTEGER PRIMARY KEY, note TEXT)"))
        conn.execute(text("INSERT INTO kept (note) VALUES ('still here')"))
    Base.metadata.create_all(engine)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT note FROM kept")).scalar() == "still here"
        names = {
            r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type = 'table'"))
        }
    engine.dispose()
    assert set(Base.metadata.tables) <= names
