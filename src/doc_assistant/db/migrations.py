"""Database schema creation and migrations.

``create_all`` is the migration for a *new table* (additive, idempotent — this
is how the `figures` table landed). It does NOT add a *new column* to a table
that already exists, so an additive column on a pre-existing table needs an
explicit ``ALTER TABLE`` here (SQLite has no ``ADD COLUMN IF NOT EXISTS``, so we
check the live schema first). Keep this list append-only.

**Rebuild migrations (ADR-026).** SQLite cannot ``ALTER`` a *constraint*, so a table whose shape
must change — a missing foreign key, a widened primary key — is rebuilt and swapped instead:
create the correct table from the model, copy the rows worth keeping, drop, rename. That is a
strictly bigger hammer than ``ADD COLUMN``, so it is rare by policy: each one is a named function
below, is idempotent (it inspects the live schema and no-ops when already correct), and must be
justified in an ADR. See ``_rebuild_document_meta_fk``.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import structlog
from sqlalchemy import MetaData, Table, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError
from sqlalchemy.schema import CreateIndex, CreateTable

from doc_assistant import config
from doc_assistant.config import SQLITE_PATH
from doc_assistant.db.errors import LibraryMissingError
from doc_assistant.db.models import Base, DocumentMeta, _utcnow
from doc_assistant.db.session import get_engine

log = structlog.get_logger(__name__)

# Additive columns on PRE-EXISTING tables: (table, column, column_ddl, index_or_None).
# create_all() never alters an existing table, so each is applied by hand below,
# guarded by a live-schema check so re-running is a no-op. Append-only.
_ADDITIVE_COLUMNS: list[tuple[str, str, str, str | None]] = [
    # Chunk 2c — categorical failure tag on the (pre-existing) reviewer table.
    ("answer_reviews", "failure_tag", "VARCHAR", "ix_answer_reviews_failure_tag"),
    # Glossary — curated definition gloss on the (pre-existing) concepts table.
    ("concepts", "definition", "TEXT", None),
    # R4 — graded per-token provenance strength on the (pre-existing) concept_edges table.
    ("concept_edges", "strength_json", "TEXT", None),
    # Conversation rename — user-set title on the (pre-existing) conversation_meta table.
    ("conversation_meta", "title_override", "TEXT", None),
    # ADR-018 — graph-vocabulary opt-in on the (pre-existing) concepts table. Lands NULL
    # on every existing row, which reads as excluded; scripts/backfill_graph_include.py
    # sets the policy (source == "manual" opts in). Indexed: load_concepts filters on it
    # on every skeleton build.
    ("concepts", "graph_include", "BOOLEAN", "ix_concepts_graph_include"),
    # ADR-025 F2 — the folder retrieval scope a turn ran under, on the (pre-existing)
    # answer_records table. NULL on every existing row, which reads correctly as "unscoped".
    ("answer_records", "retrieval_scope_json", "TEXT", None),
    # E1.1 (KI-8) — the segmentation-agnostic marker join key on the (regenerable)
    # chunk_epistemics table. NULL on existing rows, which read_epistemics_index falls back to
    # `{document_id}:{chunk_index}`; the next `compute_epistemics --apply` fills it (incl. the new
    # `{doc}:p{parent_index}` parent rows). Indexed: the live marker join is a per-turn lookup.
    ("chunk_epistemics", "chunk_key", "VARCHAR", "ix_chunk_epistemics_chunk_key"),
    # ADR-027 D2 (E3) — the effective answer-layer epistemics flag on the (pre-existing)
    # answer_records table. NULL on every existing row, which reads correctly as "unknown"
    # (pre-E3 turns recorded no such instrument snapshot). Unindexed: written per turn, read
    # only by per-record provenance lookups.
    ("answer_records", "epistemics_markers_enabled", "BOOLEAN", None),
    # ADR-028 (taxonomy T1a) — node kind on the (pre-existing) concepts table. The literal
    # DEFAULT 'concept' backfills every existing row in the same ALTER (KI-25 discipline: an
    # additive column whose absent value would change behaviour ships its backfill in the same
    # change — every pre-existing Concept is a concept, never a domain, so this is safe and
    # correct). Indexed: presence_nodes() filters on it. NOT NULL is legal here because the
    # DEFAULT supplies a value for the backfilled rows.
    ("concepts", "kind", "VARCHAR NOT NULL DEFAULT 'concept'", "ix_concepts_kind"),
    # ADR-028 D8 (taxonomy T3) — link provenance on the (increment-1) concept_hierarchy table.
    # The literal DEFAULT backfills every existing row in the same ALTER (KI-25 discipline):
    # every pre-increment-3 edge is the ANZSRC seed or a user edit, i.e. curated — a proposal
    # cannot predate the pass that makes them. Unindexed: read with the row, never filtered on.
    ("concept_hierarchy", "origin", "VARCHAR NOT NULL DEFAULT 'curated'", None),
    # ADR-046 / AD2 — source-bytes identity on the (pre-existing) source_files table. NULL on
    # every existing row and deliberately NOT backfilled: filling it means reading every source
    # file, and `library/add.py` only hashes a row when a candidate's *size* already matches, so
    # the cache fills itself on the paths that actually need it. NULL reads as "not computed
    # yet", never as "not a duplicate" — the size index, not this column, decides what is
    # compared. Indexed: the duplicate lookup is per-candidate on every inspect.
    ("source_files", "source_sha256", "VARCHAR", "ix_source_files_source_sha256"),
    # ADR-046 / AD3 - copied-vs-referenced provenance on source_files. The literal DEFAULT
    # backfills every existing row in the same ALTER (KI-25 discipline): every pre-AD3 row was
    # discovered by scanning the source dir, so it IS a copy - a fact, not an assumption.
    # NOT NULL is legal because the DEFAULT supplies the backfilled value.
    ("source_files", "origin", "VARCHAR NOT NULL DEFAULT 'copied'", None),
    # ADR-054 — exact / broad on the (pre-existing) concept_aliases table. NULL on every existing
    # row and deliberately NOT backfilled: NULL reads as exact, which is how every alias counted
    # before the column existed, so the stored graph does not move until the user classifies a
    # form (the KI-25 question — would an absent value change behaviour? — answers no).
    # Unindexed: read with the alias row, never filtered on alone.
    ("concept_aliases", "breadth", "VARCHAR", None),
    # Session 5c (ROADMAP 99) — the extractor's score and rank on the (pre-existing)
    # document_keywords link. NULL on every existing link and not backfilled: the scores were never
    # stored, so there is nothing true to backfill. NULL lists after ranked links, by name, so an
    # unranked document reads alphabetically until `extract_keywords --apply --force` ranks it.
    # Unindexed: read with the links of one document, never filtered on.
    ("document_keywords", "score", "FLOAT", None),
    ("document_keywords", "rank", "INTEGER", None),
    # ADR-060 — the answering provider, the host the text went to and who bills, on the
    # (pre-existing) answer_records table. NULL on every existing row and not backfilled: those
    # turns never recorded it, and NULL reads as "not recorded". Unindexed: read per record.
    ("answer_records", "answer_route_json", "TEXT", None),
    ("answer_records", "context_json", "TEXT", None),
    # A6 — what a rule-answered turn read (`record_lookups.RecordAnswer.as_record`). NULL on every
    # existing row and not backfilled: no earlier turn was answered by a lookup that recorded it.
    ("answer_records", "records_json", "TEXT", None),
    # A7 — the conversation's chat mode, and the mode a turn's answer prompt used. NULL on every
    # existing row and not backfilled: NULL reads as the default mode on a conversation and as
    # "not recorded" on an answer record.
    ("conversation_meta", "mode_id", "VARCHAR", None),
    ("answer_records", "chat_mode", "VARCHAR", None),
    ("answer_records", "chat_mode_evaluated", "BOOLEAN", None),
    # A8a — a chat's stored setup (`chat_setup`): its folders, the chat it was continued from and
    # how many exchanges it carried. NULL on every existing row and not backfilled: a chat from
    # before A8 has its setup worked out from its last record, and nothing is written back.
    ("conversation_meta", "scope_json", "TEXT", None),
    ("conversation_meta", "continued_from", "VARCHAR", None),
    ("conversation_meta", "carried_exchanges", "INTEGER", None),
    # *Stop* — whether the person stopped the answer. NULL on every existing row and not
    # backfilled: no earlier answer could be stopped, so NULL reads as "not stopped".
    ("answer_records", "stopped", "BOOLEAN", None),
    # ROADMAP 122 — a reference's place in its paper's list, the number the paper prints, and the
    # version of the reader that split its text, on the (pre-existing) citations table. NULL on
    # every existing row: NULL position falls back to rowid (the same order), and a NULL version
    # is what makes the next index run read the row again (`library.reference_links`), which is
    # its backfill. The version is indexed: every index run asks for the rows that lack it.
    ("citations", "position", "INTEGER", None),
    ("citations", "entry_number", "VARCHAR", None),
    ("citations", "reader_version", "INTEGER", "ix_citations_reader_version"),
    # ADR-079 — what a person says a document is, on the (pre-existing) document_meta table. NULL
    # on every existing row and not backfilled: nobody has said it, and NULL reads as "not set".
    ("document_meta", "kind_override", "VARCHAR", None),
]


def _apply_additive_columns(engine: Engine) -> list[str]:
    """Idempotently add any missing additive columns (+ their index) to existing tables.

    Returns the ``table.column`` names actually added, so a caller can say what it changed
    rather than leaving a schema drift to be discovered at the first failed write (KI-23).
    """
    added: list[str] = []
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, column, ddl, index in _ADDITIVE_COLUMNS:
            if table not in tables:
                continue  # create_all will have made it with the column already present
            columns = {c["name"] for c in inspector.get_columns(table)}
            if column in columns:
                continue
            # Identifiers are hardcoded constants in _ADDITIVE_COLUMNS, never user input.
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))  # nosec B608
            if index:
                conn.execute(
                    text(f"CREATE INDEX IF NOT EXISTS {index} ON {table} ({column})")  # nosec B608
                )
            log.info("added_column", table=table, column=column)
            added.append(f"{table}.{column}")
    return added


def _rebuild_table(engine: Engine, model_table: Table, *, keep_where: str | None = None) -> None:
    """Replace a live table with the model's version of it, carrying the rows over.

    The SQLite-documented table-rebuild dance: foreign keys off, one transaction, create the new
    shape under a temp name, copy, drop, rename, ``foreign_key_check``, commit. ``keep_where`` is a
    SQL predicate selecting the rows to carry (rows that would violate the new constraints must be
    left behind, or the rebuilt table would be lying about them).

    Only columns present in **both** the live table and the model are copied, so a rebuild is safe
    to run against a schema that predates an additive column. Executed in ``AUTOCOMMIT`` because
    ``PRAGMA foreign_keys`` is a no-op inside a transaction, with an explicit ``BEGIN``/``COMMIT``
    around the destructive middle so a crash cannot leave the table dropped-but-not-renamed.
    """
    name = model_table.name
    temp = f"{name}__rebuild"
    live_columns = {c["name"] for c in inspect(engine).get_columns(name)}
    copied = [c.name for c in model_table.columns if c.name in live_columns]

    # Render the new shape from the model. The staging MetaData needs the tables this one points
    # at, or the FK clause cannot resolve a target at compile time — only the temp table's DDL is
    # ever executed, so the copies are render-time scaffolding, nothing more.
    staging = MetaData()
    for fk in model_table.foreign_keys:
        referenced = fk.column.table
        if referenced.name != name and referenced.name not in staging.tables:
            referenced.to_metadata(staging)
    new_table = model_table.to_metadata(staging, name=temp)
    create_sql = str(CreateTable(new_table).compile(engine))
    columns_sql = ", ".join(copied)
    where_sql = f" WHERE {keep_where}" if keep_where else ""

    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("PRAGMA foreign_keys=OFF"))
        try:
            conn.execute(text("BEGIN"))
            # Belt and braces: the whole swap is transactional, so a leftover temp table
            # should be impossible — but if one ever survived, every future run would wedge.
            conn.execute(text(f"DROP TABLE IF EXISTS {temp}"))  # nosec B608
            conn.execute(text(create_sql))
            # Identifiers come from the SQLAlchemy model and this module's own constants,
            # never from user input.
            copy_sql = (
                f"INSERT INTO {temp} ({columns_sql}) "  # nosec B608
                f"SELECT {columns_sql} FROM {name}{where_sql}"
            )
            conn.execute(text(copy_sql))
            conn.execute(text(f"DROP TABLE {name}"))  # nosec B608
            conn.execute(text(f"ALTER TABLE {temp} RENAME TO {name}"))  # nosec B608
            # Recreate the model's indexes. `CreateTable` renders the table only, and the old
            # indexes died with the dropped table — so without this a rebuild silently returns a
            # correctly-shaped but unindexed table. (Latent until AD3b: `document_meta`, the only
            # previous caller, declares none.) Rendered against the live name, not the temp one.
            for index in model_table.indexes:
                conn.execute(text(str(CreateIndex(index).compile(engine))))
            violations = conn.execute(text("PRAGMA foreign_key_check")).fetchall()
            if violations:
                raise RuntimeError(f"rebuilt {name} still violates a foreign key: {violations!r}")
            conn.execute(text("COMMIT"))
        except Exception:
            conn.execute(text("ROLLBACK"))
            raise
        finally:
            conn.execute(text("PRAGMA foreign_keys=ON"))


def _rebuild_document_meta_fk(engine: Engine) -> str | None:
    """Give ``document_meta.document_id`` the foreign key it shipped without (ADR-026).

    Without it an override outlived its document: the orphan sweep and the old ``--rebuild`` bulk
    delete (KI-24) removed ``Document`` rows without touching this table, leaving rows nothing
    could read and nothing would clean. The FK makes that structurally impossible.

    Already-orphaned rows cannot be carried over — they are exactly what the constraint forbids,
    and they cannot be rescued either (an override records no filename or hash, only a dead id).
    They are dropped, and **logged in full first** so the migration never removes something a user
    typed without leaving a trace. Returns a one-line description of what changed, or None when
    the schema was already correct.
    """
    inspector = inspect(engine)
    if "document_meta" not in set(inspector.get_table_names()):
        return None  # create_all just made it, with the FK
    keys = inspector.get_foreign_keys("document_meta")
    if any(fk.get("referred_table") == "documents" for fk in keys):
        return None

    with engine.connect() as conn:
        orphans: Sequence[Any] = conn.execute(
            text(
                "SELECT document_id, title_override, authors_override, year_override "
                "FROM document_meta "
                "WHERE document_id NOT IN (SELECT id FROM documents)"
            )
        ).fetchall()
    if orphans:
        log.warning(
            "dropping_orphaned_document_meta",
            count=len(orphans),
            rows=[dict(r._mapping) for r in orphans[:20]],
            hint="metadata overrides whose document no longer exists; unreadable already, "
            "and unrescuable (an override records no filename or hash). Logged here in full.",
        )

    _rebuild_table(
        engine,
        cast(Table, DocumentMeta.__table__),
        keep_where="document_id IN (SELECT id FROM documents)",
    )
    log.info(
        "rebuilt_table", table="document_meta", added="FK document_id -> documents.id CASCADE"
    )
    return f"document_meta.document_id FK (+{len(orphans)} orphan row(s) dropped)"


def _seed_library_root(engine: Engine) -> None:
    """Guarantee the one ``library`` root row exists (ADR-046, AD3b).

    A **structural invariant**, not a migration step, which is why it runs on every `init_db`
    beside `create_all` rather than once: `SourceFile.root_id` carries the literal
    ``DEFAULT 'library'``, so every row inserted without an explicit root — which is every
    pre-AD3b code path and every test fixture — points here. If the row were merely seeded by the
    one-time migration, a freshly created database would have the column, the FK, and nothing to
    point at, and the first insert would fail on a foreign key rather than on anything meaningful.

    ``INSERT OR IGNORE`` so it never disturbs an existing row: the path is owned at runtime by
    `registry.ensure_library_root`, which is what tracks the user moving their library.

    **Stored resolved**, matching `ensure_library_root` and `register_root`. Every reader compares
    root paths through `registry.pathkey`, which normalises case and separators but does not
    expand 8.3 short names, junctions or symlinks — so "``SourceRoot.path`` is resolved" has to
    hold for *every* writer or the comparison silently misses. Seeding the raw
    `get_source_dir()` also made the next scan log a spurious ``library_root_moved``.
    """
    from doc_assistant.app_settings import get_source_dir
    from doc_assistant.db.models import LIBRARY_ROOT_ID

    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(
            text(
                "INSERT OR IGNORE INTO source_roots (id, path, kind, added_at) "
                "VALUES (:id, :path, 'library', :now)"
            ),
            {"id": LIBRARY_ROOT_ID, "path": str(get_source_dir().resolve()), "now": _utcnow()},
        )


def _migrate_source_roots(engine: Engine) -> str | None:
    """Give `source_files` its `root_id`, re-keying the registry on `(root, rel_path)` (ADR-046).

    A rebuild (ADR-026) rather than an `ALTER TABLE ADD COLUMN`, and the reason is a SQLite rule
    rather than a preference: with `PRAGMA foreign_keys=ON` — which `db/session.py` sets — SQLite
    **refuses** to add a column carrying a `REFERENCES` clause unless its default is NULL, and a
    nullable rootless row is precisely what this change exists to make impossible. The alternative,
    adding the column without the FK, would leave a migrated database structurally different from
    a freshly created one; that divergence is how `document_meta` ended up needing ADR-026 in the
    first place.

    Three things must happen in this order, and the order is load-bearing:

    1. The `library` root row must exist **before** the rebuild, or the FK check at the end of it
       fails on all 97 rows at once.
    2. The rebuild copies every column the two shapes share; `root_id` is not among them, so the
       literal ``DEFAULT 'library'`` on the new column is what backfills it (KI-25 discipline —
       an additive column whose absent value would change behaviour ships its backfill with it).
       Every pre-AD3b row *was* discovered by scanning the one source dir, so the library root is
       a fact about those rows, not a guess.
    3. The old ``UNIQUE`` on `rel_path` alone dies with the dropped table, and the model's
       ``uq_source_files_root_rel`` replaces it — which is the whole point, since the same
       `papers/rag.pdf` may now legitimately exist under two roots.

    Idempotent: returns None once `root_id` is present. Returns a one-line description otherwise.
    """
    from doc_assistant.db.models import SourceFile

    inspector = inspect(engine)
    if "source_files" not in set(inspector.get_table_names()):
        return None  # create_all just made it, correctly shaped
    if any(c["name"] == "root_id" for c in inspector.get_columns("source_files")):
        return None  # already migrated

    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        rows = conn.execute(text("SELECT count(*) FROM source_files")).scalar_one()

    _rebuild_table(engine, cast(Table, SourceFile.__table__))
    log.info(
        "rebuilt_table",
        table="source_files",
        added="root_id FK -> source_roots.id; key is now (root_id, rel_path)",
        backfilled_rows=rows,
    )
    return f"source_files.root_id (+{rows} row(s) backfilled to the library root)"


def _migrate_legacy_definitions(engine: Engine) -> str | None:
    """Give every definition written before ADR-053 a candidate row, chosen (ROADMAP 93).

    ``Concept.definition`` used to be the only place a definition lived, written by
    ``seed_concepts --define``. It now mirrors the chosen ``concept_definitions`` row, so a
    concept with text there and no candidates would show a definition nobody could see the source
    of, undo, or replace without losing it. The existing text becomes a ``user`` candidate — the
    CLI was always a person curating — marked ``legacy`` in its provenance. Idempotent: a concept
    that already has any candidate is left alone.
    """
    import hashlib
    import json
    from uuid import uuid4

    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT c.id, c.definition FROM concepts c "
                "WHERE c.definition IS NOT NULL AND TRIM(c.definition) != '' "
                "AND NOT EXISTS (SELECT 1 FROM concept_definitions d WHERE d.concept_id = c.id)"
            )
        ).all()
        for concept_id, definition in rows:
            body = str(definition).strip()
            # The same key knowledge.definitions._user_key makes; a fingerprint, not security.
            digest = hashlib.sha1(body.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
            key = "user:" + digest
            conn.execute(
                text(
                    "INSERT INTO concept_definitions (id, concept_id, text, source,"
                    " provenance_key, provenance_json, evidence_json, status, created_at,"
                    " decided_at) VALUES"
                    " (:id, :cid, :text, 'user', :key, :prov, :ev, 'chosen', :now, :now)"
                ),
                {
                    "id": str(uuid4()),
                    "cid": concept_id,
                    "text": body,
                    "key": key,
                    "prov": json.dumps({"legacy": True}),
                    "ev": json.dumps(
                        {"grade": "user", "reasons": ["Written before definitions had sources"]}
                    ),
                    "now": _utcnow(),
                },
            )
    if not rows:
        return None
    log.info("legacy_definitions_migrated", rows=len(rows))
    return f"concept_definitions (+{len(rows)} legacy definition(s) as chosen candidates)"


#: Two launches at once both find the schema old and both update it; the second meets a table or a
#: column the first has just made. Every step looks at the live schema first, so asking again is
#: enough. A schema that is really wrong fails the same way each time and is raised.
_UPDATE_TRIES = 4
_UPDATE_PAUSE_S = 0.25


def _may_be_another_launch(error: DBAPIError) -> bool:
    """SQLite's general code (1), which *already exists* and *duplicate column* give, and a broken
    constraint (19), a first row both have just written."""
    return getattr(error.orig, "sqlite_errorcode", 0) & 0xFF in (1, 19)


def _update_schema(engine: Engine, added: list[str]) -> None:
    """Every step of the update, in order, each a no-op where it is done. Notes in ``added`` what
    changed."""
    Base.metadata.create_all(engine)
    _seed_library_root(engine)
    added += _apply_additive_columns(engine)

    # Rebuild migrations run last: they replace a whole table, so they must see the schema the
    # additive pass has already brought up to date (ADR-026).
    rebuilt = _rebuild_document_meta_fk(engine)
    if rebuilt is not None:
        added.append(rebuilt)
    # AD3b (ADR-046): must follow create_all, which is what makes `source_roots` exist for the
    # foreign key this rebuild adds.
    rerooted = _migrate_source_roots(engine)
    if rerooted is not None:
        added.append(rerooted)
    # ADR-053: after create_all, which is what makes `concept_definitions` exist.
    legacy = _migrate_legacy_definitions(engine)
    if legacy is not None:
        added.append(legacy)


def init_db(reset: bool = False, *, create: bool = False) -> list[str]:
    """Create all tables + apply additive column migrations. Safe to run repeatedly.

    Returns the additive columns added by this call (empty when the schema was already
    current), so an entrypoint can log a schema change instead of silently drifting (KI-23).

    Args:
        reset: If True, drops all tables first. WARNING: destroys data.
        create: Make a new library even where one was expected: a repair has just set the old
            one aside.

    Raises :class:`LibraryMissingError`, having made nothing, when the library has to exist
    already (``config.LIBRARY_MUST_EXIST``, ADR-062 choice 7) and does not.
    """
    db_path = Path(SQLITE_PATH)
    if config.LIBRARY_MUST_EXIST and not create and not db_path.is_file():
        raise LibraryMissingError(db_path.parent)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = get_engine()

    if reset:
        log.warning("resetting_database", path=str(db_path))
        Base.metadata.drop_all(engine)

    log.info("creating_tables", path=str(db_path))
    added: list[str] = []
    for left in reversed(range(_UPDATE_TRIES)):
        try:
            _update_schema(engine, added)
            break
        except DBAPIError as e:
            if not left or not _may_be_another_launch(e):
                raise
            log.info("schema_update_again", hint="another launch may be updating it too")
            time.sleep(_UPDATE_PAUSE_S)

    # Verify
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    log.info("tables_present", tables=sorted(tables))
    return added


if __name__ == "__main__":
    import argparse

    # Program entrypoint (`python -m doc_assistant.db.migrations`): configure logging
    # here so the table-creation events are visible (ADR-003). Library imports never do.
    from doc_assistant.config import LOG_JSON, LOG_LEVEL
    from doc_assistant.logging_config import configure_logging

    configure_logging(json=LOG_JSON, level=LOG_LEVEL)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reset", action="store_true", help="Drop all tables before creating. Destroys data."
    )
    args = parser.parse_args()
    init_db(reset=args.reset)
