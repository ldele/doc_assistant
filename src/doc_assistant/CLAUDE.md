# src/doc_assistant/ — backend library (all business logic)

**Owns:** every piece of business logic — RAG pipeline, document store, enrichment sidecars.
`apps/` render it; `scripts/` drive it; neither owns logic (non-negotiable #3).

**Layout (ADR-067, over ADR-023)** — top level: only `config`, `logging_config`, `app_settings`,
`chroma_read`. A new module goes in a package (`tests/unit/repo/test_package_layout.py` fails it).
- `answer/` — what a turn retrieves and sends: `pipeline` (hybrid retrieval + rerank), `sparse_index`
  (the keyword arm, ADR-038), `prompts`, modes, scope, commands. `chat_controller/` — runs the turn.
- `integrity/` — provenance, synthesis, reviewer. `providers/` — LLM clients, keys, embeddings, `tracking`.
- `services/` — chats, export, readiness, updates. `checks/` — `docs/security.md`'s checks (S5,
  S-7). `read_surface/` — ADR-066's read-only tools (MCP, lookups).
- `library/` — document-store API, sub-domains matching `apps/api/routers/library/`: `models` ·
  `documents` · `pins` · `folders` · `keywords` · `keyword_edits` · `chunks` · `citations` · `averages` · `similarity` ·
  `source_view` (ADR-050) · `spacing` (ADR-056) · `abstract`; `reingest` per part (ADR-048). It and
  `chat_controller/` re-export flat from `__init__`; ADR-067's new packages re-export nothing.
- `db/` — SQLAlchemy models + session + **additive** migrations. `ingest/` — extract → markdown →
  chunk → embed → store (locked) + `extractors`, registry, cache, figures, tables, metadata: **`docs/extraction-passes.md`** lists each pass's constants and limits. `eval/` — the harness.
  `adapters/` — optional registry producers, never a dependency (ADR-049): `catalogue` neutral,
  `zotero` the one module allowed to know a vendor schema.
- `knowledge/` — corpus-derived sidecars: keywords/families, concept skeleton (Node A/B) + curation,
  wiki, gaps, epistemics. **Read `docs/knowledge-layer.md` first**: `contested` is NOT a measurement.

**Rules that bite here**
- **Locked settings** live in `config.py` — change only via an eval-harness experiment
  (`.claude/CONTEXT.md` table). Sidecars stay additive, idempotent, off the chunk store.
- **Never read `config.ANTHROPIC_API_KEY` at a call site** — resolve per construction via
  `credentials.resolve_key` (ADR-034), else an in-app key is silently missed. Never log key material.
- **Robustness contract:** handle an empty corpus (0 docs) without crashing; no corpus-tuned
  constants — derive thresholds from data, or name them structural.
- Type-check: **`uv run --no-sync mypy src apps`**, never `--strict`. `structlog` only; library code never configures it.
- **Monkeypatch the module that OWNS a name**, never a package that re-exports it — a re-export is a
  *separate binding*, so patching `library.<name>` silently misses (66 tests broke this way in the
  `chat_controller` split): use `library.documents._reveal_in_file_manager`,
  `chat_controller.controller.answer_record_question`, `chat_controller.helpers.SYNTHESIS_MODE`.
  Setting an *attribute on a shared module object* (`app_settings.SETTINGS_PATH`) is fine through
  any binding; `sparse_index.fingerprint` imports the tokeniser per call for the same reason.

**Tests:** `tests/<unit|integration>/<package>/test_<module>.py`; `api/` tests `apps/api`, `repo/` the repository.
<!-- Keep <=40 lines. Local only. If you're restating a project-wide rule, delete it and cite the code. -->
