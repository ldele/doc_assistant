<!-- status: active · updated: 2026-12-19 · class: living · tags: f10-platform · template: 2.0.0 -->

# FEATURE-026 — Read the library's size and rebuild its keyword index

- **State:** shipped
- **Since:** 2026-08

## What it does

Settings › *Storage* states facts about the library (documents, passages, the index sizes on
disk) and the retrieval settings in force, rather than offering tuning knobs. Its one action
rebuilds the keyword index.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| The weights shown are the ones in force | shipped | `tests/unit/api/test_settings_view.py::test_retrieval_weights_sourced_from_config`, `::test_retrieval_weights_moves_with_the_env_var` |
| *Rebuild keyword index* rebuilds and returns the refreshed facts | shipped | `tests/integration/api/test_api_settings_ingest.py::test_reindex_keywords_rebuilds_and_returns_the_refreshed_settings`; `apps/desktop/src/lib/settings/reindex.test.ts` |
| Sizes read in units, and an absent size as a dash | shipped | `apps/desktop/src/lib/settings/corpus.test.ts` |
| A failed keyword index falls back to vector search and says so | shipped | `tests/unit/answer/test_pipeline_sparse_arm.py` |

## Links

- **Decided by:** [ADR-037](../decisions/ADR-037-corpus-facts-not-performance-knobs.md) — facts, not knobs, and one action; [ADR-038](../decisions/ADR-038-retire-the-in-ram-sparse-arm.md) — degrade and report
- **Roadmap:** F10 Platform
- **Known issues:** none found
