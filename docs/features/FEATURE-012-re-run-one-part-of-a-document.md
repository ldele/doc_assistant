<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-012 — Re-run one part of a document's reading

- **State:** shipped
- **Since:** 2026-08-30

## What it does

From a document's page, the Library's selection or Settings, the user re-reads only one part of
one or more documents: metadata, figures, references or text. Each part says what it costs before
it runs, and the re-run appears in the indexing list like any other run.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Every part offered has a runner and a stated cost, cheapest first | shipped | `tests/integration/ingest/test_reingest_parts.py::test_every_declared_part_has_a_runner_and_a_cost`, `::test_the_registry_order_is_cheapest_first` |
| An unknown part is refused before anything runs | shipped | `tests/integration/api/test_reingest_routes.py::test_an_unknown_part_is_400_before_any_job_starts` |
| Text runs last, and its superseded passages are removed | shipped | `tests/integration/ingest/test_reingest_parts.py::test_text_runs_last_whatever_order_it_was_asked_in`, `::test_re_extraction_purges_the_superseded_chunks` |
| A references re-run that stores fewer rows says so | shipped | `tests/integration/ingest/test_reingest_parts.py::test_a_references_rerun_that_stores_fewer_says_so_and_goes_on` |
| A re-run during an ingest waits behind it; a crashed one leaves a readable status | shipped | `tests/integration/api/test_reingest_routes.py::test_a_re_run_during_an_ingest_waits_behind_it`, `::test_a_crashed_run_leaves_a_readable_status` |
| A manual metadata edit survives a metadata re-run | shipped | `tests/integration/library/test_document_meta.py` |

## Links

- **Decided by:** [ADR-048](../decisions/ADR-048-per-part-re-ingest-scope.md) — four parts, only what one document can own; [ADR-013](../decisions/ADR-013-document-metadata-editing.md) — the user's edits win
- **Roadmap:** F1 Ingestion
- **Known issues:** KI-44 — a sidecar reaches retrieval only through a global rebuild
