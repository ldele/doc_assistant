<!-- status: active · updated: 2026-12-24 (a text re-run the app is closed during); 2026-12-24 (the report, the closing dialog); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-012 — Re-run one part of a document's reading

- **State:** shipped
- **Since:** 2026-08-30

## What it does

From a document's page, the Library's selection or Settings, the user re-reads only one part of
one or more documents: metadata, figures, references or text. Each part says what it costs before
it runs, and the re-run appears in the indexing list like any other run: the dialog closes, and what
each part did is kept as a report, opened from the list or from the document's page.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Every part offered has a runner and a stated cost, cheapest first | shipped | `tests/integration/ingest/test_reingest_parts.py::test_every_declared_part_has_a_runner_and_a_cost`, `::test_the_registry_order_is_cheapest_first` |
| An unknown part is refused before anything runs | shipped | `tests/integration/api/test_reingest_routes.py::test_an_unknown_part_is_400_before_any_job_starts` |
| Text runs last, and its superseded passages are removed | shipped | `tests/integration/ingest/test_reingest_parts.py::test_text_runs_last_whatever_order_it_was_asked_in`, `::test_re_extraction_purges_the_superseded_chunks` |
| The app closed during a text re-run leaves the document whole: its old text, or the new one | shipped | `tests/integration/ingest/test_reread_survives_a_crash.py::test_an_app_closed_before_any_write_leaves_the_document_whole`, `::test_settling_can_itself_be_cut_short` |
| A references re-run that stores fewer rows says so | shipped | `tests/integration/ingest/test_reingest_parts.py::test_a_references_rerun_that_stores_fewer_says_so_and_goes_on` |
| A re-run during an ingest waits behind it; a crashed one says why on its row and on the document | shipped | `tests/integration/api/test_reingest_routes.py::test_a_re_run_during_an_ingest_waits_behind_it`, `::test_a_crashed_re_run_says_why_on_its_row_and_on_the_document` |
| The last report is kept with the document, past the list and the engine; one cut short has no end | shipped | `tests/integration/api/test_reingest_routes.py::test_a_report_outlives_the_engine_that_made_it`, `tests/integration/ingest/test_reingest_parts.py::test_a_re_run_cut_short_leaves_a_report_with_no_end` |
| *Retry* and *Index the remaining* take re-runs too | shipped | `tests/integration/api/test_reingest_routes.py::test_retry_asks_again_for_the_re_runs_that_failed` |
| What the user wrote survives every re-run, the text's included | shipped | `tests/integration/ingest/test_reingest_parts.py::test_no_re_run_replaces_what_the_user_wrote`, `tests/integration/library/test_document_meta.py::test_a_value_the_user_wrote_outlives_a_re_run_that_agreed_with_it` |

## Links

- **Decided by:** [ADR-048](../decisions/ADR-048-per-part-re-ingest-scope.md) — four parts, only what one document can own; [ADR-013](../decisions/ADR-013-document-metadata-editing.md) — the user's edits win
- **Roadmap:** F1 Ingestion
- **Known issues:** KI-44 — a sidecar reaches retrieval only through a global rebuild
