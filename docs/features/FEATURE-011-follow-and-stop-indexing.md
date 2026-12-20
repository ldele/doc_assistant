<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-011 — Follow an indexing run and read what it found

- **State:** shipped
- **Since:** 2026-11-04 (run controls), 2026-11-27 (*What indexing found*)

## What it does

While documents are read into the library, the Indexing window lists every file with its
outcome and, for a failure, the reason; the user can pause, stop, retry the failures or index
the rest. Afterwards each document's page says what indexing found in it: references, figures,
tables, and what looked incomplete.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Pause holds between documents; stop ends after the one in flight and offers the rest | shipped | `tests/integration/ingest/test_ingest_run_controls.py::test_a_pause_holds_the_loop_between_documents_until_resumed`, `::test_a_stop_ends_the_run_after_the_document_in_flight` |
| A failed file says why; a retry takes only the failures | shipped | `tests/integration/api/test_api_ingest_controls.py::test_retry_takes_the_failed_files_and_refuses_when_there_are_none`, `tests/unit/ingest/test_ingest_run.py::test_an_error_keeps_its_reason` |
| A file is counted once, and a document with no passages counts as failed | shipped | `tests/integration/api/test_api_ingest_controls.py::test_a_document_with_no_passages_is_counted_once_as_failed` |
| *Re-index* counts the files first and estimates only from a real measurement | shipped | `tests/integration/ingest/test_selective_ingest.py::test_the_plan_counts_what_a_reindex_reads_and_estimates_only_once_measured`, `::test_a_document_with_no_passages_is_not_a_speed_measurement` |
| *What indexing found* names a short or missing reference list and a contradicting year | shipped | `tests/unit/ingest/test_extraction_record.py::test_a_short_list_is_partial_and_a_full_one_is_not`, `::test_a_year_earlier_than_two_of_its_references_is_named`; `apps/desktop/src/lib/library/extractionRecord.test.ts` |
| A scan is read by OCR when Tesseract is installed | **uncertain** | `tests/unit/ingest/test_extractor_ocr_beside_text_layer.py::test_a_scan_with_no_text_layer_is_still_read_by_ocr`; Tesseract is an undeclared dependency (KI-47) |
| The installed engine keeps a log of a run's errors | **uncertain** | — KI-90: no log |

## Links

- **Decided by:** [ADR-047](../decisions/ADR-047-document-identity-survives-re-extraction.md) — a file's identity; [ADR-068](../decisions/ADR-068-what-the-reader-leaves-out-of-a-passage-is-recorded.md) — what the reader leaves out is recorded
- **Built to:** [ingestion-record](../specs/ingestion-record.md); [ingestion-queue](../specs/ingestion-queue.md)
- **Drawn in:** [indexing](../wireframes/indexing.md); [extraction-record](../wireframes/extraction-record.md)
- **Roadmap:** row 31 (built), row 104 (extraction polish), T-010 (indexing in the background)
- **Known issues:** KI-47 — Tesseract; KI-90 — no engine log; KI-59 — the bibliography cut
