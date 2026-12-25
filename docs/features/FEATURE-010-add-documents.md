<!-- status: active · updated: 2026-12-24 (adding a removed file again, scans); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-010 — Add documents to the library

- **State:** shipped
- **Since:** 2026-08-26

## What it does

The user drops or picks files and folders; a review sheet lists each one as ready, a duplicate
of a file already held, unsupported or too large, before anything is added. Each file is copied
into the library or referenced where it is, and an add can be undone.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Inspecting a pick registers nothing and sorts the exceptions first | shipped | `tests/integration/api/test_api_documents_inspect.py::test_inspecting_registers_nothing`, `::test_exceptions_sort_above_clean_files` |
| A file with the same bytes as one held is named as its duplicate | shipped | `tests/unit/library/test_library_add.py::test_identical_bytes_under_a_different_name_read_as_duplicate`, `tests/integration/api/test_api_documents_inspect.py::test_a_duplicate_is_named_against_the_file_it_matches` |
| A file whose document was removed can be added again; the library's own copy of it is used, not copied twice | shipped | `tests/unit/library/test_library_add.py::test_a_removed_document_can_be_added_again_without_a_second_copy`, `::test_a_removed_referenced_document_can_be_added_again` |
| Two different scans with as many pages are two documents | shipped | `tests/integration/ingest/test_ingest_orphan_cleanup.py::test_two_scans_of_the_same_length_are_two_documents` |
| An unsupported, oversized or bomb-like file is refused by name | shipped | `tests/unit/library/test_library_add.py::test_an_unsupported_file_carries_get_format_status_verbatim`, `tests/unit/ingest/test_ingest_size_caps.py::test_a_zip_bomb_is_refused_by_name_in_the_review_sheet` |
| A copied file is registered and the original left in place | shipped | `tests/integration/api/test_api_documents_inspect.py::test_add_copies_registers_and_leaves_the_original` |
| An add is undone, down to the index | shipped | `tests/integration/api/test_api_documents_inspect.py::test_undo_removes_what_add_created`, `::test_undo_reaches_the_index_over_the_wire` |
| A PDF with no text layer is added with a warning | shipped | `tests/unit/library/test_library_add.py::test_a_pdf_with_no_text_layer_is_added_with_a_warning` |
| Adding while the engine is starting, or while a run is going | **uncertain** | — not possible today (T-007, T-011) |

## Links

- **Decided by:** [ADR-046](../decisions/ADR-046-added-documents-copy-or-reference.md) — copy in or reference in place; [ADR-047](../decisions/ADR-047-document-identity-survives-re-extraction.md) — identity is the source file
- **Built to:** [feature-add-documents](../specs/feature-add-documents.md); [feature-selective-ingestion](../specs/feature-selective-ingestion.md)
- **Drawn in:** [add-documents](../wireframes/add-documents.png) — the drawing only; it has no reading file
- **Roadmap:** F1 Ingestion
- **Known issues:** KI-46 — a zero-chunk document leaves a duplicate row; KI-47 — scans depend on Tesseract on PATH
