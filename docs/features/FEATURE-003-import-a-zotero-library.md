<!-- status: active · updated: 2026-12-24 (the folder of linked files is asked for); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-003 — Import a Zotero library

- **State:** shipped
- **Since:** 2026-08-31

## What it does

The user points the app at a Zotero data folder and adds its papers like any other files, keeping
the titles, authors, years and collections Zotero already holds. The app reads Zotero's database
and never writes to it.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| A scan lists the files it found and says what it left out, and why | shipped | `tests/integration/api/test_api_catalogue_scan.py::test_a_scan_returns_paths_and_says_what_it_left_out`; `tests/unit/adapters/test_zotero.py::test_every_declined_entry_is_counted_under_a_readable_reason` |
| A scan adds nothing by itself, and a second scan duplicates nothing | shipped | `tests/integration/api/test_api_catalogue_scan.py::test_a_scan_stages_nothing_and_registers_nothing`, `::test_scanning_twice_does_not_duplicate_the_records` |
| An indexed paper takes Zotero's metadata, and a re-index never replaces it | shipped | `tests/integration/adapters/test_external_metadata.py::test_an_ingest_gives_the_document_the_catalogues_metadata`, `tests/integration/ingest/test_ingest_fills_metadata.py::test_a_re_index_never_replaces_a_catalogue_value` |
| Collections arrive as full folder paths | shipped | `tests/unit/adapters/test_zotero.py::test_collections_come_through_as_full_paths` |
| Reading never writes to the user's Zotero library | shipped | `tests/unit/adapters/test_zotero.py::test_reading_never_writes_to_the_users_library` |
| A real Zotero library, not a built fixture, imports as the tests expect | **uncertain** | — never run against one; the tests prove the mapping, not Zotero's schema (roadmap row 29) |
| A file linked under Zotero's *Linked Attachment Base Directory* is imported: the app asks for that folder when it is needed, and remembers it | shipped | `tests/unit/adapters/test_zotero.py::test_a_base_directory_link_resolves_once_the_base_is_supplied`, `tests/integration/api/test_api_catalogue_scan.py::test_the_folder_of_the_linked_files_travels_from_the_scan_to_the_add`, `apps/desktop/src/lib/library/catalogue.test.ts` |

## Links

- **Decided by:** [ADR-049](../decisions/ADR-049-ingestion-adapters-and-external-metadata.md) — an adapter is a route to paths, a catalogue's metadata a third slot; [ADR-046](../decisions/ADR-046-added-documents-copy-or-reference.md) — copy or reference
- **Built to:** [feature-selective-ingestion](../specs/feature-selective-ingestion.md) (ADR-3, the adapter seam); [feature-add-documents](../specs/feature-add-documents.md)
- **Roadmap:** row 17 (shipped), row 29 (a real library, Calibre)
- **Known issues:** none found
