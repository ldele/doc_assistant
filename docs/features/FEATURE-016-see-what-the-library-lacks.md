<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f2-library · template: 2.0.0 -->

# FEATURE-016 — See what the library holds and what is missing

- **State:** shipped
- **Since:** 2026-11-27

## What it does

The Library's *Summary* counts the documents in the library or in one folder, and how many lack a
year, authors, references or text, were marked by a check, or failed in the last run. Each count
opens the documents it counts.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| An empty library reads zero, and still counts files not yet in it | shipped | `tests/unit/library/test_library_summary.py::test_empty_library_reads_zero`, `::test_empty_library_still_counts_files_not_in_it` |
| Each count matches the filter it opens | shipped | `tests/unit/library/test_library_summary.py::test_each_count_matches_its_filter`, `tests/integration/api/test_api_library_summary.py::test_documents_issue_filter` |
| A field the user set counts as present; metadata from a catalogue is counted | shipped | `tests/unit/library/test_library_summary.py::test_override_counts_as_present`, `::test_catalogue_metadata_is_counted` |
| A folder's summary counts that folder | shipped | `tests/integration/api/test_api_library_summary.py::test_folder_scope_over_the_wire` |
| The last run's failures come from that run | shipped | `tests/integration/api/test_api_library_summary.py::test_last_run_failures_come_from_the_session` |
| The summary reads as a page of its own, per project | **uncertain** | — T-012 and T-013 open |

## Links

- **Built to:** [feature-library-summary](../specs/feature-library-summary.md)
- **Drawn in:** [library-summary](../wireframes/library-summary.md)
- **Roadmap:** F2 Library; T-012, T-013
- **Known issues:** none found
