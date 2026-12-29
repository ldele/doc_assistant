<!-- status: active · updated: 2026-12-29 (created) · class: living · tags: f1-ingestion, f2-library -->

# FEATURE-028 — Show the app where a paper's reference list is

- **State:** building
- **Since:** 2026-12-29 (not in a release yet)

## What it does

When a paper's *References* are wrong or missing, a person presses the first and the last entry on the
page. The app reads what is printed between them, says how many entries it found before anything is
kept, and uses that place again at every re-run.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| The list is shown before it is kept, with what is new and what would go | building | `tests/integration/library/test_reference_marks.py::test_a_place_is_tried_without_being_kept`; `apps/desktop/src/lib/library/marking.test.ts` |
| A marked list survives every re-run | building | `::test_a_marked_list_survives_every_re_read` |
| A mark is not used on another version of the PDF, and *Needs a look* says so | building | `::test_a_changed_file_is_not_read_at_the_old_place` |
| *Use the app's own list* brings the old list back | building | `::test_the_apps_own_list_comes_back` |
| A scan, or a file that is no PDF, says why it cannot be marked | building | `::test_the_button_says_why_a_pdf_cannot_be_marked`, `::test_what_cannot_be_marked` |
| The entries read from the page are the paper's | **uncertain** | measured 2026-12-29: 50 of 50 counted lists, on the set the reader was written on ([references](../../evals/ingestion/references.md)) |
| Two presses are easy to get right | **uncertain** | — driven by its builder only |

## Links

- **Decided by:** [ADR-077](../decisions/ADR-077-the-reader-marks-the-reference-list.md) — the place is kept, not the entries, and it is read from the page
- **Drawn in:** [mark-the-reference-list](../wireframes/mark-the-reference-list.md); [document-page-edit-and-sidebar](../wireframes/document-page-edit-and-sidebar.md) — the *Edit* menu it opens from
- **Roadmap:** row 104, row 133
- **Known issues:** KI-122 — a re-run's record can count the old text
