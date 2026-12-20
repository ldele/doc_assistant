<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-013 — Close letter-spaced words, and keep the ones meant to be spaced

- **State:** shipped
- **Since:** 2026-10-21

## What it does

A PDF often stores a spaced-out title or word as single letters (*A B S T R A C T*). The app joins
them when it reads the PDF, from the page's own glyphs, and shows each joined run on the document
page with a crop of the page. The user can keep a run spaced, set their own spacing, or keep a
whole document as it is; the choice survives every re-read.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| A letter-spaced title or word closes; maths, sub- and superscripts and visible spaces stay | shipped | `tests/unit/ingest/test_letter_spacing.py::test_a_letter_spaced_title_closes_and_keeps_its_word_break`, `::test_maths_stays_as_extracted`, `::test_spaces_the_page_shows_stay` |
| The page shows each run with a crop of the page | shipped | `tests/integration/api/test_api_spacing.py::test_extraction_records_the_run_and_the_route_shows_it`, `::test_a_crop_is_a_png_of_part_of_the_page` |
| *Keep spaced*, *Edit spacing* and *Keep every run spaced* take effect at the next reading | shipped | `tests/integration/api/test_api_spacing.py::test_keep_spaced_writes_an_entry_and_takes_effect_at_the_next_extraction`, `::test_your_spacing_is_applied_and_a_letter_change_is_refused` |
| A rule holds through every re-read | shipped | `tests/integration/ingest/test_spacing_rule_survives_reingest.py::test_a_keep_spaced_rule_holds_through_every_re_ingest` |
| The ignore list in Settings lists, removes and undoes; an unreadable list is never overwritten | shipped | `tests/integration/api/test_api_spacing.py::test_settings_lists_removes_all_and_undoes`, `::test_an_unreadable_list_is_never_overwritten` |
| The whole library re-read under the rule, checked against its eval control | **uncertain** | — the owner's re-extraction is not done (roadmap row 108) |

## Links

- **Decided by:** [ADR-056](../decisions/ADR-056-a-space-the-page-does-not-show-is-not-text.md) — closed at extraction, from the glyphs; [ADR-043](../decisions/ADR-043-received-content-is-preserved-verbatim.md) — a received text is not rewritten in place
- **Drawn in:** [letter-spacing-ignore-list](../wireframes/letter-spacing-ignore-list.md)
- **Roadmap:** row 108; T-008, T-009
- **Known issues:** none found
