<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f5-knowledge · template: 2.0.0 -->

# FEATURE-019 — Choose a concept's definition from the library's own sentences

- **State:** shipped
- **Since:** 2026-09-21

## What it does

In a concept's panel, the app offers the sentences of the user's documents that define it, each
with its source. The user chooses one, writes their own, or dismisses a candidate; nothing is
overwritten and every choice can be undone. A term not yet taken on shows what the library says
about it and stores nothing.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Every candidate is a verbatim sentence of its passage, the defining one first | shipped | `tests/unit/knowledge/test_definitions.py::test_every_candidate_is_a_verbatim_substring_of_its_chunk`, `::test_the_defining_sentence_ranks_first_and_is_strong` |
| References, title blocks and cut sentences are never offered | shipped | `tests/unit/knowledge/test_definitions.py::test_reference_entries_and_title_blocks_are_not_prose`, `::test_a_sentence_cut_by_the_chunk_boundary_is_not_offered` |
| Write, choose, dismiss and undo round-trip | shipped | `tests/integration/api/test_api_definitions.py::test_write_choose_dismiss_undo_round_trip`; `apps/desktop/src/lib/graph/definitions.test.ts` |
| Extracting from the app stores suggestions only, never a decision | shipped | `tests/integration/api/test_api_definitions.py::test_extraction_from_the_app_stores_suggestions_only` |
| A term shows what the library says and stores nothing | shipped | `tests/integration/api/test_api_definitions.py::test_a_term_shows_what_the_library_says_and_stores_nothing` |
| A merge carries the candidates, and its undo brings them back | shipped | `tests/integration/knowledge/test_concept_merges.py::test_a_merge_carries_definition_candidates_and_the_undo_brings_them_back` |

## Links

- **Decided by:** [ADR-053](../decisions/ADR-053-definitions-are-chosen-from-sourced-candidates.md) — chosen from sourced candidates; [ADR-054](../decisions/ADR-054-concepts-and-terms-names-and-forms.md) — concepts and terms
- **Roadmap:** F5 Knowledge
- **Known issues:** none found
