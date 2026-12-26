<!-- status: active · updated: 2026-12-24 (the review list is paged, its row stays at zero); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f5-knowledge · template: 2.0.0 -->

# FEATURE-021 — Place concepts and documents in fields of research

- **State:** shipped
- **Since:** 2026-08

## What it does

The *Taxonomy* view shows a forest of research fields (from a public classification) with the
user's concepts and documents placed under them. The user places a concept or a document in a
field, links one concept under another, and reviews placements the app proposes.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| An empty taxonomy is a zero state | shipped | `tests/integration/api/test_api_taxonomy.py::test_get_taxonomy_zero_state` |
| A concept can sit under two parents; a cycle is refused | shipped | `tests/unit/knowledge/test_taxonomy.py::test_polyhierarchy_two_parents_allowed`, `tests/integration/api/test_api_taxonomy.py::test_hierarchy_cycle_is_409` |
| A placed concept rolls up to its field; a document is placed in a field | shipped | `tests/integration/api/test_api_taxonomy.py::test_attach_concept_rolls_up`, `::test_attach_document_field` |
| Proposals are marked as proposals and leave the list as they are reviewed | shipped | `tests/integration/api/test_api_taxonomy.py::test_proposed_links_are_marked_on_the_wire`, `::test_proposals_list_carries_both_edge_types_and_empties_as_they_are_reviewed`; `apps/desktop/src/lib/library/taxonomy.test.ts` |
| A graph rebuild keeps the hierarchy | shipped | `tests/unit/knowledge/test_taxonomy.py::test_skeleton_rebuild_preserves_hierarchy` |
| Reviewing all proposals stays quick: the list is read a page at a time, an answer takes out one row | shipped | `tests/integration/api/test_api_taxonomy.py::test_proposals_are_paged_and_a_review_does_not_move_the_next_page`; `apps/desktop/src/lib/library/taxonomy.test.ts` |
| Each kind of proposal is counted, `is_a` too, at zero as well | shipped | `apps/desktop/src/lib/library/taxonomy.test.ts` |

## Links

- **Decided by:** [ADR-019](../decisions/ADR-019-concept-taxonomy-classification-layer.md) — a curated classification layer; [ADR-028](../decisions/ADR-028-concept-taxonomy-polyhierarchy-skos.md) — one typed polyhierarchical graph; [ADR-045](../decisions/ADR-045-taxonomy-display-rule-and-document-identity.md) — show the most specific label
- **Built to:** [feature-taxonomy-view](../specs/feature-taxonomy-view.md); [feature-taxonomy-curation](../specs/feature-taxonomy-curation.md); [feature-taxonomy-auto-propose](../specs/feature-taxonomy-auto-propose.md); [feature-taxonomy-seed-schema](../specs/feature-taxonomy-seed-schema.md)
- **Roadmap:** F5 Knowledge
- **Known issues:** none open
