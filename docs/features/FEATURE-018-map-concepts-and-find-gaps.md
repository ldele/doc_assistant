<!-- status: active · updated: 2027-01-01 (suggested concepts, mentions, documents not seen); 2026-12-24 (what the notice says, reference lists apart); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f5-knowledge · template: 2.0.0 -->

# FEATURE-018 — See the concepts the library covers, and its gaps

- **State:** shipped
- **Since:** 2026-07 (graph), 2026-08 (gap list)

## What it does

The Graph tab draws the concepts the user has taken on, linked where documents connect them, and
opens a concept's panel: which documents and passages mention it, in which forms. The gap list
names concepts that are isolated, thinly bridged or claimed without a source, so the user knows
what to read next. The user rebuilds the graph from the tab. *Manage keywords* suggests concepts from
the papers' own words, and *Mentions* lists every place one is mentioned.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| A graph never built, or an empty vocabulary, is an empty state, not an error | shipped | `tests/integration/api/test_concept_graph_api.py::test_graph_view_none_when_never_built`, `tests/integration/knowledge/test_graph_vocabulary_scope.py::test_empty_vocabulary_is_an_empty_graph_not_an_error` |
| Only concepts the user took on are drawn; a bulk promotion cannot flood the graph | shipped | `tests/integration/knowledge/test_graph_vocabulary_scope.py::test_load_concepts_returns_only_included`, `::test_bulk_promotion_cannot_reflood_the_graph` |
| A concept's panel lists the documents and passages it is present in | shipped | `tests/integration/api/test_concept_graph_api.py::test_concept_presence_returns_docs_and_chunk_keys`, `::test_route_graph_carries_the_broad_documents_beside_presence` |
| The graph says when it is stale | shipped | `tests/integration/api/test_concept_graph_api.py::test_staleness_fires_when_a_concept_was_curated_since_the_build` |
| It names the form that changed and how, and says when the gap list is of an older graph | shipped | `tests/integration/api/test_concept_graph_api.py::test_what_changed_about_a_concepts_forms`, `::test_the_view_says_when_the_gap_list_was_made_from_another_graph`; `apps/desktop/src/lib/graph/labels.test.ts` |
| A concept named only in a reference list is not present; those lists are counted apart | shipped | `tests/integration/knowledge/test_build_concept_skeleton.py::test_what_a_reference_list_names_is_not_presence` |
| A rebuild runs in the background, reports its status, and refreshes the gaps | shipped | `tests/integration/api/test_concept_graph_api.py::test_route_rebuild_202_and_status_reports_done`, `::test_rebuild_refreshes_gaps_and_drops_stale_ones`, `::test_route_rebuild_409_while_one_is_running` |
| Gap kinds: isolated, thin bridge, under-connected, unsourced claim | shipped | `tests/unit/knowledge/test_gaps.py::test_degree_zero_concept_is_isolated`, `::test_the_smaller_group_is_flagged_never_the_hub_it_hangs_from`, `tests/unit/knowledge/test_gaps_floor.py::test_unsourced_claim_aggregation` |
| A gap is triaged and stays triaged | shipped | `tests/integration/api/test_concept_graph_api.py::test_triage_route_persists_and_reflects_in_the_list` |
| It says when documents were added or read again since the build | built, not released | `tests/integration/api/test_concept_graph_api.py::test_the_view_says_which_documents_the_graph_has_not_seen` |
| Concepts are suggested from the papers' own words; an answer is kept, and can be undone | built, not released | `tests/unit/knowledge/test_concept_suggestions.py`; `tests/integration/api/test_api_concept_suggestions.py::test_look_answer_and_take_back` |
| Every mention of a concept is listed, with how it was found | built, not released | `tests/unit/knowledge/test_mentions.py`; `tests/integration/api/test_api_concept_suggestions.py::test_mentions_of_a_concept`; the synthetic set, 52 of 52 (`docs/knowledge-layer.md` §6 for its limit) |
| The graph's own counts read plurals, short forms and damaged spellings; a graph built before says it does not | built, not released | `tests/integration/knowledge/test_build_concept_skeleton.py::test_a_graph_counts_every_form_unless_told_otherwise`, `::test_the_graph_tells_two_meanings_apart_by_the_definitions`; `tests/eval/baselines/every_form_presence_2027-01-01.md` |
| Graph and gap paths at ~10,000 documents | **uncertain** | — KI-18: quadratic paths; KI-19: constants tuned near 50 documents |

## Links

- **Decided by:** [ADR-004](../decisions/ADR-004-gap-detection-layer.md) — a deterministic floor; [ADR-017](../decisions/ADR-017-concept-graph-ui-boundaries.md) — a read-only graph; [ADR-018](../decisions/ADR-018-graph-vocabulary-scope.md) — opt-in vocabulary; [ADR-054](../decisions/ADR-054-concepts-and-terms-names-and-forms.md) — concepts, terms, forms; [ADR-059](../decisions/ADR-059-every-mention-of-a-concept-is-found-in-all-its-forms.md) — every mention, in all forms; [ADR-080](../decisions/ADR-080-concepts-are-suggested-from-the-papers-own-words.md) — suggested concepts
- **Built to:** [feature-concept-graph](../specs/feature-concept-graph.md); [feature-gap-detection](../specs/feature-gap-detection.md)
- **Roadmap:** F5 Knowledge; row 106 (every instance of what the user chose)
- **Known issues:** KI-18, KI-19 — scale; KI-104 — keywords move with the library
