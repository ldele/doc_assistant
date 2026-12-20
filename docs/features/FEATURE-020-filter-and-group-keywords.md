<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f5-knowledge · template: 2.0.0 -->

# FEATURE-020 — Filter by keyword and group keywords into families

- **State:** shipped
- **Since:** 2026-07

## What it does

Each document carries keywords mined from its text; the Library's filter strip narrows the
documents to those with a keyword. In *Manage keywords* the user groups spellings into families,
takes a word on as a concept or keeps it a term, and reviews families the app proposes.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Mining writes each document's keywords with score and rank, and a second run changes nothing | shipped | `tests/integration/knowledge/test_extract_keywords.py::test_apply_stores_each_links_score_and_rank`, `::test_apply_is_idempotent` |
| A family counts the documents of all its members, and a keyword belongs to one family | shipped | `tests/integration/knowledge/test_keyword_families.py::test_doc_count_is_union_over_all_members`, `::test_add_member_moves_keyword_off_other_family` |
| Proposals group plurals and close spellings, and leave out keywords already in a family | shipped | `tests/unit/knowledge/test_keyword_families.py::test_tier1_groups_llm_and_llms`, `tests/integration/knowledge/test_keyword_families.py::test_detect_route_proposes_both_tiers_and_excludes_familied` |
| A merge of two concepts can be undone exactly | shipped | `tests/integration/knowledge/test_concept_merges.py::test_undo_splits_the_merge_back_exactly` |
| A document's main keywords are right and stable as the library grows | **uncertain** | — KI-104: they move as documents are added, and a third to a half are wrong |
| Keywords in a library the installer built | **uncertain** | — only the `scripts/` runner mines them (roadmap row 109) |

## Links

- **Decided by:** [ADR-006](../decisions/ADR-006-contrastive-keyword-termhood.md) — termhood against general English; [ADR-015](../decisions/ADR-015-tag-families-over-concept-vocabulary.md) — families share the concept table; [ADR-054](../decisions/ADR-054-concepts-and-terms-names-and-forms.md) — concepts and terms; [ADR-058](../decisions/ADR-058-a-model-proposes-each-documents-keywords-with-evidence.md) — a model proposes keywords (proposed)
- **Built to:** [feature-tag-families](../specs/feature-tag-families.md); [feature-keyword-filter-overlay](../specs/feature-keyword-filter-overlay.md)
- **Roadmap:** F5 Knowledge; rows 26, 106, 109
- **Known issues:** KI-104 — keywords move with the library; KI-44 — a sidecar reaches retrieval only by a rebuild
