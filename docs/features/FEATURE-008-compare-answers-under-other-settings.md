<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f3-chat · template: 2.0.0 -->

# FEATURE-008 — Compare an answer under other retrieval settings

- **State:** shipped
- **Since:** 2026-07

## What it does

From an answer, *Test override* asks the same question again with different retrieval settings
(how many passages, multi-query, the reviewer's evidence) and shows both answers side by side,
with the sources each one used and what changed. The override lasts for that comparison only.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| A comparison returns both answers and the sources they differ by | shipped | `tests/integration/api/test_api_compare.py::test_compare_endpoint`, `tests/unit/answer/test_compare.py::test_diff_sources_classifies_and_ranks` |
| The card says when a setting changed nothing, or only the depth | shipped | `tests/unit/answer/test_compare.py::test_compare_note_no_retrieval_change`, `::test_compare_note_top_k_depth_only` |
| Both sides search the chat's scope, and the card names it | shipped | `tests/integration/answer/test_retrieval_scope.py::test_compare_scopes_both_sides_and_labels_the_card` |
| An override out of range is refused | shipped | `tests/integration/api/test_api_chat_sse.py::test_chat_top_k_override_out_of_range_is_422` |
| An override never changes the saved settings | shipped | `tests/integration/api/test_api_chat_sse.py::test_chat_absent_overrides_reaches_controller_as_none` |

## Links

- **Decided by:** [ADR-010](../decisions/ADR-010-rag-sandbox-nonpersistent-overrides.md) — request-scoped, non-persistent overrides
- **Built to:** [feature-ab-compare-sandbox](../specs/feature-ab-compare-sandbox.md); [feature-rag-sandbox](../specs/feature-rag-sandbox.md)
- **Roadmap:** F3 Chat, row 73 (session overrides on a live answer)
- **Known issues:** none found
