<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f7-trust · template: 2.0.0 -->

# FEATURE-014 — Mark text in a document that is addressed to an AI

- **State:** shipped
- **Since:** 2026-11-20

## What it does

When a document is indexed, the app looks for text written to steer an AI that reads it (hidden
instructions, links to send data to) and marks the document. The document page shows each finding
with its page and an excerpt; the Library summary counts the marked documents.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Every planted attack in the test set is marked; ordinary prose about models is not | shipped | `tests/unit/checks/test_source_checks.py::test_every_planted_attack_is_marked`, `::test_ordinary_prose_about_models_is_not_marked` |
| A finding carries its page and a short excerpt | shipped | `tests/unit/checks/test_source_checks.py::test_a_document_finding_carries_its_page_and_a_short_excerpt` |
| Indexing checks each new document; the summary counts the marks and opens them | shipped | `tests/integration/checks/test_document_checks.py::test_indexing_checks_each_new_document_and_keeps_a_clean_one`, `::test_the_summary_counts_a_current_mark_and_opens_it` |
| A check made with older patterns reads as stale, not as a finding | shipped | `tests/integration/checks/test_document_checks.py::test_a_check_from_older_patterns_is_stale_not_a_finding` |
| A link in an answer counts only when a passage carries it | shipped | `tests/unit/checks/test_source_checks.py::test_an_answer_link_counts_only_when_a_passage_carries_it` |
| Recall on attacks outside the planted set | **uncertain** | — measured on the planted set only |

## Links

- **Built to:** [security](../security.md) — the security floor, rows A2 and A2b
- **Roadmap:** F11 Quality
- **Known issues:** none found
