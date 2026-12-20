<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f7-trust · template: 2.0.0 -->

# FEATURE-005 — See how an answer was made, and judge its claims

- **State:** shipped
- **Since:** 2026-07 (provenance, reviewer), 2026-11-20 (claim colours, *How this answer was made*)

## What it does

Under each answer the user can open *How this answer was made*: the model, the passages it
read and their scores, and a separate reviewer's verdict. Each claim is coloured by its support,
and the user can accept, reject or edit it; the decision is kept with the chat.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Every answer is recorded with its model, prompt version and sources, and can be found again | shipped | `tests/unit/integrity/test_provenance.py::test_record_answer_roundtrip`, `::test_prompt_version_hash_changes_with_each_field` |
| A turn carries every claim with its marker and its sources | shipped | `tests/integration/services/test_turn_details.py::test_a_turn_carries_every_claim_with_its_marker_and_sources` |
| Accept, reject or edit a claim, and find the decision when the chat reopens | shipped | `tests/integration/integrity/test_adjudication_persistence.py::test_accept_reject_edit_update_the_log`, `tests/integration/services/test_turn_details.py::test_a_reopened_chat_shows_its_claims_decisions_and_review` |
| The reviewer judges from the evidence only, in a separate context | shipped | `tests/unit/integrity/test_reviewer.py::test_reviewer_prompt_instructs_no_prior_knowledge`, `tests/unit/integrity/test_reviewer_isolation.py` |
| Weak, clustered or single-source retrieval is flagged | shipped | `tests/unit/integrity/test_confidence_signals.py::test_weak_retrieval_fires_when_max_below_threshold`, `::test_single_source_fires_at_two_unique_sources` |
| The source-evaluation strip shows coverage and contested markers | **uncertain** | `tests/unit/knowledge/test_epistemics.py::test_project_chunk_aggregates_coverage_and_marks_contested`; never seen on a live turn (roadmap row 73), and `contested` saturates (ADR-040) |
| A stance per source (Node B) | **uncertain** | — withheld until rebuilt on evidence (KI-33, ADR-041) |
| A server that reports no token counts shows *0 tokens* | **uncertain** | — KI-85 |

## Links

- **Decided by:** [ADR-027](../decisions/ADR-027-epistemics-surfacing-split.md) — assessment always on, influence opt-in; [ADR-040](../decisions/ADR-040-contested-is-a-surface-not-a-threshold.md) — `contested` saturates; [ADR-041](../decisions/ADR-041-node-b-stance-rebuild-or-retire.md) — epistemics stays
- **Built to:** [chunk-2a-dual-interpretation](../specs/chunk-2a-dual-interpretation.md); [feature-e2-source-evaluation-strip](../specs/feature-e2-source-evaluation-strip.md)
- **Drawn in:** [chat](../wireframes/chat.md)
- **Roadmap:** F3 Chat; F7 Trust (T1 to T3); row 73 (live-turn verification)
- **Known issues:** KI-33 — stance judged without the document; KI-85 — *0 tokens*
