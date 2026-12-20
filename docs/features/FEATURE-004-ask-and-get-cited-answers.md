<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f3-chat · template: 2.0.0 -->

# FEATURE-004 — Ask the library and get cited answers

- **State:** shipped
- **Since:** 2026-05 (CLI), 2026-07 (desktop chat)

## What it does

The user asks a question in the Chat tab and gets an answer written only from their documents,
each claim followed by a numbered citation that opens the passage it came from. With nothing in
the library, or nothing relevant found, the app says so instead of answering from general knowledge.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| An answer streams in order: sources, text, then its record | shipped | `tests/integration/api/test_api_chat_sse.py::test_chat_streams_sse_events_in_order` |
| A failed turn ends with a sentence, never a broken stream | shipped | `tests/integration/api/test_api_chat_sse.py::test_a_failed_turn_streams_its_sentence_as_an_error_event`, `::test_an_exception_that_escapes_the_controller_still_ends_with_a_sentence` |
| An empty library or an empty question is answered honestly | shipped | `tests/integration/knowledge/test_empty_input_honesty.py::test_empty_input_degrades_honestly` |
| A claim with no citation, or citing a source that does not exist, is flagged | shipped | `tests/unit/chat_controller/test_chat_controller.py::test_uncited_claim_is_flagged`, `::test_claim_citing_only_a_nonexistent_source_reads_unresolved_not_uncited` |
| Keyword and vector search are combined at the locked weights, then reranked | shipped | `tests/unit/answer/test_pipeline_retrieval.py::test_resolve_ensemble_weights_default_is_the_locked_split` |
| The desktop and the terminal show the same answer | shipped | `tests/integration/chat_controller/test_turn_parity.py::test_renderers_render_identical_content` |
| Retrieval quality on the public and private sets | **uncertain** | measured, not gated: `evals/README.md`; case-level noise between runs |
| A local model answers an absent question with citation markers only | **uncertain** | — KI-96 |

## Links

- **Decided by:** [ADR-009](../decisions/ADR-009-book-oriented-hierarchical-chunking.md) — parent and child passages; [ADR-036](../decisions/ADR-036-sparse-index-on-disk.md) — the keyword index on disk; [ADR-038](../decisions/ADR-038-retire-the-in-ram-sparse-arm.md) — one keyword arm, vector-only when it fails; [ADR-069](../decisions/ADR-069-the-reranker-reads-a-passage-with-its-running-lines.md) — the reranker's input
- **Built to:** [context-handling](../specs/context-handling.md); [chat-interface-pass](../specs/chat-interface-pass.md)
- **Drawn in:** [chat](../wireframes/chat.md)
- **Roadmap:** F3 Chat
- **Known issues:** KI-96 — citation markers alone; KI-36 — `qwen2.5:7b` cites less; KI-94 — see FEATURE-001
