<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f3-chat · template: 2.0.0 -->

# FEATURE-006 — Choose how a chat answers and where it looks

- **State:** shipped
- **Since:** 2026-08 (folders as scope), 2026-11-20 (modes, the chat line, defaults)

## What it does

Before the first question the user picks a mode (how the answer is framed) and which folders or
concept to search; the chat keeps that setup and shows it in its line. The user can save
defaults for new chats, write a mode of their own, or continue in a new chat with a new setup.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| The built-in modes keep the citation contract; a person's mode is checked and still saved | shipped | `tests/unit/answer/test_chat_modes.py::test_every_mode_keeps_the_frozen_remainder_and_its_citations_parse`, `::test_the_check_flags_skipping_citations_and_still_saves` |
| Create, edit and delete a mode; the built-in ones cannot be changed | shipped | `tests/integration/api/test_api_modes.py::test_create_edit_and_delete_a_persons_mode`, `::test_a_built_in_mode_is_a_409_and_an_unknown_one_a_404` |
| Several folders are searched as one; an empty or deleted folder searches nothing, never everything | shipped | `tests/integration/answer/test_scoped_questions.py::test_two_folders_that_share_a_document_search_it_once`, `tests/integration/answer/test_retrieval_scope.py::test_deleted_folder_searches_nothing_rather_than_everything` |
| A concept as scope searches the documents it is present in, and says when the graph is stale | shipped | `tests/integration/answer/test_scoped_questions.py::test_a_concept_scope_is_its_presence_documents_only`, `::test_a_stale_graph_is_said_beside_the_concept` |
| The first turn fixes the setup; later turns cannot change it | shipped | `tests/integration/services/test_chat_setup.py::test_the_first_turn_writes_the_setup_and_later_turns_ignore_the_request` |
| *Continue in a new chat* carries the old exchanges and leaves the old chat unchanged | shipped | `tests/integration/services/test_chat_setup.py::test_a_new_chat_carries_the_old_exchanges_and_the_old_chat_is_unchanged` |
| A person's mode is marked *not evaluated* on its answers | shipped | `tests/unit/answer/test_chat_modes.py::test_a_persons_mode_records_not_evaluated_and_the_card_says_so` |
| Answer quality under each built-in mode | **uncertain** | — only the default mode is in the eval baselines |

## Links

- **Decided by:** [ADR-025](../decisions/ADR-025-corpus-folders-retrieval-scope.md) — folders, query-time scope, scope in provenance; [ADR-033](../decisions/ADR-033-generation-presets.md) — a frozen citation contract, a swappable brief (proposed)
- **Built to:** [chat-modes](../specs/chat-modes.md); [chat-scoped-questions](../specs/chat-scoped-questions.md); [feature-corpus-folders-scope](../specs/feature-corpus-folders-scope.md)
- **Drawn in:** [chat](../wireframes/chat.md)
- **Roadmap:** F3 Chat
- **Known issues:** none found
