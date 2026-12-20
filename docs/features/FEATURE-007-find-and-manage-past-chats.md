<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f3-chat · template: 2.0.0 -->

# FEATURE-007 — Find, reopen and export past chats

- **State:** shipped
- **Since:** 2026-07

## What it does

The Chat tab's sidebar lists past chats, newest first, with filters and sorting. The user can
reopen one and keep asking, pin, archive or delete chats, and export the history as a Markdown file.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Chats are listed newest first, titled by their first question | shipped | `tests/unit/services/test_conversations.py::test_list_conversations_orders_newest_first`, `::test_list_conversations_title_is_earliest_question` |
| A chat reopens with its turns and their sources | shipped | `tests/unit/services/test_conversations.py::test_get_conversation_orders_turns_and_parses_sources`, `tests/integration/api/test_api_conversations.py::test_get_conversation_endpoint` |
| Pin, archive and delete; a deleted chat can be restored | shipped | `tests/unit/services/test_conversations.py::test_soft_delete_excludes_and_restores`, `tests/integration/api/test_api_conversations.py::test_patch_conversation_pin_archive_soft_delete` |
| Several chats are deleted at once | shipped | `tests/integration/api/test_api_conversations.py::test_bulk_delete_endpoint_hides_the_selected_conversations` |
| The history exports as a Markdown file, each export its own temporary file | shipped | `tests/integration/api/test_api_conversations.py::test_export_history_endpoint_returns_a_markdown_file`, `::test_each_export_is_its_own_temp_file_and_is_removed_once_sent` |
| Select several chats with click, Shift and Ctrl | shipped | `apps/desktop/src/lib/shell/selection.test.ts` |
| The sidebar's filter and its sort (*Group*, *Only chats that cited*) | **uncertain** | — no test found by name |

## Links

- **Built to:** [feature-conversation-history](../specs/feature-conversation-history.md); [feature-conversation-management](../specs/feature-conversation-management.md); [feature-conversation-resume](../specs/feature-conversation-resume.md)
- **Drawn in:** [chat](../wireframes/chat.md)
- **Roadmap:** F3 Chat
- **Known issues:** none found
