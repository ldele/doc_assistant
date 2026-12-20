<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f3-chat · template: 2.0.0 -->

# FEATURE-009 — Ask about the library itself

- **State:** shipped
- **Since:** 2026-11-19

## What it does

A question about the library rather than its contents (*how many documents*, *what is in this
folder*, *who wrote this paper*) is answered from the library's own records, with no model and no
search, and the answer shows the rows it read. A content question still goes to search.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Each records question reaches its lookup and returns the stored values | shipped | `tests/unit/answer/test_record_lookups.py::test_each_records_case_reaches_its_lookup_and_holds_its_values` |
| A content question is never caught by a records rule | shipped | `tests/unit/answer/test_record_lookups.py::test_no_rule_catches_a_content_question`, `::test_a_topical_word_sends_a_folder_question_to_retrieval` |
| A folder count counts the folder, not the library | shipped | `tests/unit/answer/test_record_lookups.py::test_a_folder_count_is_the_folders_not_the_librarys` |
| Every lookup answers honestly on an empty library; a field not recorded is said to be so | shipped | `tests/unit/answer/test_record_lookups.py::test_every_lookup_answers_honestly_on_an_empty_library`, `::test_a_field_that_is_not_recorded_is_said_to_be_not_recorded` |
| The answer's card lists the rows it read | shipped | `tests/integration/services/test_turn_details.py::test_the_records_card_reads_its_rows_from_records_json` |
| After a records answer, a small model repeats its note in the next answer | **uncertain** | — KI-97 |

## Links

- **Built to:** [chat-record-lookups](../specs/chat-record-lookups.md)
- **Drawn in:** [chat](../wireframes/chat.md)
- **Roadmap:** F3 Chat
- **Known issues:** KI-97 — the note repeated; KI-111 — fixed: a count said *chunks*
