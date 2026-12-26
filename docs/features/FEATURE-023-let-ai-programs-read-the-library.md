<!-- status: active · updated: 2026-12-24 (a tenth tool, `check_library`); 2026-12-23 (module paths, ADR-067); 2026-12-16 · class: living · tags: f10-platform · template: 2.0.0 -->

# FEATURE-023 — Let another AI program read the library

- **State:** shipped
- **Since:** 2026-11-19

## What it does

In Settings › *MCP*, the user turns on a local endpoint through which an outside AI
program (through MCP) can list documents, read their records and search passages, read-only. It
is off until turned on, needs a token the user can replace, and every passage it returns is
fenced and sourced.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| The endpoint is off until turned on; a missing, wrong or replaced token is refused | shipped | `tests/integration/api/test_api_mcp.py::test_the_endpoint_is_off_until_turned_on`, `::test_a_missing_wrong_or_replaced_token_is_refused` |
| A web page cannot call it | shipped | `tests/integration/api/test_api_mcp.py::test_a_web_page_is_refused` |
| Eight read-only tools, ten with conversations on | shipped | `tests/integration/api/test_api_mcp.py::test_eight_tools_while_conversations_are_off_ten_when_on`, `tests/unit/read_surface/test_read_surface.py::test_the_tools_are_the_adrs_seven_and_the_three_added` |
| A search result is fenced, sourced and checked, and logged without its question | shipped | `tests/integration/api/test_api_mcp.py::test_a_search_result_is_fenced_sourced_and_logged_without_its_question`, `tests/unit/read_surface/test_read_surface.py::test_search_passages_are_sourced_fenced_and_checked` |
| `check_library` says whether the library covers a question, with the nearest passages, fenced | shipped | `tests/integration/api/test_api_mcp.py::test_a_check_gives_its_outcome_and_the_nearest_passages_fenced`, `tests/unit/read_surface/test_in_library.py` |
| Every tool is honest on an empty library; an empty scope never widens | shipped | `tests/unit/read_surface/test_read_surface.py::test_every_tool_is_honest_on_an_empty_library`, `::test_search_never_widens_an_empty_scope` |
| The bridge says when the app is not running | shipped | `tests/integration/api/test_api_mcp.py::test_the_bridge_forwards_and_says_when_the_app_is_not_running`; `apps/desktop/src/lib/settings/mcp.test.ts` |
| A first line that starts with a byte-order mark | **uncertain** | — KI-98: read as *Not JSON* |

## Links

- **Decided by:** [ADR-066](../decisions/ADR-066-the-library-is-offered-to-a-model-as-records-and-passages.md) — records and passages, seven tools, three added since
- **Built to:** [security](../security.md) — the endpoint's guards
- **Roadmap:** F10 Platform
- **Known issues:** KI-98 — byte-order mark
