<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f10-platform · template: 2.0.0 -->

# FEATURE-001 — Choose the model that writes the answers

- **State:** shipped
- **Since:** 2026-07-11 (switch), 2026-07-28 (key in the app), 2026-11-02 (compatible servers)

## What it does

The user picks the model that writes answers in Settings, with no file to edit: Claude through
an API key, a local Ollama server, or any other server that speaks the OpenAI-compatible API. A
key is checked before it is stored and never shown again.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| A fresh install shows both setup steps outstanding | shipped | `tests/integration/api/test_api_setup.py::test_setup_reports_both_steps_outstanding_on_a_fresh_install` |
| A key is verified, stored and the model refreshed; a refused key stores nothing | shipped | `tests/integration/api/test_api_setup.py::test_post_key_verifies_stores_and_refreshes_the_model`, `::test_post_key_rejected_by_the_api_is_a_400_and_stores_nothing` |
| No response carries key material | shipped | `tests/integration/api/test_api_setup.py::test_setup_never_leaks_key_material` |
| A server is tested, saved and its models listed | shipped | `tests/integration/api/test_api_setup.py::test_test_connection_saves_a_server_and_lists_its_models` |
| The server answering now cannot be removed | shipped | `tests/integration/api/test_api_setup.py::test_the_server_answering_now_cannot_be_removed` |
| A compatible server gives a cited answer; a key is never sent to another address | shipped | `tests/integration/chat_controller/test_compatible_turn.py::test_a_cited_answer_through_a_server_of_your_own`, `::test_a_key_saved_for_another_address_is_not_sent` |
| A switch during an answer does not relabel that answer | shipped | `tests/unit/chat_controller/test_chat_controller.py::test_mid_turn_switch_does_not_relabel_the_in_flight_turn` |
| The reviewer follows a switch it was not pinned against | **uncertain** | `tests/unit/providers/test_llm.py::test_get_reviewer_client_follows_unpinned_switch`; never driven on a live turn (roadmap row 73) |
| A local Ollama reached as a compatible server answers with citations | **uncertain** | — KI-94: the prompt is cut and the answer cites nothing |

## Links

- **Decided by:** [ADR-011](../decisions/ADR-011-desktop-provider-apikey-management.md) — the live switch; [ADR-034](../decisions/ADR-034-in-app-provider-setup.md) — the key in the app; [ADR-060](../decisions/ADR-060-other-answer-providers-through-one-compatible-adapter.md) — other servers through one compatible adapter
- **Built to:** [feature-provider-switch](../specs/feature-provider-switch.md); [llm-provider-isolation](../specs/llm-provider-isolation.md)
- **Drawn in:** [getting-started-and-providers](../wireframes/getting-started-and-providers.md)
- **Roadmap:** row 73 (live-turn verification), row 100 (the app stays repairable)
- **Known issues:** KI-94 — a local Ollama through the compatible adapter cuts the prompt; KI-85 — a server that reports no token counts reads as *0 tokens*
