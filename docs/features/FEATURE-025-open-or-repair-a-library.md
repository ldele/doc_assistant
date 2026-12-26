<!-- status: active · updated: 2026-12-24 (a folder inside a library); 2026-12-19 · class: living · tags: f10-platform · template: 2.0.0 -->

# FEATURE-025 — Open another library, and repair one that will not open

- **State:** shipped
- **Since:** 2026-11-02

## What it does

In Settings › *Storage*, the user opens another indexed library folder; the app checks it first
and says what it found (documents, whether it can be searched with this model), then restarts its
engine on it. Settings opens in every state, so a library that cannot be opened can still be fixed
from the app.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| The check writes nothing, and a folder that is not a library cannot open | shipped | `tests/unit/services/test_library_home.py::test_the_check_writes_nothing`, `::test_a_folder_that_is_not_a_library_cannot_open` |
| A copy whose cache names another folder, or stores stranded in an accented path, are named | shipped | `tests/unit/services/test_library_home.py::test_a_copy_says_its_cache_names_another_folder`, `::test_stores_stranded_in_an_accented_folder_are_named` |
| A folder just above or inside a library is named, with that library offered | shipped | `tests/unit/services/test_library_home.py::test_a_folder_inside_a_library_names_the_library` |
| No passages for the current model is said, not blocked | shipped | `tests/unit/services/test_library_home.py::test_no_chunks_for_this_model_is_said_not_blocked` |
| Every read route answers an empty library | shipped | `tests/integration/api/test_empty_home_get_routes.py::test_a_get_route_answers_an_empty_library` |
| Readiness names what is missing: a key, a server, documents | shipped | `tests/unit/services/test_readiness.py::test_ollama_unreachable_is_reported_not_hidden`, `::test_zero_documents_reports_honestly` |
| The start-up wait polls and says why it is waiting | shipped | `apps/desktop/src/lib/shell/startup.test.ts`; `apps/desktop/src/lib/settings/library.test.ts` |
| Provider setup, updates and the library check answer while the library opens, and when it cannot | shipped | `tests/integration/api/test_api_start.py` |
| A library whose folder is gone opens as an empty one, silently | **uncertain** | — KI-86 |

## Links

- **Decided by:** [ADR-061](../decisions/ADR-061-an-indexed-library-opens-where-it-is.md) — a library opens where it is; [ADR-062](../decisions/ADR-062-the-app-stays-repairable.md) — Settings in every state
- **Roadmap:** row 100 (the app stays repairable)
- **Known issues:** KI-86 — a vanished folder; KI-88 — two `library.db` share an index
