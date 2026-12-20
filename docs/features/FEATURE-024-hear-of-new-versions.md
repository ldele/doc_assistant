<!-- status: active · updated: 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f10-platform · template: 2.0.0 -->

# FEATURE-024 — Hear that a new version exists

- **State:** shipped
- **Since:** 2026-09

## What it does

The app can check, if the user allows it, whether a newer release is published, and shows a link
to its page. It never downloads or installs anything. The check is off by default, and *Check now*
works with it off.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| With the switch off, nothing reaches the network; *Check now* still works | shipped | `tests/integration/api/test_api_updates.py::test_get_does_not_hit_the_network_when_auto_check_is_off`, `::test_manual_check_runs_even_with_auto_check_off` |
| An enabled check runs once per interval, never on a page load | shipped | `tests/integration/api/test_api_updates.py::test_a_second_auto_check_inside_the_interval_does_not_recheck`, `::test_a_get_never_checks_even_when_enabled_and_due` |
| Offline or a server error reads as *unknown*, never as *up to date* | shipped | `tests/unit/services/test_update_check.py::test_offline_is_unknown_and_never_current`, `tests/integration/api/test_api_updates.py::test_a_failed_check_clears_a_previous_verdict` |
| A pre-release is older than its release | shipped | `tests/unit/services/test_update_check.py::test_a_prerelease_is_older_than_its_own_release` |
| *Open the release page* opens the browser | shipped | `apps/desktop/src/lib/settings/updates.test.ts`; KI-105 fixed, seen in the installed 0.8.2 |

## Links

- **Decided by:** [ADR-044](../decisions/ADR-044-update-notification-not-delivery.md) — notification, not delivery
- **Built to:** [security](../security.md) — the one outbound call
- **Roadmap:** F10 Platform
- **Known issues:** KI-105, KI-106 — fixed
