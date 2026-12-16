<!-- status: active · updated: 2026-12-16 · class: living · tags: f9-search · template: 2.0.0 -->

# FEATURE-022 — Search chats and documents from anywhere

- **State:** shipped
- **Since:** 2026-08

## What it does

From the top bar or Ctrl/⌘ K, the user types a few words and finds a past chat or a document by
its title, then opens it. With nothing typed, the window shows recent chats only.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| An empty query shows recent chats and no documents | shipped | `apps/desktop/src/lib/shell/search.test.ts` (*empty query returns recent non-archived chats and NO documents*) |
| A chat matches on its title, case-insensitively; an archived one is found by an explicit query | shipped | `apps/desktop/src/lib/shell/search.test.ts` (*a chat matches on title*, *an archived chat can still be found*) |
| Search reaches a passage's text, not only titles | **uncertain** | — not built (roadmap F9 Search) |

## Links

- **Built to:** [feature-app-shell-search-collapse](../specs/feature-app-shell-search-collapse.md)
- **Roadmap:** F9 Search
- **Known issues:** none found
