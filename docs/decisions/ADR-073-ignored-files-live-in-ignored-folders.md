<!-- status: active · updated: 2026-12-20 (the known issues are public, ADR-074); 2026-12-18 (proposed; point 1 and 2 accepted by the owner, point 2 built, uncommitted) · class: append-only -->

# ADR-073 — What git ignores lives in folders git ignores whole

- **Status:** **proposed.** Points 1 and 2 accepted by the owner on 2026-12-18 ("We need to cleanly
  separate what is ignored from what isn't"); point 2 built the same day, uncommitted. Points 3 to
  5 are open.
- **Date:** 2026-12-18
- **Deciders:** owner + Claude Code
- **Builds on:** ADR-001 and ADR-007 (cpc is private, its gates run locally from the gitignored
  `tools/conventions/`), ADR-021 (which kept `scripts/conventions.toml` tracked at cpc's fixed
  path), ADR-029 (local-only working state), ADR-051 (the plans and reviews folders).
- **In one sentence:** private and tool-only files are today ignored one by one, inside public
  folders, so whether a file is public cannot be read from where it sits; put every such file
  under a folder ignored whole, and start with cpc's settings file.

**To decide** (each with a recommendation):

1. **The rule.** *Accepted (owner).* A file git ignores lives under a folder git ignores whole:
   `.claude/` (working state), `local/` (measurement material), `tools/conventions/` (cpc). No
   private file is ignored by name inside `docs/`, `scripts/`, `tests/` or `src/`. Two kinds stay
   outside the rule because every tool expects them where they are: build and cache output
   (`target/`, `__pycache__/`, `src-tauri/gen/`, ...) and `.env`.
2. **cpc's settings file, first.** *Accepted and built.* `scripts/conventions.toml` is read only
   by cpc and names cpc's private tickets, migrations and the owner's dated approvals. It is
   untracked and gitignored in place: cpc still finds it, a clone does not get it.
   `tests/unit/test_doc_sizes.py` skips its one comparison with the file when the file is absent.
   Its earlier versions stay in the public history; rewriting history is not proposed.
3. **Where the settings file finally lives.** *Recommended:* `tools/conventions/conventions.toml`,
   once cpc reads it there (asked of cpc on 2026-12-18; cpc hard-codes `scripts/` today, and its
   own doc says this one file cannot move). Until then it stays in `scripts/`, ignored by name:
   the one deliberate exception to point 1.
4. **The private working docs inside `docs/`.** *Recommended:* move them under `.claude/`
   through cpc's `[paths]` and `cpc-move`, which repoints the links: `docs/KNOWN_ISSUES.md`,
   `docs/FRICTION.md`, `docs/TICKETS.md`, `docs/ui-checklist.md`, `docs/plans/PLAN_*`,
   `docs/reviews/REVIEW_*`, `docs/archive/SESSION-*`, `docs/archive/local/`,
   `docs/archive/lab4tech/`, `docs/library.bib`. This reverses cpc 1.22's move of three of them
   into `docs/`, so it needs cpc's `[paths]` to hold every one; the plans and reviews folders'
   tracked READMEs would go with them or be dropped.
5. **The private eval set inside `tests/eval/`.** *Recommended:* move `cases.yaml`,
   `eval_set.json`, `qualitative_questions.md` and the three dated baselines to `local/eval/`,
   and have the eval runners take that path. It is the private library's question set, so it is
   the most important of the five to keep out of a public folder.

## Worked example: the settings file

On 2026-12-17 the push owner check was turned off in `scripts/conventions.toml`. The lines went to
GitHub with the commit: a cpc backlog id, the owner's name and the date of the approval. The same
file already held cpc ticket ids (T-139), migration file names and three dated approvals of token
budgets. None of it is read by anything a clone runs except one test comparing a number; all of
it describes a private tool. `.gitignore` already kept the cpc hook config
(`.pre-commit-config.cpc.yaml`) and the vendored gates out, so the settings were the one cpc file
left public, because cpc reads them from a fixed public path.

A clone after point 2: `scripts/` holds the runners only; `test_doc_sizes.py` reports one skip.
The developer's checkout: unchanged, every gate reads the file where it was.

## Context

Ignoring by name worked file by file, but it hides the boundary: `docs/` holds tracked ADRs and
untracked plans side by side, and only `.gitignore` says which is which. Each new private file
needs a new line, and a missing line publishes it. With every private file under a few folders
ignored whole, a new file is private or public by where it is created.

## Consequences

- One `.gitignore` line per folder instead of one per file; the by-name lines go as each move lands.
- cpc needs two things for the full rule (points 3 and 4): reading its settings from
  `tools/conventions/`, and `[paths]` for every working doc. Both are asked of cpc; the rule is
  general enough to belong in cpc's standard, proposed to it the same day.
- Links from tracked docs to moved private files still dangle in a clone, as ADR-029 accepts.

## Note 2026-12-20

Point 4 is answered for `docs/KNOWN_ISSUES.md`: it is public again rather than moved
([ADR-074](ADR-074-the-known-issues-are-public.md)). The other files of point 4 are still open.
