<!-- status: active · updated: 2026-12-22 · class: living -->

# Local-only working docs

Some files this repo's documents link to are **deliberately not in the repo**. They are working state
addressed to whoever is building the project, not part of its public record. The decision and its
trade-offs (including this one — dangling links) are recorded in
[ADR-029](decisions/ADR-029-local-only-working-state.md).

| Path | What it is |
|---|---|
| `.claude/CONTEXT.md` | Canonical facts: stack, locked settings, provider config, phase map, open questions. `AGENTS.md` carries the digest a reader needs. |
| `.claude/KNOWN_ISSUES-private.md` | Private evidence behind some known issues, under the same numbers: figures and document names from a private library. The issues themselves are public in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) since 2026-12-20 ([ADR-074](decisions/ADR-074-the-known-issues-are-public.md)). |
| `docs/FRICTION.md` | One line the first time a tool or a rule got in the way. In `docs/` since cpc 1.22, and gitignored by name. |
| `docs/TICKETS.md` | The ticket ledger (the `T-nnn` references): what the owner or another project reported, and the answer each is owed. Gitignored by name since 2026-11-13; a public report is a GitHub issue. T-001 and T-002 remain in the history before that date. |
| `.claude/RIGOR_TODO.md` | Deferred-rigor tracker — validation debt on work believed correct (the `RG-nn` references). |
| `.claude/SESSION.md` | The cross-session handoff baton (always local — per-machine by nature). |
| `docs/archive/SESSION-archive-<NNN>.md` | Older baton entries, rotated verbatim out of `.claude/SESSION.md` (local, like the baton). ROADMAP rows cite them as "baton YYYY-MM-DD". |
| `.claude/REVIEWS.md` | The review ledger — when each aspect (docs · backend · frontend · tests · conventions · UX · security) was last reviewed as a whole, and what each pass did not cover. |
| `.claude/NORTH_STAR.md` | Audience and register for the project's writing (the conventions standard's prose contract — not this repo's ADR-035). Laid as an unfilled template on 2026-08-22; ROADMAP row 89 decides whether it is filled or removed. |
| `.claude/ui-checklist-archive-001.md` | The UI checklist frozen verbatim on 2026-08-11 — the source text several ROADMAP rows cite (§2 verification debt, §3 backlog). |
| `docs/plans/PLAN_<date>_*.md` | Dated planning docs for a work track (folder since ADR-051; the folder's README is tracked). |
| `docs/reviews/REVIEW_<date>_*.md` | Internal review reports (folder since ADR-051; the folder's README is tracked). |
| `docs/ui-checklist.md` | The per-feature UI review gate (its queue moved into `docs/ROADMAP.md` on 2026-09-10). |
| `docs/ui-conventions.md` | The rules the interface follows, each with its place in the code, its check and whether the app follows it yet. What a reader needs is public: [ADR-063](decisions/ADR-063-a-buttons-look-says-what-it-does.md), `GLOSSARY.md` and `apps/desktop/src/ui-rules.test.ts`. |
| `docs/archive/local/` | Closed PLAN_/REVIEW_ docs and rotated narrative from `.claude/CONTEXT.md` / `RIGOR_TODO.md` — archived, still local-only. |
| `docs/archive/local/REVIEW_2026-09-07_crossover-daily-learn.md` | Archived 2026-11-02. A cross-project review (Daily Learn ↔ doc_assistant) whose §3 feeds ROADMAP rows 52–54. |
| `scripts/conventions.toml` | cpc's settings: budgets, gate options, keypoint checklists. Read only by cpc, gitignored since 2026-12-18 ([ADR-073](decisions/ADR-073-ignored-files-live-in-ignored-folders.md)); earlier versions remain in the history. |
| `local/` | Measurement material, gitignored since 2026-12-05: the public test corpus with its truth files and scorers (`local/public-corpus/`, formerly `C:/Projects/public-corpus`), scratch data homes from measurement and check runs (`local/homes/`), run stores (`local/runs/`), a shipped build kept for the next upgrade test (`local/releases/`) and closed side experiments (`local/archive/`). Older ADRs, baselines and DEVLOG entries name the earlier `C:/Projects/<name>` paths. The documents are downloaded for local measurement only and never re-hosted. |
| `docs/archive/lab4tech/` | The retired second machine's baton history (49 rotated archives + its final baton), rescued from its backup 2026-07-25. Per-machine session history — and the only record of the 2026-07-23/24 taxonomy + UI sessions. |

**What *is* the public record:** [`README.md`](../README.md) ·
[`docs/decisions.md`](decisions.md) (the ADR index) · [`docs/specs/`](specs/) ·
[`docs/DEVLOG.md`](DEVLOG.md) · [`docs/ROADMAP.md`](ROADMAP.md) ·
[`docs/architecture.md`](architecture.md) · [`docs/KNOWN_ISSUES.md`](KNOWN_ISSUES.md) ·
[`GLOSSARY.md`](../GLOSSARY.md).

A `KI-nn` is in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md). An `RG-nn` citation you cannot resolve from a
clone is one of these files, not a missing document. Where such an item is load-bearing for a decision, the ADR that cites it states the claim
it rests on in full.
