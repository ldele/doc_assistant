<!-- status: active · updated: 2026-12-17 · class: append-only -->

# DEVLOG — doc_assistant

Real-time development log. One entry per logical change.
Append only — never edit past entries.

Format: What changed | Why | Rejected alternatives | What it opens

> **This file keeps at most 20 entries** (`devlog_max_entries = 20` in `scripts/conventions.toml`,
> cpc rule 13b, user standard 2026-09-10; `tests/unit/test_doc_sizes.py` pins the same number).
> Past 20, one batch cuts it to the newest 10 (`devlog_rotate_to`, cpc 1.12.0, since 2026-09-29).
> Rotate with `python tools/conventions/rungate.py rotate --root . --file devlog --write` (the shim —
> calling `tools/conventions/cpc/rotate.py` directly fails under `.venv`; corrected 2026-09-16) — it moves the
> oldest entries **verbatim** into the highest-numbered archive, or starts the next one when that is
> past `archive_max_tokens`, and verifies the bytes; then update the range below by hand (cpc ticket
> T-003), and check a new archive's title (cpc 1.12.0 titles every new one "archive 001"). A day may
> be split across two files at the cut. Every archived heading is listed in
> [`docs/archive/DEVLOG-INDEX.md`](archive/DEVLOG-INDEX.md). Older entries, newest-first, unedited:
> **2026-12-04 (7) → 2026-12-07 (6)** in [`docs/archive/DEVLOG-archive-012.md`](archive/DEVLOG-archive-012.md)
> (rotated 2026-12-08: 11 entries) ·
> **2026-11-20 (3) → 2026-12-04 (6)** in [`docs/archive/DEVLOG-archive-011.md`](archive/DEVLOG-archive-011.md)
> (rotated 2026-11-27: 12 entries, 2026-11-30: 12 more, 2026-12-04: 11 more, and 2026-12-07: 11 more) ·
> **2026-11-05 (3) → 2026-11-20 (2)** in [`docs/archive/DEVLOG-archive-010.md`](archive/DEVLOG-archive-010.md)
> (rotated 2026-11-09: 11 entries, 2026-11-12: 11 more, 2026-11-16: 11 more, 2026-11-20: 11 more, and 2026-11-23: 11 more) ·
> **2026-10-24 → 2026-11-05 (2)** in [`docs/archive/DEVLOG-archive-009.md`](archive/DEVLOG-archive-009.md)
> (rotated 2026-10-31: 11 entries, 2026-11-02: 11 more, 2026-11-05: 11 more, and 2026-11-06: 11 more) ·
> **2026-09-30 (3) → 2026-10-22** in [`docs/archive/DEVLOG-archive-008.md`](archive/DEVLOG-archive-008.md)
> (rotated 2026-10-17: 11 entries, 2026-10-21: 11 more, and 2026-10-27: 11 more) ·
> **2026-09-07 → 2026-09-30 (2)** in [`docs/archive/DEVLOG-archive-007.md`](archive/DEVLOG-archive-007.md)
> (rotated 2026-09-30, the first batch: 11 entries, and 2026-10-09: 11 more) ·
> **2026-08-12 (1) → 2026-09-04 (2)** (the first 2026-09-02 and 2026-09-04 entries are unnumbered) in [`docs/archive/DEVLOG-archive-006.md`](archive/DEVLOG-archive-006.md)
> (rotated 2026-09-04, 2026-09-10, four times on 2026-09-16, on 2026-09-17, 2026-09-18, 2026-09-20, twice on 2026-09-21, twice on 2026-09-22 and on 2026-09-29) ·
> **2026-08-08 (1) → 2026-08-11 (4)** in [`docs/archive/DEVLOG-archive-005.md`](archive/DEVLOG-archive-005.md)
> (rotated 2026-08-30) ·
> **2026-08-05 → 2026-08-07** in [`docs/archive/DEVLOG-archive-004.md`](archive/DEVLOG-archive-004.md)
> (rotated 2026-08-28) · **2026-08-02 → 2026-08-03** in
> [`docs/archive/DEVLOG-archive-003.md`](archive/DEVLOG-archive-003.md) (rotated 2026-08-26 — this
> row was missing until 2026-08-28) · **2026-07-15 → 2026-08-01** in
> [`docs/archive/DEVLOG-archive-002.md`](archive/DEVLOG-archive-002.md)
> (rotated 2026-08-15) · **2026-05-21 → 2026-07-14** in
> [`docs/archive/DEVLOG-archive-001.md`](archive/DEVLOG-archive-001.md) (rotated 2026-07-21).
>
> **The 4,000-line cap in `tests/unit/test_doc_sizes.py` stays as the backstop** (an entry cap cannot
> see an entry that is itself an ADR in disguise). When either trips, rotate — **do not raise
> the cap.** The cap exists because this log reached 8,244 lines before anyone noticed: every entry
> is individually small and correct, so unbounded growth is invisible per commit.

---

## 2026-12-18 (3) — CI runs the jobs a push's paths need, and everything weekly

**What.** `.github/workflows/ci.yml` gains a `changes` job that reads the paths a push changed
(plain `git diff` against the previous commit) and gates the four jobs on them: Python on `src/`,
`apps/api/`, `tests/`, `scripts/`, `evals/` and the lock files; frontend on `apps/desktop/`; the
Rust audit on `src-tauri/`; Docker on what the image copies. A change under `.github/` runs all.
A push the Python job skips runs a new `docs` job instead: the two doc tests and the secret scan,
with only pytest and detect-secrets at `uv.lock`'s versions. A weekly run (Mondays) and a manual
one run everything, as do a new branch and a force push.

**Why.** Every push ran all four jobs, 4–6 minutes, a one-line doc change included (the owner:
"having CI running for all this is a bit weird"). The weekly run keeps what the always-on audits
gave: the Vite advisory was found by a Python-only commit's run.

**Rejected.** A workflow-wide `paths-ignore` for docs: it skips the doc tests and the secret scan,
which a document change can fail. A third-party path-filter action: one more thing to trust.

**Opens.** No branch rule requires a job by name today; one added later must name jobs that always
run (`changes`), or a skipped job blocks it.

## 2026-12-18 (2) — KNOWN_ISSUES's size cap reads the file where it is

**What.** `tests/unit/test_doc_sizes.py` caps `docs/KNOWN_ISSUES.md` at 1,800 lines; it named
`.claude/KNOWN_ISSUES.md`, where the file was before cpc 1.22 moved it.

**Why.** The old path made the cap skip as "not present" on the dev machine too, so it had not run
since the move. It passes today at 1,786 lines: the next resolved batch should rotate.

**Rejected.** Raising the cap for headroom.

**Opens.** None.

## 2026-12-18 — cpc's settings file is local-only (ADR-073)

**What.** `scripts/conventions.toml` is untracked and gitignored in place. ADR-073 (proposed;
points 1 and 2 accepted by the owner) sets the rule behind it: a file git ignores lives under a
folder git ignores whole. `test_doc_sizes.py` skips its comparison with the file when the file is
absent; `docs/local-only.md` and `scripts/CLAUDE.md` say where it went.

**Why.** The file is read only by cpc, which is private, and it named cpc's tickets, migrations
and the owner's dated approvals; the push owner check's lines of 2026-12-17 put one more on
GitHub. Every other cpc file was already ignored.

**Rejected.** Moving it into `tools/conventions/` today: cpc reads it only from `scripts/` (asked
of cpc on 2026-12-18). Rewriting history to remove the old versions.

**Opens.** ADR-073 points 3 to 5: the file's final place, the private working docs inside `docs/`,
the private eval set inside `tests/eval/`.

## 2026-12-17 (2) — Vite 6.4.6, for a critical advisory that turned CI red

**What.** `apps/desktop/package-lock.json` moves `vite` from 6.4.5 to 6.4.6 (`npm audit fix`,
inside `package.json`'s `^6.0.0`; no other package moved). GHSA-p4f5-76q4-ffq7, critical: a
development server exposed to the network permits remote code execution, in 4.0.0 to 6.4.5.

**Why.** CI's `npm audit --audit-level=high` failed on `fc35505`, whose own change is Python only:
the advisory was published after `4c02272`'s green run.

**Rejected.** Vite 7: a major version for a fix the 6 line carries.

**Opens.** None in the app: the installed build serves built files, never Vite's server, so only
a machine running `npm run dev` with the server exposed was open.

## 2026-12-17 — U01's DOI rejoined across its line break; DOIs scored

**What.** `metadata_extractor._extract_doi` takes the whole text and, when a DOI ends at a dot
followed by a break read as a space (`10.1371/journal. pone.0359542`), joins the two halves if
the document prints the joined DOI unbroken elsewhere. Three unit tests from U01's real shape: the
join, a cut DOI with no whole copy left cut, a whole DOI followed by a sentence left alone. The
`metadata-and-warnings` measure gains a DOI tally against `evals/ingestion/truth/metadata/dois.yaml`
(OpenAlex's DOI for the 52 public papers, from the cached records; colbert's printed SIGIR DOI as
its other version). A fresh index at `4c02272` plus this change: 13 of 13 read DOIs right (was
12 and U01 cut), 39 blank; titles, authors, years and warnings unchanged.

**Why.** The 0.9.0 plan's *The DOI cut short (small)*: U01 stored `10.1371/journal`.

**Rejected.** Joining whatever follows the dot: `10.1038/nrn3901. The authors` would become
`nrn3901.The`. Widening the pattern to take spaces: the same fault, everywhere.

**Opens.** A DOI that wraps and is printed nowhere else stays cut. 39 papers print no DOI in the
first 3,000 characters; reading one further in is not this change. The reference-list reader
(`ingest/citations.py`) has its own DOI pattern; whether its entries wrap the same way was not
checked. The new tests fail on `HEAD`'s reader (U01's shape gives `10.1371/journal`).

## 2026-12-16 — cpc re-vendored at `a697f61`; a feature file for every screen

**What.** `tools/conventions/` holds cpc `1.30.0+14.ga697f61`, re-vendored with `python -B` from
cpc's checkout (`c0fef3b` before). `.gitattributes` gains the two `merge=union` lines and
`.claude/.gitignore` `worktrees/`, which `cpc-drift` named; `* text=auto eol=lf` stays out, its
reason beside the stamp. The feature files' and the glossary's `updated:` dates moved to the day
they were committed (rule 12). FEATURE-004 to 026 written, one per user-facing capability the
concept map and the screens table list; each test they cite was checked to exist. Gates exit 0
after; `cpc-verdict-diff --base c0fef3b` +0/−0.

**Why.** cpc's second round: check four fixes from the first trial, and cover the app with
feature files.

**Rejected.** A file for what only a `scripts/` runner reaches (wiki, BibTeX, the demo corpus,
the gap and `is_a` proposers) or no person uses in the app (the eval harness, the CLI). Figures
measured on the private library, left out of these public files.

Then, at the owner's ask: files renamed verb-first (`FEATURE-NNN-<verb>-<object>`), tagged by
roadmap area, indexed in `docs/features/README.md` with the naming rule and the selection steps;
`[features] linked_from` names the index, so rule 24b holds it complete.

**Opens.** 31 Surface rows are uncertain and 25 name no test.

## 2026-12-15 — cpc re-vendored at master `c0fef3b`, before the 2.0.0 tag; three feature files

**What.** `tools/conventions/` holds cpc `1.30.0+8.gc0fef3b` (1.29.1 before), from a worktree of
cpc master, `cpc-init --root .`; nothing laid. A trial the owner approved; re-vendor from the
`v2.0.0` tag once cut. Done per the migration notes: digest regenerated; `## When it applies` in
`GLOSSARY.md` and the north star; `AGENTS.md` names `tools/conventions/standard/CONVENTIONS.md`
(in an existing line: the note's sentence put the entry context over its 9,000-token cap);
`cpc-template: 2.0.0` stamps in five laid files. `--add feature` laid the template; FEATURE-001
to 003 written from it. Gates exit 0 before and after; `cpc-verdict-diff --base v1.29.1` +0/−0.

**Why.** cpc asked for one real project on the new drop before cutting 2.0.0.

`[features] check` is on (the owner, same day), `linked_from` empty.

**Rejected.** Merging template differences before stamping, the 14 laid settings, the pre-push
hook: the owner's choices.

**Opens.** The stamps hide the five files' differences from `cpc-drift` until a template moves.


**What.** `ingest/cache.py` `_stable_repr` writes a set with its elements sorted, also inside a
tuple or a list (`_holds_a_set`, `_ordered_repr`). Two tests in
`tests/unit/test_extraction_cache_fingerprint.py`, both failing without it.

**Why.** Rerunning ADR-067's fingerprint simulation, two unchanged processes disagreed on
`.docx`, `.epub`, `.htm`, `.html` and `.odt`. Three frozensets of strings added with 0.8.1
(`_DOCX_SKIP`, `_ODT_SKIP`, `_NOTE_ROLES`) were hashed by their `repr()`, whose order follows
the process's hash seed, so those formats' caches read stale at every start. After the fix, all
ten digests are equal under hash seeds 0, 1 and 2, and the five that were stable are unchanged.
The simulation itself still gives the ADR's result: the move changes `.pdf` and the whole-module
digest, 2 of 10.

**Rejected.** Sorting inside every `repr()` the fingerprint takes: it would rewrite values that
are stable today and re-read every PDF once for nothing. A two-process test in the suite: 17 s a
process for the `ingest` import; the order is forced in one process instead (0 and 8 share a
slot in a small set). Turning the three constants into tuples: the next set would bring it back.

**Opens.** The five formats are read once more after this. Not verified: whether the installed
build randomises hashes, so whether 0.8.1 and 0.8.2 users saw it. A constant of another
unordered type would need its own branch.

## 2026-12-12 (7) — 0.8.2's chat and stage records

**What.** `tests/eval/baselines/release_0.8.2_chat_2026-12-12.md`: the five chat families, two
local models, three trials, from a fresh clone of `4bc6074`, paired per case against 0.8.1's
runs in one store. A `## 0.8.2` section in `stage_profile_public_2026-11-24.md`.
`evals/retrieval-and-answers.md` § The chat benchmark carries the new figures.

**Why.** The runbook records both for every release, so the next one has a point to measure
against. 0.8.2 changes nothing on the answer path and builds the same index (same digest), so
the run also shows how far two runs of the same code differ.

**Rejected.** Carrying 0.8.1's figures over as "unchanged by construction": cheaper, but the
runbook asks for a run, and a carried figure would hide a packaging or lock-file effect.
Leaving out the one *measured drop* (qwen's citation coverage on conversations, interval ending
at -0.001) because no code change explains it: it is reported as the rule words it.

**Opens.** Whether that drop stays at the next release's pairing. The papers were copied from
an earlier public home and checked against the manifest, not downloaded again.

## 2026-12-12 (6) — Version 0.8.2

**What.** The nine version strings read 0.8.2 (three of them re-locked by uv, npm and cargo).
`CHANGELOG.md` gets a dated `[0.8.2]` section with a lead, an *Install* note and *Known limits*.
`docs/security.md` §2 names the window's new command, `open_release_page` (KI-105).

**Why.** The owner asked to start 0.8.2 once the 0.8.1 walk's five findings were fixed.

**Rejected.** An *Install* note about documents listed as *changed*: nothing under `extractors`
or the cache changed since v0.8.1, so no stored document goes out of date.

**Opens.** The build from this commit, the clean-machine gate, the upgrade from 0.8.1, and the
runbook's chat-quality and stage records for the release.

## 2026-12-12 (5) — The window says passages for a document's count everywhere

**What.** The Library grid and list (`DocumentGrid.svelte`), the document page's block header
(`Chunks.svelte`: *N passages recorded at ingest*) and the *Remove from library* sentence
(`deletetarget.ts`) print a document's passage count as *passages*. The status bar, Settings'
*Corpus* and the document page's block name keep *chunks*: they show what the index stores.

**Why.** `GLOSSARY.md` U-010, added the same day; these three were the places KI-111 listed as
still against it.

**Rejected.** Renaming the document page's *Chunks* block: it lists blocks and chunks as stored.

**Opens.** Nothing. Not seen in an installed build: the 0.8.2 walk.

## 2026-12-12 (4) — A title's displaced hyphen goes back; the glossary pins passage and chunk

**What.** KI-110: `_restore_displaced_hyphen` (`metadata_extractor.py`) puts a title's hyphen
back when its heading opened with a dash, the title holds none, and the document's text
hyphenates exactly one pair of the title's neighbouring words. Measured on cached text before
and after: 1 of the 52 public papers and 2 of the library's documents change, and no other
title moves. `GLOSSARY.md` U-010 pins *passage* (a document's count) against *block* and *chunk*
(what the search index stores).

**Why.** KI-110 from the 0.8.1 walk; the owner asked for the glossary entry after KI-111 moved
one word without a rule behind it.

**Rejected.** Keeping the dash where the extractor put it: it reads as a list glyph. Joining
the first pair found: with two candidates the text does not say which the title meant. Naming
the chunk word as forbidden in U-010: the vocabulary gate reads that as every use, 1,000
warnings, where only one sense is ruled out.

**Opens.** A title already stored is kept (ADR-013): the two documents need *Edit metadata*.
Against U-010 still: the Library grid's and list's *N chunks* and the document page's *Chunks N
recorded at ingest* (noted in KI-111).

## 2026-12-12 (3) — The speed estimate counts documents read into passages; 0.8.2 checklist rows

**What.** KI-109: the ingest loop times and counts a document toward the run's seconds per
document only when it was read into passages (`measures_speed`, `ingest/estimate.py`; the loop
in `ingest/__init__.py`), so a run of scans with no text records nothing and the last
measurement stays. `docs/release-ux-checklist.md` gains the 0.8.2 rows: a run counts each file
once (KI-107 to KI-109), records answers say *passages* (KI-111), the release-page button and
General while the engine starts (KI-105, KI-106).

**Why.** The owner asked for both on 2026-12-12. The release preflight fails on a checklist with
no commit since the last tag.

**Rejected.** Rounding a tiny figure up in the window: it would dress a figure that measured
nothing. Counting the scan's own time: it reads from the cache in milliseconds.

**Opens.** The test covers the rule and the record, not the loop's call of it. A figure of 0.0 s
stored by 0.8.1 stays until the next run that reads a document.

## 2026-12-12 (2) — A run counts each file once; a failed file's path as typed; records answers say passages

**What.** KI-107: the status bar's finished line takes its *new* count from the run's per-file
counts, as it already did for *failed* (`addedCount`, `apps/desktop/src/lib/core/ingest.ts`), and
the run's message is built from the same counts (`apps/api/services.py`). KI-108: `short_reason`
(`ingest/run.py`) halves the backslashes of a quoted stretch when every run of them is doubled.
KI-111: the records answers and `/library` say *passages* for the sum of the documents' passage
counts (`query_router.py`, `commands.py`), and *how many passages* is recognised. One test per
fix; the engine test fails without the change.

**Why.** Found by the 0.8.1 walk on 2026-12-12; the owner asked for the three in 0.8.2.

**Rejected.** Changing the run's tally so a document with no passages is an error: its row
exists, the tally is what the CLI prints, and `outcome_of` documents the split. Undoubling every
backslash pair in a reason: a share's path as typed starts with a pair.

**Opens.** KI-109 is not touched: the *0.0 s per document* estimate reads the tally and the
run's time, so a retry of scans still gives it. KI-110 (a title's lost hyphen) waits for a count.
Not seen in an installed build: the 0.8.2 walk.

## 2026-12-12 (1) — cpc re-vendored at 1.29.1

**What.** `tools/conventions/` now holds cpc 1.29.1, re-vendored from a worktree of the `v1.29.1`
tag with `cpc-init --root .` and no `--profile` (1.28.0 before, 2026-12-08). Nothing was laid.
`docs_check --strict`, `integrity_check` and `init_check --profile standard` exit 0 before and
after; `cpc-verdict-diff --base v1.28.0` shows +0 and -0, and one new NOTE (the largest module
`CLAUDE.md`, `apps/desktop/CLAUDE.md`, about 896 tokens). `.claude/DIGEST.md` was already current.

**Why.** 1.29.0 and 1.29.1 were released on 2026-12-10; the owner asked for the update.

**Rejected.** Taking the template changes (`docs/BACKLOG.md`, `## Tracks` in the roadmap, a
`readme` row in the review ledger): a laid file never updates, and each is the owner's choice.

**Opens.** The 1.29.0 migration's one step for this project: `cpc-drift` lists 12 documents with
no `template:` stamp, each to be stamped with the oldest release its template surely follows.
Not done here, because a stamp later than the truth hides template changes.

## 2026-12-11 (2) — The release-page button opens the browser; General says what waits for the engine

**What.** KI-105: *Open the release page* was a plain link, which opens nothing in the Tauri window.
It is now a button calling the app's own command `open_release_page` (`src-tauri/src/lib.rs`),
which opens the address only when it is one of this repository's release pages and the
latest-release page otherwise (`release_page`, two Rust tests). KI-106: Settings › General shows
the app's version from the shell before the engine answers (`appVersion`, `updates.ts`
`noStatusYet`, three tests), draws the automatic-check switch disabled rather than off, and
disables *Check now* and *Export all conversations* while the engine is starting, with hover text
saying so.

**Why.** Both found by the owner on the published 0.8.1. A switch drawn off while it may be on is
the guessed state ADR-044 rules out; the link worked in the dev build, in a browser, so no check
had seen it fail.

**Rejected.** Tauri's opener plugin, planned in KI-105: it adds a crate and a window permission,
where a command of the app's own adds neither (the `open` crate was already in the lock through the
shell plugin) and holds the allowed address in Rust. Disabling the two buttons whenever the engine
is not *ready*: an engine that died after starting would then keep the last "up to date" on screen
with no way to replace it, the fault KI-100 closed; they wait only while it is *starting*.

**Opens.** Pressing the button in an installed build (the 0.8.2 build and walk). The engine's own
sentence for a home that has never checked, *Couldn't check for updates / not checked yet*, reads
as a failure where nothing failed.

## 2026-12-11 (1) — 0.8.1's chat baseline and stage benchmark

**What.** The release's two measured gates (`docs/RELEASE.md` §3), run from a fresh clone of
`d0f58af` on local Ollama: `tests/eval/baselines/release_0.8.1_chat_2026-12-11.md`, paired per
case against 0.8.0's, and § 0.8.1 appended to `stage_profile_public_2026-11-24.md`.
`evals/retrieval-and-answers.md` § The chat benchmark now shows 0.8.1.

**Why.** No chat score dropped beyond its interval in either column; two rose. One case moved on
a check that counts every trial: llama answered `absent_rubisco_calvin_cycle` from its own
knowledge in 2 of 3 trials, named in the record. No stage is over twice its reference; the
rerank step rose 1.47x, where ADR-069 lengthened what the cross-encoder scores. The index digest
moved with the same 28 files, because a document's hash is taken over its extracted text.

**Rejected.** Re-running `run_eval` with `--paired-baseline` to get the comparison: the two
releases' trials sit in two stores, so the groups were read from each and passed to
`compare_groups` once, the same arithmetic without another hour of model calls.

**Opens.** `--paired-baseline` cannot name runs in another store; each release so far has needed
the comparison across two. The `absent` `no_invention` check counts a refusal that names the
benchmark ("do not mention the GLUE benchmark") as an invention.

## 2026-12-10 (5) — Every PDF reads again on a machine without Tesseract

**What.** `extractors.tesseract_data()` asks PyMuPDF for Tesseract's language folder once per
process and treats its `RuntimeError` as "not installed"; `_ocr_options` and the OCR tests' skip
condition use it. New test: a digital PDF read with the lookup raising, as it does without
Tesseract.

**Why.** `pymupdf.get_tessdata` never returns None: without Tesseract it raises. `f1340b9` tested
it for None, so on a machine without Tesseract every PDF failed with "No tessdata specified and
Tesseract is not installed". 0.8.1's second clean-machine run (the engine starting now) had all
three seeded papers fail to index. This box has Tesseract and the unit test faked the call with
`lambda: None`, so nothing local saw it. CI did: the skip condition raised while the file loaded,
and CI has been red on that since `f1340b9`, three pushes, unread. With the fix, HEAD's reader
fails on a public paper with the lookup faked absent and the fixed one reads it; the three RG-012
papers read the same with and without Tesseract, except two image pages OCR fills when present.
The cache drops two shell commands per PDF.

**Rejected.** Calling the lookup per PDF, as before: installing Tesseract while the app runs
would take effect without a restart, at two shell starts for every document of a large library.

**Opens.** A rebuild and RG-012 again. Preflight does not read CI's state; a red CI reached the
release build unnoticed.

## 2026-12-10 (4) — The frozen engine carries the VC++ runtime part torch 2.14 needs

**What.** `scripts/doc_assistant_api.spec` bundles `vcruntime140_threads.dll` from System32 beside
the rest of the Visual C++ runtime, and stops the freeze if the build box lacks it. A new
`scripts/pe_imports.py` reads each bundled binary's import table and names any DLL neither bundled
nor part of Windows (System32 without the VC++ runtime); `build_sidecar` runs it after the freeze
and preflight's `backend_contents` fails on it. Six tests on PE files built in the test.

**Why.** 0.8.1's RG-012 run (built from `45cc823`): installed in 55 s, then no `/api/health` in
600 s. Started by hand in the sandbox, the engine died at import with `WinError 126` on
`torch\lib\shm.dll`: torch 2.14.1's `torch_cpu.dll` imports `VCRUNTIME140_THREADS.dll`, which
this box has from a redistributable and a clean Windows does not; torch 2.12 (0.8.0) did not
import it. The same engine started in seconds on this box. A scan of all 406 binaries found that
DLL and nothing else.

**Rejected.** Torch back to 2.12: it was raised on 2026-11-28 to clear pip-audit advisories.
Installing the VC++ redistributable from the installer: a second installer with its own prompts
and admin rights, for one 38 KB file the runtime allows to be shipped beside the app.

**Opens.** A rebuild from the fix's commit and RG-012 again. The scan approximates a clean
Windows by this box's System32 minus the VC++ runtime; another vendor's DLL installed system-wide
would still pass it.

## 2026-12-10 (3) — A body line opening with `#` stays text

**What.** `extractors._escape_body_hashes` escapes the `#` mark (`\#`) that opens a line of a
document's own text, in every reader but Markdown's: HTML and EPUB (each text node, before the
reader writes its headings), DOCX and ODT (each paragraph, and DOCX's non-grid table cells), RTF,
and plain text, which now has its own entry `extract_plain_text` (`.md` keeps `extract_text`, so
its cache fingerprint does not move). One test per reader; each fails with the escape off.

**Why.** Plan 0.8.1 session 5, owner's decision 3 (option 1). The passage splitter cuts a section
on any line opening with one to six `#` and a space; a reader that writes its own headings meets
one only as text. `text-formats`: the genomics manuscript's heading precision 0.94 → 1.00 (four
R comment lines) and *Wealth of Nations* 0.95 → 0.97 (a transcriber's `# PRICES OF WHEAT`); five
false headings gone, every other column of every file unchanged.

**Rejected.** The PDF reader: its page text is markdown already, so telling its own heading mark
from a printed `#` needs a check against the page's raw text, a riskier change to the reader every
PDF goes through: left for 0.9.0 by the owner. Escaping only the text nodes
that open a line in HTML: a node comes to open one once inline tags are unwrapped, so every node
is escaped; a stray mid-line backslash costs less than a false heading.

**Opens.** The PDF case (0.9.0). RTF and plain text are covered by unit tests only: the set has
no file of either format (`text-formats.md`, next step 5).

## 2026-12-10 (2) — A table is no longer cut at its header rule

**What.** Two changes in `ingest/table_rules.py`. (1) Two rules of one width stop being one table
when running text lies between them; `_prose_ends_stretch` now forgives a single wide line whose
nearest neighbours (past one-cell fragments, between the same two rules) are rows: a table's own
long label among its body rows. (2) `_open_foot`, for a table with no foot rule whose rows run
straight into running text, kept nothing; when every row so far splits into as many cells as the
heads and holds a figure after its first cell (`_FIGURE`), the box now ends at the last row, unless
a rule across the box lies among those rows. Three tests from made pages.

**Why.** Plan 0.8.1 session 4, `pdf-tables.md` next step 1. U09's Table 1 was boxed as its header
only: one long label among its rows ended the table at the header rule. U08's Tables 7 and 9 have
no foot rule and a note straight under their rows. Against `5ef6ae4`'s run: U09 221 → 305 of 307
XML cells, U08 518 → 588 of 638; XML cell recall 0.92 → 0.95, precision 0.94 → 0.95; pieces,
the 15 grids (387 of 391) and the quick subset unchanged; 2 extra boxes (U08's two tables each
come in two pieces). Checked on the owner's library too: one PDF's tables change.

**Rejected.** A share of running-text lines (half or more ends the table): rules are grouped
greedily, so a later rule sees a stretch running across other rules, and another table's rows
outvoted a note (V05 and U08 merged). Any row above and any row below a wide line: a paragraph
with one gapped line (an equation number) passed, losing a table under a page rule. Rows of
words in the open foot: a table of example passages starts the same way and runs on as text.

**Opens.** A long table whose cells wrap on every line can now be joined whole and then read as
one column and dropped; its 4-row fragment was kept before (`pdf-tables.md`, What could improve).
Joining the two pieces of U08's tables is the existing *join two boxes* item. Private eval not
run: no case expects the one library document that changes.
