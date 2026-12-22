<!-- status: archived · updated: 2026-12-08 · class: append-only -->

# DEVLOG — archive 012 (2026-12-04 (7) → 2026-12-07 (6))

Rotated DEVLOG entries — moved here from `docs/DEVLOG.md` once it held more than 20, **verbatim** per cpc ADR-023 rule 13b and cpc ADR-053. Newest entry on top. Append-only; never edited.

## 2026-12-20 (7) — The search model loads while the question is typed

**What changed:** when the question box goes from empty to not empty, the window sends
`POST /api/chat/prepare` (`useSearchReady`), and `ChatController.prepare_search` starts loading the
reranker on a thread. The route answers at once. The pipeline loads it under a lock, so a question sent
before the load ends waits for that load instead of starting a second one. It is asked once a question
and the engine decides: nothing is loaded for an empty library, or when it is in memory. That also covers
the load after an indexing, which builds a new pipeline. A load that fails is logged, and the question
tries again and reports it.

**Why:** the reranker was left out of launch to save 4.4 s, so the first question paid for it (interface
review, 2026-12-20). In fresh engines on the processor, from sent to found: 8.96 s before, 5.82 s when
typing took 6 s (median of 8 each), no gain when it took 1 s. Launch is unchanged and the passages and
scores are identical. In the window, one load for the first question and none for the second.

**Rejected:** loading after launch, in the background: every launch would pay 506 MB and some seconds of
processor for a session that may only read the library. Loading when the box is focused: the app
focuses it itself, as on *New chat*, with no question in view.

**Opens:** the rest of the wait is scoring, slowed by padding (`docs/performance.md`, per turn). Smaller
batches gain about a fifth with the same order, and change the recorded scores in the seventh decimal.

## 2026-12-20 (6) — An answer can be stopped, and the question box stays open

**What changed:** *Send* becomes *Stop* while an answer is written. `POST /api/chat/stop` sets the turn's
`StopSignal`; `stream_answer(stop=…)` then reads the model's stream as an async task
(`answer/stopping.py`) and the stop cancels it, which closes the connection. Without a signal (the eval
harness, the scripts) the stream is read as before. The words written by then are recorded with their
sources, `answer_records.stopped` set, tokens unknown, claims and reviewer skipped; the chat, a reopened
chat, exports and the read surface say *stopped*. Before the first word nothing is recorded. In the
window, `lib/chat/turn.ts` holds a turn's rules, the box is never disabled, and `App.svelte` keeps the
running turn so that the next question waits for a stopped one to end in the engine.

**Why:** from Enter to the end of the check the box was locked, 16.1 s for a 260-word answer at the
scripted pace (interface review, 2026-12-20), and an answer going the wrong way could not be stopped.
What a stopped answer keeps is the user's decision, in `docs/specs/chat-interface-pass.md` § Stop.
With a scripted engine the turn ends on screen 2 to 4 ms after the press, with no further word, and a key
typed during an answer takes 1.0 ms at most. With `llama3.1:8b` on the 28 public papers, the model server logged the
call cancelled 57 ms after a stop at word 50, and 0.8 s after one before the first word. The same prompt
gives the same text with and without a signal. Checked at 1400 px light and 375 px dark.

**Rejected:** a flag read between two words, which leaves a local model working through its passages until
its first word. Closing the stream on the window's side only: the engine ran on, and billed. Queueing a
question sent during an answer: it may no longer be the right one once the answer is read.

**Opens:** a compatible server (ADR-060) stops at its next word, not before its first one. A rewrite or a
search under way ends before the engine takes the next question.

## 2026-12-20 (5) — A turn says what it is doing

**What changed:** `Step` carries a `phase` (`reading`, `searching`, `found`, `checking`), the number of
documents in the chat's folders, and, for `found`, the documents the passages come from, sent once the
passages that do not fit the model's window are gone, so the list matches the sources. `reading` is now
sent before a follow-up's rewrite, not after it. `checking` is new: it goes out after the last word,
before the claims are checked and the reviewer may run. The wire model is `StepPayload`; the words are
`lib/chat/steps.ts`'s, and `TurnProgress.svelte` shows them under the question with the documents found,
until the first word and again after the last one. The composer's turning ring moved to `shared.css`.

**Why:** the engine sent "Found N relevant passages" and the window ignored it, so the longest wait in
the app showed a blinking cursor (interface review, 2026-12-20). Nothing arrives sooner. One run on the
28 public papers with a local model (`llama3.1:8b`, not yet loaded): the first word came at 36.0 s and
the documents found at 6.6 s. With a scripted engine the line changed within 10 ms of each step being
sent. Checked at 1400 and 375 px, light and dark, plus a failed turn, a records answer, nothing found and
a step without a phase, at 640 px.

**Rejected:** showing the engine's own `status` text, which puts the reader's words in the backend and
cannot name the documents as the Library does. A progress bar: no step knows how long it will take.

## 2026-12-20 (4) — The Library and the chats keep the reader's place

**What changed:** `lib/shell/places.ts` remembers, for the session, how far each list was scrolled: one
Library folder in one layout and order, or one chat. `use:keepPlace` puts a list back there, and waits
for content that arrives late (the Summary). On the way back from a document, `Library.svelte` moves the
focus to the tile it was opened from and marks it for 1.6 s; the focus stays put when the reader pressed
the top bar or the folder list. A past chat opens at its latest question, or at the very top when it has
one. The live chat still follows a streaming answer, and no longer scrolls a past chat that is on screen
meanwhile. The start screen is read from its top: the old autoscroll opened it part-way down in a small
window.

**Why:** a tab change takes the whole screen down, so every list came back at its top, with the focus on
nothing (interface review, 2026-12-20). Checked in the built app with a script, over the demo library
(28 public papers) and 2,000 made-up documents, at 1400, 640 and 375 px, light and dark: each list came
back to the pixel (571 px in the grid, 131 px in a chat; both were 0 before).

**Rejected:** keeping all three screens mounted and hiding two, which keeps every place for free but
leaves their effects and, on a large library, thousands of tiles alive. Saving places across launches: a
fresh start begins at the top, as with the open Chunks block.

**Opens:** a document's own page still opens at its top. ROADMAP 105 can take it.

## 2026-12-20 (3) — Every press answers at once (ADR-063, note of the day)

**What changed:** one rule in `app.css` tints every button while it is held (`--pressed`), so tabs, tiles
and rows have it too; a sixth check in `ui-rules.test.ts` keeps components from drawing their own. A past
chat's row is marked on the press. A line appears when the chat takes over 150 ms, and a failure is
shown with *Try again*; it used to reach only the developer console. When two chats are pressed in a
row, the last one wins: the slower answer used to (`lib/chat/opener.ts`). Dialogs close at once.

**Why:** four of five controls looked the same held as hovered, a slow chat showed nothing until it was
loaded, and closing Settings took 164 ms. Now all the controls tried differ while held (9 kinds, both
themes), the row is marked within 7 ms with 300 ms added to the request, and Settings is gone in 1 to
4 ms.

**Rejected:** a pressed look per role (`.btn-primary:active` and so on): most rows and tiles are plain
buttons with no role, and each would need its own rule.

**Opens:** nothing.

## 2026-12-20 (2) — Eight closed issues move to the archive (ADR-074 point 5)

**What changed:** KI-57, 65, 91, 92, 93, 105, 106 and 112 leave `docs/KNOWN_ISSUES.md` for
`docs/archive/KNOWN_ISSUES-resolved-002.md`, word for word. Each leaves a row in the index with the trap,
the fix that must stay and the test that guards it.

**Why:** the public file should show what is still open. All eight fixes are committed.

**Rejected:** moving KI-99 with them: its fix shipped, but an error at start still blanks the window.

**Opens:** KI-65 and KI-106 each keep one unfinished point, named in their rows.

## 2026-12-20 — The known issues are public (ADR-074)

**What changed:** `docs/KNOWN_ISSUES.md` is tracked again, at the same path, rewritten for a reader who
has only the repository. A private library's size, document names and subjects, local paths and one
network address are out; the original text of each changed section is kept locally. Entries that still
said "uncommitted" name their commit and release. `tests/unit/repo/test_known_issues.py` fails when a
tracked file names a `KI-nn` with no entry, or when the file holds a personal path.

**Why:** 372 tracked files name a known issue, and 61 of the 111 issues they name had no full account in
a clone. Closed issues were already public, and each one risked carrying a private detail when it moved
to the archive.

**Rejected:** keeping it local; moving the issues to GitHub (the code says `KI-nn`, and a session reads
the file offline); a generated short list beside a private full file.

**Opens:** eight closed entries still in full move to archive 002 in a separate change. The test cannot
recognise a document name in a sentence, so a new entry is read before its commit. Older specs and
baselines still name the file's old place in `.claude/`.

## 2026-12-19 (5) — A text file is read in the encoding it was saved in

**What changed:** the HTML, Markdown, plain-text and RTF readers decode through
`extractors._decode_text`: byte order mark, then valid UTF-8, then the declared encoding, then
UTF-8 without stray bytes when most of it is valid, then Windows-1252. No new dependency.

**Why:** all four read UTF-8 and dropped every byte that was not. A Windows-1252 page lost its
accents, dashes and curly quotes with no warning, even when it declared its encoding; a UTF-16
file came out as garbage. The cleaning plan named it on 2026-12-05 and it was never measured,
because the 32 public files are all UTF-8.

**Measured:** the 32 files and the fixtures read the same, byte for byte. Eleven made-up files (UTF-8 with and
without a byte order mark, UTF-16, Windows-1252, Shift JIS) read right, where ten did not. The PDF, EPUB, DOCX and ODT fingerprints are unchanged.
HTML, Markdown, text and RTF documents are read again at the next indexing, which repairs the ones
already stored.

**Rejected:** a detection library (statistical guesses on short files, and a dependency).

**Opens:** a guessed encoding is not shown to the user; a warning in the extraction record would.

## 2026-12-19 (4) — The backend's modules live in packages (ADR-067)

**What changed:** 44 modules left the top of `src/doc_assistant/` for a package: the new `answer/`,
`integrity/`, `providers/`, `services/` and `checks/`, and the existing `ingest/`, `library/` and
`read_surface/`. The top keeps `config`, `logging_config`, `app_settings` and `chroma_read`. No old
path is kept alive. The tests follow in `tests/<tier>/<package>/`, with `api/` for the HTTP layer
and `repo/` for checks on the repository. Two guards hold it: `test_package_layout.py` and
`test_patch_targets.py`.

**Why:** a new module had no obvious place, and the next ingestion work adds several. The owner
accepted the ADR's eight choices today.

**Proved as a move only:** with docstrings and import paths set aside, the syntax tree of 520 Python
files is the same before and after, except the planned fingerprint fix and folder depths in tests.
All ten extraction fingerprints are unchanged, so no library re-reads a document. The packaged engine,
frozen from this tree, starts and indexes a PDF; the installer was not built.

**What went wrong on the way:** the rewrite also rewrote the fingerprint's fixed name, which would
have re-read every PDF, and it wrapped a string in a JSON fixture. The digest comparison and the
suite caught them. The fingerprint test now pins the name in a form no rename can touch.

**Rejected:** shims at the old paths, and exports from the new packages (ADR-067, choices 3 and 4).

**Opens:** the document on the extraction passes, and splitting the large `ingest/` modules (the
0.9.0 plan).

## 2026-12-19 (3) — A document's own statements fill its metadata, and check it

**What changed:** `src/doc_assistant/self_statements.py` reads what a document prints about itself
outside its title block: the DOI at the foot of the first page or on half the pages, the
version-of-record date, and the year and names in its citation or running line.
`metadata_extractor` uses them when the title block gives nothing or is overruled. Extraction record
version 8 keeps them, and three warnings (`year_disagrees`, `authors_disagree`, `doi_disagrees`)
name a stored value that differs, on the document page and in the Library summary. A value the user
typed is not checked, and nothing is changed by a warning.

**Measured** (52 public papers, one fresh index each side, same truth and scorer): first author
50 → 51, year 44 → 48, DOI 13 → 20, none wrong; titles and the other warnings unchanged. The three
warnings: no false alarm; every planted wrong value named on the papers that state the field (18, 11
and 9 of 52). On a larger private library every changed field was right and nothing else moved.

**Why a warning as well as a better reader:** indexing fills blanks and never replaces a value, so a
wrong value stored by an older version stays until *Re-run… > Metadata*.

**Rejected:** the year inside the DOI and a copyright line alone as evidence against a year (false
alarms: a DOI registered a year before the paper, arXiv version years, a template's line); a file-name check (the
52 files are named from the truth, so it cannot be scored); correcting a value by itself (the plan:
no source here outranks another).

**Found on the way:** the first version crashed on a text with no page markers (HTML, DOCX), which
neither PDF set could show; the unit tests did. The scorer could match no hyphenated family name.

**Opens:** 32 of the 52 have no DOI; the lookup by title needs its own ADR (the plan, the owner's).

## 2026-12-19 (2) — The engine answers first, and opens the library behind it

**What changed:** the port opens on `apps/api/start.py`, a small app that serves health, provider
setup, updates and the library check. One thread then loads the search stack, migrates the database
and opens the index, after which every request goes to `apps.api.main`. Health is a 503 that says
`starting` with its stage, or `repair` with the reason. A library that cannot be opened no longer
ends the engine. `guards.py` holds the host guard, CORS and launch token for both apps, and
`compatible_chat.py` keeps LangChain out of the provider setup's imports. The window shows the
stage and fills each page in when the library is open.

**Why:** choosing a model needs a settings file; searching needs torch and the vector store. Served
together, the quick part waited for the slow one (ADR-062, choice 8; ROADMAP 100).

**Measured:** first answer 2.1–4.7 s instead of 21–35 s, provider setup 4.7–7.5 s; the library opens
no sooner (`docs/performance.md`). Development engine, not the installed build.

**Rejected:** a 200 while opening (the release harness, the container check and the latency script
read a 200 as *ready to answer*); a second process (two ports and two tokens for one window).

**Opens:** the rest of ADR-062 (the shell's own screen and log, fault kinds, safe start, Repair),
and a run of the installed build.

## 2026-12-19 — Settings is a window, not a side drawer

**What changed:** Settings opens as a window over the app that moves, resizes and re-centres
(`Dialog` with `shape="window"`, `lib/shell/windowFrame.ts`), with a grouped rail of nine pages and
a search that opens a setting by what it does (`lib/settings/sections.ts`). *Storage* and *Updates*
are new pages, *Letter spacing* left *Documents*, and `ProviderAndModel.svelte` went into
`ProviderSetup.svelte`. The documents folder is called that, and the open library has its own page
(KI-87, in part). Three states that misled are fixed: a provider that has not been checked no longer
gets a green tick, updates not yet checked no longer read as a failed check, and the Chat tab no
longer flashes *Two steps to get started* while the engine starts.

**Why:** the owner asked for it: the drawer was hard to use and tied to the side of the window.

**Verified** in the browser preview over a scratch library: every page, search, drag, resize, close,
light, dark, 700 and 375 px, while the library opens and with one that cannot open. Not driven in
the installed window.

**Opens:** KI-87's folder picker; the wireframe for Settings was not redrawn.

## 2026-12-18 (4) — cpc re-vendored from the v2.0.0 tag

**What changed:** `tools/conventions/` re-vendored from cpc's `v2.0.0` tag (`317a3a2`), by
`cpc-init --root .` from a clone at the tag, with `python -B`: 1.30.0+14.ga697f61 → 2.0.0, 111
modules, nothing laid. `_VERSION` reads `2.0.0`. `cpc-generate --write` refreshed the digest. The
version lines in `.claude/CONTEXT.md` and the `scripts/conventions.toml` header now name the tag.
No module is listed under `[vendor] patched`, so nothing was re-applied.

**Why:** the 2.0.0 cut was tagged; this checkout had held a pre-2.0.0 master drop since
2026-12-16, rehearsed on a scratch clone (rounds 12–14).

**Rejected:** a worktree in cpc's checkout (cpc is read-only here) and a `git archive` export (the
template report needs the history).

**Gates, same verdicts as the 42e9c5e rehearsal:** `docs_check --strict`, `integrity_check` (1273
files), `init_check`, `generate --check`, `coupling_check` OK; `run.py gates` 2/2;
`test_api_check --strict` the known 31 errors; `verdict-diff --base a697f61` +0/−0.
`cpc-init` left the untracked `scripts/conventions.toml` alone and did not mention it (ADR-073).

**Opens:** the template report lists 12 changed templates, none laid as a file that updates; take
by hand only if wanted (`templates/conventions.toml`, `docs/REVIEWS.md`, `docs/security.md`).
`cpc-drift` still lists 14 settings passed over and 12 laid documents with no `template:` stamp.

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

## 2026-12-10 — A scan's drawn text layer is no longer read twice by OCR (KI-102)

**What.** `extract_pdf_pymupdf` passes PyMuPDF4LLM its own OCR callback,
`_ocr_beside_text_layer`, when Tesseract is installed (`_ocr_options`; without Tesseract the call
is as before). The callback is the library's steps: take the legible text off a copy of the page,
OCR the copy, lay the OCR text onto the page. It adds one: on a scan whose drawn text lies over
the page image (`_SCAN_TEXT_OVER_IMAGE_MIN`, 0.8 of the page's drawn text), that text's line
boxes are painted white on the copy first. The reference heading also takes one stray mark
either side (`## \ **References** )`). Tests from made PDFs: a scan with a drawn layer reads each
line once (twice on the old path), a scan with none is still OCR'd, a figure's label does not
trigger the mask.

**Why.** Plan 0.8.1 session 3b. PyMuPDF4LLM OCRs any page with a detailed image; on a scan the
words removed from the copy are still in the image, so both copies reached the markdown. The
gate comes from measuring: of 4,552 pages (the library and the 52 public PDFs), 336 carry drawn
text over an image; a scan's sit at 1.0, a digital paper's at 0.61 at most. Masking those
digital pages too changed 57 of them, mostly OCR noise for other noise, but one public paper had
a paragraph read into its figure. Gated, only the one scan's pages are masked; every other page
takes the library's own path, so the public PDFs read as before (pdf-text cannot move; references
48 of 50, 2,611 of 2,616, unchanged). On the scan: repeated phrases 14.7 to 1.7 per 10,000
characters, text 749k to 408k characters, its list found again.

**Rejected.** No OCR on a page that prints text: a scan with only a stamped header would lose
its OCR. Masking every span over an image (above).

**Opens.** The PDF fingerprint changes, so a library re-reads its PDFs (0.8.1's already do). The
contents pages of that scan still repeat entries across table cells (the table reader).

## 2026-12-09 (4) — Two reference lists the parser missed: a heading with a full stop, bare numbers

**What.** `ingest/citations.py`: a references heading may end in a full stop or a colon
(`## References Cited.`, `## References:`), in a heading and in a table cell. A paper that prints
no heading and numbers its entries bare (`1 A. B. Author, A book (Press, City, 1994).`, a quote
mark or a bullet allowed before the number) is read by `_headless_bare_list`: the longest run
counting up from 1 at line starts, at least three entries, more than half with a year, each
entry under `ENTRY_MAX_CHARS` (the 1,500 characters `_entry_paragraph` already used, now named).
An entry is its first paragraph, carried on only while it stops mid-sentence, so a page footer
between two entries (and the paper's own DOI in it) stays out. Four tests from made text; three
fail on the old parser, the fourth (a numbered list of steps is not a list) guards the year rule.

**Why.** Plan 0.8.1 session 3: two of the re-read library's documents with no list found had
one of these shapes, each read whole now (local review). On the 52 public papers nothing moves
(48 of 50 within tolerance, 2,611 of 2,616 entries), and no document of the per-format, hostile
and public scratch homes changes its list. The parser is not in the extraction fingerprint:
an existing library gets these lists when References is re-run.

**Rejected.** Teaching `_REF_START` bare numbers for every list: a line opening with a volume or
a page number (`118, e2102...`) would start an entry inside a headed list.

**Opens.** Initials-first author lists (`J. A. Author, C. Beta,`) parse their authors as the
first initial; field parsing is not measured (`evals/ingestion/references.md`).

## 2026-12-09 (3) — The concept panel counts only documents the library holds (KI-82)

**What.** `definitions._read_index`, under `chunks_mentioning` and `parents_mentioning`, reads the
library's documents first and counts, ranks and reads only the index hashes the library holds. One
query now returns each matching document with its count of matching blocks; the ranking (most
blocks, then hash) and `top_docs` are applied after the library filter, in Python. Two tests: a
leftover index at 0 documents matches nothing; a deleted document neither counts in
`documents_matched` nor takes a `top_docs` slot. Both fail on the old code.

**Why.** KI-82: the index file outlives deletes (KI-78 forgets in memory only, the pipeline leaves
the file at 0 documents, a `text` re-run changes a hash), so the panel said *"Read in the 0
documents that mention it most, of N"* and deleted documents took the usage examples' slots.
ADR-059 choice 5 puts the fix inside the finder, which reads through this function.

**Rejected.** Reading through the open `SparseIndex` instead: the panel's path runs without the
pipeline loaded, and the library table is the truth about what exists either way. Passing the
library's hashes into the SQL: a 10,000-document library would pass 10,000 parameters.

**Opens.** Documents shown a page at a time (ADR-059 choice 5), next in session 1.

## 2026-12-09 (2) — The concept finder can read extraction damage, behind a switch (ADR-059 layer b)

**What.** `form_matcher(..., damage=True)` (and `concept_matchers`, `match_presence`) also finds a
form as an extraction leaves it: a hyphen inside a word with at most one line break after it
(`retrie-` over `val`, `re-ranker`, a soft hyphen); the joiner between words lost
(`denseretrieval`); a ligature whole, as its character, as its first letter (KI-64) or dropped
(`classication`); the form letter-spaced (`N E U R O N`). Guards, structural: damage inside a word
only in words of six letters or more, letter-spacing only from four letters. A cased form keys with
the damage taken out and must keep every letter. Combines with layer (a). Off by default; no caller
passes it. 21 tests.

**Measured.** Synthetic set: layer (b) alone recall 0.63 -> 0.71, precision 0.75 -> 0.77
(`broken_text` 8 of 8, no new wrong hit); (a) + (b) 0.79 / 0.75. Gate still fails: 11 misses,
mostly layer (c) short forms. On the 28 stored public papers it adds 8 mentions, all real by my
reading, not the owner's labels (`local/probes/kl_damage_spans.py`). No substring prefilter is
possible, so every text is scanned: 0.28 s against 0.07 s for 1.7 M characters and 13 concepts
(`local/probes/kl_damage_perf.py`); ADR-059 runs it on request, on documents another form picked
(not wired yet). Records: `local/knowledge-proving/baselines/synthetic-*damage.json`.

**Why.** Session 1 of `docs/plans/PLAN_knowledge-layer-next.md` §5; ADR-059 choice 1.

**Rejected.** Accents: no ADR-057 file and no synthetic case. Repairing the stored text: ADR-043
keeps received content verbatim. A plain line break inside a word: it would join any two lines.

**Opens.** KI-82 inside the finder, paging, and each mention naming its layer (ADR-059 choices 5
and 1); then RG-009 with the owner's labels before presence switches over.

## 2026-12-09 — The concept finder can read plurals and possessives, behind a switch (ADR-059 layer a)

**What.** `concept_skeleton.form_matcher(..., inflect=True)` also finds the plural and the
possessive of a form's last word (`neurons`, `neuron's`, `neurons'`, `queries`, `keys`,
`language models`, `Cre's` for a form written `Cre`). The regex only proposes; a match counts when
`keyword_families.stem_candidates` (made public, was `_stem_candidates`) accepts it, so the finder
and the family detector share one rule about plurals. A cased form keeps its case on the word's
base. A new `concept_matchers` builds one concept's matchers for `match_presence` and the scorer,
and with the switch on it drops a form another form already covers (`neurons` beside `neuron`), so
a mention counts once. `match_presence(..., inflect=False)` is the default, and no caller passes
it, so the app does not change. 24 tests are in `tests/unit/test_concept_skeleton.py`.

**Measured** on the synthetic set (`local/public-corpus/eda/kl_score.py synthetic --inflect`, now
using the app's own `concept_matchers` and `FormMatcher.finditer` instead of copying them):
recall 0.63 -> 0.71, precision 0.75 -> 0.73; `plural_possessive` 1.00/1.00; *neuron*, *query* and
*language model* all found. The two new wrong hits are artificial `neurons` under the biological
*neuron* (`homograph_neuron`), as ADR-059's walk-through predicts: telling them apart is decision 3
(the meaning check), not inflection. The gate (all found, none wrong) still fails: 15 misses, mostly
layer (b) damage and layer (c) short forms. Run record:
`local/knowledge-proving/baselines/synthetic-inflect.json`.

**Why.** Session 1 of `docs/plans/PLAN_knowledge-layer-next.md` §5 (ADR-059, accepted 2026-12-08
on `agent/keywords-work-report-000d68`, not yet merged): layer (a) takes *neuron* from 484 to
1,763 mentions on the library (regex counts, indicative), with no word list and no model.

**Rejected.** A stemmer (ADR-059's option): it strips derived words (`neuronal`), which the ADR
counts as a related concept, not a form. Writing every plural form out: `-es` is ambiguous without a
lexicon, which `stem_candidates` already handles. Irregular plurals (`analyses`, `corpora`): left
out by the shared rule; they would need a word list.

**Opens.** Layer (b), extraction damage (`broken_text`: 4 misses), the next step of session 1. The
switch flips in the app only on the owner's yes, after RG-009's labels on *neuron*, *RAG* and *Cre*.
`match_broad_presence`, `definitions`, `epistemics` and `term_signals` still call the plain matcher.

## 2026-12-08 (9) — Haiku 5.5 by default for figures, chat and the reviewer

**What.** `FIGURE_VLM_MODEL`, the Anthropic chat default (`LLM_MODEL`), `REVIEWER_MODEL` and the
desktop's `DEFAULT_CLAUDE_MODEL` default to `claude-haiku-5-5` (was `claude-haiku-4-5`);
`JUDGE_MODEL` stays on Haiku 4.5. `.env.example`, `docs/figures-and-tables.md` and
`docs/performance.md` §1 follow. §1 also gains the keyword hybrid
routes (script narrows, model chooses), priced and scored against Opus on the five trial papers
with a local model. The Docker image was rebuilt from `ba60b37` as a check: it builds
(`uv sync --locked --extra cpu`, 501 s, 3 GB), reports healthy after 43 s and carries torch
2.14.1+cpu, so the torch upgrade did not break it.

**Why.** Haiku 5.5 costs about a tenth of Haiku 4.5 per figure ($7.70 against $82 per 10,000
documents, estimated), accepts the forced `tool_choice` the describer sends and skips thinking on
that call (its migration notes).

Chat and the reviewer move on the owner's choice; the adapters already send no `temperature` and
leave thinking room on newer models (`llm.is_older_claude`).

**Rejected.** Moving the judge too: it is a pinned instrument, and moving it breaks comparison with
every recorded run.
Caching the describer's prefix now: worth a quarter of each call, but it belongs with the first real
run.

**Opens.** No real figure has been described on Haiku 5.5 yet (no paid call): the first run should
read `vlm_call_skipped_reason` on five figures. The reviewer now samples at the default
temperature (Haiku 5.5 refuses one), so its verdicts are less repeatable; chat thinks at effort
`medium` by default, which costs output tokens and first-token time. Neither is measured yet.

---

## 2026-12-08 (8) — LLM tokens per document, by route, in the cost record

**What.** `docs/performance.md` §1 gains *LLM tokens per document*: which indexing and enrichment
steps call a model (only the enrichment runners; all but `describe_figures` default to Ollama),
tokens per document for each, and what the keyword and figure routes cost per document and at
1,000 and 10,000 documents, standard and through the Batches API. §6 records that no Claude
tokenizer count exists yet. Figures are marked measured or estimated: figure crops and their image
tokens measured on the 54 public papers; Node B and the taxonomy proposer measured with Ollama;
Claude-side counts estimated, because no paid call was made (rule 12).

**Why.** Token cost is now a deciding factor between a script and a model for keywords
(ADR-058), and the record held time and disk but no tokens.

**Rejected.** Calling `count_tokens` for exact Claude counts: it is an outbound call carrying
paper text, made without the owner's yes; the estimate is enough to rank routes an order of
magnitude apart. Pricing the subagent route as billed: it runs on a Claude Code plan, so it is
priced as Haiku 5.5 input, an upper figure.

**Opens.** `FIGURE_VLM_MODEL` still defaults to Haiku 4.5, about 10x Haiku 5.5's cost per figure;
a switch needs a check of the forced tool call. Node B's 2,048-token output cap is reached near
14 concepts in one document. The measuring run (`scan_trial.py haiku`, about $0.01) waits on
credit and a yes.

---

## 2026-12-08 (7) — Authors read from the block under the title; years stated past the head

**What.** `metadata_extractor._author_block` reads every name between the title and the abstract:
bold rows with footnote marks, one author per line beside an affiliation and an e-mail, names in
front of their university, capitals with the affiliation after them, a received date before the
names. Marks, ORCID signs, e-mails and code spans separate names; an organisation word ends a
line's names; what follows a line's last e-mail is an affiliation; when any line is bold, roman
lines are affiliations. The block ends at the abstract (or keywords, an editorial block), at a
line of running text, at a plain heading at the title's level after the names, and at a one-word
line before any name. When it finds nothing, the old one-line scan runs as before. A new year tier,
`_YEAR_STATED`, reads a copyright line (*© The Author(s) 2025*) or a full publication date
(*Published online: 12 April 2022*) anywhere in the text when the head states no year, before the
head's loose number. Author truth from the cached OpenAlex records
(`evals/ingestion/truth/metadata/authors.yaml`) and an author and year tally in
`metadata-and-warnings`.

**Why.** Authors were blank on 22 of the 52 public papers and wrong on 4 (a date line, an
affiliation, a citation line, a third row of names): the extractor tried one line near the title
and the names spread over several in shapes it did not take. A fresh index now gives the first
author right on 50 of 52 (2 blank) and the year on 44 (was 40); titles and every other year are
unchanged; `metadata_missing` fires on 4 documents (was 25). Proved first offline, HEAD's module
against the working tree on the cached text of three homes and the 32 text-format files.

**Rejected.** A word list of organisations or countries to tell names from places: the separators
the page prints (marks, e-mails, commas, bold) carry the decision, and the organisation words kept
are the vocabulary of institution names. Reading the stated year ahead of the head's own keyword:
the head's *Published* line is about the document, a later copyright can be a reprint's.
Collecting one-word names outside bold: it lets *London, UK* in.

**Opens.** Space-separated rows stay one entry; *X University of Y* with no separator keeps X with
the name; ACM capitals lines keep the names before the first affiliation; years one year early,
where the head prints both a published and an earlier date, are untouched. Values already stored
are kept: *Re-run… > Metadata* re-reads a document.

---

## 2026-12-08 (6) — Mermaid charts that survive GitHub's renderer

**What.** The five charts (README, `docs/architecture.md` x2, `docs/how-answers-work.md`,
`docs/knowledge-layer.md`) redrawn with lines of at most about 14 characters, one ADR per line,
edge labels of a word or two, and columns (`flowchart LR` over `direction TB` subgraphs) instead
of six-box rows. Same colours and frames as 2026-12-07. Checked in GitHub's own viewer
(`viewscreen.githubusercontent.com`, fed through its message protocol from a github.com page), dark
and light, at the README's 567 px column and at 880 px: no line re-wrapped, nothing shrunk.

**Why.** On GitHub the 2026-12-07 charts lost text. GitHub's mermaid build wraps a label near 14
characters where the local mermaid 11.17.2 does not (*ADR- / 018*, *Write the / answer / ... /
provider*), so boxes grow, the wide charts shrink to fit the column (text about 6 px), the viewer's
zoom buttons cover the last box, and an LR edge label loses its first letter (*f flagged*). The
local render with GitHub's config and page CSS does not show it.

**Rejected.** Keeping the long labels with a mermaid `config` block: GitHub's build is not the
local one, so a setting proven locally proves nothing there. Static SVG images: they would go stale
against the code, which is what the 2026-12-07 redraw was for.

**Opens.** Detail the charts dropped (formats list, CANDIDATE_K, human mode) stays in each
document's prose. A new chart should be checked in GitHub's viewer, not a local render.

## 2026-12-08 (5) — DOCX italic subsections under bold sections

**What.** `extract_docx`: in a document with no heading style, a whole italic short line (the
bold-line shape, `_is_bold_line`) is a `###` subsection when the document has bold-line sections
and the next body paragraph is plain (not a heading, not all bold or all italic, not a table).
`_docx_all_bold` takes `attr="italic"`. Two tests. Text-format measure, all 32 files: DOCX
headings 0.78 -> 0.84, precision 0.89 -> 0.91, every other column of every format unchanged; one
file moved (GffTchad 0.24 -> 0.97, 61 of 63; precision 0.79 -> 0.94).

**Why.** 0.8.1's fast track; the cleaning plan's next 3.

**Rejected.** Every italic short line: nine of the HardwareX template's italic instructions became
headings (its precision 0.96 -> 0.69); each runs into a heading or more italics, which the
follow-on test uses. Italic lines as headings with no bold sections: as likely emphasis.

**Opens.** The four false headings left are R comments starting with `# `, not bold lines (the
report had it wrong): a body line read as a markdown heading by the chunker, every format; the
fix is the owner's call (`\#` would show in passages). Appendix 1 and 4 (16, 24 words) are over
`BOLD_HEADING_MAX_WORDS`. The ODT reader has no italic rule (no ODT in the set needs it).

## 2026-12-08 (4) — EPUB contents pages are not body text

**What.** `extractors._drop_contents_pages`: in an EPUB document, an outermost block with at least
`CONTENTS_MIN_LINKS` (3) links into the book whose words are mostly link text is left out before
the HTML reader runs. Four tests. Text-format measure, all 32 files: EPUB furniture 0.80 -> 0.64,
every other column of every format unchanged. Against the old reader only the five contents
lists go (Opticks prints none), nothing added.

**Why.** 0.8.1's fast track; the cleaning plan's next 1, the contents pages in all six books.

**Rejected.** The same rule for HTML: a *See also* list of relative links reads as navigation, and
"into the page" cannot be checked as exactly as "into the book". A minimum of 2 links: the same
five blocks here, but *see Chapter 2 and Chapter 5* would go.

**Opens.** A chapter's own section list, one link per paragraph (Pressbooks), is still read.

## 2026-12-08 (3) — Hyphens kept from the document's own words, built

**What.** ADR-068's amendment, accepted as recommended and built: `reading.document_words`, the
`by` field on each kept hyphen (`spelled`/`words`), `READING_VERSION` 2, `hyphens_from_words` to
the API and *What indexing found* ("12 hyphens kept (5 inferred)"), 7 tests. The first build
showed two matching faults the probe had hidden by normalising: ligatures in the text layer and
a soft hyphen after the drawn one; both fixed. Fresh homes before (`73a9e41`) and after: joined
116 -> 47, recall 0.979 -> 0.983, no paper worse; passages measure unchanged.

**Why.** 0.9.0's fast-track fixes; the PDF text report's first *Next step*.

**Rejected.** Normalising ligatures in every use of the layer (the page read again keeps them):
only the hyphen pass needs it. Matching a bare soft hyphen: it marks a typesetting break.

**Opens.** A label for TeX-set papers (*frame-work*). Scratch homes `eval-r1-hyphens` (the first
build) and `eval-r1b-hyphens` (this one) kept until the owner says.

## 2026-12-08 (2) — ADR-068 amendment proposed: hyphens from the document's own words

**What.** An amendment to ADR-068's point 1, proposed, not built: a line-end hyphen the page draws
is also kept when both halves occur as words elsewhere in the document and the closed form never
does. Measured on every line-end break of the 18 journal papers, labelled by their XML: real
hyphens kept 140 -> 185 of 221, breaks hyphenated 0 of 552 either way. On the 34 arXiv papers
(no labels) about 14 of its 86 additions are closed words TeX split (*frame-work*), read by eye.

**Why.** The PDF text report's first *Next step*: most of its 116 joined words are hyphens point 1
had no evidence for.

**Rejected.** The closed form absent alone (114 wrong of 552). A veto from other documents'
spelling: it cuts the arXiv slips but makes a reading depend on the library; kept as the seam.

**Opens.** The owner's four points in the amendment; then the build, `READING_VERSION` 2, and the
PDF text and passages measures before and after on a fresh scratch home.

## 2026-12-08 (1) — cpc re-vendored, 1.26.1 to 1.28.0

**What.** 2026-12-08 — re-vendored cpc 1.26.1 -> 1.28.0 (tools/conventions/cpc/, 89 modules), from a
worktree of the `v1.28.0` tag, on Lucas's "update cpc"; nothing laid. `cpc-verdict-diff --base
v1.26.1` shows +0 and -0. The cpc gates, `init_check`, `docs_check --strict` and
`integrity_check` pass. CONTEXT.md and the `conventions.toml` header name 1.28.0.

**Why.** Two releases behind. Neither migration note asks anything of this project: no
`version_files` pattern, no rc tags, no test imports cpc, no `docs/wireframes/`.

**Rejected.** The new opt-in pieces (`--add ui`, `[gates] slow`, `python -m cpc.workers`,
`[release] migrations`): nothing here needs them yet. `docs/performance.md` already exists by hand.

**Opens.** `cpc-drift` still names one heading, `## Resolved index` in `docs/KNOWN_ISSUES.md`
(the deny rules open on 2026-11-26 are no longer reported); on Lucas's yes.

## 2026-12-07 (14) — Ingestion reports closed

**What.** The close of the ingestion-reports plan. Every relative link in `evals/`, the README
and `docs/architecture.md` resolves (100 links, anchors included). The measure tests pass with an
empty corpus folder, so a clone or CI without the documents runs them (29 tests). One stale path
fixed: `test_extractors_structure.py` named the old local format scorer.

**Where things stand.** Seven categories, each a report in `evals/ingestion/` with a re-run
command: text formats, PDF tables and PDF figures run on the documents alone; references,
metadata and warnings, passages and PDF text on a scratch home built by `index-home`.

**Why.** Session 6 of the plan.

**Rejected.** Adding `evals/` to CI's ruff step: the commit hook already lints it, and CI was to
stay unchanged.

**Opens.** No truth yet for the arXiv papers' text, for authors, or for markdown and plain text.

## 2026-12-07 (13) — PDF text and reading order measured

**What.**
- `measure/pdf_text.py`, `pdf-text HOME`: the stored markdown of the 18 journal papers against
  their publishers' XML (JATS). Body recall over 6-word runs, paragraphs out of the XML's order
  (longest in-order sequence), and added words in the body's span sorted by rule (repeated,
  joined, garbled, numbers, other), with those inside a paragraph counted apart.
- The truth is the abstract and the body's own sections: Europe PMC keeps back matter (funding,
  declarations, footnotes, even the reference list) inside `<body>` in its own order, and a
  supplementary note inside the abstract, so those are left out by section type and title.
- `pdf-text.md` written in seven sections; index tables; 3 tests.

**Measured** at `73a9e41` (the passages home): body recall 0.979; 7 of 1,006 paragraphs out of
place; 2.6% of the body's words added, most of them tables the finder did not frame (U08, V07),
formulas and page-1 matter; 116 words joined where a line-end hyphen was dropped.

**Why.** Session 5 of the ingestion-reports plan, which had planned hand truth per page on the
quick subset; the publishers' XML is blind, already fetched and gives paragraph order directly.

**Rejected.** Hand truth per page (running lines, body start and end) on the quick subset: slower,
smaller, and mine. Sequence alignment over a whole paper (`difflib`): quadratic on 10,000-word
papers, where runs score all 18 in a second.

**Opens.** The 34 arXiv papers have no truth (their LaTeX sources would give it). Five
out-of-place paragraphs not traced. The hyphen rule misses compounds a paper never writes inside
a line.

## 2026-12-07 (12) — Passages measured from the repo

**What.**
- `measure/passages.py`, `passages HOME`: each case through the app's own retrieval
  (`RAGPipeline.retrieve`, top `TOP_K`, query expansion off, no answer model) in a child process
  with `DOC_DATA_DIR=HOME`; scores value in the prompt, rank of the first passage holding it all,
  source found, and the longest passage made and returned.
- `truth/passages/long-tables.yaml`: the 9 ADR-072 long-table cases moved in; the 18 public
  cases and the table case are the control.
- `index-home --wide-docx` adds the NPOS and FAIR DOCX; `index-home` now puts the checkout's
  `src` first on the path, so a worktree at another commit indexes with its own chunker.
- `passages.md` rebuilt in seven sections; index tables; 3 tests.

**Measured** on a fresh index at `73a9e41` (52 PDFs and 2 DOCX, about 19 minutes): long-table
values in the prompt 7 of 9, 4 at rank 1; control 17 of 19, 12 at rank 1; longest passage
returned 2,849. ADR-072's last row exactly. Its *longest passage* was the longest returned to a
case; the longest made is 3,335, a FAIR row kept whole (point 2), and all 11 passages over 2,000
are FAIR rows.

**Why.** Session 4 of the ingestion-reports plan.

**Rejected.** Running the probe in the runner's own process: `doc_assistant.config` fixes the data
folder on first import, so a process that had imported it could search the repository's `data/`.
A chunks-only rebuild to make an arm cheap: not built yet, listed as a next step.

**Opens.** No cases about prose cuts; over-long table rows (FAIR) still run to 3,335 characters.

## 2026-12-07 (11) — References, metadata and warnings measured from the repo

**What.**
- `measure/home.py`, `index-home HOME [--quick]`: copies the PDF set into a new scratch data home
  and runs the app's own indexer there (`python -m doc_assistant.ingest`, `DOC_DATA_DIR=HOME`,
  `LLM_PROVIDER=ollama`, the Anthropic key blanked). Refuses the repository's `data/` and any
  non-ASCII path.
- `measure/references.py`: the parser's entry counts on the home's cached markdown against
  `truth/references/counts.yaml` (50 papers); `--citations FILE` for a before and after.
- `measure/metadata_warnings.py`: the local `warnings_measure.py` moved in, scoring unchanged,
  truth from `truth/metadata/titles-years.yaml` (OpenAlex, CC0), the reference counts, the table
  truth and the publishers' XML.
- `references.md` written; `metadata-and-warnings.md` rebuilt in seven sections; index tables.
- Tests: 6 more (the home's guards, paper keys, the tolerance rule, title kinds, truth coverage).

**Measured** on a fresh index at `ac1715f` (52 PDFs, about 14 minutes): references 48 of 50 within
tolerance, 2,611 of 2,616 entries, the 2026-12-03 figures exactly; every warning row the same as
the second 2026-12-05 run. New in the report: titles right on 48 of 52, years on 40 of 52, and 22
papers stored with no authors.

**Why.** Session 3 of the ingestion-reports plan.

**Rejected.** Rebuilding the record outside indexing to skip the index run: the record is written
with a database session inside indexing, so a copy of its passes would score something the app
does not store. Running the parser through `cache.load_or_extract` as the old script did: without
a home it writes a cache into the repository's `data/`.

**Opens.** No author truth yet, and 22 papers without authors. The reference and title warnings
stay untested here: the set has almost no faults for them.

## 2026-12-07 (10) — The High-level flow says what the SQLite store holds

**What.** `docs/architecture.md`, the plain-text High-level flow: "SQLite document store (Folder →
Document → Part → Chunk)" becomes "SQLite library store (folders ↔ documents, figures,
citations, records; no chunks)". Chunks live only in Chroma, `document_parts` is never filled,
and a document can sit in several nested folders (`document_folders`).

**Where it landed.** In `ac1715f` (*docs: add PDF table and figure reports*), not a commit of its
own: two sessions share this checkout's index, and that commit took the staged line with it.
Left there rather than rewriting a pushed commit.

**Why.** The old line contradicted the parent-child section of the same document.

## 2026-12-07 (9) — PDF tables and figures measured from the repo

**What.**
- `evals/ingestion/corpus/pdf-unseen.yaml`: the 24 unseen PDFs with DOI, licence (all CC BY),
  SHA-256 and, for the 18 journal papers, the Europe PMC id and hash of their JATS XML.
  `fetch pdf` takes these plus the 28 arXiv papers of `tests/eval/corpus_manifest.yaml`;
  `fetch jats` the 18 XML files. The nine Springer Nature papers are listed to save by hand.
- `measure/pdf_tables.py`: the finder as indexing runs it, scored for pieces (hand counts,
  `truth/pdf-tables/unseen.yaml`), cells in the right column (the 15 grids of
  `tests/fixtures/tables/grids.json`, the unit test's own definition) and cells against the
  XML; `eval-pages.yaml` (not blind) apart. `measure/pdf_figures.py`: figure labels and caption
  words against the XML, from `detect_figure_regions` directly (no data home, no model).
  `measure/jats.py`: the XML reader both share. `--quick` subsets chosen by failure kind.
- Reports `evals/ingestion/pdf-tables.md` and `pdf-figures.md`; index tables updated.
- Tests: 8 more in `tests/unit/test_eval_ingestion_measure.py` (scorers on small inputs, the
  fetch lists, truth names files of the manifest, licences).

**Measured** at `5ef6ae4`: pieces 128 of 130, cells 387 of 391, XML tables 98 of 102 (cell recall
0.92); figures 86 of 86 by label, 78 of 86 captions at word recall 0.9 or more. The figure port
reproduces the 2026-12-03 figures exactly (mean recall 0.965, precision 0.991). 39 papers in
about 30 s for tables, 18 in about 25 s for figures.

**Why.** Session 2 of the ingestion-reports plan.

**Rejected.** Keeping the grids in `unseen.yaml` too: they duplicate the committed fixture, so
the measure reads the fixture. Scoring figures from an indexed data home, as the old script did:
the rows are the finder's regions one for one, and a home costs an indexing run.

**Opens.** The XML shows what the piece count hides: U09's Table 1 is boxed as its header rows
only. The unseen sets are fitted now (fixes of 2026-11-30 to 12-04 read them); a blind number
needs a third set. Long captions continued below their first block are cut (8 of 86).

## 2026-12-07 (8) — The High-level flow names the eight formats

**What.** `docs/architecture.md`, the plain-text High-level flow: PDF/EPUB/HTML/DOCX/MD becomes
PDF/EPUB/HTML/DOCX/ODT/MD/TXT/RTF, the reader's own list (`extractors.SUPPORTED_EXTENSIONS`).

**Why.** Closes what entry (7) left open.

## 2026-12-07 (7) — The mermaid charts redrawn against the code

**What.**
- `README.md`: indexing, stores and answering as three bands. It now shows all eight formats,
  the reading and table passes, row groups (ADR-072), the figure, reference and metadata passes
  with the extraction record, and providers other than Claude and Ollama (ADR-060).
- `docs/architecture.md`, full pipeline: the passes run after the loop on what the run added
  (`_read_whole_documents`, `ingest/record.py`), the record lookups that need no model, the
  rerank with running lines (ADR-069), the FTS5 keyword index as a store, and the runners as
  optional. Parent-child chart: row groups, table pieces with the caption and header in front,
  and a figure's parent carrying its citing prose. The paragraph beneath it no longer calls a
  table "atomic" or "parent==child": the chunker cuts children from a table's parent too.
- `docs/how-answers-work.md`: questions about the library itself are answered from its records.
- `docs/knowledge-layer.md`: derived and curated groups; the wiki fed by document similarity.
- One look everywhere: four `classDef` colours (steps, stores, model, checks) with their own
  text colour, and dashed transparent frames, so a chart reads the same in GitHub's light and
  dark themes.

**Checked.** Every chart rendered with mermaid 11.17.2 in the `default` and `dark` themes
(headless Chrome), re-extracted from the edited files; no parse errors.

**Why.** The README chart still showed five formats and an ingest that stopped at embedding.

**Rejected.** Subgraph frames on the parent-child chart: their centred titles sat under the
edges, so each tier's sizes went into its node labels. Node-level edges across frames in the
two pipeline charts: mermaid then ignores a frame's direction and stacks its chain.

**Opens.** The plain-text "High-level flow" in `docs/architecture.md` still lists five formats.

## 2026-12-07 (6) — The evals split by kind; the text-format measure moves into the repo

**What.**
- `evals/README.md` is now an index of three kinds: ingestion, retrieval and answers, cost. The
  answer benchmarks moved verbatim to `evals/retrieval-and-answers.md`; the two extraction
  sections to `evals/ingestion/metadata-and-warnings.md` and `passages.md`, to be rebuilt.
- `evals/ingestion/`: one report per category in seven sections (how it is read, measured,
  results, limitations, improvements, next steps, re-run). The first is `text-formats.md`.
- The text-format scorer, its note drafter, the 32-file manifest and 29 notes moved in from the
  local EDA folder; `python -m evals.ingestion.measure` runs `list`, `fetch <set>` and
  `text-formats [--quick]`. Documents stay out of git, fetched by manifest and SHA-256.
- Tests: `tests/unit/test_eval_ingestion_measure.py` (10), guards on licences included.

**Measured.** The moved scorer gives identical results to the old one on all 32 files at
`46fc674`; a redraft reproduces all 32 notes byte for byte. Full set 11 s, quick set 3 s.

**Why.** The owner asked for one re-runnable report per ingestion category. The instruments
lived in a gitignored folder with no history and no off-machine copy.

**Rejected.** Notebooks per category (harder to run as a check); committing the three arXiv
HTML notes, which quote a sentence per section of papers under arXiv's default licence (kept
in `<corpus>/truth-local/`, owner to decide).

**Opens.** The other categories' scorers and truth (tables, figures, references, warnings,
passages); the PDF text category has no truth yet.

## 2026-12-07 (5) — Each piece of a table names its table and columns (ADR-072 amended)

**What.**
- `ingest/chunking.py`: an embedded piece lying inside a passage's framed table gets the
  paragraph before the frame (at most 300 characters) and the header row in front, unless it
  holds the header already (`_table_piece_context`, `_table_region`). By position: a piece cut
  from inside a long cell has no cell border and still gets it. Prose pieces get nothing; the
  parent, the offsets and the cached text are unchanged.
- Tests: seven more in `tests/unit/test_chunk_table_groups.py`; the offset test strips the prefix.

**Measured.** Retrieval only, three homes (52 public PDFs, identical text; NPOS, FAIR):
long-table values in the prompt 5/9 whole tables, **1/9** row groups (`2efd80c`), **7/9** with
the prefix (4 at rank 1, from ranks 2 to 8); public and table cases 17/19 in all three. Table in
ADR-072 *Amendment*. Answer level (Ollama `llama3.1:8b`, `--repeat 3`): long-table values
in the answer 0.33 → 0.43, citation coverage 0.61 → 0.86, both intervals touching zero at n = 9;
public cases unmoved.

**Why.** Row groups alone took four row values out of reach: a piece of rows with no caption or
column names stopped matching a question that names the table. The owner amended point 5.

**Rejected.** A cell border at line start as the test for a table piece: it lost FAIR research
(rank 6 → miss), whose cells are paragraphs. The passage's first 300 characters as caption.

**Opens.** U10's notation table and NPOS's glossary miss in every version (how they are read).

## 2026-12-07 (4) — A long table is cut into row groups (ADR-072)

**What.**
- `ingest/chunking.py`: `_table_row_groups` cuts a framed table over `PARENT_CHUNK_SIZE` into
  groups of whole rows, each repeating the caption, the frame's opening lines and the header
  row. A row longer than a passage is a group of its own. Each group carries its span in the
  cache, and a piece inside it is looked up there or gets no offset.
- `extractors._is_docx_grid`: a text-format table of three or more columns is framed whatever
  its cells hold (`WIDE_TABLE_MIN_COLS`); two-column long-celled tables stay text.
- Tests: `tests/unit/test_chunk_table_groups.py`; the DOCX long-table test asserts groups.

**Measured.** Table passages over 2,000 characters on the public set: PDF 26 → 0, DOCX
15 → 11 (rows over a passage, up to 3,335), ODT 2 → 0, HTML 4 → 0. Reader grids: DOCX
0.87 → 0.89, U10's HTML symbol table 0.67 → 1.00; nothing else moved. Table in ADR-072
*As built*. Retrieval is not yet measured.

**Why.** A framed table was one passage whatever its length: one row of V10's Table 1 cost the
answer prompt 9,711 characters. The owner judged wide tables worth their own change and took
all six ADR-072 points as recommended.

**Rejected.** Labelled cells for long rows (a second form of a table); a larger passage for
tables (a locked setting).

**Opens.** The retrieval measure before ADR-072 is accepted as built; the header on each
embedded piece (point 5), a retrieval experiment of its own.

## 2026-12-07 (3) — `filelock` 4.3.3, `serde_json` 1.0.157: both audits red on new advisories

**What.** `uv.lock`: `filelock` 4.2.4 → 4.3.3 (`uv lock --upgrade-package filelock`); the
4.1.0 branch, for Python < 3.11 only, is unchanged. `apps/desktop/src-tauri/Cargo.lock`:
`serde_json` 1.0.150 → 1.0.157 (`cargo update -p serde_json`, nothing else moved).
**Found by:** the pre-commit audit run for the ODT change: 30 `filelock` advisories (29 fixed in
4.3.0, one in 4.2.12) and RUSTSEC-2026-0649/-0650 (`RawValue` validation skip, stack overflow).

**Why.** CI runs both gates as blocking, so every push went red, whatever it touched. Nothing
here imports `filelock` (huggingface_hub, torch and virtualenv do); the advisories need another
local account writing to a shared lock directory. Checked: both gates pass (pip-audit on a
`uv export` of CI's three extras: 0 unreviewed; 4.2.4 flagged, 4.3.3 clean on the same command);
on 4.3.3 via a `--target` overlay, a lock-contention probe (8 threads + 4 processes, 600/600)
and the embedding, retrieval and reranker tests (44 passed). Not compiled: the Rust tree.

**Rejected.** Reviewed ignores: a fixed release resolves for both packages.

**Opens.** Nothing new.

## 2026-12-07 (2) — DOCX, HTML and EPUB keep their structure

**What.** `extractors.py`, each change answering a miss the truth notes show:
- HTML: `_html_main` reads the one `main` (or outermost `article`) holding over half the words,
  plus the title block and notes outside it; ARIA landmarks, `hidden` parts and non-note asides
  are dropped; a heading stays on one line.
- HTML, EPUB and ODT tables become framed grids like DOCX (`TEXT_TABLE_MARKER`, was
  `DOCX_TABLE_MARKER`); a LaTeXML equation layout is not a table. `ingest/record.py` counts
  them (`TEXT_TABLE_FORMATS`).
- MathML is written once, as its TeX. EPUB reads in spine order, numbers tables across
  documents and adds its title only when no heading says it.
- DOCX: notes as `[^n]`, tracked insertions in and deletions out, text boxes once, content
  controls read, the contents page not; Title and outline levels are headings.
- A heading-styled paragraph over 50 words or starting *Table N* stays text
  (`STYLED_HEADING_MAX_WORDS`, structural: true headings top out at 35 words of 2,709). With no
  styled heading at all, one-line bold paragraphs of at most 14 words become headings.

**Measured.** 26 public files, HEAD → working tree: HTML furniture 0.46 → 0.10, grids 0 → 0.92;
EPUB headings 0.73 → 1.00; DOCX furniture 0.23 → 0.04, headings 0.58 → 0.78, notes 0.20 → 1.00.
Body text unchanged. Full table: `evals/README.md`. PDF's fingerprint is unchanged.

**Why.** Cleaning per format (plan 2026-12-05), session 2.

**Rejected.** Dropping Gutenberg's licence pages (a rule for a source, not a format); bold
lines as headings in styled documents (there they are emphasis); lifting the 500-character
cell limit the PDF finder shares.

**Opens.** EPUB furniture stays 0.80; GffTchad's italic headings (24%, 4 false); the quick
subset has no DOCX contents page.

## 2026-12-07 — The ODT reader reads the whole document (KI-103); the text formats get a scorer

**What.**
- `extract_odt` is rewritten as `_OdtReader`: document order over `office:text`, whole inline
  text (spans, links, spaces, tabs, line breaks), headings by outline level or style, lists,
  framed grid tables, notes as `[^n]`, text boxes. Tracked deletions, comments and the table
  of contents are skipped. Tests: `tests/unit/test_extractors_structure.py`.
- `local/public-corpus/eda/formats_measure.py` (local, like the other EDA scripts) scores every
  reader on the 32-file public format set against the truth notes: body sentences, furniture,
  headings found and their precision and order, grids, table text, notes, references, encoding.
  `--quick` runs a 14-file subset; `--compare` prints the deltas against a saved run.

**Measured.** ODT, 6 public files: body sentences 0.28 → 0.98, headings 0 → 0.89 (precision
0.97), notes 0.05 → 1.00, grids 0 → 0.70. Furniture reads 0.01 → 0.34, one artifact: a
repeated hashtag that is also body text.

**Why.** KI-103: a styled run of text was silently dropped, mid-sentence. The scorer is the
before-and-after the plan asked for, and a check any later reader change can re-run.

**Rejected.**
- `odf.teletype.extractText` on each paragraph: whole text, but no notes, boxes or tables, and
  it reads deleted text.
- Scoring with a greedy order walk: one moved heading scored a document 0.01; the scorer uses
  the longest common subsequence.

**Opens.** The 10 files of the format set not yet given truth notes.

## 2026-12-05 (2) — Two warnings stop naming what is not there

**What.**
- `ingest/extraction_report.py` `table_mentions`: a page *names a table* when a line of it
  passes the table finder's caption test (`table_rules.TABLE_CAPTION_PATTERN`), after taking off
  markdown's emphasis and heading marks. The record's own pattern, any line starting *Table N*,
  is gone.
- `ingest/regions.py` `image_area_on_page`: the page classifier counts only image area on the
  page. An inverted box counts nothing, and a box running off the page counts its overlap.
- `ingest/figures.py` `detect_figure_regions` keeps no region that has neither a box nor a
  caption.
- Tests for each; the record spec's `tables_missed` row and `docs/figures-and-tables.md` say
  the new rules.

**Measured.** A second fresh index of the 52 public papers (`C:/Projects/pv-warn2`, working
tree on `bfa34b6`), scored with `warnings_measure.py`. The evals section has both runs.
- `tables_missed`: right on 2 of 2 pages, was 2 of 8. Its two misses are unchanged and out of a
  caption check's reach.
- `figures_uncaptioned`: 0 raised, was 3 wrong of 3.
- On the 52 cached texts the new mention rule drops exactly the six false pages and adds 33 that
  hold a table: eLife's *Appendix 1—table N* and the upper-case *TABLE 1* were missed before.
- Four empty figure rows dropped: the three Frontiers first pages and a table of photographs in
  relation_networks.
- Nothing else moved. All 52 cached texts are identical between the runs, every other figure
  row and table count is the same, and so are the other warnings.

**Why.** The first measure (entry below) found both warnings wrong more often than right, each
for one cause. The owner chose fixing the causes over rewording them as hints.

**Rejected.**
- Excluding *Table N* followed by a verb with a word list: the finder already has a caption
  definition (one since `754014f`), and two definitions drift.
- Only the empty-row guard in the figure pass: the classifier would still read an off-page
  image as a page of photo, and a photo page is never a table candidate.
- Only clipping the box to the page: an inverted box clipped still covered 13% of page 1.

**Opens.**
- `regions` is in the table fingerprint, so every PDF re-reads its tables at the next indexing.
  0.9.0 already does that, since the 2026-12-04 `table_rules` fixes.
- The roman-numeral caption needs punctuation after the number (*Table IV.*), as in the finder,
  so *Table IV Means* no longer counts. One unit test changed for that.

## 2026-12-05 — The extraction warnings, scored against the public set's truth

**What.** `evals/README.md` gains *Extraction warnings, checked against truth*: for each warning
the extraction record raises, how often it was raised, right, wrong, the faults it missed, and its
false alarms, on the 52 public papers (one fresh index at `fb8d4cf`, data home
`C:/Projects/pv-warn`). The scorer is `public-corpus/eda/warnings_measure.py`, outside the repo
like the `ext_*` scripts. It reads every warning through `ingest.record.as_dict`, so it scores
what the app shows. Two pieces of truth were added by eye on 2026-12-05: the five eval-set pages
`tables_missed` named (`truth/eval_tables.py` `WARNED_PAGES`, all without a table), and two
printed titles (gpipe's pinned version was retitled; OpenAlex adds "(HyDE)").

Result:
- `tables_missed` is right on 2 of 8 pages. All six wrong pages open a line of running text with
  *Table N shows…*, which `_TABLE_MENTION` takes for a caption.
- `figures_uncaptioned` is wrong on 3 of 3, all one empty `caption_only` row on page 1 of three
  Frontiers papers.
- `year_before_references` is right on 1 of 1. It missed 4 of the 5 years that are too early;
  all four are within its one-year slack.
- The reference and title warnings never fired. They had 0 false alarms on 48 and on 50
  documents with no fault, and nearly nothing to find: 2 lists short by 1 and 2, no wrong title.

**Why.** First item of the 0.9.0 plan's reliability stack. A warning nobody has measured is a
guess shown as a fact. The plan's rule: a warning that is wrong more often than right gets its
cause fixed, or it is reworded as a hint.

**Rejected.**
- Scoring the records already in `pv-071-cost`: they predate the 2026-12-04 table fixes.
- Counting a later stored year as a fault the year warning missed: it can only see a year that
  is too early, and on the arXiv papers a later year is the venue's.
- Calling a blank title a miss of the title warnings: blanks are `metadata_missing`'s.

**Opens.**
- The owner's choice for the two failing warnings: fix the cause or reword. The fixes are a
  caption-shaped `_TABLE_MENTION` (`ingest/extraction_report.py:50`) and no row for a figure
  page that found neither a region nor a caption (`ingest/figures.py:183`). Either way, re-run
  the scorer afterwards.
- The lonely-caption fact (`captions_without_table`, not a warning, not shown anywhere) is right
  on 2 of 18. Seven of the wrong ones are eLife's *Continued on next page* lines.

## 2026-12-04 (9) — CI runs the suite on every runner core; the suite's cost is on record

**What.** `.github/workflows/ci.yml`: the pytest step gains `-n auto` (one process per runner
core, coverage combined across them). `docs/performance.md` §1 gets *The test suite*: before and
after times, where the time went, and what a performance review re-measures; §2 a ledger row for
(7) and (8); §7 the commands.

CI's command run here on 4 processes: 3,959 passed, 3 skipped, coverage 94.39% (CI's last serial
run: 94.36%), 3 min 27 s. CI's own time is the first run after the push; serial it was 6 min 35 s
and 8 min 56 s on two runs.

**Why.** The owner: test benchmarks belong in performance reviews, beside the app's own costs.
CI's runner has 4 cores and 16 GB; four processes of up to ~2 GB fit.

**Rejected.** A fixed `-n 4`: `auto` follows the runner if it changes. A separate file for the
suite's cost: `docs/performance.md` is the one home for what things cost.

**Opens.** Read CI's time on the next push and fill the §1 row.

## 2026-12-04 (8) — `just test-parallel`: the suite on several processes

**What.** `pytest-xdist` 3.8 joins the `dev` extra (lock: it and `execnet`, nothing else moved).
`just test-parallel` runs `tests/unit tests/integration` on `DOC_TEST_WORKERS` processes, 6 by
default; `just test` stays serial. One test made robust: the preset-key test in
`test_api_setup.py` asserts what the setup state reads after a 2 s probe, and under ten processes
the probe of its in-process fake server came late; it now gives the probe 30 s. Forcing the probe
timeout near zero gave the same failure, so it was load, not the tests sharing state.

Measured here, same counts as serial (3,959 passed, 3 skipped): 6 processes 2 min 40 s and
4 min 11 s on two runs (other work on the machine), 10 processes 2 min 22 s with free memory down
to 4.5 GB; serial 7 min 09 s.

**Why.** Each test process already has its own data home (`tests/conftest.py`), so the suite was
ready to split; after (7) the schema no longer dominates, and the rest divides by process.

**Rejected.** `-n auto`: 28 processes here at up to ~2 GB each. Making `just test` parallel: the
serial run stays the one CI's command matches.

**Opens.** CI on `-n auto` (four cores there); affected-only runs and a `slow` mark.

## 2026-12-04 (7) — the suite copies its database schema instead of building it 1,400 times

**What.** `tests/conftest.py` `_create_all_from_template`: when `Base.metadata.create_all` runs on
an empty SQLite file, the suite copies in a schema built once per process (SQLite's backup API)
instead of building it from nothing. Another metadata, a subset of tables, an in-memory database
or one already holding tables (the migration tests) gets the real call;
`DOC_TESTS_REAL_CREATE_ALL=1` turns the copy off. `tests/unit/test_suite_schema_template.py`
compares the copy with a real build, row by row of `sqlite_master`, and checks that an older
schema keeps its rows.

Measured on this machine, same counts before and after (3,957 passed + the 2 new, 3 skipped):
serial 16 min 56 s → 7 min 09 s; on six `pytest-xdist` workers 7 min 05 s → 2 min 40 s. A probe
around `create_all` counted 1,410 real builds a run (36 tables, ~0.53 s each, ~2,000 s across the
six workers); 238 remain, 14 s in all.

**Why.** Three quarters of the suite's time was this one fixture step, repeated by 31 copies of a
`temp_db` fixture and by the app's own `init_db()` on each test client.

**Rejected.** One shared fixture replacing the 31 copies: 95 call sites in 87 files, and
`init_db()` inside the app would still build from nothing. An in-memory database: the tests and
the app open the file by path.

**Opens.** `pytest-xdist` as a dev dependency and a parallel recipe; then affected-only runs
(`pytest-testmon`) and a `slow` mark for the dozen ingest tests of 10–32 s.
