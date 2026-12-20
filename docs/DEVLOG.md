<!-- status: active · updated: 2026-12-20 · class: append-only -->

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

## 2026-12-20 (5) — Each file keeps its own cached text; a sentence is not an author list (KI-116, KI-115)

**What changed:** the extraction cache names every file but a PDF by its full name (`paper.html.md`),
so `paper.html` and `paper.txt` no longer share an entry. The four readers that rebuilt the path share
`cache.locate_cache`, and a re-read clears only the file's own entry. An author line with a sentence mark
(a colon before a lowercase word, a stop after a lowercase word of four letters or more) reads as
prose. A web page, Markdown, text or RTF document's title or authors stored as the reader before
2026-12-19 damaged them ("Mller") is replaced by what its text now gives.

**Why:** the installed-build walk of 2026-12-19 gave an HTML file the authors of the text file beside
it, stored a sentence as the authors, and kept "Mller" after the encoding fix re-read the file.

**Rejected:** the two fixes KI-116 named. A new path for every file re-reads every PDF; a longer path only
for a shared stem makes a path depend on its neighbours. A word list for sentence marks (`et al.`
aside): the length rule needs none. Replacing any stored value the new text does not give: a
catalogue's spelling differs from the text without being wrong.

**Measured:** no field changes on the 52 public papers, the 32 public format files, the demo set or a copy
of the owner's library, and every stored cache path there comes out the same, so no PDF is re-read.

**Opens:** each non-PDF file is read once more on updating, as KI-112 and the encoding fix already
ask; the old shared entry stays on disk unused. A UTF-16 file's old values are not repaired this way.

## 2026-12-20 (4) — ADR-059's acceptance reaches `main`

Written 2026-12-08 on a branch (`8600c63`, `5cffaef`) that was never merged, so `main` still
called ADR-059 proposed. The two ADR files come over as written, and the index rows by hand.
ADR-059 gains a dated note, and the index and ROADMAP row 106 say what is built: layers (a)
and (b), since 2026-12-09, behind a switch. The account of 2026-12-08, as written then:

**What.** ADR-059 (every mention of a concept found in all its forms) is accepted, with the
knowledge-layer grill's changes in a dated *Acceptance* section. Inflections and extraction damage
(layers a and b) are built first. A paper's own short forms (layer c) wait for the paper glossary.
The meaning verdict is one per document by default, uses no model, and can be undone. The view is
named *Mentions*. ADR-058 stays proposed and held, with a dated note on choice 6. The note gives a
trial in which five public papers got the same input, the same prompt (`kwscan-v1`) and the same
checks from six readers: TF-IDF, Opus 5.5, Sonnet 5.5 and Haiku (both as Claude Code subagents),
`qwen2.5:7b` and `llama3.1:8b`. The decisions index is updated.

**Why.** The owner's direction is that a keyword they choose finds its mentions, and every later
count rests on that finder. The trial showed that the chosen-keyword path needs no model, and that
a model only proposes. In the trial, TF-IDF missed a main topic and filled one list with
reference-list debris. The two local models gave vague terms or none, and llama hit its output cap
on one paper. Haiku and Sonnet 5.5 read close to Opus.

**Rejected.** Amending ADR-058's choice 6 to a paid model now: five papers is a development set, the
agreement was measured against Opus's list rather than the owner's labels, and no paid call has
run. A model for the meaning verdict: the grill chose the document's own keywords and concepts.

**Opens.** Session 1 of the knowledge-layer plan: layer (a) in `concept_skeleton.form_matcher`,
scored first on the synthetic measuring set (baseline recall 0.63, precision 0.75). Then the
three-arm measurement for ADR-058 (TF-IDF, Haiku 5.5 through the API, `qwen2.5:7b`) on the 15
seeded documents, once the owner's labels exist. *Mentions* goes into the GLOSSARY before session 4.

## 2026-12-20 (3) — The release preflight reads CI

**What changed:** `scripts/release_preflight.py` has a `ci` check, written 2026-12-11 on a branch (`0f11516`)
and applied now. It asks `gh` for the runs on the commit being released and takes the newest of each
workflow. A red run fails the preflight. A run still going, cancelled or skipped, an unpushed commit, a
`gh` that is missing, signed out or hung, or an answer it cannot read, warns. Added while applying it: a
green run that skipped jobs warns too, and names the command that runs them all.

**Why:** CI went red at `f1340b9` before 0.8.1 and stayed red for three pushes nobody read; the bug reached
the release build, where every PDF failed to index on a clean machine. The second half is because CI has run
only the jobs a push's paths need since 2026-12-18: a docs-only commit on top of a red one is green. `680626a`
is such a commit, green with no Python, Docker or frontend job run.

**Rejected:** a warning on a red run, since nobody acted on the red run either. Reading the workflow `CI` by
name only: a second workflow would not be seen. Walking back to the last commit that ran each job: more code
than one manual run on the release commit, which also audits the dependencies on the day.

**Opens:** a warning still lets the release go on; the runbook says to wait for green.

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
