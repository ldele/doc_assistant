<!-- status: archived · updated: 2026-12-21 · class: disposable -->

# KNOWN ISSUES — history of open entries (archive 001)

Open entries as they stood at `b4e390c`, moved here **verbatim** on 2026-12-21 when the live file
took its open-only shape (about 25 lines an entry). Each live entry keeps what happens, the cause,
the workaround, the real fix and what must not be undone, and points here for the dated story:
the measurements, the instances, the fixes of its closed halves. Where the two disagree, the live
entry is current.

## KI-113 — the concept map no longer matches the code: 19 layer breaks, 16 unowned modules, 9 import cycles — OPEN (filed 2026-12-16)

**What happens.** `docs/architecture.md`'s `## Concept map` (drafted 2026-11-10) names, for each
group of modules, the paths it owns and the groups it may import. Checked against the import
graph with a local lint, the code breaks it in three ways:

- **19 layer breaks (G004).** 17 are `apps/api` importing ingest or model-access modules directly
  (`services.py`, `routers/sources.py`, `routers/library/documents.py`, `routers/chat.py`,
  `routers/health.py`, `models/sources.py`, `routers/library/extraction_record.py`), which the
  Renderers row does not allow. Plus `pipeline` → `ingest/cache`, and `eval/adapters` →
  `synthesis` and `chat_controller/events`.
- **16 modules no concept owns (G006),** all newer than the map: `read_surface/` (5 files),
  `mcp_server`, `source_checks`, `document_checks`, `record_lookups`, `retrieval_scope`,
  `turn_details`, `chat_modes`, `chat_setup`, `context`, and the two package `__init__`s.
- **9 import cycles (G001),** e.g. `provenance` ↔ `synthesis`, `chat_setup` ↔ `conversations`,
  `ingest/record` ↔ `library/documents` ↔ `library/summary`, `ingest/tables` ↔ `tables_marker`,
  `library/chunks` ↔ `library/source_view`, `knowledge/gap_suggest` ↔ `gaps`.

**Why it matters.** The map is how a session finds where code belongs, and the feature files'
coverage step reads it. A stale map sends new code to the wrong place; a layer break means the
"thin shell" rule for `apps/` (AGENTS.md) is not what the code does.

**Not decided.** Each break is either a fix in the code or a row of the map that should allow it
(the map's own comment already admits upward edges). Which, per break, is the owner's call.

**Not part of this issue:** the same check lists functions with no caller; most are FastAPI
route handlers.

## KI-99 — after an upgrade, the window draws the older app's saved lists and stays blank — FIXED 2026-11-26 in `739453bf`, shipped in 0.8.0; the root boundary OPEN (filed 2026-11-26)

**What happens.** 0.8.0 installed over 0.7.3: the window is blank on every launch, the engine
healthy on 8001, the page making no request to it. The page's error, read through
`WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=9222`: `TypeError: Cannot read
properties of undefined (reading 'folders')` in the chat list's label line.

**Cause.** The window keeps its lists in `localStorage` (`provenote.lastSession.*`,
`lib/core/lastSession.ts`) and draws them before the engine answers. The copies carried a format
number, 1 since they landed, and no app version. 0.7.3's chat rows lack `labels`, `mode_name` and
`folders`; 0.8.0 read them as its own, `labelLine(c.labels)` threw at mount, and the fetch that
would have replaced the copy never ran.

**Why no gate saw it.** RG-012 and every sandbox walk start from a fresh window profile; the
upgrade test compared records through the API, never the window over a 0.7.3 profile.

**Fix.** A copy is stamped with the app version (Vite's `__APP_VERSION__` from `package.json`) and
read back only by the same version: an upgrade or a downgrade starts without copies. Tests in
`lastSession.test.ts`. **Do not undo:** reading a copy across versions brings this back on the next
shape change.

**Still open.** An error at mount blanks the whole window: no `<svelte:boundary>` at the root says
what failed. **Workaround if it returns:** remove the four `provenote.lastSession.*` keys through
the debug port above.

## KI-94 — a local Ollama reached through the OpenAI-compatible adapter cuts the answer prompt and the answer cites nothing — OPEN (filed 2026-11-15)

**What happens.** The same `qwen2.5:7b` answers with citations through the Ollama adapter and with
none through the OpenAI-compatible adapter pointed at Ollama's `/v1`. Found by H4's adapter column
(spec `docs/specs/eval-harness-chat.md`, the `qwen-7b-v1` column): citation coverage 0.000 against
0.417 on the same four smoke cases, 2026-11-15.

**Measured (2026-11-15, eval data home of the 28 public papers, one question, 10 sources).** The
answer prompt is 18,271 characters. Ollama's native `/api/chat` with the app's `num_ctx` of 8,192
reads 5,354 prompt tokens; its `/v1/chat/completions` reads 2,050. The start, which asks for
citations, is what goes, and the call succeeds.

**Cause.** KI-66's cut, back through ADR-060's adapter. The Ollama adapter asks the server for
`OLLAMA_CONTEXT_TOKENS` (`config.py`); the OpenAI-compatible request carries only `model`,
`messages` and `stream` (ADR-060 choice: nothing else), so Ollama falls back to its default window
(about 4,096) and keeps only the end of a longer prompt.

**Who meets it.** A person who adds their own Ollama as an OpenAI-compatible server in Settings
(ADR-060 makes that a normal setup). The app has a cut warning (`providers.prompt_cut_note`), but
it needs the server to report usage, and local streaming reported none to the app in H4's smoke
run (`turn_input` 0 on both adapters): whether the warning shows in the window is not checked.

**Not decided.** Ollama reads `OLLAMA_CONTEXT_LENGTH` from its own environment; the app could say
so for an Ollama address, warn when a compatible server's window is unknown (KI-66's rule), or
route an Ollama address to the Ollama adapter. Each is a change to ADR-060's surface. H4 records
the gap as it is; the baseline's `qwen-7b-v1` column carries it.

**2026-11-17, A5.** The app now fits each turn to a window it knows (`docs/specs/context-handling.md`):
for a compatible server that states none, the floor of 8,192 tokens, said on the answer. That does
not reach this cut: Ollama's `/v1` keeps about 2,048 whatever the app fits to, because the request
still sets no window. Still open, with the same three routes.

## KI-89 — the author scan stores a sentence of body text as a document's authors — OPEN (filed 2026-11-05; the guard landed in `9f5ee8c`, rows stored before it need a hand)

**What happens.** `metadata_extractor._extract_authors` takes the first of the 15 lines under the
title that `_looks_like_author_line` accepts: under 400 characters, a capital first letter, no
affiliation word, no e-mail, no discourse lead, and a comma, an *and*, initials or a *By*. A sentence
passes every one of those. The public case is `pointer_networks_vinyals_2015.pdf`: no line of its
author block passes (each name shares its line with an affiliation), and the head's 3,000-character
cut leaves the second Introduction paragraph as a ~260-character fragment, so the authors became
*"Nonetheless, these methods still require the size of the output dictionary…"*.

**Why it matters.** Since `1123b3d` the app's own index run fills blank title, authors, year and DOI
from `extract_metadata` (`ingest._fill_missing_metadata`), so this reaches every newly indexed
document, not only a *Re-run… › Metadata*. Like KI-54's journal title it is plausible at a glance
and wrong.

**The fix is structural, no word list** (`_reads_as_prose`, `9f5ee8c`, 2026-11-05). In a name list every
lowercase word is a particle (*de*, *van der*) or a connective (*and*), so lowercase words come in runs
of at most three (*and van der*). A candidate with a run of four or more is prose when it also has
more lowercase words than capitalised ones, or opens like a sentence (one capitalised word, then the
run). It loses, and the scan goes on to the next line or to None. The second condition keeps a
name-heavy line with a role phrase (*"…, on behalf of the X Consortium"*); a journal name has runs of
two and stays KI-54's. Tests in `tests/unit/ingest/test_metadata_extractor.py` (KI-89 block): the
prose cases fail without it; a 23-name list, *de*/*van der*/*de la*/*y*, *and*, the three-word
boundary, a consortium credit and three journal names pass.

**Measured 2026-11-05** on a private library, the extractor before and after the guard: no correct
author list was lost, and every value that changed had been wrong before.

**What is left.**
- `colbert_khattab_2020.pdf` keeps its ACM reference line (*"Omar Khatab and Matei Zaharia. 2020.
  ColBERT: … DOI: …"*): not prose, the right authors followed by the paper's own citation, so the
  guard correctly leaves it. Cutting such a line at its `. YYYY.` is a separate, narrower fix.
- Other wrong shapes, not prose: an affiliation, a lecture header, an all-caps section heading, an
  editor's line with an affiliation, a venue and copyright footnote. Short sentences: KI-115.

**The stored rows stay wrong after a re-run.** Where the guarded extractor returns None, neither
runner writes None over a value: `reingest._rerun_metadata` sets only the fields it found, and
`metadata_enrich` fills only NULL columns. **Workaround:** correct them in the metadata editor (an
ADR-013 override). Open question: should a metadata re-run clear a field the extractor no longer
finds? It is what the re-run's own docstring argues (`Document.authors` holds nothing but the
extractor's last answer), and it would also clear KI-26's stale titles.

## KI-88 — two `library.db` files whose paths read alike share one search index — OPEN (filed 2026-11-05)

**What happens (driven on a copy, 2026-11-05).** When the data folder's path holds a non-ASCII
character, the vector stores move to `%PROGRAMDATA%\doc_assistant\chroma\<sha1 of the path>` (KI-11,
`config.chroma_base_for`). The hash is of the path's text, and nothing checks that a store belongs
to the `library.db` beside it. So two different `library.db` files that answer to the same path open
one store.

Seen with an engine started from inside a packaged (MSIX) Windows program: Windows shows such a
process its own private copy of `%LOCALAPPDATA%`, while `%PROGRAMDATA%` is the real one. The engine
opened an empty `library.db` beside the real library's store and showed:
- the real library's chunk count on the status bar and in *Getting started*;
- an empty Library;
- from `/api/compare`, passages of a document the Library does not list (retrieval reads only the
  store, `pipeline.py`).

**Why it matters.**
- Writes are shared too (by reading, not driven): an engine started that way would add chunks to the
  real store, and a full command-line ingest there would sweep the real library's chunks as orphans.
- Any second `library.db` at an accented path shares the store the same way: a deleted and recreated
  folder (KI-86), or ADR-062's *Start a new library* (its step 5).

**Workaround.** Start the engine from an ordinary terminal or the installed app, never from inside a
packaged program.

**Fix direction:** the store records which library it belongs to: an id written into `library.db`
and beside the store at the first index. At start-up the engine compares the two. A mismatch is a
state (ADR-062 choice 4's *search index* fault), and the engine does not serve that store. Hashing
the folder's real location (`resolve()`) would separate the MSIX case, but not a recreated folder,
and it may orphan existing users' stores. Test: two data homes that hash alike.

## KI-87 — Settings › Documents calls the documents folder *Library folder*, so a library reads as open when it is not — PARTLY FIXED 2026-12-19 (filed 2026-11-05)

**What happens (seen in the installed 0.7.2).** The top of Settings → Documents read *Your documents
→ Library folder* and showed `source_dir`, the folder documents are read from. The library itself,
its data home with `library.db` and the index, was shown much lower, under *Corpus → Data home*. With
`source_dir` pointing inside another library's folder, the top line named that other library and
read as if it were the open one. The folder picker (`chooseLibrary`, no default path) also opens in
the last folder used, which can be one level below a library.

**Fix direction:** one name per thing: the top field becomes the documents folder, and the open
library (its path and counts) heads the tab with *Open another library…* beside it; the picker
starts at the open library's parent; a folder with no `library.db` whose parent holds one could say
so. Drive it in the installed build with two libraries.

**Built 2026-12-19:** *Settings › Documents* now says *Documents folder*, and the open library has
its own page, *Settings › Storage*, headed by its path with *Open another library…* beside it.
**Left:** where the folder picker starts, a word for a folder whose parent is the library, and the
drive in the installed build.

## KI-59 — the bibliography cut drops everything after the References heading: about a quarter of what it removes is appendices, methods and late-emitted sections — OPEN (found 2026-10-01 while measuring body-only presence)

**What happens.** `keywords.strip_reference_section` (`src/doc_assistant/knowledge/keywords.py:511-534`)
returns the text before the first whole-line References or Bibliography heading past the document's
halfway mark. Everything after that heading goes, not only the reference entries. Three readers use
it: the keyword extractor (`keywords.py:980`) and, through `definitions._body_chunks`
(`knowledge/definitions.py:180-200`), the definition and usage-example scan and the written-form vote
(`knowledge/written_forms.py:76`).

**Measured 2026-10-09 on prose passages of a private library**
(`tests/eval/baselines/prose_parents_2026-10-09.md` §5 holds the table). The cut removes 16% of the
text, and 23% of what it removes sits in sections that are not back matter: appendices,
supplementary material, methods placed after the references, and in a few two-column PDFs a section
the extractor emitted after the reference heading (a conclusion, for one). The split is a classification of each
later heading by its words, read through by hand; it errs both ways. Body text that follows the list
with no heading of its own is not counted. A first measurement (2026-10-01) also counted figure
chunks and read higher (KI-62).

**What it costs today.** Keywords, definition candidates, usage examples and written forms never see
that text. A term defined in an appendix has no candidate from it.

**Why it surfaced.** Presence reads the whole text, reference lists included, so some
concept–document pairs exist only past the cut. Moving presence to body text with this cut would
drop the pairs that are mentions in a content section along with those in reference lists.

**Fix shape (not built).** Remove the reference section, not the tail: end the cut at the next
heading that is not itself a reference or back-matter heading. Every reader's output moves, so the
fix carries a before/after for the per-document keywords, the definition candidates and the written
forms.

**Do not undo:** the cut itself. Without it a bibliography's surnames dominate the keywords
(the function's docstring, `keywords.py:516-521`), and reference titles pass for first mentions of
a concept (`definitions.py:183-185`).

## KI-58 — CI on `main` goes red and nobody sees it: three times now, the last for five days and seven pushes including a release — OPEN (filed 2026-09-10; the session-start check is wired, the shape is not closed)

**2026-10-17, a silent variant: CI did not go red, it hung.** `93edbe6`'s run sat "in progress"
for three hours in `test_ingest_rebuild_preserves_library` (and again on a rerun, same place): the
extraction pool forked a multi-threaded process on Linux and the two children deadlocked. Every
green run before it had logged Python's "multi-threaded, use of fork() may lead to deadlocks"
warning for that test. Fixed by spawning on every OS (`ingest/workers.py`); the pytest step now
has `timeout-minutes: 20`, so a hang turns red. The session-start check reads `in_progress` as
"not yet", so it saw nothing wrong.

**The shape.** Every gate is green on this Windows box, the baton says so, and `main` is red on
Linux for days. Three instances: `uv.lock` left at 0.4.0 (the install step died before any gate
ran, 2026-08); the Docker image with no job at all (2026-08-01 → 09-04); and 2026-09-02 → 09-07,
where two tests passed here only because `data/library.db` exists and one test built a
Windows-only path variant — seven red runs, the v0.6.0 tag among them, unnoticed until a
close-out session opened Actions (DEVLOG 2026-09-07 (3)).

**Why it recurs.** Nothing in the session protocol *reads* CI. The baton records what was run
locally; the only dev box is the platform CI does not run on. "Every gate green locally" is therefore a true sentence about the wrong
machine.

**Wired 2026-09-10, in the local session-start check:** `gh run list
--branch main --limit 1` runs in the session-start floor and the checklist says what to do with
a red line. That makes the state *visible*; it does not make the two platforms agree.

**Still open — the two halves that would close it:**
- a **Windows CI job** (ROADMAP **76** — until 2026-09-16 this pointed at row 60, which never carried it; the shipped installer is Windows and no job runs there;
  the inverse blindness is just as likely), and
- ~~a shared `empty_library` fixture in `conftest.py` (also ROADMAP 76) so no test can pass on this box because the
  real library exists (DEVLOG 2026-09-07 (3) "Opens")~~ — **done 2026-10-01**, see the note below.

**2026-10-01 — the wired check can print a stale run.** At a session start the keypoint's
`gh run list --branch main --limit 1` printed a failed run from 2026-09-04 while `main` was green.
Reproduced once: the first call
returned the old run and the next call the current one. The cause is not established — it was seen
twice in one session and not since. Until it is: when the keypoint prints a red or an old line,
run it again and compare the run's commit with `git rev-parse origin/main` before acting on it.

**2026-10-01 — the shared fixture landed, as a data directory of the suite's own** (KI-60, closed):
`tests/conftest.py` points `DOC_DATA_DIR` at an empty directory before `config` is imported, so no
test can read or write this box's `data/` — and none can pass here because the working library
exists. That closes the second of the two halves below. The Windows job is untouched.

**2026-10-01 — a fourth instance, and the first one seen the same day.** `07f4b50` passed every
gate here and failed in CI at the new secret-scan step (run 36892884458). This time the blind
platform was this box: the scanner read files in cp1252 and skipped 47 of them, so Linux reported
three findings Windows had never seen (KI-61). `main` was red for 2 h 12 min with no push on top
of it; it was seen because the session read the run after the user's push — the habit wired
above, not a new control. Fixed in `bc9a419` (run 36909157150, green). **What it adds to the
shape:** a control that only runs in CI gets one run on Linux before it is called done (WSL here:
uv + Python 3.12, the venv under `~`); and the Windows job below would have shown the two
verdicts side by side in one run.

**2026-10-09 — a fifth instance, seen within minutes.** `b50941a` (a frontend change, ROADMAP 96)
failed both audit steps in CI (run 37933120201): pip-audit on two advisories published since the
last green run eight days earlier (fsspec, multidict), `npm audit --audit-level=high` on one
(source-map-js). Tests, lint and types passed; the secret scan, which runs after pip-audit, was
skipped. Seen because the session read the run before continuing with the next piece of work, and
stopped to fix it. The local gates could not have caught it: the hooks do not audit, and
`just audit` would have had to be run by hand before a commit that touched no dependency.
**What it adds to the shape:** this is the second push in eight days that changed no dependency
and turned `main` red (the first was `a5bb634`). A blocking audit in CI with nothing that looks
between pushes makes every push pay for whatever was published since the last one — the case for
alerts or a scheduled audit run, not decided.

**2026-11-11 — a sixth instance: five days, seven pushes, the release commit among them.** From
the title-bar merge `5ed8bf5` (2026-11-06) to `823bf3b` (chore: release 0.7.3), every CI run on
`main` failed one test, `test_every_tracked_app_file_is_shipped_or_named_as_not`: ADR-065 added
`apps/desktop/src-tauri/tauri.windows.conf.json` without classifying it for preflight. The local
gates at each commit ran the tests of the code touched, which did not include that test. Seen only
by the release's full gate. Fixed by listing the file in `SHIPPED_PATHS` (DEVLOG 2026-11-11 (2)).
**What it adds:** a new file under `apps/` fails a test no commit-time check runs; the session-start
`gh run list` line exists, but no session between those pushes read it before working.

**Do not undo:** the `gh run list` line in the keypoint. If `gh` is unavailable offline, the floor
fails — that is the honest state ("you do not know if `main` is green"), not a bug to suppress.

## KI-54 — the title picker chooses a bare journal name over the paper's own title — OPEN (filed 2026-08-30; rare, not systemic)

**Found by driving the per-part re-run (ADR-048) over a real document:** it stored the journal's name
as the document's title. Authors and year were both correct, so this is the title candidate alone.

**It is not the `~~` bug, which is fixed.** The same run first stored the name with its strikethrough
markers, because `_clean_markdown` stripped `*` and `_` but never `~`. That is a one-line fix with a
guard test (`test_clean_markdown_strips_strikethrough`) and it is done.

**The machinery to prevent this exists and did not fire.** `metadata_extractor` already knows about
this class — its `_JOURNAL_HEADER` comment says outright that *"the journal line is usually the H2"*
and that dropping the old H1-over-H2 preference (KI-26) surfaces exactly this. `_JOURNAL_HEADER`
matches a *dated* header (`J. Physiol. (1952) 117, 500-544`); a bare journal name with no year or
volume on the line matches nothing, so nothing skips it.

**Why it matters.** `docLabel` prefers the title, so the wrong string becomes what the library grid,
the breadcrumb and the search index show — and it is *plausible*, which is worse than blank: a user
scanning tiles has no cue that it is wrong. With no title the grid shows the filename, which is more
honest.

**Do not fix it by listing journal names.** `_SKIP_HEADINGS` takes terms that "can never be a real
title", and one journal's name is corpus-tuning — the robustness contract's exact prohibition. The
fix is structural: a title candidate that is a bare periodical name (no verb, title-case, matches a
journal-ish shape, and appears above the author block) should lose to the candidate below it.

**Measured 2026-08-30 on a private library:** one title was this bug, so the structural fix is not
yet worth its risk: it would be new heuristic risk across every row to correct one. A screen for
"short, title-case, no verb" does not discriminate and should not be reused as a detector: it simply
describes a normal machine-learning paper title (`Neural Turing Machines`, `Pointer Networks`).

**The lead-in half is FIXED 2026-08-30.** A candidate ending in `:` is a lead-in to something else,
never the thing itself, so `_is_skippable_heading` now rejects it — real titles carry their colon in
the *middle*, which the guard leaves alone. Rejecting `Preprint of the paper:` let the picker fall
through to the actual title, **`AI Usage Cards: Responsibly Reporting AI-generated Content`**, which
contains a mid-string colon and so doubles as proof the guard does not over-reach. Guarded by
`test_a_candidate_ending_in_a_colon_is_a_lead_in_not_a_title` (fails without it).

**Workaround:** the metadata editor. A user's own title is an ADR-013 override in `DocumentMeta`,
so it survives any number of re-runs.

## KI-47 — scanned-PDF extraction silently depends on Tesseract being on PATH, an undeclared optional dependency — OPEN (2026-08-19)

**Found:** 2026-08-19, re-extracting a scanned paper. The same code, the same pinned dependencies and
the same PDF produced **0 characters on 2026-08-08 and 34,600 eleven days later**. Nothing in the repo
changed: PyMuPDF4LLM discovers a `tesseract` binary on `PATH` and OCRs pages that have no text layer,
and that binary reached the machine's `PATH` at some point between the two dates.

**Why it is a defect and not a happy accident.** Extraction output is supposed to be a function of
(source bytes, extractor code, extractor config, dependency versions) — that tuple is literally
what `ingest/cache.py::extraction_fingerprint` hashes (KI-40). An external binary's presence is in
none of it, so:
- **the cache cannot see the change.** The stale, near-empty extraction stayed "fresh" forever; its
  fingerprint still matched the live one exactly. Only deleting the cache entry by hand recovered
  the document.
- **two installs of the same version produce different libraries** from the same PDF. One user's
  scan is 15 pages of text; another's is `extraction_health='broken'`.
- **the shipped installer almost certainly has no OCR at all.** `tesseract` is a system binary, not
  a Python package; `doc_assistant_api.spec` never mentions it, and neither do `README.md` or
  `docs/setup.md`. So the desktop app's behaviour on a scanned PDF is the *0-character* one.

**Not fixed here, and the fix is a decision, not a patch.** ADR-039 (OCR sidecar, still
**proposed**) is the designed answer and deliberately makes recovery **opt-in and marked as
OCR-derived**; what happens today is neither — recovered text enters as ordinary prose that
retrieval and citation cannot tell apart from a real text layer. Options: declare the dependency
and detect it explicitly (fingerprint it, so the cache invalidates), bundle it, or suppress the
implicit path and let ADR-039 own recovery.

**Until then:** a document's extraction quality is only reproducible on a machine whose PATH you
know. `RG-025`'s measurement of that OCR
(`tests/eval/baselines/ocr_quality_middleton_2026-08-08.md`) remains the evidence that the *text* is
worth retrieving; this entry is about the *trigger*.

## KI-46 — the orphan sweep cannot see a zero-chunk document, so a recovered file leaves a permanent duplicate row — OPEN (2026-08-19)

**Found:** 2026-08-19, immediately after the re-extraction in KI-47. `doc_hash` hashes the extracted
*text*, so recovering a document mints a **new** identity — and the pre-change row survived every
cleanup pass, leaving the paper in the library **twice**, one row healthy and one `broken` with 0
chunks.

**Root cause, one line.** `ingest/cleanup.py::cleanup_orphans_sqlite` builds its candidate set from
**Chroma metadata** (`get_all(db_for_metadata)`), so only hashes that have *chunks in the vector
store* can ever be classified. A document with **zero chunks was never in that set**, so
`_find_orphan_hashes` never sees it and the row cannot be removed — not by an incremental ingest,
not by a full one. Verified: a full ingest ran cleanup and left the duplicate.

**Why it matters more than one row.** This is precisely the shape of every *recovery*: a broken
document has no chunks by definition, so the moment its extraction starts working it duplicates
itself. If ADR-039's OCR recovery is ever enabled over a corpus, it duplicates every scan it heals.

**Workaround:** delete the stale row directly via `session.delete(row)` — the same call cleanup
uses, so the FK cascades drop outbound citations and `doc_similarities` — guarded on
`chunk_count == 0` plus the existence of a healthy sibling. **Deliberately NOT
`library.documents.delete_document`**, which is the app's user-facing delete and sends the **source
file to the Recycle Bin** (ADR-014) — the surviving identity needs that file.

**The fix:** seed the orphan scan from the SQLite `documents` table as well as from Chroma, keeping
the existing "a source that extracts empty is left untouched" guard so a transient extraction
failure still cannot delete live chunks. Related: RG-027 / ADR-042 (document identity is
content-derived, which is what makes recovery mint a new id at all).

## KI-45 — citation resolution is **frozen at extraction time**, and its surname+year rule needed no title agreement — **PART 1 FIXED 2026-08-26**, part 2 (freshness) OPEN

> **2026-08-26 — precision fixed.** `match_to_library`'s rules 2 **and** 3 now call
> `resolution_is_credible` before accepting a match, so surname+year only *narrows the candidates*
> and the title decides. One predicate, shared with the read-side guard, so they cannot drift apart
> again. `--reresolve` re-points stored rows without re-extraction. On the library measured it
> dropped the false links and added many true ones, each inspected by hand.
>
> **A word-coverage test had to be added on top of the ratio.** The first version of the fix
> created three *new* false links — "Bidirectional recurrent neural networks" → "Relational
> recurrent neural networks" (0.91) and "…grammars" → "…regularization" (0.80). Two long titles
> differing in one decisive word are mostly the same characters, so `SequenceMatcher` cannot see a
> substitution; comparing the *sets* of words can. Every false link scored coverage **0.75**, every
> true one **0.88+**, so `MIN_TITLE_WORD_COVERAGE = 0.80` sits in an empty band. **Found by reading
> the proposed links rather than trusting the count** — the same discipline this issue exists to
> enforce.
>
> **Part 2 (freshness) remains open:** resolution still re-runs only when asked, so ingesting a
> paper does not re-point references that name it. `--reresolve` is the manual form of the hook
> that would close it. The read-side guard stays — the database can still receive rows from older
> code paths, and defence in depth here costs one string comparison.

**Found:** 2026-08-10, building the Library's References block, whose one interactive feature is
"a reference already in your library is a link". Measured before shipping it, and the feature was
resting on data that is wrong in both directions.

**Two independent defects, same function** (`ingest/citations.py::match_to_library`, written
through `scripts/extract_citations.py::_persist`).

**1 · Most of the links that existed were false.** Rule 2 matched on **first-author surname + year
with no title comparison at all** (`citations.py:424-434`). On a library holding many papers of one
year by common surnames it fires constantly: a reference resolved to a paper
from an unrelated field.

**2 · Resolution never re-runs.** `_persist` returns early when a document already has citation
rows (`extract_citations.py:83-84`, no `--force`), and `target_document_id` is computed **only at
insert time**. So each row records what the library looked like the day that document was parsed.
A library that grew, or whose titles and DOIs were filled in later, misses true links.

**The read-side guard (2026-08-10):** the References block **re-checks every stored resolution at
read time** before presenting it as a link — `library/citations.py::resolution_is_credible`: exact
DOI, or title ratio ≥ `FUZZY_TITLE_THRESHOLD`, or one normalised title contained whole in the other
(which recovers the true match the regex prefixed with an author-list tail, scoring 0.78). A
rejected resolution keeps its place in the list and loses only its link — the paper does cite it.
The other consumers of `Citation.target_document_id` read the stored rows without it:
`similarity.document_connections` → `cited_by` (the "Cited by" list in the Connections block) ·
`citations.graph_subgraph` (the citation-network view) · `knowledge/concept_skeleton.py:1160` →
`citation_pairs`, **fed to the concept graph's provenance annotators** · `commands.py:193-206` (the
CLI citation display). *(`knowledge/wiki.py` is **not** among them — its `target_document_id` read
at `:352` is `DocSimilarity`, not `Citation`.)*

**What closes part 2:** resolution re-runs when the *library* changes, not only when a document is
parsed. Ingesting a paper should re-point references that name it.

**Do not raise the read-side threshold to compensate** — measured, the false links score 0.11-0.37
and the true ones 0.93-0.99. The separation is clean; the defect was upstream.

---

## KI-44 — a sidecar-only enrichment can only reach retrieval through a **global `--rebuild`**, so the figure pass is O(corpus) to publish — OPEN (2026-08-09)

**Found:** 2026-08-09, running `describe_figures`, then `ingest`. The ingest was a **no-op**:
`--dry-run` reported every document as unchanged, and the store held **0 figure chunks** afterwards.
Nothing says so: the run exits 0.

**Mechanism, one line** (`src/doc_assistant/ingest/__init__.py:175`):

```python
if h in indexed:          # h = hash of the EXTRACTED markdown
    return "skipped"
```

Figure chunks are materialised inside `process_one_document` (`figure_units(document_id)`), *after*
that gate. But a VLM description writes only the `Figure` sidecar — it cannot change the extracted
text, so `h` is unchanged, so the gate skips the document and the figure chunk is never built. The
enrichment layer produces data that only the ingest path may publish, and the ingest path's freshness
test cannot see that the data changed.

**Consequence, and why it is not just an inconvenience.** The only way through is `ingest --rebuild`
— a **global** wipe and re-embed of every chunk in both stores: minutes at about a hundred
documents, and against the project's own robustness contract (~10,000 documents)
`docs/performance.md`'s ~3.6 h of embedding, to publish a sidecar that changed nothing about the
text. It also drags in KI-43's risk surface — a rebuild is exactly the operation that re-derives
ids — for a change that touched no document's content.

**Workaround:** `ingest --rebuild`, with the id and sidecar counts taken before and after (KI-43's
interim check, run by hand). Do not skip the counts — the rebuild is silent about loss.

**Fix, not yet built.** The gate needs a freshness signal that includes the sidecars a document's
chunks are built from, not only its extracted text — e.g. fold a cheap figure-state fingerprint
(count + max description timestamp per `document_id`) into the skip decision, so a document whose
figures changed is reprocessed and one whose text and figures are both unchanged still costs 0.4 ms.
That is the same shape as `sparse_index`'s fingerprint, which already solves this problem correctly
for its own index. Scope it against ADR-042 (KI-43) rather than before it — both are about what
identifies a document's derived state.

**The rule this earns:** *if a layer is the only writer of the chunk store, its freshness test must
cover every input that layer reads — otherwise a sidecar can be updated and silently never published.*

## KI-43 — a document's identity is its *extracted content*, so any extraction change orphans every id-keyed sidecar — **LARGELY CLOSED by ADR-047** (2026-08-25)

> **2026-08-25:** `_existing_document_id` now falls back to the **source path** when the text
> hash misses (ADR-047), so a re-extraction keeps its id and its sidecars.
> **Still open in one direction:** identity is now path-shaped, so a file *moved* between
> folders is still a new document. That remainder is RG-027's, not this issue's.

**Found:** 2026-08-08, when the `figures` table read **0 rows** after a chunking sweep's rebuilds.
The few rows it had held before were themselves the residue of earlier decay: a re-derive produced
about thirty times as many.

**Mechanism, one line** (`src/doc_assistant/ingest/__init__.py`):

```python
document_id = _existing_document_id(h) or str(uuid4())   # h = hash of the EXTRACTED markdown
```

Identity is keyed on extracted **content**. Same bytes ⇒ same id ⇒ sidecars stay linked. **Different
bytes ⇒ a brand-new UUID**, and every id-keyed sidecar (`figures`, `chunk_epistemics`,
`concept_presence`) is orphaned and swept. The comment directly above it claims a re-ingest "reuses
the existing row's id so its figures + other id-keyed sidecars stay linked", which is true *only*
while extraction output never changes — and it changes often:

- an extractor fix (the 2026-08-07 text-layer fallback — which fires on exactly the image-heavy
  documents that *have* figures, so the correlation is causal, not bad luck: every document that
  owned figures changed id in that sweep);
- a PyMuPDF / PyMuPDF4LLM upgrade;
- **the project's own table splice** — `extract_tables_marker` rewrites the cached markdown, and its
  docstring already concedes "a content change drops that doc's sidecar enrichment", which is the
  same defect acknowledged in one place and denied in another.

**Why it is invisible:** nothing warns. The rebuild's own log says the registry "(folders, tags,
metadata, figures) is preserved". No count is compared before/after, and the sidecars are re-derived
by separate runners nobody re-runs, so the loss surfaces only as "the image pipeline doesn't work".

**Workaround:** after **any** change to extraction, a table splice, or a PDF-library upgrade, re-run
the enrichment chain — `extract_figures --apply` at minimum. It is idempotent and cheap.

**Fix: decided in `docs/decisions/ADR-042-document-identity-is-the-source-not-its-extraction.md`
(2026-08-08, proposed).** Identity becomes the **source file's bytes** (a new `source_hash`), while
`doc_hash` keeps its cache/extraction-version job — no single hash can serve both, because one must
change when extraction changes and the other must not. The ADR also forces the sidecar split this
issue exposed: **source-derived** (`figures` + PNGs, ADR-039's OCR artifact — a function of the PDF,
must survive) vs **extraction-derived** (`chunk_epistemics`, `concept_presence` — genuinely invalid
when chunking changes, so they must be **invalidated loudly**, not deleted silently).

**Interim, adopted by the ADR and still worth having afterwards:** make the rebuild count id-keyed
sidecar rows before and after and **fail loudly on a negative delta**. It does not prevent the loss;
it ends the silence, and it verifies the invariant rather than assuming it.

**Unbuilt and gated:** the migration + backfill are unvalidated — **RG-027** owns proving that the
backfill preserves every existing sidecar link and that the source file is always available and
stable to hash.

**The rule this earns:** *if derived data is keyed on an id, that id must be as stable as the thing
it describes. Keying identity on content makes every improvement to extraction a silent data loss.*

## KI-36 — `qwen2.5:7b` cites less than the other models: 70% of sentences, against 89% for `llama3.1:8b` and 83.5% for Haiku — OPEN, narrowed to qwen (2026-11-15; filed 2026-08-05 as a local-model floor)

> **2026-11-15 — re-measured on the fixed build: the floor was mostly the cut.** Same 27 cases,
> three runs, Ollama logging `truncated = 0` on every call: `llama3.1:8b` 89.3% pooled (was 36.4-37.6%),
> `qwen2.5:7b` 70.0% (was 13.5-18.0%); answers citing nothing 0 of 81 and 1 of 81 (were 12 and 18 of
> 27). Pipeline adapter, not the controller. `tests/eval/baselines/h4_retrieval_and_citation_2026-11-15.md`.
> The rest of this entry describes the cut prompt. **Narrowed to `qwen2.5:7b` (the user,
> 2026-11-15):** the llama half is closed; qwen still cites less than the paid model and llama.
>
> **2026-10-26 — this measurement is probably confounded (KI-66).** Until then every answer prompt
> to Ollama rode its default window and was cut to its last ~2,050 tokens when longer, which drops
> the instructions to cite; on the RG-012 questions `llama3.1:8b` went from 0 to 3 cited answers once
> the window was set. The local rates below were taken with that cut in place. Re-measure them on the
> fixed build before treating the gap to Haiku as a model property.

**Found:** 2026-08-05, measuring what KI-35 turned out not to be. Format was never the problem;
**coverage** is. The prompt's first rule is *"Cite EVERY substantive claim"* (`prompts.py:47`).

**Method.** A private question set on a private library, run through the real `ChatController`.
**The cases whose source document is degraded were excluded first** (ROADMAP **EX1** / ADR-039: the
app already labels those documents `broken` or `marginal`). A case whose document is unreachable has
nothing to cite; mixing the two confounds the measurement.
27 cases, 1 repeat, shipped settings, `ollama/llama3.1:8b`, $0. Provider forced through
`app_settings.get_llm_selection` (see the trap in KI-38 — env vars cannot do it).

**Measured.**
- **Pooled sentence coverage: 79/217 = 36.4%.** Mean per-answer 0.491, median 0.545.
- **The distribution is bimodal, not mediocre:** **11 of 27 answers cite nothing at all** (coverage
  exactly 0.000) and **9 cite ≥85%**. Almost nothing sits in between. An answer either cites
  properly or not once — so this is a *mode* the model falls into, not a per-sentence tendency.
- Of the 11 zero-citation answers, **8 are substantive uncited assertions** and 3 are refusals
  (KI-37). The 8 are on-topic, plausible, and read exactly like the cited ones.
- **138 claims flagged `unsupported`** across 27 answers; 122 of those on non-refusal answers.

**THE DECIDING COMPARISON — the same prompt gets 81% from a paid model. This is a local-model
capability floor, not a prompt bug.** Identical cases, corpus, retrieval and prompt:

| provider / model | pooled coverage | median | answers citing **nothing** |
|---|---|---|---|
| `anthropic/claude-haiku-4.5` | **155/191 = 81.2%** | 0.875 | **0 / 27** |
| `ollama/llama3.1:8b` (shipped local default) | 79/217 = 36.4% | 0.545 | 11 / 27 |
| `ollama/qwen2.5:7b` | 40/296 = 13.5% | 0.000 | 18 / 27 |

Haiku's *worst* answer (0.333) still beats llama's median, and **no** Haiku answer failed to cite.
Two consequences: **(1) the prompt is not the defect** — a sixth citation rule cannot be what
separates 81% from 36%; **(2) `llama3.1:8b` is the better of the two locals and is already the
default**, so there is no better choice to switch to among what a local user has.

**What this makes it: an honest limitation of the free path, to be documented, not a bug to fix
before release.** The integrity layer is *working* — it correctly reports that a local model's
answers are largely uncited. The product problem was that a first-run tester on Ollama met a wall
of flagged claims with no explanation that the provider is the reason.

**✅ SURFACED 2026-08-05** — `ProviderSetup.svelte`'s Ollama card now states the gap where the
choice is made (and it is the ongoing switcher too, being embedded in `Settings.svelte`), with the
run size and corpus named so it is reproducible, closing on what stays true: *"Answers stay grounded
in your documents; more claims will simply show as uncited."* Inform, don't block — nothing is
gated. **Re-measure before editing those numbers**; the method is the DEVLOG's 2026-08-05 (2) entry.

**Still open here:** the coverage gap itself. Whether it is worth *closing* (few-shot citation
examples in the prompt for local providers? a post-hoc citation-attachment pass?) is an
eval-harness question with a control, not a prompt edit — and it is explicitly not a release
blocker now that the user is told.

**`[Source n]` — KI-35's premise — appeared 0/54 times** across both models. It was a one-off, not
a behaviour. (`qwen2.5:7b` does use the bare-list `[2, 4]` form, which the tolerant parser resolves —
the 2026-07-14 tolerance is earning its keep, just not for the form KI-35 named.)

**Two genuinely unresolvable forms did appear, and neither is the one that was filed:**
- *"According to Source 6 `[<file name>.pdf]`"* — the number is
  **outside** the bracket and a **filename inside**. No parser resolves it; all 14 sentences flagged
  despite the prose attributing every one. This is the real "wrongly-formatted" case (1/27).
- `[2][11][17]` against **10** sources — hallucinated source numbers (1/27).

**Do not "fix" this by widening the parser.** Both forms above are correctly surfaced as
malformed/out-of-range today, and the dominant failure — 8 answers with no citation of any form —
is untouchable by any parser. The lever is the prompt (or the model), and moving it is an
**eval-harness experiment with a control**, not a prompt edit on intuition: the current prompt
already carries five explicit citation rules, so a sixth is not obviously the answer.

**⚠ UPDATE 2026-08-06 — the citation FORM did bite, in the form KI-35 should have described.**
RG-012 run 2 produced a fully attributed answer citing **`[Source 1: reranking_bert_nogueira_2019.pdf]`**
six times — the *source header* copied verbatim out of the context block. Nothing resolves it
(`_CITATION_TOKEN_RE` takes a label plus digits, not a filename): `valid=[]`, 6 malformed,
**12/12 sentences uncited**, every claim badged `uncited`, on an answer that names and quotes its
source in every paragraph. **Three runs of the same question on the same model gave three different
forms** — `[Source 1]` (2026-08-05), `[1]` (2026-08-06 run 1), `[Source 1: paper.pdf]` (run 2).

**Fixed at the cause, not the parser** (see DEVLOG 2026-08-06 (3)): `format_docs_for_prompt` no
longer brackets the header — `[Source 3: paper.pdf, page 4]` → `Source 3 — paper.pdf, page 4` — so
square brackets appear **nowhere** in the context and `[3]` in the instructions is the only
bracketed thing in the prompt. Measured after: **0/6 header-copies**, 5/6 clean canonical.
**Widening the parser was deliberately rejected** — this file's own KI-35 warns that *"a silently
widened parser hides model drift"*, which is exactly what it would have done: the model would have
kept emitting a non-canonical form and we would have lost the ability to see it. Guarded by
`test_source_headers_carry_no_square_brackets`.

**One defect the paid path does have, and it is a FALSE alarm.** 1 of 27 Haiku answers
wrapped each claim in brackets — *"The authors developed [a model …][7]"* — the exact anti-pattern `prompts.py:53` names and forbids.
The citations themselves resolve (coverage 1.000), but `_MALFORMED_BRACKET_RE` counts the seven
**phrase** brackets as failed citation attempts, so a fully-cited answer renders
*"⚠ Citation check: 7 malformed citation(s)"*. The audit's own docstring says those tokens mean
"the model *tried* to cite" — here it did cite, immediately after the phrase. **A bracketed phrase
directly followed by a resolvable citation token is a style violation, not a citation attempt**;
the audit should not warn on it. Same disease as KI-35 — a checker crying wolf — one layer down.

**✅ RE-MEASURED 2026-08-07 on the shipped prompt — coverage did not move.** The 2026-08-06 header
change cured the *format* failure outright (header-copies 6 → 0, RG-012 FAIL → PASS) and left
coverage where it was: llama3.1:8b **36.4% → 37.6%**, qwen2.5:7b **13.5% → 18.0%**, Haiku
**81.2% → 83.5%**. All three deltas are same-signed but inside what one repeat over 27 cases can
resolve against ~3% case-level retrieval noise — **not reportable as an improvement**. Zero-citation
answers: 11→12, 18→18, 0→0; on llama **no** answer that cited nothing started citing.

**This is the second independent line of evidence for the capability-floor conclusion.** The first
was cross-provider (same prompt, 81% vs 36%); this is same-provider (changed prompt, same coverage).
Prompt engineering fixed what it could and did not touch the rest. Full method, per-arm spread and
the decision not to update the shipped card: `tests/eval/baselines/citation_coverage_2026-08-07.md`.

**Not established:** whether Sonnet differs from Haiku; whether coverage tracks retrieval quality
per case (the case with the Haiku minimum, 0.333, retrieved fine); and whether
the small same-signed drift is real — that needs repeats, not another single run.

**Baseline data:** the per-case rows are in the DEVLOG entry for this date; the runner used is
disposable (scratchpad), the method above is what to re-create.

## KI-33 — Node-B stance is judged WITHOUT the document, and its verdict moves with list position — OPEN (2026-08-03)

> **2026-11-02 — the position half may be KI-66.** The study behind it
> (`tests/eval/baselines/node_b_stance_validity_2026-08-02.md`) ran on `llama3.1:8b` through Ollama
> before KI-66's fix, when a prompt longer than ~2,050 tokens kept only its tail, and a cut that
> keeps the tail changes with list position. Whether its prompts were that long is not recorded.
> Re-run `scripts/validate_node_b_stance.py --positions` on the fixed build ($0) before KL3 is
> designed. The other half (stance judged without the document) is a design fact and stands.
> RG-035; the 2026-11-02 review, G3.

**Found:** 2026-08-03 (the two baselines carry `2026-08-02` in their filenames — a mis-dating, same
day's work), validating the input to `contested` before choosing how to surface it
(ADR-040 option 5). The research-integrity layer — the product thesis — rests on **65 Node-B stance
annotations**, and they are not measuring the corpus.

**Two structural facts, from the code, before any measurement.**
1. **The model never sees the document.** `concept_skeleton_enrich.build_messages(present_labels,
   pair_labels)` composes the whole user turn from concept labels and a numbered pair list.
   `annotate_relations`' own docstring says it: *"the LLM is handed only that document's present
   concepts and the subset of skeleton edges among them."* The system prompt still asks for stance
   *"from the document's apparent framing"* — of a document it is never shown.
2. **There is no neutral stance.** `POLARITIES` is `supports | refines | contradicts | supersedes`,
   two of which are `OPPOSING_POLARITIES`. Every co-present pair must take one. Citation-polarity
   corpora put neutral above 60% (the majority class) and contrasting/negative as the rarest —
   this vocabulary cannot express the common case. The boundary is thin too: `refines`
   ("improves") is supporting, `supersedes` ("replaces") is opposing, and the prompt's own example
   verb is *"improves on"*.

**Measured** (`tests/eval/baselines/node_b_stance_validity_2026-08-02.md`, $0, `llama3.1:8b`,
temperature 0.0 — the shipped settings):
- **30.8% of the 65 stances are opposing**; **14 of 19 annotated edges carry more than one stance**;
  one takes **all four**.
- Relation and stance contradict each other: `is a component of` → `supersedes` (×2), `uses` →
  `contradicts` (×3), `builds upon` → all four.
- **Replaying the real prompts reproduces 5/5 recorded stances** — the pipeline is deterministic, so
  the instability is genuine and not a reconstruction artifact.
- **THE CONTROLLED RESULT: one document, same 7 concepts, same 17 pairs, temperature 0, varying
  ONLY the pair's index in the list → four distinct verdicts, crossing the supporting/opposing
  boundary** (index 0 `supports` · 4 `supersedes` · 8 `contradicts` · 12 `supersedes` · 16
  `refines`). A pair alone at index 0 reliably reads `supports`.

**Impact — this is the root cause of the `contested` saturation, and it subsumes the other
explanation.** Pair-list length scales with a document's concept count, so dense-coverage documents
produce long lists → deep indices → opposing stances → `contested`; sparse documents produce
one-pair prompts → index 0 → `supports`. That is exactly the measured confound between fields: the
concepts of a thinly covered field are not settled, their documents just yield one pair. **53.3% of assessed chunks carry a marker derived
from this.**

**Consequently every ADR-040 option except 5 is downstream of an invalid input** — no threshold,
precedence fix, continuous surface, relabel or field-relative reference class can rescue a signal
whose disagreement is manufactured by prompt composition.

**Do not "fix" this by:** swapping the model (facts 1 and 2 are structural and hold for any model);
raising `max_tokens` (the JSON parses fine — KI-28 was a different failure); or tuning the
`contested` threshold (measured inert, `contested_density_2026-08-02.md`).

**A real fix has to give the model the evidence and a way to decline** — pass the actual passages
where the two concepts co-occur, add a neutral/no-stance option, and annotate one pair per call (or
otherwise remove the position dependence). That is a Node-B redesign with its own ADR, and it should
carry a hand-labelled ground-truth study the way RG-015 did for taxonomy placement.

**✅ CONTAINED 2026-08-03 (v0.4.1) — the surfaces no longer present it.** Two changes, both
reversible, nothing deleted:
- `config.EPISTEMICS_MARKERS_ENABLED` default **true → false** — the same containment R7 used, for
  a different reason one layer down. Pinned by `test_markers_disabled_by_default`, and
  `test_markers_still_available_when_explicitly_enabled` proves the opt-in still works so the flip
  is one env var to undo once ADR-041 lands.
- `SourceEvaluation.svelte` — the coverage + `superseded` chips are **commented out with the reason
  at the line**, markup and CSS together, so restoring is one contiguous uncomment. The wire field
  and read model are deliberately untouched. **All three coverage values are withheld, not just
  `contested`**: `ns`/`nc` both come from `stance_by_doc`, so `corroborated` and `unique` inherit
  the same defect. The strip keeps year, relevance score and graph freshness.

**Until the rebuild:** do not present stance-derived output as an epistemic signal. Repro:
`uv run --no-sync python -m scripts.validate_node_b_stance --replay --positions`.

## KI-18 — knowledge layer: corpus-linear/quadratic hot paths fall over well before 10k docs — OPEN (2026-07-19)

> **2026-11-16 — the *Look in my library* bound is not a one-line `top_docs` (A3, read, not
> measured).** The plan had it ride along with A3. It cannot be done by passing `top_docs` to
> `chunks_mentioning` at `apps/api/routers/definitions.py:159`: `find_passages` counts
> `concept_docs` over the documents it is given and stores it in each candidate's evidence ("N of
> the M documents that use it"), so a cap would store a wrong M. A bound needs the true document
> count handed in beside the capped chunks (`parents_mentioning` already returns
> `documents_matched`). Left for its own change.

> **2026-11-02 — worse in one place, better in another (the whole-project review, G4; read, not
> measured).** *Worse:* the in-app *Rebuild* now runs `derive_written_forms` over the whole
> vocabulary (every concept, term and alias) against every prose sentence, with a
> second, sentence-split copy of the corpus in RAM (`concept_skeleton.py:1771-1772`,
> `written_forms.py:93-102`); the per-concept rescan below was over the curated concepts only. *New on a
> request:* *Look in my library* calls `chunks_mentioning` with no `top_docs`
> (`apps/api/routers/definitions.py:159`), loading every matching document's parents, and KI-18's
> full read when the index file is missing; vocabulary search loads every `ilike` match before
> cutting to 20 (`concept_graph_view.py:310-335`); the graph payload carries `broad_doc_ids` beside
> `doc_ids`. *Fixed before v0.6.0:* flat-mode chat no longer loads the marker index per turn
> (`chat_controller/controller.py:373`). *Partly fixed:* wiki material fits the window (KI-65).
- **Symptom:** every knowledge/ cluster has at least one path whose cost scales with the corpus
  (not the vocabulary), invisible at n≈50: presence loads **every** child chunk incl. denormalized
  parent_text in one unpaginated `coll.get` then rescans the corpus once per concept
  (`knowledge/concept_skeleton.py:1100`/`:214`); edge provenance is a per-edge doc×doc Cartesian
  product (`:332`); the keyword extractor holds all corpus text + per-occurrence term streams in
  RAM and pays the full-corpus load even for a single-doc re-extract (`knowledge/keywords.py:733`);
  family Tier-2 is O(n²) pairwise cosine (`knowledge/keyword_families.py:149`) and
  `list_keyword_families` is an N+1 COUNT (`library.py:486`); the epistemics projection is a
  full-recompute O(chunks × concepts) regex scan, whole corpus in RAM, `re.compile` in the
  per-chunk loop saved only by Python's 512-pattern cache (`knowledge/epistemics.py:140/258/445`),
  and flat-mode chat loads the entire marker index per turn (`chat_controller.py:722`); the
  unsourced-claims sweep loads every claim ever persisted (`knowledge/gaps.py:242`); wiki
  synthesis re-summarizes unchanged topics with unbounded material (`knowledge/wiki.py:547/440`).
- **Cause:** built and validated on corpora of under 100 documents; the 0–10k contract was never a review lens
  until now.
- **Impact:** first failure is memory (presence + keyword loads), then rebuild wall-clock
  (provenance product, projection scan ~34 s at about 50 documents → hours at 10k), then LLM-call volume (KI-19's
  budget half). Nothing is wrong at current size.
- **Workaround:** none needed at n≤~100; do not bulk-ingest thousands of docs before the P1 fixes.
- **Fix:** the mechanical P1 list in `docs/archive/local/REVIEW_2026-07-19_scale-robustness.md` (page/stream the
  loads, invert the provenance loop, hoist/alternate the regex pass, blocked similarity, grouped
  counts, scope the flat index, skip-unchanged topics, bound the claims sweep). No behavior change.
- **Pointer:** REVIEW findings CS-1/2/6/9, KW-1/2/3, GP-3, WE-3/4/10.

## KI-19 — knowledge layer: corpus-tuned constants + unbounded LLM budgets encode n≈50 — OPEN (2026-07-19)
- **Symptom:** thresholds that mis-tune (or already mis-tune) off the current corpora:
  `_DEFAULT_MIN_DEGREE=3` is a frozen snapshot from one small graph while the gaps.py
  docstring claims "corpus-derived" (`scripts/build_gaps.py:46`); family Tier-2's
  `DEFAULT_EMBEDDING_THRESHOLD=0.86` sits above bge's own measured same-domain ceiling (~0.82) so
  the tier under-fires structurally (`knowledge/keyword_families.py:28`); `contested` fires on
  `nc>=1` (one disputing doc) — over half of all chunks already marked at about 50 documents, saturating with growth,
  `agreement_ratio` computed but never consulted (`knowledge/concept_skeleton.py:699`); the wiki
  ships the absolute-cosine 0.90 clustering the monolith recorded as the wrong primitive, fix
  inert behind `WIKI_USE_CONCEPT_COMMUNITIES=false` (`config.py:387/404`);
  `CONCEPT_SKELETON_MIN_COOCCURRENCE=2` is validated on one small corpus only; `KEYWORD_MIN_CHARS=3`
  deletes (not demotes) sub-3-char specialist tokens; `KEYWORD_CORPUS_TOP_K=60` ≈ the current
  vocabulary size. Plus three **unbounded LLM loops** that scale with corpus/vocab: Node B one
  call per doc (`knowledge/concept_skeleton_enrich.py:151`), gap_suggest one per thin concept
  (`knowledge/gap_suggest.py:129`), wiki one per topic incl. singletons (`knowledge/wiki.py:547`).
- **Cause:** the exact over-optimize-on-current-corpus failure the 2026-07-19 review was ordered
  to find; contrast with the honest structural constants (`MIN_DATED_DOCS_PER_SIDE=2`,
  `_MIN_CONCEPT_LEN=3`), which show the discipline exists — it just wasn't applied everywhere.
- **Impact:** silent mis-ranking/saturation as the corpus grows; surprise hour-long (or, if a paid
  provider is forced, costly) enrichment runs.
- **Workaround:** none needed at current size; treat every constant in the REVIEW inventory table
  as suspect before citing it in a design argument.
- **Fix:** measurement-gated only — RG-016 (graph floors + kind ranking), RG-017 (family
  threshold), RG-018 (wiki communities flip), RG-019 (contested min-N); one ADR for the shared
  LLM-budget policy (Node B / gap_suggest / wiki caps). **Never hand-tune these without the
  experiment.**
- **Pointer:** REVIEW findings CS-3/4/7/8, KW-4/5/6/9, GP-1/2/5, WE-5/6; the inventory table in
  `docs/archive/local/REVIEW_2026-07-19_scale-robustness.md`.

## KI-79, as it stood until 2026-12-24 — what the 0.7.0 walkthrough left for after the tag — OPEN (2026-10-30)

Each was driven on the installed `d8a6b3c` build. None loses data, so they go to *Known limits*. The re-add sentence is the closest to rule 4's "mislabels": the file is in the folder and the document is not in the library.

- **Backend gone, window open.** The status bar stays green with the old count, and panels and chat show "TypeError: Failed to fetch". Not the zero-state, so the row's blocker did not return, but nothing polls `/api/health` after start-up. **Fixed 2026-12-20** (DEVLOG 2026-12-20 (11)): the window asks `/api/health` every 15 s while it is in view, when it comes to the front and after a failed turn. A lost engine reads *the engine stopped answering — retrying* in red, a question sent meanwhile waits in the box, and the window goes back to ready by itself when the engine returns. Driven on a development engine, not yet on the installed build.
- **Port 8001 taken at launch.** The backend exits and the window stays on "starting the engine…" with no word of a conflict. `docs/release-ux-checklist.md` §6 expects a report.
- **Re-adding a removed file** reads "Already in your library": *Remove from library* keeps the file and its `SourceFile` row (KI-52's reasoning), and `inspect` compares against the registry rather than the documents. Reachable through Settings → *Manage files*.
- **Absolute figure paths.** `figures.image_path` stores the full path, so a moved data folder loses every image until *Figure images* is re-run. The app says so.
- **A scan already in the library** says only "· broken" on its page and "0 chunks" on its card. Two different scans with the same page count extract to the same page markers, so by `doc_hash` the second may read as unchanged: not tried.
- **A `text` re-run that changes a document's hash** leaves its old chunks in the keyword index until a relaunch. By reading; not driven.
- **Polish.** Raw "[WinError 2]" in a stopped add; "1 figure lost their"; "1 chunks"; "1 setup steps left"; `[Table VI(a)]` counted as a malformed citation; the sanitised `<img>` left as a broken-image icon; the file picker opening in the install folder; "1 file ready: docs" for a folder; "about 25 min" for 60 small notes; "would be added" still shown after adding; the folder rename field has no accessible name.

- **Keyboard reach.** A document's ⋯ and a chat's rename and pin are `display: none` until `:hover`, so neither the keyboard nor UI Automation reaches them, and Delete has no other door. Found 2026-10-30 with the host locked. **Fixed 2026-12-21** (DEVLOG 2026-12-21 (5)): both show while a key has put the focus on their row, hidden meanwhile in a way Tab still reaches, and Shift+F10 opens a document's ⋯ from its tile. Driven by keys on a development engine, not yet through UI Automation on the installed build.
- **A deleted concept in the gap list** shows its id (`ce733efc-…`) until a rebuild, while the rail still shows its name.
- **The "still starting" hint** says to restart the app, which does nothing when another program holds port 8001 (the row above).
