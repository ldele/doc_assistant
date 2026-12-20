<!-- status: active · updated: 2026-12-20 · class: living -->

# KNOWN ISSUES

Open weaknesses, recurring failures and their workarounds: what a `KI-nn` in the code, a test or a
document points to. To report a problem, open a GitHub issue.

**Shape:** open issues in full, the newest at the top; closed ones as short rows in
**Resolved — index** at the foot, which point at their full account in
[archive 001](archive/KNOWN_ISSUES-resolved-001.md) or [002](archive/KNOWN_ISSUES-resolved-002.md).
When an issue closes, its body moves to the archive and its row keeps the trap and the fix that must
not be undone. Numbers are global and never reused.

**This file is public (ADR-074).** Write every entry for a reader who has only the repository: no
size, document name or subject of a private library, no personal path, no account or machine name.
"Measured on a private library" means the figures are kept locally. A measurement of the app that a
file in `tests/eval/baselines/` already publishes may be quoted, with its path. An unfixed security
hole is not described here until its fix is released.

## KI-116 — two files in one folder with the same name and different extensions share one cached text — OPEN (filed 2026-12-19 by Claude Code, from the sandbox walk of the `ec6ab1e` build)

**What happens.** For a file in the library folder, `get_cache_path` (`src/doc_assistant/ingest/cache.py:65`)
replaces the extension with `.md`, so `paper.html` and `paper.txt` both write `cache/paper.md`. The last
one read wins. In the walk, `fresh_1252.html` was given the authors line of `fresh_1252.txt`.

**What it touches.** Everything that reads the cached text: metadata at indexing (seen), and by the code
keywords, the document page and the Library summary (not driven). The losing file reads *changed* after
every scan, and re-reading it moves the problem to the other. **The search passages are right**: each format has its
own fingerprint, so one file is never indexed with the other's text (four pairs of formats checked).

**Not affected:** referenced files (their cache path is a digest of the whole path). The code line dates
from 2026-06-26, so 0.8.2 has it too (by the code; not driven there).

**A fix to weigh.** Changing every path would re-read every library once. Giving an extension-bearing path
only to a file whose stem is shared keeps the others, but the path then depends on its neighbours.

## KI-115 — a sentence that names people is stored as the authors, and a re-read does not correct it — OPEN (filed 2026-12-19 by Claude Code, same walk)

**What happens.** Two parts, both seen in the installed build on short test files:

- **A sentence passes as an author list.** `_reads_as_prose` (`src/doc_assistant/ingest/metadata_extractor.py`)
  rejects a line only when it holds three lowercase words in a row, so "Quorvane notes by Miller and Garcia:
  the cafe at Orleans measured 37 C, and estimates failed." is stored as the authors. What is left of KI-89.
- **A value taken from badly decoded text stays.** The encoding fix (DEVLOG 2026-12-19 (5)) re-reads the
  file and its passages come out right, but `fill_missing_metadata` fills only blank columns, so a title or
  authors stored by 0.8.2 as "Mller" keeps that form.

**A fix to weigh.** A colon or a closing full stop after a word, as signs of a sentence (measure on the
52 public papers first). For the second part, replacing a stored value that the old text produced and the
new text no longer does, never one the user edited or a catalogue filled.

## KI-114 — Provider & model says *10 models installed, at no cost* under *Billing not known* — OPEN (filed 2026-12-19 by Claude Code, same walk)

For an Ollama address on another computer the card says *Billing not known* and the line under it says
*at no cost*. The second line should drop the cost when the first does not know it. Wording only.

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

## KI-112 — five formats get a new extraction fingerprint in every process, so their caches never read fresh — FIXED 2026-12-14, committed in `801fb18`, not in a release yet (filed 2026-12-14 by the rerun of ADR-067's fingerprint simulation)

**What happens.** `extraction_fingerprint` gave `.docx`, `.epub`, `.htm`, `.html` and `.odt` a
different digest in two unchanged runs; `.pdf`, `.md`, `.rtf`, `.txt` and the whole-module one
were stable. `is_cache_fresh` compares the stored digest with the running process's, so a cached
document of those five formats reads as *changed* at the next start and is read again
(`registry._cache_is_fresh`, `load_or_extract`). In 0.8.1 and 0.8.2.

**Cause.** `_DOCX_SKIP`, `_ODT_SKIP` and `_NOTE_ROLES` (`extractors.py`, added with 0.8.1's
format work) are frozensets of strings. The fingerprint hashed each one's `repr()`, and a set
of strings iterates in a different order in every process (hash randomisation). `_stable_repr`
guarded against memory addresses only.

**Measured (2026-12-14, dev venv).** Two fresh processes, hashed inputs diffed for `.docx` and
`.html`: one line differs in each, the frozenset. **Not verified:** the installed build (whether
its interpreter randomises hashes was not checked) and what the window shows for such a document.

**Fixed (2026-12-14, committed in `801fb18`).** `_stable_repr` writes a set with its elements sorted, also
inside a tuple or a list; a value holding no set keeps its text. Under hash seeds 0, 1 and 2 all
ten digests are equal, and `.pdf`, `.md`, `.rtf`, `.txt` and the whole-module one are the digests
they were. The five formats' digests change once, so each such document is read once more.
Tests: `test_a_set_constant_is_hashed_in_sorted_order`,
`test_two_equal_sets_in_different_orders_hash_alike` (both fail without the fix).

**Must not be undone.** A constant the fingerprint hashes must render the same in every process:
a new unordered type (a `dict` of sets, a custom container) needs its own branch in `_stable_repr`.
A two-process test would catch any such case, and was left out for its cost (17 s a process, the
`ingest` import).

## KI-106 — Settings › General, opened before the engine answers, shows the update switch off and the version unknown — FIXED 2026-12-11, committed in `74874df`, in the 0.8.2 build (filed 2026-12-11 by the owner, on 0.8.1)

**What happens.** General draws at once since KI-93, but its *Updates* part and *Export all
conversations* read everything from the engine (`/api/updates`, the conversations in
`library.db`). Until the engine answers, *Check for updates automatically* is drawn **unchecked**
whatever was saved (`update?.auto_check_enabled ?? false`), the status reads *version unknown
until the first check* although the window knows its own version, and *Check now* and *Export*
look ready but fail when pressed.

**Why it matters.** A switch drawn off when it is on is a small lie (ADR-044: never guess a
state), and buttons that fail on a cause the window already knows read as faults.

**Fixed (2026-12-11, committed in `74874df`; not driven in the installed 0.8.2).** The version comes from the shell (`appVersion`, allowed by
`core:app:default`); the switch is disabled with *This setting is shown once the engine has
started*; *Check now* and *Export* are disabled while the engine is **starting** (`shell.status`
`connecting`), with hover text saying they wait. An engine that went down after starting keeps
*Check now* pressable, so KI-100's *Couldn't check* still replaces the last verdict. Seen in the
dev preview before and after the engine came up (2026-12-11); the shell's version shows only in
the installed window.

## KI-105 — *Open the release page* does nothing in the installed app — FIXED 2026-12-11, committed in `74874df`, in the 0.8.2 build (filed 2026-12-11 by the owner, on 0.8.1)

**What happens.** After *Check now* finds a newer version, the button is a plain
`<a href={update.release_url} target="_blank">` (`screens/settings/General.svelte:166`). The
Tauri window opens no new window for it and holds no permission to open an address in the
browser (`src-tauri/capabilities/default.json`: no shell or opener permission, on purpose since
KI-73), so the press does nothing. The address itself is right.

**Why no check saw it.** The dev build runs in a browser, where the link opens; the walkthrough's
update rows check the three states, not the link; it is the only link in the app that leaves it.

**Fixed (2026-12-11, committed in `74874df`; seen in the installed 0.8.2, Windows Sandbox, 2026-12-12).** Not the opener plugin first planned: a command of the app's
own, `open_release_page` (`src-tauri/src/lib.rs`), opens the address the window sends only when it
is one of this repository's release pages, and the latest-release page otherwise (`release_page`,
two Rust tests), through the `open` crate already in the build. No crate and no window permission
were added. The button calls it (`lib/core/tauri.ts` `openReleasePage`) and, if the browser
cannot be started, says so with the address.

## KI-104 — a document's main keywords move when other documents are added, and a third to a half are wrong — OPEN (filed 2026-12-08)

**What happens.** The main keywords stored for each document (`knowledge/keywords.py`
`tf_idf_keywords`) are a TF-IDF ranking whose IDF is computed over the whole library
(`idf = ln((N + 1)/(df + 1)) + 1`). Adding or removing any document changes `N` and the document
frequencies, so an unchanged document's keywords and their order shift after a rebuild: the same
paper read in two libraries gets two keyword lists. They are also unreliable: on 15 seeded documents,
after the junk filters, **64% [50, 77]** of a document's keywords are real terms under the agreed
rule, and **48% [37, 60]** on the owner's own labels only (`tests/eval/baselines/keyword_cleanup_2026-10-23.md`,
ROADMAP 99, session 5c). The filters did not move either figure.

**Why it matters.** Anything built on a document's keywords (the Library keyword chip, the concept
graph's co-occurrence, gap grades) inherits both faults, and a user cannot tell a keyword that
moved because the library grew from one that moved because the document changed.

**Decided (2026-12-08).** Ingestion stores facts only (text, structure, references, and a
per-paper glossary of short forms and their spelled-out forms to come). Main keywords, presence and
the graph become judgements: derived afterwards, versioned, and rebuilt on request. Main keywords
stop being an ingestion step.

**Workaround.** None in the app. Read a document's keywords as a suggestion of the moment, never as
a stored property of the document; the keywords the user chooses (ROADMAP row 106) do not have
this fault.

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

## KI-98 — the MCP bridge reads a first line that starts with a byte-order mark as "Not JSON" — OPEN (filed 2026-11-24)

**What happens.** `doc-assistant-api --mcp-bridge` answers the client's `initialize` with
`{"code": -32700, "message": "Not JSON"}`; every later line works. Seen in the 0.8.0 walkthrough
(installed build, Windows Sandbox) from a client started through .NET's `Process.StandardInput`,
which writes a UTF-8 byte-order mark before the first line.

**Cause.** `apps/api/mcp_bridge.py` `forward` calls `json.loads(line)` on the line as read; a leading
`﻿` is not JSON whitespace.

**Who meets it.** An MCP client built on .NET or Windows PowerShell that writes a BOM. The JavaScript
and Python clients send none, and A4 was driven from Claude Code over the bridge.

**Fix (after 0.8.0).** Strip a leading `﻿` from each line before parsing, with a test.

## KI-97 — after a records answer, a small model repeats its note in the next answer — OPEN (filed 2026-11-24)

**What happens.** In one chat, "How many documents are in folder X?" was answered from the records
(A6); the next question, `/folder X: …`, got an answer saying "the library's records indicate no
passage was read and no model was asked" and giving the library's counts, neither of which applied.
The scope line and the refusal were right. `llama3.1:8b`, 0.8.0 walkthrough, 2026-11-24.

**Cause.** A records turn joins the session's history (`docs/specs/chat-record-lookups.md`); the rewrite of
the next question carries it, and the model echoes the note's words.

**Who meets it.** Someone who mixes records questions and content questions in one chat on a small
local model.

**Not decided.** Leave records turns out of the history the rewrite reads, or carry only their
question; either is A6's history rule, and needs the conversation family's cases to show it.

## KI-96 — a local model sometimes answers a question the library cannot answer with citation markers alone — OPEN (filed 2026-11-24)

**What happens.** The whole answer is `[8][7]`: two citation buttons and no sentence. The person
sees sources and nothing that says the library holds no answer.

**Measured (eval stores, 2026-11-24).** 1 answer in 300 in the 0.8.0 release baseline
(`absent_chinchilla_tokens_per_parameter`, `llama3.1:8b`, trial 2); 3 in 2,588 in the earlier
store (H4's absent run, and twice in A7's *Critical reading* runs on
`absent_pointer_networks_wmt_bleu`). All four are `llama3.1:8b`, all on a question the library
cannot answer. `qwen2.5:7b`: none.

**Cause.** Not traced. The model returns the markers as its whole reply; nothing in the app
removes text. A likely reading: the model treats the citing rule as the answer when it finds
nothing to say.

**Who meets it.** Someone on `llama3.1:8b` asking about something their library lacks, rarely.

**Not decided.** The window could say that an answer holds no text beyond its citations, which
informs without hiding the reply. `no_invention` still scores such
an answer as holding, since it invents nothing; no scorer flags it.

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

## KI-93 — Settings shows nothing until the engine is online, and does not fill when it comes up — FIXED 2026-11-12 in `7b133971`, shipped in 0.8.0 (filed 2026-11-12)

**Resolution (2026-11-12).** The drawer renders its rail and pane at once.
General and Getting started need no `/api/settings`; the three sections that do say *Waiting for
the engine*, and the read is made again when `shell.status` turns `ready`, so the open page fills
in place (DEVLOG 2026-11-12). Checked in the dev preview with the engine cut off in the page and
let back, and in an installed build on 2026-12-19: *Provider & model* worked before the library had
opened.

**What happens.** In the installed 0.7.3 the engine takes tens of seconds to start. Settings opened
in that time showed *Loading…* or *Couldn't load settings: TypeError: Failed to fetch* in place of
the whole drawer, the appearance switch included, and stayed that way after the engine answered:
it had to be closed and reopened. Reported from the 0.7.3 walkthrough.

**Cause.** `screens/settings/Settings.svelte` called `getSettings()` once at opening and put the
rail and every section behind its answer. The library, chat list and graph already show the last
session while the engine starts (`lib/core/lastSession.ts`); Settings was left out of that.

**Where it sits.** This is the window half of ADR-062 choice 8's third bullet (accepted
2026-11-12). The engine half, the engine answering first so Provider & model works within
seconds, is ROADMAP row 100.

**Must not be undone:** the retry tracks `shell.status` only. Tracking `settings` or `loading`
too makes a read that fails on a running engine loop.

## KI-92 — a worker pool that breaks while jobs are being submitted escapes into ingest, and the test that meets it fakes a frozen build whose children all die — FIXED 2026-11-11 in `2f25d9e7`, shipped in 0.8.0 (filed 2026-11-11)

**Resolution (2026-11-11).** `warm_extraction_cache` guards the whole pool
block: a failure of the pool itself (a break at `submit`, or a child that cannot start) logs
`extraction_warmup_pool_failed` and returns, counting every document it did not finish as failed,
for the serial pass to do. Tests use a stub pool, so nothing races a real child:
`test_a_pool_that_breaks_while_jobs_are_submitted_is_not_fatal` breaks at the first, second and
third `submit` (all three failed before the fix), and the frozen-guard test asserts that a pool is
started, no longer a pool whose children all die. 20 worker tests and 81 ingest integration tests
pass. Whether CI's Linux runner stays green on it is for the next runs to show.

**What happens.** `tests/unit/ingest/test_ingest_workers.py::test_the_frozen_guard_can_be_lifted_deliberately`
fails now and then on CI's Linux runner with `BrokenProcessPool` and passes on a re-run: twice so
far, run 40041172523 on `344b3d6` and run 43070327008 on `a8408c0` (the `v0.7.3` commit, which
changed only the CHANGELOG; 3,226 passed, 1 failed). Never seen on Windows.

**Cause, measured.** The test sets `sys.frozen = True` in an ordinary interpreter. With that flag,
`multiprocessing`'s spawn starts each child as `python --multiprocessing-fork …`, an option only a
frozen entry point's `freeze_support()` understands, so **every child exits at once** (a probe on
this machine: 10 pools of 2 workers, 30 of 30 jobs broken, 0 run). The test still passes when the
break reaches `fut.result()`, which `warm_extraction_cache` catches; it fails when the break lands
first and the next `pool.submit` raises, which nothing catches (CI log: `workers.py:174`, the
`futures = {pool.submit(...)}` line). Which one comes first is timing, so the test is intermittent.

**Two things wrong.** (1) The product: `warm_extraction_cache` promises that "if it fails
wholesale, ingest is merely as slow as it was yesterday", but a pool that breaks during submission
(a child killed for memory, say) raises out of the warm-up into the ingest run. (2) The test cannot
show what it is named for: no child ever runs, so it asserts only that a pool was asked for.

**Fix direction.** Guard the whole pool block, not only `fut.result()`: a `BrokenProcessPool` at
submit or later logs `extraction_warmup_worker_died` and returns what was done, leaving the rest
to the serial pass. A test that breaks the pool at submit deterministically (a stub executor whose
`submit` raises) and checks the warm-up returns. The frozen-guard test keeps its point (the
environment variable lifts the guard) without real children: assert the pool is constructed, with
the executor stubbed, as `test_the_pool_spawns_and_never_forks` already does.

## KI-91 — every release marks every PDF *changed*, because the app's own version is in the PDF extraction fingerprint — FIXED 2026-11-11 in `1966ece1`, shipped in 0.8.0 (filed 2026-11-11)

**Resolution (2026-11-11).** `_extraction_closure` now treats a class written
in `extractors` as code: `_class_parts` walks its methods (and those of any base written there)
like the module's functions, hashes its class-level values as constants, and adds only a foreign
base's package to the module list. `doc_assistant` is out of every fingerprint. Measured: the PDF
fingerprint moved once (`72f4aab8da6266fa` → `b4d61cccbf2cbc78`) and the eight other formats kept
theirs; the PDF closure now holds six methods of the three KI-64 classes. Two guard tests in
`tests/unit/ingest/test_extraction_cache_fingerprint.py`, both failing before the fix: no format moves
with `doc_assistant.__version__`, and an edit to `_CellTextOfBlocks.__call__` moves `.pdf` and no
other. The second failure was a hole of its own: an edit to the KI-64 wrappers between releases
went unseen, hidden only because each release moved the version. The 0.8.0 upgrade still marks
every PDF *changed*, once; the CHANGELOG says so.

**What happens.** After any upgrade, Settings → Documents lists every PDF as *changed*, and a
Re-index offers to read them all again, though no PDF extraction changed. Found 2026-11-11 by the
0.7.2 → 0.7.3 upgrade run in the sandbox: 4 of 5 documents *changed* (the 4 PDFs; the text file
stayed *ingested*), where the checklist and the 0.7.3 CHANGELOG say nothing is read again. Every
record came across intact; the documents stay searchable as they are.

**Cause.** `ingest/cache.py::_extraction_closure` maps any class a reached function names to its
package and hashes that package's version, which is right for an imported library
(`BeautifulSoup`). The KI-64 ligature fix (2026-10-14) added two classes *defined in*
`extractors.py`, `_CellTextOfTextPage` and `_CellTextOfBlocks`, referenced from
`_keep_ligature_letters_in_table_cells`. Their package is `doc_assistant`, so `doc_assistant=<app
version>` entered the PDF fingerprint: `8a0b69a5c6bf59a0` at v0.7.2 and `72f4aab8da6266fa` at HEAD,
same interpreter, and the only input that differs is that one module line. So every release since
0.7.0 has done this; the 0.7.1 → 0.7.2 upgrade expected a re-read anyway (ADR-056), which hid it.

**Fix direction.** A class defined in `extractors` is code, not a dependency: walk its methods
like the module's functions (their bytecode, the constants and modules they reach) and never add
`doc_assistant` to the module list; a guard test that the PDF fingerprint does not move with
`doc_assistant.__version__`, plus one that a change to such a class's method does move it (KI-40
must not come back). The fix itself moves the PDF fingerprint once more, so the upgrade it ships in
still marks every PDF *changed*; only later upgrades stop.

## KI-90 — the installed engine keeps no log, so a one-off engine error cannot be read afterwards — OPEN (filed 2026-11-11)

**What happens.** The packaged shell spawns the engine and copies its stderr to the shell's own
console (`apps/desktop/src-tauri/src/lib.rs`, "Drain the sidecar's stderr"); a windowed app has
none, and nothing writes a file. So when the installed window shows an error, the traceback that
explains it is gone. Found 2026-11-11 explaining the 0.7.3 *"Couldn't load connections: TypeError:
Failed to fetch"*: the message had three possible causes and no record could tell which. A sweep of
every document's connections, references and figures on a copy of the library returned 200 for all.

**Done since:** the error half. A route's unhandled error used to reach the window without CORS
headers, so it read as a dead engine; `apps/api/server_errors.py` now answers it as a 500 the window
can read (DEVLOG 2026-11-11).

**Fix direction:** the bundled engine writes a size-capped log file in the data home (or the app's
log folder), named in Settings or the about box so a user can send it; with KI-79's health poll,
which tells "engine gone" from "engine error".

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

## KI-86 — an opened library whose folder has gone is silently recreated empty at launch — OPEN (filed 2026-11-05)

**What happens (read in the code, not driven).** The shell remembers an opened library in its
`library.json` and, at every launch, hands it to the engine as `DOC_DATA_DIR`
(`apps/desktop/src-tauri/src/lib.rs` `spawn_backend`). Only *Open this library* checks that the
folder holds a `library.db` (`open_library`); launch does not. The engine resolves the path
(`config._resolve_data_path`) and `db/migrations.py:387` makes the folder with `mkdir(parents=True)`
before `create_all`, so a library that was moved, renamed or deleted comes back as a new, empty one
at the old path: 0 documents, no sentence, and a stray folder.

**Why it matters.** Moving or renaming the folder that holds an opened library makes the app look as
if it had lost everything. The documents are still where they were moved to. **Workaround:** put the
folder back, or use *Open another library…* on its new place.

**Fix direction** (with ROADMAP 100): at launch, a remembered folder with no `library.db` is a
state, not a new library: the shell starts nothing on it and the window says where it looked, with
*Choose the folder*, *Use the app's own library*, and nothing created.

## KI-85 — an answer from a server that reports no token counts says *0 tokens* in its provenance header — OPEN (filed 2026-11-04)

**What happens.** `_token_suffix` (`src/doc_assistant/chat_controller/helpers.py`) prints
` · local` for a local model and otherwise the sum of the reported tokens. Since ADR-060 a turn is
local only when it runs on this computer and nobody bills it, so an Ollama on another computer (or
an Ollama cloud model, or a compatible server that reports no usage) falls to the sum, and the sum
of nothing is printed as **0 tokens**. The usage line under the same answer is right: *Sent to
<address>. Billing not known. (… the server reported no token counts.)* Seen in the installed
0.7.2 build, in Windows Sandbox chatting to an Ollama on the host.

**New in 0.7.2:** 0.7.1's `_is_local` was `provider == "ollama"`, so every Ollama printed *local*.
**Fix direction:** carry "the server reported no counts" to the header (the usage line already
knows it) and print nothing, or *no token count*, instead of a zero; a test with an Ollama host
that is not this computer.

## KI-84 — an ingest run builds its own copy of the embedding model, ~1.8 GB of committed memory in the engine — OPEN (filed 2026-11-04)

**What happens.** `ingest.main()` calls `embeddings.get_embeddings()` on every run, and that
constructs a fresh `HuggingFaceEmbeddings` (no cache), beside the one the chat pipeline already
holds. In the installed 0.7.2 build (Windows Sandbox, 6 GB, fixed pagefile, 21 documents) the
engine's private bytes went from **2.4 GB at launch to 4.25 GB after one run that embedded nothing**
(20 files unchanged, 2 unreadable); the working set stayed under 0.7 GB. Repeated runs did not grow
it further (six runs ended at 4.33 GB), so it is a one-time commit, not a per-run leak.

**Why it matters.** Commit is what a fixed or small pagefile runs out of: after a run of eight
30-page PDFs the sandbox's next run failed at once with *The paging file is too small for this
operation to complete. (os error 1455)* (the `(os error N)` form is a Rust library's, most likely
Chroma's core), and the screen showed *Indexing failed*. A restart gave the memory back and the
same Retry then worked. A real machine with a system-managed pagefile grows it instead, so this is
an 8 GB-laptop risk, not a sandbox-only one.

**Not new in 0.7.2:** `main()` built its own embedder before ROADMAP 31; only the per-file loop is
new. **Fix direction:** hand the controller's embedder to `ingest.main()` (the API already holds
it), or cache `get_embeddings` per model name; then re-measure the commit before and after a run.
Found driving the 0.7.2 walkthrough.

## KI-81 — reviewing taxonomy proposals reloads everything on every click, so reviewing them all is quadratic — OPEN (filed 2026-11-02)

**What happens.** `GET /api/taxonomy/proposals` returns every proposed link, unpaginated
(`apps/api/routers/taxonomy.py:51`), and `LibraryTaxonomy.svelte` renders them all. Every accept
or reject runs `reloadTaxonomy` (`apps/desktop/src/lib/library/taxonomy.svelte.ts:108`), which
re-fetches the whole view and the full proposal list. The propose runner writes one proposal per
unclassified document, so at 10,000 documents a review is about 10k clicks, each reloading about
10k rows. Invisible on a small library. Found by the 2026-11-02 review (G4); by reading, not
measured. Sits beside KI-69 (the same pane at zero). **Fix (not built):** page the list, and on
accept or reject remove the row locally instead of reloading.

## KI-70 — at a narrow window the Graph rail cuts concept names to about four letters — OPEN (filed 2026-10-26)

**What happens.** Each rail row holds the concept's name, its gap chip (*Uncited in answers*,
sometimes with "+1") and a count. At an 800-pixel window the chip takes the room and the names
keep about four letters and an ellipsis; only short ones survive. Found by the
0.7.0 pre-launch check in the dev app (2026-10-26). **Workaround:** widen the window, or hover a
row. **Fix (not built):** let the name keep a minimum width and the chip shrink to its dot, or move
the chip under the name. Checklist §6 asks for a usable window down to 640×480.

## KI-69 — the proposals pane never says there is no `is_a` proposal, and hides itself at zero — OPEN (filed 2026-10-26)

**What happens.** `LibraryTaxonomy.svelte` lists `is_a` and field proposals in one list and shows
the *Proposed placements* entry only while that list is non-empty. When every proposal is a *belongs
to*, nothing says that no *is a kind of* proposal exists; with zero proposals the entry is gone
rather than saying so. Release checklist §2 row 73 asks for a sentence instead of a blank. Found by
the 0.7.0 pre-launch check (2026-10-26). **Fix (not built):** keep the entry at zero with "Nothing to
review", and under the list say how many of each kind there are ("0 *is a kind of*").

## KI-68 — the graph's staleness notice names the concept that changed, not the form — OPEN (filed 2026-10-26)

**What happens.** After a form is added to a concept in Manage keywords and marked broad, the Graph
tab reads "Name or forms changed since this graph was built: <concept>." The concept is named; the
form and what changed about it are not. Release checklist §4 row 97 asks for both. *Rebuild* clears
the notice. Found by the 0.7.0 pre-launch check (2026-10-26). **Fix (not built):** carry the changed
forms in `GraphStaleness` and list them after the concept ("<concept>: added *<form>* (broad)").

## KI-65 — a wiki topic's prompt grows with its size, and a local model silently cuts it: the note then describes the last few papers — RESOLVED 2026-10-18 (found 2026-10-17 measuring RG-018)

**Resolution (2026-10-18):** fixed in `828fddc`, merged by PR 12 (`2925fff`), CI green — DEVLOG
2026-10-18. The prompt is bounded by `WIKI_CONTEXT_TOKENS` (8,192): a large topic is summarised
from a fixed hash sample of its members and its note says so ("written from N of M papers");
Ollama gets `num_ctx` from the model's own context length. Checked live on three models: ~6,300
tokens sent for the largest topic, no truncation in the server log. **Left:** a topic past the
sample still leaves papers out; RG-018's coherence re-measure. The body below is the filed report.

**What happens.** `wiki.summarize_cluster` (`src/doc_assistant/knowledge/wiki.py:479`) sends every
member's title, keywords and two 300-character excerpts in one prompt, about 175 tokens per
document, with no budget. `llm.OllamaClient` sets no `num_ctx`, so Ollama uses its VRAM-based
default (4,096 tokens on the machine measured) and drops the front of a longer prompt. Nothing
reaches the app: the call succeeds and the note is written.

**Measured 2026-10-17** (`tests/eval/baselines/wiki_clustering_2026-10-17.md` §3): the largest topic
sent 15,245 tokens; Ollama logged `truncating input prompt limit=2050 prompt=15245`, which keeps
roughly the last dozen documents of the material. The note was titled after one of those and read as
if the topic were that one paper. A topic past about 20 documents loses material on that model and
machine.

**Workaround (before the fix):** read the Sources list, not the summary.

**Fix as first proposed:** bound the material per call (sample members, or summarise in stages) and
pass `num_ctx` from the model's own context length; the shared LLM-budget policy KI-19 asks for
covers the call count, this is the size of each call.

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

## KI-57 — a page marker can carry the *previous* page's text, so a page-level jump lands one page early — FIXED 2026-11-28 in `23de7a0a` (ADR-068 point 4), shipped in 0.8.1 (found 2026-09-01 by ROADMAP 18)

**Fixed:** a page byte-identical to the one before it is read again from its text layer. A library's
caches get it at their next re-read.

**Found by building the source viewer**, which is the first thing in the app to put the cache's
idea of a page next to the actual page of the PDF. Nothing before it had any reason to compare the
two.

**What happens.** `extract_pdf_pymupdf` writes `<!-- page:N -->` and then appends
`pymupdf4llm.to_markdown(pages=[N-1])` (`src/doc_assistant/ingest/extractors.py:97-101`). For a small
number of pages the appended text is **the previous page's**, byte-identical to the segment before
it — so the cache contains page N-1 twice and page N not at all, and every consumer that resolves a
character offset to a page (`ingest.chunking.extract_chunk_metadata`, and now
`library.source_view.page_for_offset`) reports N for text that is visibly on N-1.

**Measured 2026-09-01, read-only, $0** — cache page segments compared against the PDF's own text
layer by word overlap. It is rare, and it clusters: in one scanned book every misaligned page was an
**exact duplicate** of the page before it, which is a mechanism, not a coincidence.

**It is not the text-layer recovery, despite the obvious suspicion.** The scanned book is one of the
documents `_recover_lost_page` was built for (DEVLOG 2026-08-07), so the recovery path was the first
hypothesis — but the other documents it recovers are **clean**. Whatever produces the duplicate is in
`pymupdf4llm.to_markdown(pages=[...])` or in how a page that returns nothing is handled, and it has
not been isolated.

**What must not be concluded from this.** The marker layout itself is sound: the rule "the last
marker at or before the offset" is correct; what was occasionally wrong is the *text placed under a
marker*. Do not "fix" this by changing the offset-to-page rule — that would break nearly every page to
patch a few.

**Detector:** a page segment byte-identical to the one before it is the cheap, exact signal. It found
every case in that book with no false positives, and needs no PDF comparison at all.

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

## KI-2 — Python-3.12 runtime pin — STILL OPEN (cause renamed after PR-M5: native deps, not Chainlit)
- **Original cause (gone):** Chainlit's anyio stack broke on 3.14. **Chainlit was removed in PR-M5
  (2026-06-25)** — so that cause no longer exists, but the runtime pin does **not** lift.
- **M5 ADR-2 verification (2026-06-25):** with Chainlit gone, `uv sync --python 3.14 --extra cpu --extra dev`
  resolves + installs cleanly (torch `2.12.0+cpu` has a cp314 wheel; chainlit absent), and ruff /
  `mypy --strict src` / bandit all pass on 3.14 — **but the full pytest suite hard-crashes the interpreter**
  (no Python traceback; the process dies at ~47–54%, first surfacing in `tests/unit/providers/test_llm.py` under
  full-suite load). It does **not** reproduce unit-only or for that test in isolation (load/order-dependent).
  327+ tests pass before the crash; Python 3.12 runs all **602** clean.
- **Cause:** a native/compiled dependency in the LLM-client import path (anthropic / langchain /
  `pydantic-core` / `tokenizers` — Python 3.14 is new and several C/Rust wheels aren't yet cp314-stable).
- **Workaround:** **run + test on Python 3.12** (the pinned runtime). CLI / FastAPI / Tauri all work on 3.12.
- **Real fix:** revisit when the native deps ship stable cp314 wheels — re-run the M5 ADR-2 check
  (`uv sync --python 3.14 …` + full gate) and lift the pin only when 602 pass on 3.14. Do **not** add
  3.13/3.14 trove classifiers until then.
- **Note:** the literal `--python 3.12` pin (the old `just chat`/`chainlit` recipe) is **deleted** (M5); the
  only thing now holding the runtime at 3.12 is this native-dependency stability gate.

## KI-4 — Anthropic-default credit leak on "local" enrichment runs — OPEN (workaround known)
- **Symptom:** Enrichment / self-eval runs intended to be local (Ollama) silently bill the Anthropic API.
- **Cause:** `.env` defaults are all-Anthropic; every generator/reviewer/judge inherits the default
  provider unless overridden.
- **Workaround:** **Force `--provider ollama`** (and reviewer/judge provider flags) on every
  enrichment / self-eval run. Cost-guards exist but the default is the trap.
- **Real fix:** A local-first default profile, or a hard guard that refuses paid calls outside an
  explicit `--allow-paid`. Contract: `docs/specs/llm-provider-isolation.md`.

## KI-5 — Sandbox cannot write runtime data; enrichment runners must run on the host — OPEN
- **Symptom:** Metadata backfill / citation extraction / other enrichment CLI passes appear to no-op
  or fail to persist when invoked from a sandboxed context.
- **Cause:** `data/` (SQLite + Chroma) is host-local and gitignored; the sandbox/host filesystem
  isn't synced for writes.
- **Workaround:** Run the idempotent enrichment runners (`scripts/extract_*`, `compute_doc_vectors`,
  etc.) **on the host**, not the sandbox. They're idempotent, so re-running is safe.
- **Real fix:** N/A — environmental; document and run on host.

## KI-6 — SSL crash on a `uv`-managed Python (Windows) — OPEN (per-machine; documented workaround)
- **Symptom:** App dies instantly with no traceback (`OPENSSL_Uplink(...): no OPENSSL_Applink`) on the
  first HTTPS call (Claude API, Ollama, any networked test).
- **Cause:** OpenSSL in uv's bundled (python-build-standalone) interpreter; an official CPython is unaffected.
- **Status:** a persistent per-machine environmental quirk; the fix is **deliberately not pinned in-repo**
  (`docs/decisions.md`) — kept as a documented remedy, revisited only if more boxes hit it.
- **Workaround:** Rebuild the venv on an official python.org 3.12 (`py install 3.12` →
  `uv venv --clear --python …` → `uv sync --all-extras`). Behind a TLS-inspecting proxy, prefix uv
  commands with `UV_NATIVE_TLS=1`. Offline work (ingest/embeddings/retrieval) is unaffected either way.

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

## KI-26 — document metadata extraction: banner titles and wrong years — LARGELY FIXED (2026-07-25)

- **What it was.** Three title faults: an access banner or other page furniture above the title
  taken as the title (`OPEN ACCESS`, `Disclaimer`, `Graphical abstract`); the author line taken as
  the title; and no title found at all in old scans. And a worse fault, because it is silently
  *wrong* rather than missing: the year of a *cited* paper taken as the document's own
  (`dpr_karpukhin_2020.pdf` recorded as 2012).
- **Where it bites:** everywhere a title is the document's identity — the Library list, the
  Connections panel, citations, and taxonomy auto-propose, which classified documents on the string
  "OPEN ACCESS" and still returned a confident field. A wrong year can invert a direction verdict,
  because `superseded_trend` is derived from the median year per side (G3/G6).
- **Six fixes, each a different failure shape, each with a guard test**
  (`tests/unit/ingest/test_metadata_extractor.py`, +11):
  1. **Page furniture as title** — `OPEN ACCESS`, `Disclaimer`, `Graphical abstract`,
     `ORIGINAL ARTICLE` … are headings *above* the title in publisher front matter. Added to
     `_SKIP_HEADINGS` (exact-match only, so "Meta-analysis of X" is untouched).
  2. **Frontiers title recovery** — the real title is in the self-citation block, so it is *read
     back* rather than guessed: `(YYYY) <title> _Journal_`.
  3. **Author line as title** — the title is a **bold line**, the authors are the **heading**;
     preferring headings picked the authors. Now **position beats markup level**. *No capitalisation
     heuristic can do this — it flags "Attention Is All You Need"; order separates them cleanly.*
  4. **In-text citation years** — the loose scan ran over the whole head and read a *cited* paper's
     year (DPR → 2012). It is now bounded to the front matter (cut at abstract/introduction).
  5. **Tier order + reach** — `published`/`copyright`/`©` now outrank `received`/`accepted`
     (submission ≠ publication), the keyword window may cross a line break (PMC manuscripts wrap),
     a **journal running header** (`… VOL. 51, NO. 7, JULY 2004`) is a tier, and a **filename year**
     fills in below all of them — but never overrides a date the document states about itself.
  6. **Dead code found in passing** — `_JOURNAL_HEADER` was anchored `^[A-Z]` while
     `_is_skippable_heading` lowercases first, so the journal-citation skip **never fired**; the old
     H1-over-H2 preference had been masking it. Its own test (`test_title_prefers_h1_over_h2`) is
     what caught the regression when that preference was removed.
- **Still open (the honest floor).** Old scans (`mdl_tutorial_grunwald_2004.pdf`, for one) have **no
  title anywhere in their extracted markdown**; `None` is the right answer, and the year comes from
  the filename. A title stored before the fixes keeps its old value, because the runner will not
  overwrite a value with `None`: correct it in the Library metadata editor (ADR-013), which survives
  re-ingest. Books, lectures and primers that never state a year have none.
- **2026-12-02:** a stale title is now *seen*: the record's `title_is_boilerplate` warning names a
  stored machine title the extractor would skip, with *Re-run… > Metadata* as its fix. The extractor
  also skips PubMed Central's manuscript banners and a bare link.
- **Retained for the next reader:** *a wrong year is worse than a missing one* — it is shown in the
  source-evaluation strip as fact and can invert a direction verdict. The tier order encodes that:
  every tier above the loose scan is a statement the document makes about *itself*.

## KI-79 — what the 0.7.0 walkthrough left for after the tag — OPEN (2026-10-30)

Each was driven on the installed `d8a6b3c` build. None loses data, so they go to *Known limits*. The re-add sentence is the closest to rule 4's "mislabels": the file is in the folder and the document is not in the library.

- **Backend gone, window open.** The status bar stays green with the old count, and panels and chat show "TypeError: Failed to fetch". Not the zero-state, so the row's blocker did not return, but nothing polls `/api/health` after start-up.
- **Port 8001 taken at launch.** The backend exits and the window stays on "starting the engine…" with no word of a conflict. `docs/release-ux-checklist.md` §6 expects a report.
- **Re-adding a removed file** reads "Already in your library": *Remove from library* keeps the file and its `SourceFile` row (KI-52's reasoning), and `inspect` compares against the registry rather than the documents. Reachable through Settings → *Manage files*.
- **Absolute figure paths.** `figures.image_path` stores the full path, so a moved data folder loses every image until *Figure images* is re-run. The app says so.
- **A scan already in the library** says only "· broken" on its page and "0 chunks" on its card. Two different scans with the same page count extract to the same page markers, so by `doc_hash` the second may read as unchanged: not tried.
- **A `text` re-run that changes a document's hash** leaves its old chunks in the keyword index until a relaunch. By reading; not driven.
- **Polish.** Raw "[WinError 2]" in a stopped add; "1 figure lost their"; "1 chunks"; "1 setup steps left"; `[Table VI(a)]` counted as a malformed citation; the sanitised `<img>` left as a broken-image icon; the file picker opening in the install folder; "1 file ready: docs" for a folder; "about 25 min" for 60 small notes; "would be added" still shown after adding; the folder rename field has no accessible name.

- **Keyboard reach.** A document's ⋯ and a chat's rename and pin are `display: none` until `:hover`, so neither the keyboard nor UI Automation reaches them, and Delete has no other door. Found 2026-10-30 with the host locked.
- **A deleted concept in the gap list** shows its id (`ce733efc-…`) until a rebuild, while the rail still shows its name.
- **The "still starting" hint** says to restart the app, which does nothing when another program holds port 8001 (the row above).

## Resolved — index

Full accounts (symptom, cause, workaround, fix, guard test, pointers) live verbatim in
[`docs/archive/KNOWN_ISSUES-resolved-001.md`](archive/KNOWN_ISSUES-resolved-001.md) — the same living-index / frozen-archive
split ADR-022 applied to the decisions monolith. Each row keeps the two things that still bite:
**what the trap was**, and **what now keeps it fixed** (undo that, and the issue returns).

- **KI-111** (2026-12-12, fixed same day in `a733989` and `07db4aa`, shipped in 0.8.2) — a records answer counts *chunks* differently from the status bar. In full: `docs/archive/KNOWN_ISSUES-resolved-002.md`.
- **KI-110** (2026-12-12, fixed same day in `d42df6a`, shipped in 0.8.2) — the stored title *PASSAGE RE RANKING WITH BERT* has lost its hyphen. In full: `docs/archive/KNOWN_ISSUES-resolved-002.md`.
- **KI-109** (2026-12-12, fixed same day in `49df609`, shipped in 0.8.2) — after a run that held only scans, *Re-index* estimates *0.0 s per document*. In full: `docs/archive/KNOWN_ISSUES-resolved-002.md`.
- **KI-108** (2026-12-12, fixed same day in `a733989`, shipped in 0.8.2) — a failed file's reason shows its path with doubled backslashes. In full: `docs/archive/KNOWN_ISSUES-resolved-002.md`.
- **KI-107** (2026-12-12, fixed same day in `a733989`, shipped in 0.8.2) — a scan with no text counts as *new* and as *failed* in the same run. In full: `docs/archive/KNOWN_ISSUES-resolved-002.md`.
- **KI-102** (found 2026-12-03, fixed 2026-12-10 in `f1340b9`) — a scanned PDF with a drawn text layer over its page images read every phrase twice, so its references heading was not found: PyMuPDF4LLM OCRs any page holding a detailed image, and the words it removed from its copy were still in the image. `extractors._ocr_beside_text_layer` paints a scan's drawn layer white before OCR, only past `_SCAN_TEXT_OVER_IMAGE_MIN` (0.8) of the page's drawn text over images; every other page takes the library's own path. Keep that gate: masking digital pages moved figure text into body paragraphs. `tests/unit/ingest/test_extractor_ocr_beside_text_layer.py` guards it. Full account in archive 002.
- **KI-82** (found 2026-11-02, fixed 2026-12-09 in `80a9b87`) — the concept panel opened the keyword-index file itself, past KI-78's in-memory forgetting, so after deletes (or at 0 documents, where the old file stays) it counted deleted documents and they took the usage examples' slots. `definitions._read_index` reads the library's documents first and counts, ranks and reads only those. Keep that filter before the ranking; the two leftover-index tests in `tests/unit/knowledge/test_definitions.py` guard it. Full account in archive 002.
- **KI-103** (found 2026-12-05, fixed 2026-12-07 in `55dd22c`) — `extract_odt` read only the direct text of `text:p` paragraphs, so headings, every styled run, links and notes were dropped, often mid-sentence (body sentences found 0.28 on the 6 public ODT files). `_OdtReader` walks `office:text` in document order with whole inline text, headings, lists, framed tables, notes and text boxes: body 0.98, headings 0.89. Keep the document-order walk and the inline walk; the ODT cases in `tests/unit/ingest/test_extractors_structure.py` guard them, and `formats_measure.py` re-measures. Full account in archive 002.
- **KI-101** (found 2026-12-01, fixed 2026-12-03 in `af1b339`) — the markdown reader read a references page set beside an abbreviations column as one table, so the heading sat in a cell and U08 parsed 0 of 47 references. `citations._unroll_reference_table` reads that table back as a list and `_entries_after` follows the numbering past the other column's headings, stopping at the first number the text does not print. The stored markdown keeps the wrong table. Keep both passes; the KI-101 tests in `tests/unit/ingest/test_citations.py` guard them. Full account in archive 002.
- **KI-100** (found 2026-11-26 by the owner's 0.8.0 walk, fixed 2026-11-27 in `65c208fa`, 0.8.0) — a *Check now* whose request never reached the engine left the last green "up to date" on screen, with "Update check failed: Failed to fetch" under it. `runUpdateCheck` now replaces the shown status with `unreachableStatus(update)`: *Couldn't check for updates · The engine did not answer, so no check ran.* Keep the replacement in the `catch`; `a check that never reached the engine replaces the last verdict (KI-100)` in `lib/settings/updates.test.ts` guards the helper.
- **KI-95** (found 2026-11-16 grading H5's sample, fixed 2026-11-19 in `24572b4e`, 0.8.0) — "How many documents are in the Demo corpus folder?" was answered with the whole library's count (28, not 18) on every model: `query_router`'s count rule matched "how many" and never read the folder. `record_lookups` now runs its folder rules before the library's patterns, counts inside the named folder, and says so when no folder has that name. Keep the order; `test_a_folder_count_is_the_folders_not_the_librarys` guards it, and the records family's `contains_all` now checks the value.
- **KI-83** (found 2026-11-02 by the whole-project review, fixed 2026-11-04 in `2eae1bd`, 0.7.2; preflight `dev_commands` ok on the released build) — chat replies built in `commands.py` told an installed-app user to run `python -m scripts.…`, and the preflight's "no developer commands" check read `.svelte` files only, with no `python -m` pattern. The replies now name the app's own control or say the pass is not in the app; `check_dev_commands` reads `.ts` files and the string literals of `CHAT_REPLY_MODULES`, and `tests/unit/repo/test_release_preflight_inputs.py` plants each shape and proves it fails. A new module that builds chat replies must join `CHAT_REPLY_MODULES`, or the check cannot see it.
- **KI-80** (found 2026-10-30, fixed 2026-10-31 in `83c9af1`, 0.7.1, seen fixed on the installed build) — installing over 0.6.0 left the app on "still starting": 0.6.0's engine outlives its window (KI-71) and held port 8001, and the 0.7.0 installer finished with exit 0 around it. Its 1.5 GB file at the install root stayed for good, and a force-ended engine left 2.4 GB in `%TEMP%`, a Windows restart included. Found only because the notes said "install over it" and nobody had: RG-012 installs fresh. `nsis/hooks.nsh` POSTINSTALL now ends the engine, deletes the file and removes `_MEI*` folders holding our reranker model; `test_the_installer_clears_what_an_older_engine_left` and the upgrade row in checklist §7 hold it. POSTINSTALL because PREINSTALL runs before the app check, and a double-click runs 0.6.0's own uninstaller first, which leaves the locked file.
- **KI-78** (2026-10-30, fixed same day in `4a22951`, seen fixed on the installed build) — a deleted document stayed citable until a relaunch: delete and undo reached Chroma and never the open keyword index. `SparseIndex.forget` now holds the removal, passed in through `purge_document_record`.
- **KI-77** (2026-10-30, fixed same day in `4a22951`, seen fixed on the installed build) — on Windows, every add to a non-empty library turned keyword search off until a relaunch, reported only in Settings: the new controller's index build could not replace the file the old one held open (`PermissionError [WinError 32]`). The old controller now releases it first. Since `26ff0990`, 2026-07-30.
- **KI-76** (2026-10-30, fixed same day in `4a22951`, seen fixed on the installed build) — the add review read a PDF with no text layer as a clean add ("Added", "0 errors", then 0 chunks and only "· broken"), and the same bytes twice in one selection as two adds ("Added 8", seven documents). `inspect` now warns on a scan, leaves it ticked, stays silent where `tesseract` is on `PATH` (KI-47), and marks the twin a duplicate. Still open: a scan already in the library says only "· broken".
- **KI-75** (2026-10-30, fixed same day in `f8477ac`, seen fixed on the installed build) — after a first add the chat kept saying "Nothing indexed yet" until a relaunch, and after *Undo all* the status bar kept the old chunk count: the run-finished effect read `/api/health` without setup, and `onAdded` refreshed the documents only. Both now call `refreshHealth`.
- **KI-74** (2026-10-30, fixed same day, `841fc75`) — with nothing retrieved, the model was
  asked anyway. `_handle_rag` had no zero-source branch and called `stream_answer` with an empty
  `Sources:` block, trusting the prompt's "say so clearly". At 0 chunks `llama3.1:8b` answered "it
  does describe a technique where "a random subset of units is not updated during backpropagation"
  [4]": a quotation and a source that do not exist (348-token prompt, no source text). The citation
  check flagged it (0 valid, out-of-range [4]) but beside an answer already on screen. Found by the
  user in the 0.7.0 walkthrough; the checklist row had been waiting to be driven. An empty or
  deleted folder took the same path, and `feature-corpus-folders-scope.md` S3 had assumed it was
  honest. **Fixed:** `if not scored:` in `_handle_rag` returns `_no_sources_result`, with one
  sentence per case from `_no_sources_answer` (empty library, nothing matched, empty folder, folder
  gone) and no model. The turn is still recorded (the sidebar reads the records), and stays out of
  `session.history`, so a second question needs no rewrite. **Do not undo:** the branch; a human-mode
  turn keeps its own path. Guard: `test_a_turn_with_no_sources_*` in
  `tests/unit/chat_controller/test_chat_controller.py`, `tests/integration/answer/test_retrieval_scope.py`. Account: DEVLOG
  2026-10-30.

- **KI-73** (2026-10-27, fixed same day: `a5d3231` + `167ef5d`) — the installed app took 38–72 s to
  answer at every launch, with an empty window meanwhile: the backend was a 1.6 GB one-file
  PyInstaller build that unpacked to a temp folder each time (29.4 s of 38.5 alone, 52 s of 72
  with the window). **Fixed:** (1) in `a5d3231`, the window draws a start screen and the last
  session's library, chats and graph (`lib/core/lastSession.ts`) until the engine answers; (2) the
  backend is a one-dir folder (2,515.9 MiB, 17,855 files) shipped as a Tauri resource and started
  by path — 9.3–9.9 s to health with the window (28.9 s on the first launch after a build). NSIS
  could not take the folder SOLID (32-bit makensis, "error mmapping datablock" past ~2 GB, with
  LZMA and zlib; a hook cannot override the compressor), so the installer uses Tauri CLI 2.11.4's
  own template with `SetCompressor` non-solid (`src-tauri/nsis/installer.nsi`, 1,642,519,979
  bytes). Preflight's `backend_contents` checks the folder by path for KI-34's files. **Do not
  undo:** one-dir; the template line; `test_the_installer_compresses_file_by_file`. On a Tauri
  upgrade, re-take the template. Account: DEVLOG 2026-10-27 (3), `docs/desktop-packaging.md`.

- **KI-72** (2026-10-27, fixed same day: `a5d3231`) — a first-run user could not set up
  an answer engine from Settings. *Getting started* rendered nothing until `/api/setup` had
  probed Ollama (4.1 s in the sandbox with none answering); a key's verdict (`note`) was drawn at
  the panel's foot under the Ollama card, so a refusal looked like nothing happening; *Provider &
  model* disabled a keyless provider with no key field or pointer, kept the old model on a switch
  (the walkthrough's sandbox ended on Ollama with `claude-haiku-4-5-…`, which can never answer),
  and the refusal for a missing key said "add it to .env", a file the installed app never reads.
  Found by the 0.7.0 walkthrough's §0 in a clean sandbox (the user, 2026-10-27). **Fixed:** the
  panel draws from `probe=false` first and probes after (`setup.ts` `displaySteps`); one result
  line per card; `llm.model_mismatch` refuses an impossible pair in `set_llm_selection` and
  `readiness` names a stuck one with its fix; *Provider & model* points to *Getting started* and
  fills a model (`modelForProvider`); the status bar is re-read after a switch. **Do not undo:**
  the two-phase draw; the per-card notes; `test_a_claude_model_on_ollama_is_not_ready_and_says_why`,
  `test_model_mismatch_refuses_only_what_can_never_answer`. Account: DEVLOG 2026-10-27.

- **KI-71** (2026-10-26, fixed same day: `c97f861` + `dc5135e`) — closing Provenote left its backend
  running: `lib.rs` dropped the sidecar's handle at spawn, and the shell plugin's exit hook ends
  only the children the window spawns. The backend kept port 8001 and its launch's token, so the
  next launch's own backend could not bind and its window read through the old one with a new
  token: every write refused ("needs the token the app was started with") until a reboot. Since
  0.7.0's S-6; 0.6.0 left the backend running too, but it served the next window. Found by the
  0.7.0 walkthrough in the sandbox: after a close, both `doc-assistant-api` processes (launcher
  and server) still listened, and a reopened window could not create a folder; a plain icon
  launch did the same. **Fixed:** the shell keeps the child and on `RunEvent::Exit` ends its tree
  (`taskkill /PID … /T /F` by full path, `CREATE_NO_WINDOW`); it passes `DOC_PARENT_PID`, and
  `apps/api/parent_watch.py` stops the server once that process ends (a crash, a forced close);
  checked live: the server stopped 1 s after its parent died. **Do not undo:** either half;
  `tests/unit/api/test_api_parent_watch.py` (a real process watched; the Rust contract pinned).
  Account: DEVLOG 2026-10-26 (4).

- **KI-67** (2026-10-26, fixed same day in `eefefcc`) — the installed Windows app never got
  past "still starting": Tauri 2 serves its window from `http://tauri.localhost` on Windows, and
  the API's CORS list named only `tauri://localhost` (macOS and Linux) and the dev server. The
  engine ran and answered, but the window discarded every response, so the health loop retried
  forever and Settings never filled in. Shipped in 0.6.0 too (same list, same Tauri 2.11.3); likely
  what KI-39's tester saw. RG-012 passed throughout because it calls the API from PowerShell, which
  ignores CORS. Found 2026-10-26 in the 0.7.0 sandbox: a screenshot showed the waiting window while
  `/api/health` answered 200 in 0.5 s, and a request carrying `Origin: http://tauri.localhost` got
  no `Access-Control-Allow-Origin`. **Fixed:** `http://tauri.localhost` in `apps/api/main.py`
  `_ALLOWED_ORIGINS`; RG-012 asks `/api/health` with the window's origin and fails packaging
  without it, and preflight fails a run that never asked. **Do not undo:** either origin;
  `tests/integration/api/test_api_window_origins.py`; `test_the_harness_asks_as_the_windows_window_does`.
  **The trap generalises:** a gate that drives the backend from outside the window cannot vouch
  for the window. Account: DEVLOG 2026-10-26 (2).

- **KI-66** (2026-10-26, fixed same day in `2a9b40b`) — every Ollama call but the wiki's asked for no
  context window, so Ollama used its VRAM-based default (4,096 on a 12 GB card) and cut a longer
  prompt to its last 2,050 tokens without an error: answer prompts on 10 sources (4,032–5,176
  tokens) lost the system prompt and its instructions to cite; the reviewer's prompt likewise.
  Found by RG-012 Tier-2 for 0.7.0 (0 of 3 answers cited, packaging fine). **Fixed:**
  `config.OLLAMA_CONTEXT_TOKENS` (8,192) as `num_ctx` in `pipeline.build_chat_model` and
  `llm.make_client`; host check 0 → 3 of 3 answers cited, `truncated = 0` in Ollama's log.
  **Do not undo:** the two `num_ctx` arguments; `test_build_chat_model_local_asks_ollama_for_an_explicit_window`
  and `test_make_client_ollama_asks_for_the_configured_window`. KI-65 is the same cause on the
  wiki. Account: DEVLOG 2026-10-26.

- **KI-64** (2026-10-14, fixed same day) — table cells lost the second letter of a "fi", "fl" or "ff" ligature ("fne-tuning", "Ofine", "ShufeNetV2") in many PDFs; prose kept it. Importing `pymupdf4llm` calls `pymupdf.TOOLS.unset_quad_corrections(True)` for the whole process, which gives the second letter of a split ligature a zero-width box, and both cell filters keep a character only if more than half its box is inside the cell. **Fixed** (`6697446`): `extractors._keep_ligature_letters_in_table_cells` hands `pymupdf.table.extract_cells` and `pymupdf4llm.helpers.utils.extract_cells` (the layout path's, the one that mattered) characters whose zero-width boxes are 0.01 pt wide at their origin; measured: insertions and no other edit, no damaged word left. **Do not undo:** the call inside `extract_pdf_pymupdf` (it puts the fix in the PDF extraction fingerprint, so caches re-extract); the wrapper on the layout path's own copy of the filter; `test_the_table_cell_functions_keep_their_shape` (an upgrade that moves either function silently unwraps it). **Reported upstream** 2026-10-15: pymupdf/PyMuPDF#5185 — when it is fixed and the pin moves, the wrappers can go (keep the shape test until then). Account: DEVLOG 2026-10-14 (4), `tests/eval/baselines/ligatures_2026-10-14.md`.
- **KI-63** (2026-10-14, fixed same day) — the shared form matcher was literal: a label with a space missed text written with a hyphen, and the reverse. The keyword extractor drops a hyphen inside a term, and a hand-made row can carry a hyphen the text leaves out (`cosine-similarity`), so some multi-word rows were under-counted and the term-signal review called labels "never in the text" that were. **Fixed** (`87fbf34`): `concept_skeleton.form_source` is the one definition of what a form matches — a space, hyphen or dash between two of its words matches any of them, across a wrapped line but not a paragraph break — and presence, written forms, definitions, epistemics, term signals and the keyword-index query all build on it. Measured: pairs were gained and none lost. **Do not undo:** the one-line-break limit (any whitespace joined two words across a page header's blank line); the per-concept dedupe in `match_presence` (`cross-encoder` and `cross encoder` would count every mention twice); `tidy_spelling` in the written-form vote (a hyphen with a space after it, as extracted). Account: DEVLOG 2026-10-14 (3), `tests/eval/baselines/hyphen_matcher_2026-10-14.md`.
- **KI-62** (2026-10-09, fixed same day) — the knowledge layer read figure chunks as the document's own text. A described figure is stored as a parent chunk of its own, after the prose: its caption, the vision model's description, and a whole copy of the passage that cites it. `concept_skeleton.load_presence_inputs` and the keyword index's `parents` table returned it like any other parent. So a cited passage counted twice toward the two shared chunks a link needs; some concept–document pairs existed only in a model's description; and the appended text pushed the References heading before the bibliography cut's halfway mark, so the cut missed some documents altogether. **Fixed** (`be47118`): `concept_skeleton.prose_parents` — the one reader leaves out `chunk_type == "figure"` — and the same rule in `definitions.chunks_mentioning`. **Do not undo:** the copy inside the figure chunk and its own `parent_index` (an answer reads a figure inside the passage that argues from it); and `epistemics.load_pc_parent_chunks` keeps reading figure parents, because a retrieved figure needs its markers (`test_the_two_parent_readers_differ_on_figures_on_purpose`). **The trap generalises:** a measurement over parent text says which parents it read — KI-59's first figures counted figure chunks as text the cut removes. Account: DEVLOG 2026-10-09 (3), `tests/eval/baselines/prose_parents_2026-10-09.md`.
- **KI-61** (2026-10-01, fixed same day) — on Windows the secret scanner skipped every file it could not decode as cp1252: 47 of 838 tracked files, 28 of them code or tests, with no message. `detect-secrets` opens a file in the platform encoding and treats a decode error as "binary, skip". The local hook and a local run of the gate were blind to those files; the gate's first CI run (Linux) reported three findings they had never seen and turned `main` red on `07f4b50`. **Fixed:** the scanner runs under `python -X utf8` in `.pre-commit-config.yaml` (`entry` override, same rev) and in `scripts/secret_scan_gate.py`; the three false positives were recorded in `.secrets.baseline` by a UTF-8 scan. **Do not undo:** either `-X utf8`, and `test_a_file_the_windows_default_encoding_cannot_decode_is_still_scanned`. **The trap generalises:** a tool that reads the repository and answers differently here and in CI — try UTF-8 mode before reading its logic. Account: DEVLOG 2026-10-01 (7), `docs/security.md` S14.
- **KI-60** (2026-10-01, fixed same day) — the test suite reached the working library: a full run applied a schema migration to `data/library.db` (two route tests enter the app lifespan on the default engine), and every run left extraction-cache folders and session logs under `data/` and opened the working vector store. **Fixed:** `tests/conftest.py` gives the suite a data directory of its own (`.pytest-data/run-*`, set through `DOC_DATA_DIR` before `config` is imported; fails closed; removed when the run ends); a full run now leaves `data/` as it found it (every file compared by size and modification time). **Do not undo:** the assignment ahead of every `doc_assistant` import and the check under it (`setdefault` would hand an exported `DOC_DATA_DIR` to the tests), and `tests/unit/repo/test_suite_data_home.py`. The directory is in the repository, not the system temp, because a non-ASCII data path relocates the vector stores to `%PROGRAMDATA%` (KI-11). Account: `docs/archive/KNOWN_ISSUES-resolved-002.md`.
- **KI-56** (2026-08-31, fixed same day) — the re-enabled Graph cited documents the library no longer had and rendered their raw ids in the title slot (re-extractions before ADR-047 minted new ids and the build artifact kept the old ones). **Fixed** in two places: `GraphStaleness` gained `missing_document_ids`, so the *corpus* the graph was built over is watched alongside the vocabulary; and the view lists only what resolves, states the shortfall, and never falls back to the id. A rebuild (`build_concept_skeleton --apply`, zero LLM) cleared them. **Do not undo:** `docTitle` must never return `docId` — an identifier is not a label; and the staleness asymmetry is deliberate (a document *added* since the build is ordinary lag, a document *cited* and unresolvable is a broken reference). **Recurrence condition:** any change that moves document identity leaves the skeleton stale until it is rebuilt.
- **KI-50** (2026-08-27, fixed 2026-08-31) — most figure crops were gone from disk while every row and every VLM description survived. **Fixed:** a `crops` pass that re-renders from the page and bbox already recorded and writes no row; every missing crop was restored. **Do not undo:** no re-detect step in the repair, `--force` is not the recovery path (it deletes the rows), and `cleanup_orphan_figures` stays `gone`-only. Cause never established — it predates every retained backup, so a recurrence should be traced, not repaired.
- **KI-55** (2026-08-31, fixed same day) — the `figures` re-run rebuilt a document's rows and wrote `vlm_description=None` into every one, so the cheapest-looking box in the dialog discarded paid descriptions — and, because retrieval admits a figure on its *description*, dropped those figures out of search. **Fixed:** descriptions are carried across the rebuild, matched on page + bbox rounded to whole points. **Do not undo the other half:** a region that moved must get **no** description and the run must say so — carrying one onto a different picture is the worse failure.
- **KI-53** (2026-08-30) — the ingest record described every document as a PDF: `chunk_count <= 1` filed a clean 2 KB HTML article as `broken` (rendered "html · broken"), and `extractor_used` was hardcoded to `config.PDF_EXTRACTOR` on every format. **Fixed:** `broken` now means text missing *relative to a container*, `.txt`/`.md` are exempt, and `extractors.extractor_name` follows the dispatch branch. **Do not undo:** `_EXTRACTOR_NAMES` must stay parallel to `_EXTRACTORS` (the fingerprint walk falls back to a whole-corpus re-extraction — KI-48), and health is asserted before the extractor in the integration test or the provenance failure masks it.
- **KI-48** (2026-08-25, fixed same day; closed here 2026-09-16) — an EPUB/HTML-only extractor refactor invalidated every PDF cache, because the extraction fingerprint hashed every function in `extractors`. **Fixed:** the fingerprint is scoped per format (`extraction_fingerprint(suffix)`, DEVLOG 2026-08-25 (3)). **Do not undo:** never re-record an old fingerprint onto new caches (KI-40 re-introduced); a shared exit step must still move every format (`test_a_shared_exit_step_moves_every_format`).
- **KI-32** (2026-07-30) — the answer path held the whole BM25 corpus in RAM (265 → 195 MB after step 1, linear, ~20 GB at the 10k contract). **Resolved by ADR-036:** the sparse arm is an on-disk SQLite/FTS5 index; heap 195 → 21 MB with no corpus resident and backend RAM is now flat. Retrieval ranking changed (FTS5's BM25 ≠ rank_bm25's) — gated on an A/B, `DOC_SPARSE_INDEX=0` is the rollback.

| KI | What it was | What keeps it fixed — do not undo | Resolved |
|----|-------------|-----------------------------------|----------|
| [KI-1](archive/KNOWN_ISSUES-resolved-001.md) | `print()` + stdlib `logging` in `src/` instead of structured logs (32 calls / 4 modules). | The single `configure_logging` seam (`logging_config.py`) called once per **entrypoint**; library code never configures logging (ADR-003). | 2026-06-23 |
| [KI-3](archive/KNOWN_ISSUES-resolved-001.md) | The win32 `cu130` torch wheel instantly segfaults on a box with no usable GPU. | Per-machine torch via mutually-exclusive uv extras. **Never `cu130` on a GPU-less box** — `--extra cpu` there. | 2026-06 |
| [KI-7](archive/KNOWN_ISSUES-resolved-001.md) | The open-vocabulary per-document LLM concept graph fragmented concepts and dominated cost (36–40 calls/doc). | `concept_graph.py` is deleted; epistemics + wiki read the Node-A/B curated skeleton. Don't reintroduce per-doc open-vocabulary extraction. | 2026-07-07 |
| [KI-9](archive/KNOWN_ISSUES-resolved-001.md) | The frozen build downloaded model weights on first run — ≈218 s of cold start, and offline launch never went green. | `doc_assistant_api.spec` stages a symlink-free, blob-less HF hub cache into the freeze; the entrypoint points `HF_HOME` at it and forces offline. Don't drop that staging block (it is why the installer is ~1.5 GB). | 2026-06-24 |
| [KI-10](archive/KNOWN_ISSUES-resolved-001.md) | The frozen build's bundled `certifi` rejected corporate-MITM'd HTTPS — startup crash on-proxy. | `truststore.inject_into_ssl()` at the API entrypoint, so outbound TLS uses the **OS** trust store. Removing it re-breaks every proxied box. | 2026-07-09 |
| [KI-11](archive/KNOWN_ISSUES-resolved-001.md) | chromadb didn't persist its hnsw `.bin` segments under a **non-ASCII** path → a corpus that wouldn't reload (any accented username). | `config._chroma_base` relocates **only** the Chroma dirs to an ASCII `%PROGRAMDATA%` path, namespaced by a hash of the data home. Never point Chroma straight at the user data home. | 2026-06-24 |
| [KI-12](archive/KNOWN_ISSUES-resolved-001.md) | Inverse orphan: chunks in both Chroma stores with no `Document` row (the F1 write reorder's narrow window). | `main()` subtracts `inverse_orphans` from the dedup set so the row is recommitted next ingest. Keep the dedup gate an **intersection** of both stores. | 2026-06-26 |
| [KI-13](archive/KNOWN_ISSUES-resolved-001.md) | `seed_concepts` mined `Keyword` rows — but nothing in the codebase ever wrote one, so the concept-skeleton seam was dead on real data. | `knowledge/keywords.py`: a deterministic, zero-LLM corpus TF-IDF extractor writing `Keyword(source="extracted")` + `document_keywords`. | 2026-07-01 |
| [KI-14](archive/KNOWN_ISSUES-resolved-001.md) | PyMuPDF4LLM `==> picture … intentionally omitted <==` placeholders polluted chunks and keywords. | `extractors.strip_image_placeholders` in the extract→markdown step, before chunking and keywording. | 2026-07-02 |
| [KI-15](archive/KNOWN_ISSUES-resolved-001.md) | `epistemics.concepts_in_text` searched chunk text for concept **UUIDs** (Node A's ids) instead of labels → 0 claims on the real corpus, silently. | Match on labels/aliases via `concept_skeleton.compile_boundary_pattern`. The trap generalises: **an id-space change upstream can silently no-op a downstream matcher** — it survived three sprints. | 2026-07-08 |
| [KI-16](archive/KNOWN_ISSUES-resolved-001.md) | Vendored `docs_check` scanned `.claude/worktrees/` (+ their `.venv`) → ~70 phantom header errors. | cpc 1.2.2 re-vendor; rule 1 now shares rules 3–4's parts-exclusion. Re-vendoring an older cpc brings it back. | 2026-07-16 |
| [KI-22](archive/KNOWN_ISSUES-resolved-001.md) | Declared base dep `send2trash` was absent from the venv → `DELETE /api/library/documents` 500s at call time (lazy import, so startup stayed green). | The dep is installed, and `tests/unit/repo/test_declared_dependencies.py` guards it. **The real lesson:** the failures were carried in the baton as "pre-existing venv drift" for several sessions — a declared dep missing from the venv is a defect, never drift. | 2026-07-19 |
| [KI-23](archive/KNOWN_ISSUES-resolved-001.md) | Additive schema columns never reached a running install: `init_db()` ran on ingest only, so a chat-only user (and the packaged build) silently drifted for weeks. | The API lifespan calls `init_db()` and logs `schema_migrated_at_startup` / `schema_current`. Don't remove that call — it is the only migration trigger the app has. (Filed as KI-20; renumbered — the append-only DEVLOG/baton of 2026-07-20 still say KI-20.) | 2026-07-20 |
| [KI-24](archive/KNOWN_ISSUES-resolved-001.md) | `ingest --rebuild` deleted every `Document` row, so folder membership, tags, metadata overrides and **all figure chunks** silently vanished while the folders still listed. | The rebuild **keeps** its rows; `_sweep_rebuild_rows` removes only what the run did not reproduce, and protects a source that is present but produced nothing. Never reintroduce `delete(DBDocument)` there. | 2026-07-20 |
| [KI-30](archive/KNOWN_ISSUES-resolved-001.md) | `--doc` meant three different things across four sidecar runners; `extract_citations` / `extract_doc_metadata` filtered on `doc_hash` only, so a real `Document.id` — the identifier every other surface hands out — exited 1 with "No documents matched." | One shared `library.documents.resolve_document_prefix` (id prefix first, then hash, wildcards escaped) behind **all four** runners. `tests/unit/library/test_doc_prefix_resolver.py` pins the regression *and* that each runner actually imports it. Don't re-add a private per-runner resolver. | 2026-07-29 |
| [KI-29](archive/KNOWN_ISSUES-resolved-001.md) | The parent-child chunker never called `clean_chunk_text`, so `<!-- page:N -->` reached the embeddings, the LLM's evidence block and the user's source panel — many child chunks and **even more parent texts**. | `build_parent_child_chunks` strips **both** `page_content` and `parent_text`, at assembly (so chunk boundaries and table-caption binding are unchanged). `ingest` guards both Chroma upserts on a non-empty list — a text-less scan now yields 0 chunks and must not crash the run. | 2026-07-29 |
| [KI-31](archive/KNOWN_ISSUES-resolved-001.md) | `get_all` concatenated only `list` values, but chromadb returns `embeddings` as an **ndarray** — so every page after the first was dropped and document similarity ran on the first page of documents only. `strict=False` in the caller's `zip` hid it. | `chroma_read._is_array` extends concatenation to numpy arrays; the caller raises on a length mismatch and zips `strict=True`. **A fake collection must return an ndarray for `embeddings`** or it cannot see this bug. | 2026-07-29 |
| [KI-52](archive/KNOWN_ISSUES-resolved-002.md) | deleting a document from the Library left its registry row behind, so the app reported a file as *missing* that the user deleted through the app | **Fixed 2026-08-28, on purpose and with its own tests**, alongside the ADR-046 delete dialog — | 2026-08-28 |
| [KI-51](archive/KNOWN_ISSUES-resolved-002.md) | "Undo all" did not undo an indexed add: the document, its chunks and the referenced root all survived | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-28 |
| [KI-49](archive/KNOWN_ISSUES-resolved-002.md) | a guarantee added at one layer can be defeated by an earlier pass, and the run still exits 0 | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-25 |
| [KI-42](archive/KNOWN_ISSUES-resolved-002.md) | Marker is unrunnable on this box, so the table-extraction runner is silently broken; `marker-pdf` was never pinned | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-08 |
| [KI-41](archive/KNOWN_ISSUES-resolved-002.md) | the 2026-06-06 chunking sweep compared one configuration with itself six times | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-08 |
| [KI-40](archive/KNOWN_ISSUES-resolved-002.md) | the extraction cache was keyed on mtime alone, so an extractor fix never reached a library that already ingested | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-07 |
| [KI-39](archive/KNOWN_ISSUES-resolved-002.md) | the readiness gate gives up after 60 s, permanently, and then tells the user to run `just api` | **Fix shape (small, and none of it needs a measurement first).** | 2026-08-06 |
| [KI-38](archive/KNOWN_ISSUES-resolved-002.md) | `load_dotenv(override=True)` made **every** env-var override silently ineffective | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-07 |
| [KI-37](archive/KNOWN_ISSUES-resolved-002.md) | "unsupported" named two different things in one card, and a correct refusal got the accusing one | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-08-05 |
| [KI-35](archive/KNOWN_ISSUES-resolved-002.md) | the RG-012 gate re-implemented the citation contract more strictly than the app, and scored a PASSING turn as FAIL | **Fix (2026-08-05).** The gate now mirrors the app's own token and reports the three outcomes | 2026-08-05 |
| [KI-34](archive/KNOWN_ISSUES-resolved-002.md) | the frozen build could not ingest ANY PDF: `collect_all("fitz")` misses `pymupdf`'s data files | **Fix.** Add `"pymupdf"` alongside `"fitz"` in the spec's `collect_all` list. Verified the data | 2026-08-05 |
| [KI-28](archive/KNOWN_ISSUES-resolved-002.md) | thinking models returned an EMPTY completion through `OllamaClient` | **Fix (`src/doc_assistant/providers/llm.py`):** `OllamaClient(model, *, reasoning=False)` — `reasoning` maps | 2026-07-26 |
| [KI-8](archive/KNOWN_ISSUES-resolved-002.md) | PC→baseline marker mapping (PR-M1) is coarse at parent boundaries | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-07-21 |
| [KI-17](archive/KNOWN_ISSUES-resolved-002.md) | stochastic gap rows outlive their concept → orphaned gaps served to the graph UI (2026-07-18, RESOLVED 2026-07-21, E0.2) | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-07-21 |
| [KI-20](archive/KNOWN_ISSUES-resolved-002.md) | concept curation hard-deletes vocabulary where ADR-018 mandates demote | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-07-21 |
| [KI-21](archive/KNOWN_ISSUES-resolved-002.md) | in-app graph rebuild refreshes the skeleton but not the gaps the view serves | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-07-21 |
| [KI-25](archive/KNOWN_ISSUES-resolved-002.md) | the concept graph emptied itself the moment KI-23 was fixed (`graph_include` landed NULL) | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-07-20 |
| [KI-27](archive/KNOWN_ISSUES-resolved-002.md) | unpaged whole-collection Chroma reads fail hard past ~32.7k chunks | see the archived entry (auto-rotated 2026-09-10 — refine when next touched) | 2026-07-25 |
