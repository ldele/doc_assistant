<!-- status: active · updated: 2026-12-21 · class: living -->

# KNOWN ISSUES

Open weaknesses, recurring failures and their workarounds: what a `KI-nn` in the code, a test or a
document points to. To report a problem, open a GitHub issue.

**Shape:** open issues only, the newest at the top, each about 25 lines: what happens, the cause,
the workaround, the real fix or the ADR that holds it, and what must not be undone. An entry's dated
story goes word for word to [history 001](archive/KNOWN_ISSUES-history-001.md); the fix's story is
the DEVLOG's. When an issue closes, its entry moves word for word to a resolved archive
([001](archive/KNOWN_ISSUES-resolved-001.md), [002](archive/KNOWN_ISSUES-resolved-002.md)) and one
row, the trap and the fix that must not be undone, goes to the
[resolved index](archive/KNOWN_ISSUES-INDEX.md). A heading names only what is still open: the digest
reads *fixed*, *resolved* or *closed* anywhere in it as a closed issue. Numbers are global and never
reused. Move a closed entry by hand for now: `cpc-rotate --file known-issues` writes its index rows
into this file.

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

**What happens.** `docs/architecture.md`'s `## Concept map` (drafted 2026-11-10) names each module
group's paths and the groups it may import. Checked against the import graph with a local lint:
- **19 layer breaks (G004).** 17 are `apps/api` importing ingest or model-access modules directly
  (`services.py`, `routers/sources.py`, `routers/library/documents.py`, `routers/chat.py`,
  `routers/health.py`, `models/sources.py`, `routers/library/extraction_record.py`), which the
  Renderers row does not allow; plus `pipeline` → `ingest/cache` and `eval/adapters` → `synthesis`
  and `chat_controller/events`.
- **16 modules no concept owns (G006),** all newer than the map: `read_surface/` (5 files),
  `mcp_server`, `source_checks`, `document_checks`, `record_lookups`, `retrieval_scope`,
  `turn_details`, `chat_modes`, `chat_setup`, `context` and two package `__init__`s.
- **9 import cycles (G001),** among them `provenance` ↔ `synthesis`, `chat_setup` ↔
  `conversations`, `ingest/record` ↔ `library/documents` ↔ `library/summary`, `ingest/tables` ↔
  `tables_marker`, `library/chunks` ↔ `library/source_view`, `knowledge/gap_suggest` ↔ `gaps`.

**Why it matters.** Sessions find where code belongs through the map, and the feature files'
coverage step reads it. A layer break means the thin-shell rule for `apps/` (AGENTS.md) is not
what the code does.

**Not decided.** Each break is a fix in the code or a map row that should allow it; which, per
break, is the owner's call. Functions with no caller, which the same check lists (mostly FastAPI
route handlers), are not part of this issue.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-113.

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

## KI-99 — an error while the window mounts blanks the whole window, and nothing says what failed — OPEN (filed 2026-11-26 with an upgrade case, repaired the same day)

**What happens.** No `<svelte:boundary>` sits at the window's root, so one error at mount leaves
the window blank, the engine healthy and the page making no request. Seen after 0.8.0 was installed
over 0.7.3: `TypeError: Cannot read properties of undefined (reading 'folders')` in the chat list,
read through `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=9222`.

**That case, repaired in `739453bf` (0.8.0) — do not undo.** The window's saved lists
(`provenote.lastSession.*`, `lib/core/lastSession.ts`) are stamped with the app version and read
back only by the same version, so an upgrade or a downgrade starts without them
(`lastSession.test.ts`). Every gate had started from a fresh window profile, which is why none saw it.

**Workaround if it returns.** Remove the four `provenote.lastSession.*` keys through the debug port.

**The real fix.** A boundary at the root that says what failed and offers a reload.

The upgrade case in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-99.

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

**What happens.** The same `qwen2.5:7b` cites through the Ollama adapter and cites nothing through
the OpenAI-compatible adapter pointed at Ollama's `/v1`: coverage 0.417 against 0.000 on four smoke
cases (H4's `qwen-7b-v1` column, `docs/specs/eval-harness-chat.md`). On one question over the 28
public papers, an 18,271-character prompt reads as 5,354 tokens through `/api/chat` with the app's
`num_ctx` of 8,192, and as 2,050 through `/v1`: the start, which asks for citations, is cut, and the
call succeeds.

**Cause.** KI-66's cut through ADR-060's adapter. The Ollama adapter asks for
`OLLAMA_CONTEXT_TOKENS`; the OpenAI-compatible request carries only `model`, `messages` and `stream`
(ADR-060's choice), so Ollama keeps its default window. Fitting each turn to a known window
(2026-11-17, `docs/specs/context-handling.md`) does not reach it, since the request still sets none.

**Who meets it.** Anyone who adds their own Ollama as an OpenAI-compatible server in Settings.
`providers.prompt_cut_note` warns of a cut only when the server reports usage, and local streaming
reported none in H4's run: whether the warning shows is not checked.

**Workaround.** Choose the Ollama provider for a local Ollama, or set `OLLAMA_CONTEXT_LENGTH` in
Ollama's own environment.

**Not decided — each changes ADR-060's surface:** say so for an Ollama address, warn when a
compatible server's window is unknown (KI-66's rule), or route an Ollama address to the Ollama
adapter.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-94.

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

**What happens.** `metadata_extractor._extract_authors` takes the first line under the title that
`_looks_like_author_line` accepts, and a sentence can pass every test it applies. Public case:
`pointer_networks_vinyals_2015.pdf`, whose authors became *"Nonetheless, these methods still
require the size of the output dictionary…"*. Since `1123b3d` the index run fills blank metadata
from `extract_metadata`, so this reaches every newly indexed document.

**The guard — do not undo** (`_reads_as_prose`, `9f5ee8c`). In a name list lowercase words are
particles or connectives and come in runs of at most three (*and van der*). A candidate with a run of
four or more loses when it also has more lowercase than capitalised words, or opens like a sentence.
No word list. Tests: the KI-89 block in `tests/unit/ingest/test_metadata_extractor.py` (the prose
cases fail without it; long name lists, particles, a consortium credit and journal names pass).
Measured on a private library: no correct author list lost. Since `6dbcd39` (2026-11-27) the
read-only extraction report also flags an author line that reads as prose.

**Still open.**
- Rows stored before the guard stay wrong after a re-run: neither `reingest._rerun_metadata` nor
  `metadata_enrich` writes None over a value. **Workaround:** the metadata editor (an ADR-013
  override). Open question: should a metadata re-run clear a field the extractor no longer finds?
- Other wrong shapes that are not prose: an ACM reference line (`colbert_khattab_2020.pdf`, cut at
  its `. YYYY.` would fix it), an affiliation, a lecture header, an all-caps heading, an editor's
  line, a footnote. Short sentences: KI-115.

The case analysis and the measurement in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-89.

## KI-88 — two `library.db` files whose paths read alike share one search index — OPEN (filed 2026-11-05)

**What happens.** When the data folder's path holds a non-ASCII character, the vector stores move to
`%PROGRAMDATA%\doc_assistant\chroma\<sha1 of the path>` (KI-11, `config.chroma_base_for`). The hash
is of the path's text, and nothing checks that a store belongs to the `library.db` beside it, so two
different `library.db` files that answer to the same path open one store. Driven on a copy: an engine
started from inside a packaged (MSIX) Windows program sees a private copy of `%LOCALAPPDATA%` but
the real `%PROGRAMDATA%`; it opened an empty `library.db` beside the real library's store, showed
the real chunk count, an empty Library, and passages of documents the Library does not list.

**Why it matters.** Writes are shared too (read from the code, not driven): such an engine adds
chunks to the real store, and a full command-line ingest there sweeps the real chunks as orphans.
Any second `library.db` at an accented path shares the same way: a recreated folder (KI-86), or
ADR-062's *Start a new library*.

**Workaround.** Start the engine from an ordinary terminal or the installed app, never from inside
a packaged program.

**Fix direction.** The store records which library it belongs to: an id in `library.db` and beside
the store, written at the first index and compared at start-up. A mismatch is a state (ADR-062
choice 4's *search index* fault) and the store is not served. Hashing the resolved path separates
the MSIX case but not a recreated folder, and may orphan existing stores. Test: two data homes that
hash alike.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-88.

## KI-87 — choosing a library opens the folder picker in the last folder used, which can be one level below a library — OPEN (filed 2026-11-05; the naming half built 2026-12-19)

**What happens.** The library folder picker (`chooseLibrary`, no default path) starts in the last
folder used. That can be a library's documents folder, one level below its data home, and a folder
with no `library.db` whose parent holds one says nothing about it.

**Built 2026-12-19 — do not undo.** *Settings › Documents* says *Documents folder* for the folder
documents are read from, and the open library has its own page, *Settings › Storage*, headed by its
path with *Open another library…* beside it. Before, the top line read *Library folder* and showed
the documents folder, so a library could read as open when it was not.

**Left.** The picker starts at the open library's parent; a word for a folder whose parent is a
library; a drive in the installed build with two libraries.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-87.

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

## KI-59 — the bibliography cut drops everything after the References heading: about a quarter of what it removes is appendices, methods and late-emitted sections — OPEN (found 2026-10-01 while measuring body-only presence)

**What happens.** `keywords.strip_reference_section` returns the text before the first whole-line
References or Bibliography heading past the document's halfway mark, so everything after it goes,
not only the reference entries. Its readers: the keyword extractor and, through
`definitions._body_chunks`, the definition and usage-example scan and the written-form vote.

**Measured 2026-10-09 on a private library** (`tests/eval/baselines/prose_parents_2026-10-09.md` §5):
the cut removes 16% of the text, and 23% of what it removes is not back matter: appendices,
supplementary material, methods placed after the references, and in a few two-column PDFs a section
the extractor emitted late. The split classifies later headings by their words and errs both ways.

**What it costs.** Keywords, definition candidates, usage examples and written forms never see that
text: a term defined in an appendix has no candidate from it. Presence reads the whole text, so
moving it to body text with this cut would lose real mentions too.

**The real fix, not built.** Remove the reference section, not the tail: end the cut at the next
heading that is not a reference or back-matter heading. Every reader's output moves, so it carries a
before/after for keywords, definition candidates and written forms.

**Do not undo:** the cut itself. Without it a bibliography's surnames dominate the keywords and
reference titles pass for first mentions of a concept.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-59.

## KI-58 — CI on `main` goes red and nobody sees it: six times, the longest for five days and seven pushes including a release — OPEN (filed 2026-09-10)

**What happens.** Every local gate passes on the Windows development machine while `main` fails on
Linux CI, for hours or days, until someone opens Actions. The six: a stale `uv.lock` (2026-08); the
Docker image with no job (2026-08-01 → 09-04); tests that passed only because a real library
existed, seven red runs with the v0.6.0 tag (2026-09-02 → 09-07); a secret scan that skipped 47
files on Windows (KI-61, 2026-10-01); audit advisories published between two pushes (2026-10-09);
a new file under `apps/` failing `test_every_tracked_app_file_is_shipped_or_named_as_not` for five
days and seven pushes, the 0.7.3 release among them (2026-11-11). On 2026-10-17 a run hung for three
hours instead: a fork deadlock, fixed by spawning on every OS; the pytest step now has
`timeout-minutes: 20`, so a hang turns red.

**Cause.** Nothing in the session protocol reads CI, and the only development machine is a
platform CI does not run on.

**In place — do not undo.** The session-start keypoint runs `gh run list --branch main --limit 1`;
offline it fails, which is the honest state. Tests run over a data directory of the suite's own
(`tests/conftest.py`, KI-60), so none passes because a real library exists.

**Workaround.** When the keypoint prints a red or an old run, run it again and compare the run's
commit with `git rev-parse origin/main` (it printed a stale run once, 2026-10-01, cause not
established). A control that runs only in CI gets one run on Linux (WSL) before it is called done.

**Still open.** A Windows CI job (ROADMAP 76). Something that audits between pushes (alerts or a
scheduled run), so a push does not pay for advisories published since the last one: not decided.

Each instance in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-58.

## KI-54 — the title picker chooses a bare journal name over the paper's own title — OPEN (filed 2026-08-30; rare, not systemic)

**What happens.** A per-part re-run (ADR-048) stored a journal's name as a document's title, with
the right authors and year. `_JOURNAL_HEADER` skips a *dated* journal line
(`J. Physiol. (1952) 117, 500-544`); a bare name with no year or volume matches nothing. The grid,
the breadcrumb and the search index then show a plausible wrong title, which is worse than the
filename a blank title falls back to.

**Seen since 2026-11-27 (`6dbcd39`).** The read-only extraction report flags a stored or extracted
title that is also a line repeated at the pages' edges (`title_is_running_line`), which is how a
journal's name usually appears.

**Workaround.** The metadata editor: the user's title is an ADR-013 override and survives re-runs.

**Do not fix it by listing journal names** (corpus-tuning, against the robustness contract). The
structural fix: a bare periodical name above the author block loses to the candidate below it.
Measured on a private library on 2026-08-30: one title was this bug, so the fix was not yet worth
its risk to every other row. "Short, title-case, no verb" does not discriminate: it describes
ordinary titles (`Pointer Networks`).

**Do not undo.** `_clean_markdown` strips `~` (`test_clean_markdown_strips_strikethrough`), and
`_is_skippable_heading` rejects a candidate ending in `:` as a lead-in, while a mid-title colon
stays (`test_a_candidate_ending_in_a_colon_is_a_lead_in_not_a_title`).

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-54.

## KI-47 — scanned-PDF extraction silently depends on Tesseract being on PATH, an undeclared optional dependency — OPEN (filed 2026-08-19)

**What happens.** The same code, dependencies and PDF gave 0 characters on 2026-08-08 and 34,600
eleven days later: PyMuPDF4LLM finds a `tesseract` binary on `PATH` and OCRs pages with no text
layer, and that binary had reached the machine's `PATH` in between.

**Why it is a defect.**
- The extraction cache cannot see it: `ingest/cache.py::extraction_fingerprint` (KI-40) hashes the
  source, the extractor's code and config, and the dependency versions, not an outside binary, so a
  stale near-empty extraction stays "fresh" until its cache entry is deleted by hand.
- Two installs of the same version build different libraries from the same PDF.
- The installer almost certainly has no OCR: nothing in `doc_assistant_api.spec`, `README.md` or
  `docs/setup.md` names Tesseract, so a scanned PDF gives the 0-character result there.
- Recovered text enters as ordinary prose; retrieval and citation cannot tell it from a text layer.

**Workaround.** Extraction of a scanned PDF is reproducible only on a machine whose `PATH` you know;
delete its cache entry to re-extract after Tesseract arrives or leaves.

**The real fix is a decision.** ADR-039 (OCR sidecar, proposed) makes recovery opt-in and marked
as OCR-derived. Options: declare the dependency and fingerprint its presence, bundle it, or suppress
the implicit path and let ADR-039 own recovery. The OCR's quality is measured in
`tests/eval/baselines/ocr_quality_middleton_2026-08-08.md`; this entry is about the trigger.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-47.

## KI-46 — the orphan sweep cannot see a zero-chunk document, so a recovered file leaves a permanent duplicate row — OPEN (filed 2026-08-19)

**What happens.** A document whose extraction starts working (KI-47) gets a new identity, since
`doc_hash` hashes the extracted text, and the old row survives every cleanup: the paper is in the
library twice, one row healthy and one `broken` with 0 chunks.

**Cause.** `ingest/cleanup.py::cleanup_orphans_sqlite` takes its candidates from the vector store's
metadata, so only a document with chunks can be classed an orphan. Verified: a full ingest ran
cleanup and left the duplicate. Every recovery has this shape, so ADR-039's OCR recovery would
duplicate each scan it heals.

**Workaround.** Delete the stale row with `session.delete(row)`, the call cleanup uses (its cascades
drop outbound citations and similarities), guarded on `chunk_count == 0` and a healthy sibling. Not
`library.documents.delete_document`: that is the user's delete and sends the source file to the
Recycle Bin (ADR-014), and the surviving row needs the file.

**The real fix.** Seed the orphan scan from the `documents` table as well, keeping the guard that
leaves alone a source that extracts empty, so a passing extraction failure still cannot delete live
chunks. Related: KI-43 (identity from content is why a recovery mints a new id).

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-46.

## KI-45 — a citation is matched to the library only when its document is parsed, so a paper added later is not linked from the references that name it — OPEN (filed 2026-08-10; its false-link half was repaired 2026-08-26)

**What happens.** A citation row's `target_document_id` is computed when that document's
references are parsed, and never again: `scripts/extract_citations.py::_persist` returns early when
rows exist. A library that grows, or whose titles and DOIs are filled in later, misses true links.

**Workaround.** `--reresolve` re-points the stored rows without re-extracting.

**The real fix.** Resolution re-runs when the library changes: ingesting a paper re-points the
references that name it.

**Do not undo (the half repaired 2026-08-26).** Surname and year only narrow the candidates in
`match_to_library`; the title decides, through `resolution_is_credible`, the same predicate the
References block checks at read time. A word-coverage test (`MIN_TITLE_WORD_COVERAGE = 0.80`)
catches two long titles that differ in one word: every false link scored 0.75, every true one 0.88
or more. Keep the read-side check, since older code paths can still write rows, and do not raise
its threshold to compensate (false links scored 0.11–0.37, true ones 0.93–0.99).

**Readers of stored links that skip the read-side check:** `similarity.document_connections`
(*Cited by*), `citations.graph_subgraph`, `knowledge/concept_skeleton.py`'s `citation_pairs`, and the
CLI citation display in `commands.py`.

The original two-defect account and the precision fix in full:
[history 001](archive/KNOWN_ISSUES-history-001.md), § KI-45.

## KI-44 — a sidecar-only enrichment can only reach retrieval through a **global `--rebuild`**, so the figure pass is O(corpus) to publish — OPEN (filed 2026-08-09)

**What happens.** After `describe_figures`, an `ingest` run is a silent no-op: every document reads
as unchanged and the store holds no figure chunks. Figure chunks are built inside
`process_one_document`, after a gate that skips a document whose extracted-text hash is already
indexed, and a figure description changes the `Figure` sidecar, not the text.

**Consequence.** The only way through is `ingest --rebuild`, a wipe and re-embed of every chunk:
minutes at about a hundred documents, about 3.6 h of embedding at 10,000 (`docs/performance.md`),
to publish data that changed no text. A rebuild is also where ids are re-derived (KI-43).

**Workaround.** `ingest --rebuild`, with the id and sidecar counts taken before and after by hand.

**The real fix, not built.** The skip gate's freshness signal covers the sidecars a document's
chunks are built from, such as a figure-state fingerprint (count and latest description time per
document), the shape `sparse_index` already uses for its own index. Scope it with ADR-042 (KI-43).

**The rule it earns:** the only writer of the chunk store needs a freshness test that covers every
input it reads.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-44.

## KI-43 — a file that moves and reads differently in the same run becomes a new document, and its id-keyed sidecars are orphaned — OPEN (filed 2026-08-08; narrowed by ADR-047 on 2026-08-25)

**What happens.** A re-ingest keeps a document's id through `ingest/store.py::_existing_document_id`:
the hash of its extracted text first, its source path second (ADR-047). A file moved to another
folder whose extracted text also changed in the same run (an extractor fix, a PDF-library upgrade,
a table splice) matches neither, gets a new id, and every id-keyed sidecar (`figures`,
`chunk_epistemics`, `concept_presence`) is cut loose. Nothing warns.

**Workaround.** After moving files and changing extraction together, re-run the enrichment chain:
`extract_figures --apply` at minimum. It is idempotent and cheap.

**The real fix.** Identity from the source file's bytes (ADR-042, proposed): a `source_hash` for
identity beside `doc_hash` for the cache. RG-027 owns proving that its backfill keeps every link.
Worth having either way: a rebuild that counts id-keyed rows before and after and fails loudly on a
loss.

**Do not undo.** The path fallback: before it, one extractor change would have orphaned 4,123 rows
of the library measured, 19 of them typed by the user. Its trade, by design: a different document
written to the same path inherits the previous one's id and sidecars.

**The rule it earns:** an id that derived data is keyed on must be as stable as the thing it
describes.

The original account (content-keyed identity, before ADR-047) in full:
[history 001](archive/KNOWN_ISSUES-history-001.md), § KI-43.

## KI-36 — `qwen2.5:7b` cites less than the other models: 70% of sentences, against 89% for `llama3.1:8b` and 83.5% for Haiku — OPEN (filed 2026-08-05; narrowed to qwen 2026-11-15)

**What happens.** Same 27 cases, three runs, Ollama logging `truncated = 0` on every call:
`qwen2.5:7b` cites 70.0% of sentences, `llama3.1:8b` 89.3% pooled; answers citing nothing, 1 of 81
and 0 of 81 (`tests/eval/baselines/h4_retrieval_and_citation_2026-11-15.md`). Haiku cited 83.5%
(`citation_coverage_2026-08-07.md`). The lower local rates measured before 2026-10-26 were taken
while Ollama cut the prompt to its last ~2,050 tokens (KI-66) and do not describe the models.

**Cause.** Not established beyond the model: all three get the same prompt and the same passages.

**What the user is told.** The Ollama card in `ProviderSetup.svelte` states the gap where the
provider is chosen; nothing is gated. Re-measure before editing its numbers.

**Do not undo.** Source headers in the context carry no square brackets
(`Source 3 — paper.pdf, page 4`), so a model cannot copy one as a citation
(`test_source_headers_carry_no_square_brackets`). The citation parser is not widened to accept
malformed forms: a widened parser hides model drift (KI-35).

**Still open.**
- The qwen gap. Closing it (few-shot examples for local providers, a citation-attachment pass) is
  an eval-harness experiment with a control, not a prompt edit.
- A false alarm: a bracketed phrase followed at once by a resolvable citation
  (*"[a model …][7]"*) counts as a malformed citation, so a fully cited answer shows a warning
  (1 of 27 Haiku answers, 2026-08-05). The audit should not warn on it.

The 2026-08 measurements, the citation forms seen and the header fix, in full:
[history 001](archive/KNOWN_ISSUES-history-001.md), § KI-36.

## KI-33 — Node-B stance is judged without the document, and its verdict moves with list position — OPEN (filed 2026-08-03; contained in v0.4.1)

**What happens.** The 65 Node-B stance annotations behind the `contested` marker do not measure the
corpus: 30.8% are opposing, 14 of 19 annotated edges carry more than one stance, and in a controlled
replay (one document, the same 17 pairs, temperature 0) moving only a pair's index in the list gave
four different verdicts across the supporting/opposing line
(`tests/eval/baselines/node_b_stance_validity_2026-08-02.md`, `llama3.1:8b`).

**Cause.** Two facts in the code. `concept_skeleton_enrich.build_messages` gives the model concept
labels and a pair list, never the document. `POLARITIES` (`supports | refines | contradicts |
supersedes`) has no neutral value, so every pair must take a side. The position half may be KI-66's
prompt cut (the study ran before that fix): re-run `scripts/validate_node_b_stance.py --positions`
on the fixed build ($0) before KL3 is designed (RG-035).

**Contained — do not undo without the rebuild.** `config.EPISTEMICS_MARKERS_ENABLED` defaults to
false (`test_markers_disabled_by_default`; `test_markers_still_available_when_explicitly_enabled`
keeps the opt-in). `SourceEvaluation.svelte` has the coverage and `superseded` chips commented out,
the reason at the line; all three coverage values are withheld, since they share the stances.

**Do not "fix" it by** swapping the model (both facts are structural), raising `max_tokens`, or
tuning the `contested` threshold (measured inert, `contested_density_2026-08-02.md`).

**The real fix.** A Node-B redesign with its own ADR: pass the passages where the two concepts
co-occur, add a neutral value, annotate one pair per call, and score it against a hand-labelled set
as RG-015 did for taxonomy placement. Until then no stance-derived output is shown as an epistemic
signal. Repro: `uv run --no-sync python -m scripts.validate_node_b_stance --replay --positions`.

The measurements and the containment in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-33.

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

## KI-18 — knowledge layer: corpus-linear and quadratic hot paths fall over well before 10,000 documents — OPEN (filed 2026-07-19)

**What happens.** Each knowledge cluster has at least one path whose cost grows with the corpus,
invisible at about 50 documents. Read from the code, not measured past ~100:
- presence loads every child chunk in one unpaged read, then rescans the corpus per concept; edge
  provenance is a document × document product per edge (`knowledge/concept_skeleton.py`);
- the in-app *Rebuild* runs `derive_written_forms` over the whole vocabulary against every prose
  sentence, with a second sentence-split copy of the corpus in memory (`written_forms.py`);
- the keyword extractor holds all corpus text in memory, even for one document
  (`knowledge/keywords.py`); family Tier-2 is pairwise cosine, O(n²) (`keyword_families.py`);
- the epistemics projection is a full O(chunks × concepts) regex scan (`knowledge/epistemics.py`),
  ~34 s at about 50 documents;
- the unsourced-claims sweep loads every stored claim (`knowledge/gaps.py`); wiki synthesis
  re-summarises unchanged topics (`knowledge/wiki.py`);
- *Look in my library* calls `chunks_mentioning` with no `top_docs`
  (`apps/api/routers/definitions.py`), and vocabulary search loads every match before cutting to 20.

**Impact.** Memory fails first, then rebuild time, then LLM-call volume (KI-19). Nothing is wrong
at today's sizes. **Workaround:** do not bulk-ingest thousands of documents before the fixes.

**The real fix.** Page or stream the loads, invert the provenance loop, scope the regex pass, block
the similarity, group the counts, skip unchanged topics, bound the claims sweep: no behaviour change.
Bounding *Look in my library* is not a one-line `top_docs`: `find_passages` stores "N of the M
documents" from what it is given, so the true count must be passed beside the capped chunks.

The dated reviews and the line-level list in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-18.

## KI-19 — knowledge layer: corpus-tuned constants and unbounded LLM budgets encode about 50 documents — OPEN (filed 2026-07-19)

**What happens.** Thresholds tuned on small corpora, read from the code:
- `_DEFAULT_MIN_DEGREE=3` (`scripts/build_gaps.py`) is a snapshot of one small graph, though the
  gaps docstring says "corpus-derived";
- family Tier-2's `DEFAULT_EMBEDDING_THRESHOLD=0.86` sits above bge's measured same-domain ceiling
  (~0.82), so the tier under-fires (`knowledge/keyword_families.py`);
- `contested` fires on one disputing document, over half of all chunks at about 50 documents, while
  `agreement_ratio` is computed and never read (`knowledge/concept_skeleton.py`; see KI-33);
- the wiki clusters on absolute cosine 0.90, its fix inert behind `WIKI_USE_CONCEPT_COMMUNITIES=false`;
- `CONCEPT_SKELETON_MIN_COOCCURRENCE=2` is checked on one corpus; `KEYWORD_MIN_CHARS=3` deletes
  short specialist tokens instead of demoting them; `KEYWORD_CORPUS_TOP_K=60` is about today's
  vocabulary size.
Three LLM loops have no budget: Node B one call per document, `gap_suggest` one per thin concept,
the wiki one per topic, singletons included.

**Impact.** Silent mis-ranking and saturation as the corpus grows; hour-long enrichment runs, costly
when a paid provider is forced (KI-4).

**Workaround.** Treat each of these constants as suspect before citing it in a design argument.

**The real fix — measurement-gated only, never hand-tuned.** RG-016 (graph floors), RG-017 (family
threshold), RG-018 (wiki communities), RG-019 (contested minimum), and one ADR for an LLM-budget
policy shared by Node B, `gap_suggest` and the wiki.

The original account with line references: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-19.

## KI-79 — what the 0.7.0 walkthrough left for after the tag — OPEN (2026-10-30)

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
