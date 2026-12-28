<!-- status: archived · updated: 2026-12-28 (KI-121 added); 2026-12-27 (KI-118 and KI-119 added); 2026-12-24 · class: disposable -->

# KNOWN ISSUES — resolved (archive 003)

Closed entries moved word for word out of `docs/KNOWN_ISSUES.md`, from 2026-12-24 on; archive 002 is
full. Each keeps its heading as it stood while open. What fixed it is its row in the
[resolved index](KNOWN_ISSUES-INDEX.md).

## KI-121 — a run that dies midway leaves its documents without title, references or record — OPEN (filed 2026-12-28)

**What happens.** `ingest.main` reads every file of a run, then fills titles, authors, years and DOIs, checks
the text, and runs the figure and reference passes on what the run indexed. When the program or the computer
dies in between, the documents already read are in both stores and have a row, so every later run skips them
and the last steps never reach them. Found when a computer lost power during a long run; reproduced on a
library of one file.

**Impact.** The documents answer questions as usual. They have no title but the file's name, no references, no
figures and no extraction record. A stop asked for in the app is not concerned: it ends the loop and the last
steps run.
**Workaround.** The app lists them with the documents an older version read; *Re-run* fills them.

**The real fix.** Take the documents that have a row and no record into the last steps of the next run, or run
those steps file by file. Mind that a library made before 0.9.0 has no records either: its documents must not
all be read again unasked.

## KI-118 — two letters printed as one glyph named like `Q_u` keep only the first — OPEN, low (filed 2026-12-24)

**What happens.** Some fonts print two letters as one glyph and name it by joining them with `_`. MuPDF
keeps the first, so the stored text has *Qery*, *Atention*, *Te*. Of 28 public papers one is affected
(`colbert_khattab_2020.pdf`): 107 of its 9,343 words. Common pairs (*fi*, *ffi*) are read whole. Not
KI-64, which was about table cells.

**Impact.** A search for the right word misses those places. The picture of the page is right.
**Workaround.** None.

**The real fix.** Give such a glyph all of its letters when the page's text is built. It changes the PDF
fingerprint, so every library reads its PDFs again: do it with the next change that already does.

## KI-119 — a table on a page saved turned is not found — OPEN (filed 2026-12-24)

**What happens.** A landscape table on a page stored with a turn (`/Rotate 90`) is missed whole. The same
table on an upright page is found.

**Impact.** The table's words are read as running text, without rows or columns. **Workaround.** None tested.

**The real fix.** Turn the words and rules by the page's own matrix in `table_rules._read`. It changes the
PDF fingerprint too, so it belongs with KI-118.

## KI-114 — Provider & model says *10 models installed, at no cost* under *Billing not known* — OPEN (filed 2026-12-19 by Claude Code, same walk)

For an Ollama address on another computer the card says *Billing not known* and the line under it says
*at no cost*. The second line should drop the cost when the first does not know it. Wording only.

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

## KI-59 — presence counts a mention that sits in a reference list — OPEN (found 2026-10-01 while measuring body-only presence; the cut itself put right 2026-12-22 in `cc3b0bf`)

**Fixed: the text after the list.** `keywords.strip_reference_section` returned the text before the
References heading, so appendices, methods and sections the extractor emitted late went with the
list. Keywords, definition candidates, usage examples and written forms never saw them: 23% of what
the cut removed on a private library (`tests/eval/baselines/prose_parents_2026-10-09.md` §5). It
also missed every list whose heading sits before the halfway mark, which is where a long appendix
puts it. `knowledge/reference_section.py` now says which spans are the list and its back matter, and
all three readers keep the rest. Before and after:
`tests/eval/baselines/reference_cut_2026-12-22.md`.

**Open: presence.** Presence reads the whole text, reference lists included, so some
concept–document pairs rest on a cited title alone. The owner decided on 2026-10-01 that such a
mention is not presence. That is the second half of ROADMAP row 95.

**Limits of the cut.** A list with no heading, or one read as a table, stays in the text. An appendix
of sample output (translations, prompts) now counts towards a document's keywords.

**Do not undo:** the cut itself. Without it a bibliography's surnames dominate the keywords, and
reference titles pass for first mentions of a concept. And keep the entry runs cut from later
sections: a page read out of order leaves part of a list under the heading of the section before it.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-59.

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
