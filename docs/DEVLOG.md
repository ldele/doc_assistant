<!-- status: active · updated: 2026-12-12 · class: append-only -->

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
