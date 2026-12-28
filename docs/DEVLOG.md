<!-- status: active · updated: 2026-12-28 · class: append-only -->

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
> **2026-12-20 (3) → 2026-12-24 (8)** in [`docs/archive/DEVLOG-archive-013.md`](archive/DEVLOG-archive-013.md)
> (rotated 2026-12-22: 18 entries, when this branch met `main`. Both had numbered their entries of
> 2026-12-20 to 2026-12-22, so a few numbers appear twice: the title tells them apart; 2026-12-24:
> 25 more) ·
> **2026-12-04 (7) → 2026-12-20 (7)** in [`docs/archive/DEVLOG-archive-012.md`](archive/DEVLOG-archive-012.md)
> (last rotated 2026-12-21: 11 entries) ·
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

## 2026-12-28 (3) — field-offset 0.3.8: the locked version was withdrawn

**What.** `field-offset` goes from 0.3.6 to 0.3.8 in the desktop shell's `Cargo.lock`. No other package moves.

**Why.** Its author withdrew 0.3.2 to 0.3.7 on 2026-12-27: safe code could use memory already freed. The weekly run
on `main` failed on it (`cargo_audit_gate`), and so would the first push of any branch.

**Checked.** The gate passes. The package comes with GTK, on Linux only: the Windows build's packages are the same
269 before and after, so the installed app does not change. The Linux shell was not compiled.

**Rejected.** A reviewed ignore: a fixed release exists.

## 2026-12-28 (2) — The one-core limit also holds when the library folder is empty

**What.** A run sets the page-layout model's thread limit when it found files **or the library has documents**
(`ingest.main`). Before, a run whose walk found nothing skipped it.

**Why.** Documents added from another folder are not in the walk. The clean-up reads them again when their stored
text is out of date, and `--rebuild` adds them to its list only after the limit was decided, so either could take
the whole machine. Found reading the change below before it was joined to this branch.

**Checked.** One test, for the clean-up and for the rebuild: both failed before the change. A library with no
document still loads no reader.

**Rejected.** The limit inside the function that reads a file: it would be asked again for each one.

## 2026-12-28 — Three papers of a private library lost something in the re-read

**What.** Four fixes to the change below, found by indexing a private library before and after it:

1. **A reference list is not split by a misnamed entry** (`column_order`). The rule for a list that starts in new
   columns refused when the layout model called the right column's first entry a *caption*: the list's heading was
   read before the closing statements, and one paper kept 6 of its 338 references. A caption followed by text now
   counts as text; one over a table or a figure does not.
2. **A DOI low on page 1 is found** (`self_statements.labelled_doi`). With the sidebar read after the text, a DOI
   printed under the addresses fell outside the head. It needs its label, no other DOI on the page and no footnote.
3. **A table inside the reference list is left out of it** (`citations`). A table with no caption is stored last on
   its page, there between two entries: they were joined, or an entry kept the table's text.

4. **Centred rows of authors are read across** (`column_order`), not down: one paper's fourth author came second.

**Checked.** The order changes on 2 of 4,055 saved pages, the two at fault. Over every stored text of the public
papers and the private library, no title, author or year changes and no DOI is lost; three papers gain theirs, read
on the page. Nine entries lose a table's text and one more reference is read.

**Private eval, before and after both entries** (one local model, five repeats before, three after: the last two
lost the model's server and are not counted). After reranking, the right papers rank as before on every question; one
question's paper now reaches the first ten before reranking. Answers stay within run-to-run noise.

**Rejected.** Taking the only DOI of page 1 without its label: an existing test shows a footnote's cited work.

**Opens.** KI-121: a run that dies before its last step leaves documents without title and references.

## 2026-12-27 — Every fix that re-reads the PDFs, in one go

**What.** Five changes to how a PDF is read (ROADMAP rows 104 and 27), together because each makes every PDF be
read again:

1. **Columns are read one after the other** (`ingest/column_order.py`; its rules: `docs/extraction-passes.md`).
2. **Three kinds of table the finder missed** (`table_rules`; ADR-071, amended).
3. **Two letters printed as one glyph** are both read (KI-118, `ingest/pdf_fonts.py`), also by the search inside
   a paper and the mark on a passage.
4. **A table on a page saved turned** is read (KI-119).
5. **The PDF fingerprint sees more.** 30 functions hashed as one unstable value, so an edit to a number inside them
   would not have re-read anything. Not asked for; done later it would cost a second re-read.

**Why.** On some two-column pages a passage mixed the columns, so a quote could join halves of two sentences.

**Checked, on the 52 public papers.** Badly ordered two-column pages 15 to 2 of 188, none worse; tables 293 to 299,
none lost or changed; references 2,612 of 2,616 (2,611 before); titles, years and DOIs as before. Letters differ on
ten pages only, whose joined letters are now whole. A little worse: words of a sidebar inside a paragraph, 626 to
767. Turned pages are tested on pages the test turns: neither set has a real one.

**Faults found on the way, in this change.** The order score assumes one run of columns a page, so it missed these;
a full index before and after showed them: a reference list cut from 52 entries to 3, a grid of authors read down
its columns, a year lost with the sidebar, and a damaged font object that raised.

**For next time.** A change to the order of a page is checked by what is read from it, not by an order score alone.

**Rejected.** A simpler ordering rule that scored better: it cut captions in two. Reading every ruled box on a page
with no caption: code listings, algorithm boxes and plots' grids came with the tables.

**Opens.** Two public pages stay badly ordered.

## 2026-12-27 — Reading a PDF takes one core, not the machine

**What.** (1) PyMuPDF4LLM's page-layout model gets one thread in every process that indexes
(`ingest.workers.limit_layout_threads`), the installed app's engine included. (2) Extraction workers and
`python -m doc_assistant.ingest` run below normal priority (`lower_process_priority`); one started lower still
stays there. (3) The comments that called two workers "2 cores" are corrected.

**Why.** Indexing slowed the whole computer. The budget counted processes and nothing bounded one: PyMuPDF
opens its two ONNX sessions with no thread limit, and their threads spin while they wait.

**Measured** on 31 public pages: a serial read 14 cores and 394-400 s of CPU before, 1 core and 25-28 s after; two
workers 8-12 cores before, about 2 after. Wall time shows no clear change on a busy machine. Table and conditions:
`docs/performance.md` § What one reader takes.

**Checked.** The PDF reader's text with and without the limit is the same on all 1,057 pages of the 52 public papers
(4.0 million characters, OCR on), and so is the letter-spacing record; the whole stored text on four of them. The PDF
fingerprint is the same value, so no library is read again.

**Rejected.** Low priority for the engine's indexing thread: PyMuPDF keeps Python's lock while it reads, and on two
busy cores the thread that answers waited 5.5 s. Turning only the spinning off: as quick on four pages, but a reader
could still take every core. The limit inside `extractors`: it is part of the fingerprint, so every PDF would be
read again for the same text.

**Opens.** Workers in the installed build (ROADMAP row 77) would give it low priority too, and keep reading out of
the process that answers. The gain from 2, 4 and more workers was measured before the cap. Embedding on the
processor keeps PyTorch's own thread count.

## 2026-12-26 — What the first Windows run on GitHub found

**What.** (1) `test_orphan_sweep_keeps_an_override_with_its_document` put its missing file in `/tmp`. The sweep
judges a file only when its folder can be seen, and `C:\tmp` exists on the dev machine and not on GitHub's: the
test now uses its own folder. The app was right. (2) `tests/conftest.py` closes the vector stores after each test.
(3) It also fails a test that leaves more than 50 files open, under its own name.

**Why.** In one of the two runs a test process reached *Too many open files* (Windows stops at 512), and nine
unrelated tests failed: one that saves a PDF, and eight that share a small search index made after that point.
Looking for the cause showed that every indexing test left its two stores open until the process ended, about 31
threads each here: 687 threads after one file of tests.

**Checked.** The full suite here: 5,047 passed, 4 skipped, so no test comes near the 50. The file of tests that
reached 687 threads now ends at 79. The guard on a test that leaks 80 files on purpose: that test is named, the
next one passes. Reading a 60-page PDF holds one more file open at most, so the app's own reading is not what
filled it.

**Rejected.** Raising the limit to 2,048, or running the tests again on failure: both would hide the cause.

**Opens.** What filled the 512 is not known: the open stores are a real pile-up, but they do not show in the file
count here. The next time it happens, the guard names the test.

## 2026-12-25 (4) — Four flaws from the walk

**What.** (1) `ingest/registry.py` has a fifth status, `outdated`, shown as *to read again*: the file is the one that
was indexed and its stored text is out of date. *changed* is now said only of the file itself. The *Re-index* plan
counts the two apart; a run still reads both. (2) A concept's row in *Manage keywords* gives the Graph's document
count (`familyCount`), and *not in the graph yet* for one taken on since the last build; a term keeps *keyword in
N docs*. The view loads the graph if its tab was not opened. (3) The links on the definition card have the card's
text size; they inherited the page's. (4) The dot before a tile's year is its own piece, so the row's gap is on both
its sides.

**Why.** The owner's walk of 2026-12-22, stops 7 and 8. The 2026-12-21 fix had only labelled the keyword count;
"keyword in 0 docs" beside the Graph's 19 still read as a fault.

**Checked.** On the 28 public papers: 26 were *changed* with none edited, now 0 changed and 26 to read again; the 18
concepts' counts equal the Graph's; links, their neighbours and the buttons at 13.9 px; 5.09 px on each side of the
dot on 15 tiles. Dark, light, 375 px. The two new status checks fail on the code before.

**Rejected.** *Read by an older version* as the word: letter-spacing entries and a lost cached text put a file there
too, so the hover text says it. Both counts on a concept's row: two numbers for one thing is what was reported.

## 2026-12-25 (3) — The roadmap drops the second extractor

**What.** The roadmap and the README no longer promise an in-depth reading mode for 0.9.0. Row 104 now has
the order of two-column pages and the user's corrections, row 27 the three table cases left.
**Why.** The owner's call of 2026-12-22: a count of what a second, layout-aware extractor could still fix
found too little. Tables are found (99 of 102 against the publishers' files), and most pages stored out of
order come right with a rule in the extractor we have: on 188 two-column pages of public papers, 15 bad
before, 3 after. No other extractor was run, so this says nothing about how good one is.
**Opens.** The rule itself. It re-reads every PDF, so it goes with KI-118 and KI-119, which do too.

## 2026-12-25 (2) — What needs a look, and one search box for the open paper

**What.** (ROADMAP 127.) `library/needs_a_look.py` lists the papers where only a person can say whether something is
wrong, each finding with its effect on an answer and one action; `settled_looks` keeps *It's fine* against the
finding's own fingerprint. `need_attention` is gone from the summary: its tile counts that list and opens it. Papers
an older version read are one offer for the library, sent to the indexing list as re-runs, and the status bar says
*Reading papers again… 12 of 28*. `library/find_in_document.py` finds typed words in one document, a line a page,
and gives their places for the page's picture; the sidebar's box uses it when a paper is open. `NotDoneYet` is removed.

**Why.** The owner could not tell what *Not done yet for this document…* was for. It said three things in one line:
nothing is wrong, something may be, and more could be added.

**Checked.** On copies of the public papers: the list, both answers, the offer, a real re-read stopped part-way, the
search on a PDF and on a paper whose file is gone, light and dark, 700 px. A search takes 1 to 2 ms once the paper
is prepared (27 ms, a 15-page paper).

**Rejected.** A second search box on the paper's page (drawn, found complicated). One line a match: 97 lines for one
word. Starting the re-read alone: 2 to 4 minutes a paper here, without a graphics card, that nobody asked for. A paper without authors or year on
the list: many print none.

**Opens.** *Add more…* waits for row 109. Row 128: words lost at line ends in one public paper.

## 2026-12-25 — Papers renumbered outside the app keep their own notes

**What.** `ingest/moved.py` pairs documents and files again: a document whose file is no longer the one it was read
from is looked for by bytes, then by text, also when its old path holds another file. All the moves of a run are
planned in a file, then made, so one cut short at any step is ended at the next start. The cached text moves with
its file. An indexing run from the app does the same when a name it reads holds another file. `--rebuild` indexes
the documents that stay without their file from their saved text, and is refused when one has neither. References
waiting for the end of a re-run list are written down, so closing the app does not lose their links.

**Why.** A third review: after files were renumbered, a command-line run put the notes of one paper on the next. New
since older-dated files are noticed; before, the document kept the old text under a wrong file.

**Checked.** Three stories (room made, gap closed, two swapped) by four routes, twice each; an interruption at each
of 13 writing steps. The check costs about 2 ms a paper once the files have been opened (200 papers, 2026-12-25).

**Rejected.** The review's smallest fix, by bytes only: after a run from the app the recorded bytes are the new
file's already. Moving nothing at a taken path and warning: the notes would sit beside the wrong text.

**Opens.** An old version set aside keeps the notes and the new one starts empty (ADR-047, addendum): the owner may
prefer the reverse.

## 2026-12-24 (18) — Six findings of a second review, and corrections that count

**What.** The second review's six findings, on the joined tree. A reference holding a long chain of hyphenated
names no longer freezes the engine: a hyphen belongs to a name, never between two. A book stored in several
writes is marked while it is stored (`reread.LongWrite`), so one cut short is taken out and read again.
References are linked once per list, not once per re-run document. A pasted text is not looked up word by
word, and an MCP call runs beside the window's requests. A title, authors or year written by hand are what the
BibTeX export and the matching of references use (`db/shown.py`), linked again after each edit. The page marks
read a copied library's own text: 59 of 60 sampled passages marked, none before.

**Why.** Each piece passed its own tests; these faults sat between two of them, or in input nobody had tried.

**Rejected.** Matching references with the title read as well as the one written: a wrong one would keep its
wrong links. A length limit on reference entries instead of the fix: it would leave long ones unread.

**Opens.** Shortening a title by hand can lose a link that rested on the full one, unless a DOI is known.

## 2026-12-24 (17) — Two gates measured: a document's other details, citations in words

**What.** ADR-016 proposed: DOI, venue, link and type, corrected by hand first, then read from the file, a
server last. `scripts/measure_written_citations.py` with its questions, answers, readings and baseline. No app
code.

**Why.** ROADMAP 28 rested on "text gives nothing, Crossref wins". On 58 public documents the first page prints a
DOI or an arXiv number for all 52 PDFs, and a trial reader got every one. Crossref by DOI repeats the page; by
title, 23 of 34 papers get only other works. ROADMAP 90 rested on 45 of 1,239 pieces, from answers older than
today's prompt. In 611 answers *Source 6* is 2% of uncited sentences, and 14 of the 25 that would turn cited
should not. The prompt's own tag, copied, is right to read in 16 of 16.

**Rejected.** Reading *Source 6*: it is used as much to say that a passage does not hold the answer. Leaving
out sentences with *not*: a word list per language, still 3 wrong of 13. Asking a server by title: it writes
wrong journals that look right.

**Opens.** The owner's six points in ADR-016; whether to build the tag rule. The BibTeX export and the matching
of references ignore a person's corrections. `[CLS]` and `\[ \]` formulas count as unreadable citations.

## 2026-12-24 (16) — A rebuild that cannot lose data, and files that move

**What.** `--rebuild` sets both stores aside in one step or refuses, with a sentence and an error code; it reads documents added from
other folders and keeps those it cannot reach. A file moved outside the app is matched by its bytes, then its text, and keeps its folders
and tags. The size, date and SHA-256 of each file are kept beside its text, so a replacement with an older date is read. The year no longer
comes from a cited paper: 84 public documents, one changed, none made wrong. In the chat: each call is priced by its own model (the default
was shown at ten times its cost), `/review` follows the model in use, a question about what papers say no longer gets the library's count,
and a failed keyword rebuild keeps the old index. Figures are cut in the right place on turned pages, one bad page costs its own only,
and charts of many marks are quick.

**Why.** ROADMAP 70, second pass: the open findings of the first, then the rest of `ingest/`, `chat_controller/` and `answer/`.

**Rejected.** Matching moved files by name: it can be wrong. Hashing every cached file at once: it would download files kept online.

**Opens.** Tables on turned pages are missed; the fix re-reads every PDF. Claude's prices are a dated table to keep. `citations.py` is not read.

## 2026-12-24 (15) — The cited passage marked on the picture of its page

**What.** `library/page_marks.py` finds a passage's words on its page and returns the areas as shares
of the page; `GET /api/library/passage-place` serves them; `PageMarks.svelte` draws them over the
picture, and a line under it says the place in words. A passage over a page break is placed on each
page. ADR-050 has an addendum.

**Why.** *Show the page* opened the right page and left the reader to find the passage.

**How it was measured.** 28 public papers, half to tune, half to test, judged by another PDF program:
851 of 882 right, 22 loose, 6 declined, 3 counted wrong and right by eye. 40 pictures by eye, none
wrong (`tests/eval/baselines/page_marks_2026-12-24.md`).

**Rejected.** The band between two anchors that ADR-050 proposed: it needs the column first and covers
text that is not the passage. Storing the areas at indexing: 24 ms does not need it, and every library
would have to be read again. Marking the likeliest place when unsure.

**Opens.** The 6 declined are all tables without rules. MuPDF keeps one letter of a joined glyph named like
`Q_u`: 107 words of one paper in 28, and the fix makes every PDF be read again.

## 2026-12-24 (14) — The knowledge layer to 10,000 documents

**What.** Graph rebuild 1,788 → 229 s and keyword family list 298 → 0.7 s at 10,000 made-up
documents, epistemics 61 → 10 s at 1,000. A passage is asked only about the forms that share a word with it
(`form_index.py`), the text is held once and read by document (`library_text.py`), the store is read
page by page, edge provenance is counted, family pairs are compared at once. Enrichment scripts say
their number of model calls before the first. KI-19's constants measured at four sizes, none changed.

**Why.** KI-18 was read from the code and never measured. Memory did fail first: the old text read
passed 4 GB at 10,000 documents.

**Rejected.** Letting the index decide a match (it could differ from the matcher). Similarity in blocks
(last digits may differ). A limit on model calls (it changes what is written).

**Opens.** A rebuild still reads every document (about five minutes at 10,000): a count kept per
document would end that. Left: the wiki's unchanged topics, *Look in my library* without a limit, the
keyword extractor's memory. No real vector store above 240 documents was read.

## 2026-12-24 (13) — A review's nine findings, and libraries that were copied or moved

**What.** No question, passage or key reaches the log through an error. The library check tells a network
path, a read-only or busy index and short memory from damage. A clean-up removes a document only when its
file's folder can be reached and nobody worked on it. Every reader of a stored path looks for the
library's own copy, so a copied library shows its passages in context and on their page (0 of 1,236
before, 1,236 after). The sentence splitter knows the usual abbreviations.

**Why.** An outside read of the new code, and a fault met while drawing row 115. A full index run on a moved
library removed every document with its folders and tags.

**Rejected.** Rewriting the stored paths in the vector store: that changes the chunk store. Comparing a passage
strictly with the text at its place: 18 of 1,299 passages are pieces of long tables, stored with their
caption and heading row, and would have been hidden. Joining after every *et al.*: it hides sentences that
cite nothing.

**Opens.** The token estimate runs 18 to 60% high on answer prompts and up to 51% low on tables and
digits; ten table passages estimated at 6,616 tokens measured 9,797. Changing it alters what an answer reads.

## 2026-12-24 (12) — Text size, zoom, and one outline for controls

**What.** *Settings › General* offers three text sizes that scale the app from its root, set before
the first paint. In the installed app Ctrl +, - and 0 zoom the window; the level is kept and shown in
the status bar when not 100 %. A new token, `--control-border`, gives buttons an outline of 3:1 or
more, as fields had. 332 written font sizes became seven tokens. *Letter spacing* is part of
*Documents*. *at no cost* is dropped when billing is not known (KI-114). Two new checks in
`ui-rules.test.ts` fail a control drawn with the thin line and a font size written by hand.

**Why.** On one page, buttons had outlines of 1.35 to 1.47 where WCAG 2.2 SC 1.4.11 asks for 3:1, and
eleven text sizes between 12 and 21 px. Text could not be made larger in the app.

**Rejected.** The toolkit's own zoom switch: its level cannot be read or restored. A 3:1 outline on
cards and rows: the Library became a grid of boxes. Six sizes: two that sit side by side would merge.

**Opens.** Zoom is proven with a stand-in only: the installed build must show it. It needs one more
window permission (ADR-065, amended). Spacing is still written by hand.

## 2026-12-24 (11) — Drafts for the help page, the claims list and two decisions

**What.** Two wireframes (`help-page`, `claims-and-passages`) and two proposed records (ADR-075,
how many passages an answer reads; ADR-076, leaving a passage out). No app code.

**Why.** These rows wait for the owner. Each draft opens with its decisions and a real case.
Measured on the 28 public papers: every passage has its place, unless the library was copied (none
does) or the chat is a past one (the place is not kept). Ten passages fit a window of 8,192 and
twenty never do. The embedding model cannot tell a reworded question from a different one about
the same paper (45%, interval 27% to 65%, 42 pairs).

**Rejected.** A rule that hides a passage for questions that look alike. A deeper search by
default: it changes the top ten for 27 of 31 questions. A help window of its own. Nearest passages
shown as support: in the drawn example the nearest one contradicts the sentence.

**Opens.** The copied-library fault. A measure on a large library about one subject.

## 2026-12-24 (10) — A re-run keeps the text; one search model; files that are gone

**What.** *Text & chunks* reads into a folder set aside and notes what it replaces
(`ingest/reread.py`); the row's hash is the one moment of change, and the next start settles a
cut-short run. `get_embeddings` shares one model per name. A document whose file is missing says so
(`library/missing_files.py`, `GET /api/library/missing-files`). A removed document can be added
again. A scan is known by its file as well as its page marks. The Zotero import asks for the folder
of linked files; `reference_root` became `reference_roots`. The library picker starts beside the
open library and names a library above the chosen folder.

**Why.** The text was deleted before the file was read, so a closed app left none. Indexing held a
second model. Two scans of equal length were one document. Linked attachments were skipped unsaid.

**Checked.** Every write cut in tests, 26 re-runs of a real PDF killed, 9,481 vectors identical, peak private
memory 7.46 to 6.73 GiB.

**Rejected.** A backup copy restored on failure: it cannot tell a finished run from a cut one. A disk
check per tile. Reading Zotero's preferences file, which belongs to another program.

**Opens.** KI-84's 1.8 GB is to be measured on an installed build. A changed file re-read by an
ordinary run has no note. A *Find the file* action.

## 2026-12-24 (9) — CI on Windows, and docs that match the app

**What.** Seven faults in `ingest/` fixed: page numbers in the flat store drifted (1,318 of 1,334 passages on a
300-page text); a document over 5,461 passages could not be written; a missing library folder read as every document
deleted; one odd byte refused an RTF; a carriage return gave a document two hashes; `~$` and `._` files counted as
documents; a renamed file kept its old name. CI gains a Windows job and a Rust job, Python is stated as 3.12, and
the coverage floor goes from 40 to 90 (measured 94.6). The taxonomy router's SQL moved to `knowledge.taxonomy`; one
duplicate script deleted, five archived. QUICKSTART, DEMO, usage, RELEASE and desktop-packaging follow the app.

**Why.** ROADMAP 70, 76, 81, 82, 83. Nobody had read `ingest/` end to end, and the installer's own system ran no job.

**Rejected.** A new path function in `ingest.cache`: `resolve_source_path` already holds the rule. A floor at the
measured number: Linux skips other tests.

**Opens.** Four findings (new known issues). The CI jobs have not run on GitHub. The flat store's old page numbers
last until a `--rebuild`. The README GIF.
