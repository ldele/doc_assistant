<!-- status: active · updated: 2026-12-30 · class: append-only -->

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
> **2026-12-20 (3) → 2026-12-25** in [`docs/archive/DEVLOG-archive-013.md`](archive/DEVLOG-archive-013.md)
> (rotated 2026-12-22: 18 entries, when this branch met `main`. Both had numbered their entries of
> 2026-12-20 to 2026-12-22, so a few numbers appear twice: the title tells them apart; 2026-12-24:
> 25 more; 2026-12-28: 11 more) ·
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

## 2026-12-30 (3) — A folder in the sidebar unfolds to its documents

**What.** ROADMAP 133, screen 2 of its wireframe. Each folder row has an arrow. `folderTree.ts` holds the rules: a fold made by hand is
kept (`localStorage`), any other folder is unfolded only while a paper opened from it is on screen. Past ten documents, six rows: the
open paper, the ones after it in the list's order, then *Show all*. Back and Forward keep the folder a paper came from.

**Why.** With a paper open, going to the next one meant leaving it.

**Rejected.** The first documents of a large folder after the open paper: the rows never move on, so most of the folder is out of
reach. Guessing a folder for a paper opened from a search: it may be in several.

**Measured.** Made-up folder of 10,000: unfolding 33 ms by title, 87 ms by author; the next paper 0.05 ms.

**Opens.** Similar papers (ROADMAP 134), once this has been used.

## 2026-12-30 (2) — A marked reference list survives a merge and a missing file

**What.** When two rows of one file are merged, in a run or a rebuild, `hand_over` carries the marked places too, and the row that
stays reads its references again from the mark. A paper with a mark whose file is gone stays in the library, as one with a note does.

**Why.** `place_marks` (ADR-077) had not joined the list of what a person did, so the mark went with the row.

**Rejected.** Carrying the mark only: the row that stays had read its list without it, so the screen would name a mark and show
another list until the next re-run.

**Opens.** *It's fine* on a finding is not carried over either; the question is then asked once more.

## 2026-12-30 — A person's keywords are built

**What.** ADR-078, accepted. A paper's page has a *Keywords* block, edited in place; the select bar has *Add keyword…*; *Filter by
keyword* lists *Yours* first; a keyword pressed on a page filters the Library. `library/keyword_edits.py` keeps a person's words in
`tags` and what they removed in a new table, `removed_keywords`, which `knowledge/keywords.py` skips. One function,
`shown_keywords`, puts the two lists together. The wire's `tags` field is now `own_keywords`.

**Measured.** On a copy of the 28 public papers, the app's words found again: *alignment* and *LSTM* kept, *wsj* away, *lstm*
shown as *LSTM* on 3 papers. At 10,000 made-up papers: 23 ms to keep a word, 6 ms a letter typed. That was 436 ms while every match
was sorted; now the best six are kept on the way.

**Found while driving.** A button that leaves with its word took the focus along, so a second *Esc* left the page. Every change
now returns to the box.

**Decided here.** The Library's box finds a person's words, not the app's. The page's old one-line keyword list is gone.

**Rejected.** A shared word box in `shell/`: screens take three parts from there, by test. It lives with the Library.

**Opens.** `hand_over` does not carry a marked reference list (`place_marks`) when two rows of one file are merged. Older than this.

## 2026-12-29 (7) — Keywords a person can edit: the drawing and the decision to take

**What.** `docs/wireframes/keywords.md` (five screens) and ADR-078, proposed: a person adds words to one paper or several and removes
wrong ones. No code.

**Why.** On the 28 public papers 394 of 407 of the app's words are on one paper, so the filter groups nothing. A person's word on
several papers does.

**Measured.** On a copy of the demo library, with the person's words put where the app keeps its own, finding the app's words again
lost an added word (*alignment*), brought back a removed one (*wsj*) and left *LSTM* beside *lstm*. `Keyword.source` says who found
a word once for the whole library, not per paper. The same word in the unused `tags` table stayed.

**Corrected.** The first drawing said *Found at indexing*. Neither indexing nor a re-run finds keywords, only
`scripts/extract_keywords.py`, so an installed library has none (ROADMAP 109).

**Rejected.** One table of edits copied into the app's list: the same fact twice, and each writer has to put the person's words back.

**Opens.** ADR-078's seven points, then the build.

## 2026-12-29 (6) — The Edit menus go; the metadata gets its own block and a list

**What.** The *Edit* menus of entry (5) are gone. The document page has one *Re-run…*, beside the title; *Mark the
list…* is a plain button at *References*; *What indexing found* is folded at the foot, and *Details* is gone. A
*Metadata* block shows authors, year and DOI with a mark on what is missing or doubtful. The Library has *Metadata
to check*, over everything or one folder, with *Edit…* on each line. Nothing new is stored: *It's fine* uses the
table *Needs a look* has.

**Why.** The owner used the menus on a copy of a real library: four of the five offered little but the same re-run, and
the way to the metadata was hidden in one of them. The rule is now: a section has an edit control only when there is
something of its own to correct, and a re-run is not a correction.

**Measured.** `library/metadata_doubts.py` asks about authors that are a title, a sentence or an address. It marks 0
of 606 author lists from publishers' files and 0 of the 51 authors stored for the public papers. It misses some, such
as a company's name alone.

**Rejected.** Marking a missing DOI: it cannot be typed, so the mark would have no way out. Putting these papers in *Needs
a look*: a missing year does not make an answer wrong, and would bury what does.

**Found while driving.** The document list reads named columns, so the new DOI field broke it (500) until its column was
asked for; the route tests now pass over it. A jump to a folded section scrolled before its text had come.

**Opens.** Keywords a person can remove or add, drawn first (ROADMAP 133).

## 2026-12-29 (5) — A person marks the reference list, and the app reads it from the page

**What.** ADR-077 is accepted, its seven points as recommended, and built. *Edit › Mark the list…* on
*References*: two presses on the page, the count before anything is kept, the place read again after every
re-run. `ingest/marked_list.py` reads the page, `library/reference_marks.py` keeps the mark (`place_marks`), record
version 9 says where the list came from. Every section of the document page has its *Edit* menu, *Source* has
first, last, a typed page and the PDF's contents, and a list that skips a number says so.

**Why.** No rule reads every list, and a person had no way to mend one.

**Measured.** 50 of the 50 counted lists within tolerance from the page, 2,615 of 2,616 entries (the parser: 48,
2,612), on the set the reader was written on (`evals/ingestion/references.md`).

**Found by using it, missed by the first measure.** An end marked in the middle of a list ran on for several
entries (8 of 150 right, now 144 of 146). Another number of columns started from the last reading's place, not
the person's, so 2, then 1, then 2 gave 51 in place of 76. A lost mark still chose the page to open.

**Rejected.** Running a scan's pages through text recognition to mark them: later, if asked for. A question before *Use
the app's own list*: two presses bring the mark back.

**Opens.** KI-122 (a re-run's record can count the old text). Figures and tables through the same table and
menu. Nobody but the builder has marked a list yet.

## 2026-12-29 (4) — One *Edit* menu per section, chosen

**What.** The owner chose the *Edit* menu as the way in to every correction on the document page. The two
other layouts are off the drawing and the mock. ROADMAP 133, both wireframes and ADR-077's walk-through say so.

**Why.** Corrections of figures, tables and notes are to follow the reference list. In a menu each adds a line.

**Rejected.** A named button on each section, and an *Edit* switch for the whole page.

**Opens.** The seven points of ADR-077, then the build. The menu is built with the marking, its first use.

## 2026-12-29 (3) — Edit buttons, folders that unfold, and the marking screens redrawn (drawings only)

**What.** A new wireframe, `document-page-edit-and-sidebar`: three ways to put a correction beside every
section of a document, the sidebar with a folder's documents under it, and a sketch of *similar papers* for
later. `mark-the-reference-list` is redrawn on the app's real layout, with a clickable mock beside it, kept out
of the repository. ROADMAP rows 133 and 134.

**Why.** The owner asked for the edit buttons and the document list, and wanted to see the marking as it
would look in the app.

**Corrected.** ADR-077's example said the app loses entry 8 of its paper. It does not: entries 8 and 9 are
run together, 8 is shown as 9, and 9 is the lost one. The line about a skipped number now says an entry *may*
be missing. The ADR now gives both wrong counts: 2 entries as one column, 51 as three.

**Rejected.** Named buttons on every section, because a marked reference list would hold four. A switch for
the whole page, because it hides the way to mend a wrong list. Both stay drawn for the owner to choose.

**Opens.** The owner's choice of layout, and the seven points of ADR-077.

## 2026-12-29 (2) — Reference lists cut short or run together are read whole

**What.** Five rules in `ingest/citations.py`. Numbers inside a line split a list only when they count up. A heading
with no word in it does not end a list. An author-year list is followed past whole sections set inside it, as long as
what follows is in alphabetical order and carries on. *Reference List* and *List of References* are headings, here and
in `knowledge/reference_section.py`. An entry may end on `]`.

**Why.** Papers outside the public set showed 0 to 4 references of a full list. The page number that ends an entry
(*Sensors 18, 873.*) was read as the number of the next.

**Checked.** Nine tests: seven failed first, two guard what already worked. The 52 public papers give
the same entries as before, one by one. Papers outside the set, compared one by one: no list got shorter.

**Rejected.** Taking every entry after the list whatever its order: it pulled three entries of an appendix's own list
into `vlae`'s. A cut on the number's size: it would be fitted to these papers.

**Opens.** A list stored as a table, and a scan, still read badly: ADR-077. Stored lists change at the next re-read of
the text, or with *Re-run… › References*.

## 2026-12-29 — Marking the reference list: proposed and drawn, nothing built

**What.** ADR-077 (proposed) and its wireframe, `docs/wireframes/mark-the-reference-list.md`: a person presses the
first and the last entry of a reference list on the page, sees how many entries that gives, and saves the place.

**Why.** Reading a list again gives the same list, so a person has no way to mend a wrong one (ROADMAP 104).

**Found on the way.** Showing the app the right span of its stored text is not enough: the text itself is often what
is broken. Reading the PDF's page, column by column, counts 27 of the 28 public lists numbered at a line start
exactly, with the right number of columns, and 17 of 28 when read as one column. One trial script, not kept.

**Rejected, for now.** Marking a span of the stored text; typing the missing entries; rules alone.

**Opens.** The owner's answers to the ADR's seven points and the markup. Author-year lists read from the page are not
measured.

## 2026-12-28 (4) — The next run finishes what a killed run had read

**What.** A run that dies after reading its files no longer leaves them without title, authors, year, DOI, figures,
references and record (KI-121). The commit that stores a document's row also marks it (`unfinished_documents`,
`ingest/unfinished.py`); the mark goes with its record. The last steps of the next run take what is still marked,
also when there is nothing new to read.

**Why.** Those steps run once, at the end. After a power cut the documents were in both stores with a row, so every
later run skipped them.

**Older libraries.** One made before 0.9.0 has no marks, so its documents are left alone until the user asks.

**Two tries.** A file a native reader dies on would otherwise end every later run at the same place. After the second,
the document is left as it is and *Re-run…* still works on it. A *Re-run…* of one document does not start on the
others.

**Checked.** Seven tests; on the code before, those with a killed run failed. A process killed for real in the middle
of the passes, then a second run. The PDF fingerprint is the same value, so no library is read again.

**Rejected.** Taking every document without a record: an older library has none, and a document read again keeps the
record of its old text. The steps file by file: the one in flight is still lost, and every stored reference would be
linked again for each file.

**Opens.** Documents a run left before this change have no mark: *Re-run…* fills them. A demo paper whose run died is
not put in the demo folder. Two runs at the same time on one library could both finish the same document.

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
