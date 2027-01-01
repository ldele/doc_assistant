<!-- status: active · updated: 2027-01-01 · class: append-only -->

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
> **2026-12-20 (3) → 2026-12-29 (2)** in [`docs/archive/DEVLOG-archive-013.md`](archive/DEVLOG-archive-013.md)
> (rotated 2026-12-22: 18 entries, when this branch met `main`. Both had numbered their entries of
> 2026-12-20 to 2026-12-22, so a few numbers appear twice: the title tells them apart; 2026-12-24:
> 25 more; 2026-12-28: 11 more; 2026-12-30: 12 more) ·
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

## 2027-01-01 (3) — Mentions and the concept search hold at 10,000 papers

**What.** *Mentions* asks the keyword index which documents use a concept, and how often, and reads only the page it
shows (`definitions.page_mentioning`). Before, it read the text of every one of them for each page of twenty. *Look for
concepts* works out each word once (`concept_suggestions._read_word`) and builds a phrase only when it is wanted.

**Why.** Timed on made-up libraries of 1,000 and 10,000 papers: a common concept's first page took 9.0 s and 1.5 GB, the
search 635 s. Now 1.9 s and 0.1 GB, and 428 s.

**Checked.** The same mentions for all 32 concepts and the same suggestions on both public libraries; the same 6,024
suggestions at 1,000 papers. Pages now go by the number of matching passages in the index; on those two libraries every
document still comes once. New test for the page's order, its end and a document only the graph counted.

**Rejected.** Giving up a phrase at its first word that no title uses: same list, no time gained.

**Opens.** The search offers 27,766 names at 10,000 made-up papers; renamed words inflate that, but nobody reads such a
list. A rebuild that counts every form was measured at last: 479 s against 223 s with 200 concepts.

## 2027-01-01 — A library without concepts reaches a graph, and every mention can be read

**What.** Three things on the Graph tab and in *Manage keywords*.
- *Suggested concepts* (`knowledge/concept_suggestions.py`, ADR-080, proposed): what the papers name, offered with
  its sentences, taken on or refused, undoable. Two additive tables; `scripts/build_concept_suggestions.py` prints it.
- *Mentions* (`knowledge/mentions.py`, `mention_lookup.py`, ADR-059): every place a concept is mentioned, and how each
  was found, one page of documents at a time through the keyword index.
- The graph records which documents it read, and says when some were added or read again since.
- The graph counts every form, as *Mentions* does (the owner's choice, 2027-01-01): `CONCEPT_SKELETON_PRESENCE_MODE`
  is `every_form`. A graph built by the older rule keeps its counts and says so until its rebuild.

**Why.** A new library has no concept and no keyword, and the app had no way to get one: *Build the graph* gave an
empty graph. Presence reads only the forms given, so *RNN* was not a recurrent neural network.

**The switch.** On 52 public papers and 29 concepts: 22 concept-document pairs gained, none lost, 72 links instead of
39. The build now reads definitions and `is_a` links, and the finder's count of reference lists; without that the two
screens could still differ. They agree on all 14 concepts of the scratch library. As first written the finder cost 363 ms
a document at 200 concepts; it passes over concepts the document cannot hold and keeps its patterns: 39 ms, same output.

**Checked.** On 52 public papers, in the app: 373 suggestions in 7 s, 14 taken on, a graph in 2.6 s, each concept's
mentions in under 0.4 s. The synthetic set passes, 52 of 52 (its limit: ADR-059's note).

**On connected papers.** 21 papers on retrieval that cite each other, in a new library, in the app: 3 first, then 18
after the build. 30 names offered, then 123; 18 taken on; the graph said 18 documents were added; 78 links, rebuilt in
4 s. Every concept's documents are those of a plain text search. It found two faults, both fixed: *Mentions* missed a
paper that writes *reranking* in one word, so it now asks the index for that too and reads every document the graph
counted; and a list of suggestions older than the library did not say so.

**Found on the way.** The damage matcher lost *Long Short-Term Memory*: it took the hyphen out before comparing
capitals. A paper that spells RAG out as a gene counted for *retrieval-augmented generation*. Both have a test.

**Rejected.** The existing keyword extraction as the source: on these papers it gives *nsubject* and *lemma*. Order by
documents alone: *learning rate* led. Short forms added as forms: *BN* is batch normalization in one paper and bulimia
nervosa in another.

**Opens.** A rebuild at 10,000 documents is about 5 minutes longer (projected, `performance.md` §2). A changed
definition can move a count, and the graph does not say so. Nobody has labelled mentions on real papers. Papers on one
subject make a dense graph: 78 of 153 possible links here. The ten weakest, read, rest on two passages that name both
concepts, often in a list, and say nothing of how the two relate (KI-19's `K=2`, the curated links of row 75).

## 2027-01-01 (2) — The priority test loads before it goes to idle

**What.** In `test_ingest_workers.py` the child process loads at normal priority, sets itself to the class under test, runs the check and
goes back to normal to exit.

**Why.** It was started at idle priority and then had to import the package, about 14 s of processor time (torch). A busy machine gives an
idle process almost none, so it ran past its 120 s, twice on GitHub's Windows runner.

**Measured.** On one core shared with a busy program: 50 s and the right answer; the old form had not finished after 90 s. With the guard
for idle taken out of a copy of the code, the test still fails.

**Rejected.** A longer timeout: how long an idle process waits has no bound.

**Opens.** Nothing.

## 2027-01-01 — A start test no longer depends on which tests ran before it

**What.** `test_a_failed_migration_never_reaches_the_index_or_a_route` opens a folder of its own.

**Why.** It used the data folder the whole run shares. An empty `library.db` beside an index there is refused first, rightly, so the
schema was never reached. It failed once on Windows, on a commit where it had passed the day before. With those two leftovers put there
on purpose it failed the same way, and passes now.

**Rejected.** Running the check again until it passes: the order would bring it back.

**Opens.** Nothing.

## 2026-12-31 (2) — A document's kind is set in *Edit metadata…*

**What.** ADR-079 built. `DocumentMeta.kind_override` holds what a person chose, `library/kinds.py` puts it before Zotero's type, and the
Library's list carries the result. A cap for a thesis, a book, or the page; the *Metadata* block says who gave the kind, or why a long
document has the book's sign.

**Why.** The owner accepted the six points as recommended.

**Rejected.** Filling the dropdown with Zotero's kind: saving a year would then have made it the person's, and a later correction in
Zotero would no longer show. *Not set (Zotero says book)* says it instead.

**Measured.** 10,000 made-up papers with a Zotero record each: the list takes 160 ms, and 100 ms with no import.

**Opens.** A kind on several documents at once; listing one kind only. No real Zotero library has been read yet.

## 2026-12-31 — What kind of document it is: the drawing and the decision to take

**What.** ADR-079, proposed, and three screens in `document-kind.excalidraw`. Nothing is built.

**Why.** The book's sign goes by the length, and a thesis got it. Only a person, or Zotero, knows.

**Rejected.** A sign of its own for a report: at 14 px it looks like the page. Letting the text decide: the rule tried found one thesis and
nothing false, which is one case.

**Opens.** The six points of the ADR, for the owner.

## 2026-12-30 (5) — A folder in the sidebar lists all its documents and stays still

**What.** The owner tried (3) and called the short list super bad design: the open paper went on top and the rest reordered under it.
`FolderPapers.svelte` now lists every document in the Library's order, drawn as the grid is (`virtual.ts`), with the folder's row kept
on top. A folder that unfolded for a paper stays unfolded; `NavEntry` and the folder a paper came from are out again. New signs: *folder-open*
and *book* (an EPUB, or more than 100 pages), here and in the grid and list; a box with the file type when it is not a PDF.

**Why.** A list that moves when it is pressed reads as a ranking. Similar papers will be a list of their own.

**Rejected.** Six rows were compared on real titles at 260 px. The type on every row left 153 px of 184 for the title and, in a library of
PDFs, says the same on each. Author and year below: the stored names are often wrong. Two-line titles: half as many rows. Calling a long document a *book*
in words: a thesis is long too, so the hover text gives the pages.

**Measured.** 10,000 made-up documents in one folder: 21 ms to unfold, 10 ms a scroll step (median), 12 ms to open one; a press moves nothing.

**Opens.** A kind set by hand (paper, book, thesis…) needs a stored field; Zotero's `item_type` could fill it.

## 2026-12-30 (4) — The Library's list layout no longer fails on the way back

**What.** A row's second line stays on one line, and long authors end in "…".

**Why.** Since `f699ecd1` (2026-12-21) the list draws only the rows near the view and counts on one height. A sentence stored
as the authors (KI-89) wrapped, to twice the height. Going back near the end of the list then measured one height, drew other
rows, measured another, and Svelte stopped the window (*effect_update_depth_exceeded*). No published version has it.

**Rejected.** Measuring once and keeping it: the rows would still not be where the list thinks they are.

**Opens.** Nothing.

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
