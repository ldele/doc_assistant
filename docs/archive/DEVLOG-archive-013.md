<!-- status: archived · updated: 2026-12-25 · class: append-only -->

# DEVLOG — archive 013 (2026-12-20 (3) → 2026-12-25)

Rotated DEVLOG entries — moved here from `docs/DEVLOG.md` once it held more than 20, **verbatim** per cpc ADR-023 rule 13b and cpc ADR-053. Newest entry on top. Append-only; never edited.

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

## 2026-12-24 (8) — *In your library?*: one rule, three uses

**What.** `read_surface/in_library.py` says whether the library covers a question: *found*, *little* (cannot tell)
or *not found*, with the nearest documents and passages. No model. Used by the search window's *In your library?*, a line above
a chat answer, and a tenth MCP tool, `check_library`.

**Why.** The owner wants to know quickly whether something is in the library, and to be told when there is too little.
A low score alone would be wrong on 13 of 30 answered questions of the testing half, and a high one passes some absent
subjects. The rule joins the reranker's midpoint with whether a subject word occurs anywhere.
On 140 questions over 28 papers, *not found* was wrong on 0 of 100 covered ones (95%: 0% to 4%). Baseline:
`tests/eval/baselines/in_library_2026-12-24.md`.

**Rejected.** Showing the chat line for *little*: 20 of 60 answered questions get it. Word rarity from `wordfreq`: the installed
app does not hold it. Withholding the answer: not built, the owner's choice.

**Opens.** Libraries of one to five papers: wrong on 8 of 120. A broad question whose words are all known stays *little*, the owner's
RAG pipelines question among them. Follow-ups are not measured.

## 2026-12-24 (7) — Search inside chats and by meaning; dialogs that move

**What.** The search window lists the last five searches, finds what chats say and opens them at the
turn (`services/chat_search.py`), and can rank documents by meaning (`library/by_meaning.py`). Every
dialog but the side panel moves by its title row. The two defects noted on 2026-07-21 turned out to
be eleven symptoms, seven in the search window and four in the narrow window's sidebar; all are fixed.

**Why.** The words one remembers are often in an answer, not in the first question. The defects had no
written symptom, so nobody could fix them.

**Rejected.** A full-text index over the answers: reading them all takes 4 to 450 ms for ordinary
requests at 2,000 chats, and an index is a second copy to keep right. Loading the chats into the
window. A cut-off for closeness: it differs by model and question, so the window says *closest*. A
grip for dragging: the title row is what people reach for.

**Opens.** By meaning, a reference entry can put a paper first. Not measured on a large library. The
wide window's collapse button showed no fault, so if that was the complaint it is still uncaptured.

## 2026-12-24 (6) — References read the same everywhere, and link when a paper arrives

**What.** A new reader of one reference entry (`ingest/reference_entry.py`) finds number, authors, year,
title, where published, DOI and arXiv id. On the 28 public papers: no title 81 → 2, stray "In" 348 → 0,
authors opening with "[n]" 587 → 0, arXiv papers without a link 352 → 2. The document page shows every entry
in one layout, with *As printed* and *Find on the web*. After each index run, `library/reference_links.py`
links the references of other documents to the papers just added, and reads old rows again.

**Why.** The parts were stored and wrong, or right and not shown. A link was worked out once, before the
cited paper was there.

**Rejected.** Opening the files again to improve old rows: each keeps its text. Comparing each reference
with every document: 0.2 s each at 1,500 documents; a word index gives the same answers (238 s → 0.68 s for
1,200). Loosening the match: its rules are untouched. A general "open this address" command: the window
opens three kinds of page only.

**Opens.** A title edited by hand does not link until the next run. Entries run together by columns stay
together. The field check against publishers' lists was one-off; its scorer is not in the repository.

## 2026-12-24 (5) — The app stays repairable when the engine cannot start

**What.** A failed open is sorted into five faults; an unsorted one is shown as it is. Four repairs
run at start (`DOC_REPAIR`), before anything opens the library: they check the damage again, refuse
a library in use, only rename, and undo a move that fails half way. Vector stores are tested in a
child process. Settings › Storage › *Repair* asks before each. The shell keeps the engine's log in
two files, names the port's holder, checks the remembered folder, starts the engine once more
without the library when it dies opening it, and makes the update check itself. An error while the
window is built says what failed.

**Why.** A damaged library, a taken port or a missing folder left a window with nothing to do, or an
empty library in place of the real one (KI-86).

**Rejected.** Testing the vector stores in the engine: garbage in `header.bin` ends the process.
Opening a damaged database for writing to check it: SQLite discards a journal it cannot use. A route
that starts a repair: the engine would be moving files it holds open. Ending whatever holds the port.

**Opens.** The shell's half has not run in an installed build; the rows are in
`release-ux-checklist.md` §6. A full index rebuild was stopped at 9 of 28 papers. Windows' own proxy
setting is not read by the shell's update check.

## 2026-12-24 (4) — A re-run that does not hold the window, and what *healthy* means

**What.** *Edit metadata…* is always on the document page, which names the values the user wrote. What
indexing found is one line above the abstract, with *Re-run…*. *Re-run* closes its dialog: the page
and the status bar follow it, and its report opens from the page or the indexing list, kept in
`rerun_reports` past an engine restart. The document page and the Summary say what *healthy*,
*marginal* and *broken* mean and why, worked out from the stored passages (`library/document_health.py`).

**Why.** ROADMAP 120 and 121. The dialog stayed open because the report was read nowhere else, and the
health reasons went to a log. Found on the way: saving the editor dropped a user's value once a re-run
had found the same one, so a later re-run could replace it; *Retry* refused failed re-runs; row ids
start again with each run while old reports were kept.

**Rejected.** Storing the health reasons: documents already in the library would have none until read
again. A history of reports: one per document answers what was asked. Keeping
`/api/library/reingest/status`: it followed the latest request, not a document.

**Opens.** The other metadata fields (row 28); a mark for a document a person has checked, proposed and
waiting for the owner's decisions; *Text & chunks* deletes the stored text before reading again, so an
app closed in between leaves none.

## 2026-12-24 (3) — `/library` as doors, and the rewrite step measured

**What.** `/library` answers with the counts and the ten documents added last as data (`LibraryListing`), drawn
by `LibraryCard.svelte`; the document commands take a title. KI-98: the MCP bridge reads UTF-8 and drops a
byte-order mark. KI-85: *tokens not reported*. KI-96: `only_citations` and one line under the answer. KI-46: the
clean-up also reads rows with no passages. `scripts/measure_rewrite.py` measures the rewrite step alone.

**Why.** `/library` printed every document with an internal id. The rewrite step mixed the last subject into
a new question, seen once and never counted.

**Rejected.** Listing by title (the same ten every time). Removing an empty row whenever its file is still there:
a read that fails once would cost the document. Tuning the rule after seeing its misses: thirty pairs are too few to
tune on. Switching the rewrite prompt: it is locked behind the owner's gate.

**Opens.** The measure: today's step carried the old subject into 11 of 12 new questions, and a rule that keeps a
question naming its subject halves that. The owner decides whether it goes to the gate. Formulas and code colours need a new dependency: the owner's decision.

## 2026-12-24 (2) — The graph counts what a document says, not what it cites

**What.** Presence reads the documents' own text (ROADMAP 95, second half): `split_reference_lists`
divides the stored passages, a passage holding both where the list starts, and the lists' mentions
are a count of their own on the node. The Graph's notice names the changed form and how (KI-68), and
says when the gap list is of another graph (ROADMAP 91). *Proposed placements* is paged by position,
takes out one row per answer (KI-81) and stays at zero with a count per kind (KI-69). Rail names wrap
(KI-70).

**Why.** Four of the five documents counted for *sentence embeddings* only cited a paper with those
words in its title. On 28 public papers 22 of 128 pairs, 5 of 47 links went, two gaps came; 60 removed
mentions read by eye, none wrong (`tests/eval/baselines/reference_mentions_2026-12-24.md`). At 10,000
proposals a click took 430 to 798 ms and 2.6 MB; it takes 17 to 53 ms.

**Rejected.** An offset for the pages: rows leave the list while it is read, so it would skip some. A
table for reference mentions: one screen reads them. Folding either new notice into `stale`: the chat's
concept scope reads it, and the library has not moved.

**Opens.** Every graph needs one rebuild, and says so. Lists the cut misses (3 of 52 papers) still
count. A build that changes presence but no link keeps the graph's version, so row 91's notice misses
it.

## 2026-12-24 — Going back in a long list lands where it was

**What.** Back from a document, the Library shows the list where the reader left it, also far down. *Search
in* and the Library's side list write 10,000, not 10000; *Manage…* sits on the line of *Folders*.
**Why.** Found at 10,000 documents while preparing the walk: past the first screens, the opened tile came
back at the window's bottom edge, 720 px from its place. `keepPlace` had already scrolled the list, but
`reveal` measured from the position before it, its scroll event being still to come, found the tile out of
view and moved the list. It now reads the position first.
**Checked** live at seven depths from 0 to 340,000 px. No unit test: the fault is in the order of two
components' events, which `node:test` cannot run.

## 2026-12-23 (5) — An Ollama model is picked, not typed; a help page on the list

**What.** On *Provider & model*, Ollama's model is a list of the installed ones, with no box to type
in; while Ollama is not running it holds the model in use, greyed. The other providers keep the
typed name, and *Back to the list* leaves it. ROADMAP row 119: a help page the app's texts link to.
**Why.** The owner's walk. Ollama answers only with a model it has, so a typed name could only fail; a
cloud provider's names change, and its list can be missing. Other apps do the same: the server's
list first, a typed name for what it leaves out.
**Rejected.** Pasting the long notes elsewhere now: where help opens and what moves there is drawn first.
**Checked** in the preview with Ollama stopped, and with made-up replies for a running one and Claude.
**Opens.** ADR-060 has the amendment to choice 8.

## 2026-12-23 (4) — *Provider & model*: the model in use, then one list

**What.** The page has two parts. On top, *Answering with*: the model in a list you can change there,
its provider, its status, where the text goes and who bills. Below, the other providers as plain rows
under *On this computer*, *Cloud, with your own key* and *Your own server*: name, who bills, status
and one button for the next step (*Use*, *Add key*, *Replace key*, *Set up*, *Choose model*). A row
opens in place, one at a time. Fields have an outline of 3:1 or more in both themes
(`--field-border`), on every Settings page that uses the shared field.
**How.** The state and the requests moved from the form into `lib/settings/providers.svelte.ts`: a
provider moves from the list to the card when it is chosen, and its result line and typed text go
with it. `ModelChoice` is new; `rowAction`, `rowFact` and `listsModel` are plain functions with tests.
Every function of the old page is kept. Copied style rules fell from 114 to 111.
**Why.** The owner's walk, twice: the page looked bad. It showed the active provider three times (the
card, a boxed row, the form) and squeezed the form into half the width.
**Rejected.** A tab per provider (the statuses could not be compared); hiding providers without a key
(nobody would find them).
**Checked** in the preview with made-up replies: a refused and an accepted key, a switch, an own
server, Ollama not running, a model Ollama runs elsewhere, a name not in the list; at 1400 and 375 px,
dark and light. Not tried: a real key, a real own server, the installed app.
**Opens.** Buttons still have a faint outline (1.1 to 1.5 to 1); batch 2 of the walk's feedback.

## 2026-12-23 (3) — Trial settings say they are on; tables use the page

**What changed:** while *Settings › Retrieval* holds a changed value, a line above the question box says
what it is, with *Compare with defaults* (it was *Test override*, beside *Send*) and *Back to defaults*
(`lib/chat/trial.ts`, `TrialSettings.svelte`). A control put back at its default is no longer an override.
The comparison is one list, what the settings change first, instead of two columns that repeated the
same passages (`lib/chat/compare.ts`); passages show formatted, end at a sentence, and it opens at its
top. It says when the search found fewer passages than asked for. Tables in answers take the whole
column, wrap, and below 34rem turn each row into a card when there are four columns or more
(`lib/chat/tables.ts`). Text lines go from 68ch to 80ch: 86
characters on average, from 73. That is past the 80 WCAG 2.2 suggests at AAA, above the level the app holds.

**Why:** the owner's walk: the comparison button "seems random", there was no way back to the defaults
where the change is felt, and tables scrolled while a third of the column stood empty.

**Rejected:** a confirm button on each setting: the change is free to undo and now says it is on. Tables
drawn as pictures: their text could not be copied, searched, enlarged or cited. More than 20 passages:
20 is all the search brings back (`CANDIDATE_K`), a locked setting (ROADMAP 114).

**Opens:** ROADMAP 116 to 118: a passage's place in its document, rating or hiding one, and two sources
behind one claim.

## 2026-12-23 (2) — A question sent during an answer is queued

**What changed:** Enter while an answer is written puts the question in a queue above the question box
(`lib/chat/queue.ts`, `QueuedQuestions.svelte`). It goes by itself, in order, when the answer ends or is
stopped; each can be edited or removed. After a failed question the queue waits for *Send now*. Under
the last question stand *Resend* and *Edit question* (`TurnActions.svelte`): one that left nothing
behind is replaced, a recorded answer stays above the new one. A stopped answer shows its words and its
note, without its sources, their evaluation and *How this answer was made*; the note says when a paid
provider may still bill. The page also stays at its end when a stop or the queue changes its height.

**Why:** the owner's walk. The question was kept in the box and never sent, which reads as a fault, and
what stood under a stopped answer described an answer that was never finished.

**Rejected:** sending the queue on after a failure: with the model closed, every question in it would
fail in turn. Removing a recorded stopped answer when it is asked again: it would come back when the
chat is reopened, because the record and the chat's memory keep it.

**Opens:** going back to an earlier question and dropping what follows needs the engine to take a turn
back, from the chat's memory and from its records.

## 2026-12-23 (1) — The library and the model each have a state

**What changed:** the status bar has two halves with a dot each. The library's is what the one dot
was. The model's (`lib/shell/modelstate.ts`) is green on evidence only: a server on this computer
that answered the check, a question it answered, or a key it accepted. It is red when a check, the
last question or the key failed, and an empty circle when nobody has asked: a cloud provider is never
contacted only to be tested. Pressing it opens the model menu (`shell/ModelMenu.svelte`): the state
in words, where the text goes, who bills, *Check now* for a local server, and *Provider & model*. A
chat title is cut by measuring its words (`lib/chat/fitTitle.ts`), again when the row's width
changes. Settings' group names are larger and darker.

**Why:** the owner's walk. With Ollama closed the dot stayed green beside *Ollama is not answering*,
the group names were hard to read, and titles were still cut inside a word.

**Rejected:** a style-only title cut: the browser breaks at a word, then takes letters from it to fit
the "…", and reserving that space moves the fault to other titles. A test call to a cloud provider at
launch: it costs a request and tells it the app is open.

**Opens:** any failed question turns the model red, even when the fault was elsewhere (the search,
say); the chat gives the reason. Telling them apart needs the engine to send the cause.

## 2026-12-22 (8) — Two advisories reviewed: pillow and transformers

**What changed:** `pip-audit-ignore.toml` gains CVE-2026-137940 (pillow, a crash in `ImageMath`) and
CVE-2026-145808 (transformers, its `transformers serve` model server). Neither part is used or
loaded here; each entry says what would change that.

**Why:** both are new, and the audit failed CI on a branch that touched no dependency.

**Rejected:** upgrading transformers now. The fixed 5.25.0 needs huggingface-hub 2 and Python 3.11
(the project declares 3.10), and it runs both search models: retrieval has to be measured before and
after.

**Opens:** that upgrade, as its own change with an eval run.

## 2026-12-22 (7) — A test no longer watches other runs' directories

**What changed:** `test_a_run_whose_config_was_imported_first_is_refused` checks that a refused run
leaves no data directory behind. It now looks only at that run's own, by process id.

**Why:** it compared every directory in `.pytest-data/` before and after. With `-n`, another worker
that finished in between removed its own, and the test failed: three runs of `tests/unit/repo` out of
three with 8 workers. CI runs the suite with `-n auto`, so it could fail there too.

**Rejected:** running it alone in a worker group: a second test run on the same checkout would still
break it.

**Opens:** nothing.

## 2026-12-22 (6) — Six fixes from the walk through the interface

**What changed:** six points the user raised while trying the branch. *Hover text:* the next button's
text waits 250 ms (it had no wait) and the last one has faded out by then; both fades take 100 ms,
none under reduced motion. *Scrolling:* the wheel works over the page's sides. `main` takes the whole
width and gives its sides as `--page-side` (`lib/shell/column.ts`); the chat, the Library list and the
document page reach across them (`.edge-scroll`). *Tabs:* Chat, Library and Graph sit in the middle
of the top bar. *Settings:* *AI programs* is *MCP*. *Chat list:* a title is cut after a word, and the
hover text says it whole. *Modes:* one line says what the chosen mode does.

**Why:** at 2,400 px wide, about 320 px on each side of a page did not scroll. The app never said what
*Critical reading* does differently.

**Rejected:** passing the wheel on from the sides by script: it loses the system's smooth scrolling.
Fading the text across from one button to the next: it slides over what the reader is aiming at.

**Opens:** the rest of the walk's feedback: text size and zoom, contrast of controls, what *healthy*
means, a plain answer when the library has little on a question.

## 2026-12-22 (5) — Fourteen small interface gaps closed

**What changed:** fourteen of the 20 gaps in the interface's rules. A wide table or code block in an
answer scrolls in its own box (it made the whole chat scroll sideways). `public/boot.js` puts the
chosen theme on the start screen. Doors to a window that asks end in "…"; the app menu has three
groups; *Export transcript* and *Rebuild* are greyed with a reason, not hidden; the waiting files'
*Clear* is *Don't add*; the retrieval comparison names its number relevance. `--font-mono` and
`--radius-sm` exist, `--shadow-side` is gone, the light warning colour is amber (above 5.3:1 on
every ground), and three more animations have a still version.

**Why:** the user asked for these before item 16, which touches every screen. The new test that every
used token exists found six more that did not (`--line`, `--bg-2`, `--warn`, ...): two search boxes in
*Manage keywords* had no outline and three buttons no hover shade.

**Rejected:** an inline script for the theme: the window's CSP admits only the app's own files, and
loosening it for one line is a poor trade.

**Opens:** six gaps: text sizes (item 16), the window's place and last view (item 17), and three that
are the user's to choose: dialog widths, one shared menu, a menu named after the app.

## 2026-12-22 (4) — The interface's rules have a file

**What changed:** `docs/ui-conventions.md` lists the rules the interface follows: where each lives in
the code, what checks it, and whether the app follows it yet. It is gitignored, listed in
`docs/local-only.md`, and named in `apps/desktop/CLAUDE.md`, so it is read before a screen changes.

**Why:** the rules were spread over ADR-063, the glossary, `ui-rules.test.ts` and past feedback, and
nothing said which departures were on purpose. Item 16 of the interface review touches every screen.

**Rejected:** tracking it: it cites a private ledger of rules shared with other projects. What a
reader needs is already public in ADR-063 and the glossary.

**Opens:** 20 rules the app does not fully follow, each a `gap` row with its place in the code.

## 2026-12-22 (3) — The status bar says what is loaded and where text goes

**What changed:** *6,850 chunks · ollama/llama3.1:8b · bge-base* is now *28 documents · llama3.1 on
this computer*, or *… · claude-haiku-5-5 · your text goes to api.anthropic.com*. The rule is
`lib/shell/statusline.ts` (tested); hovering gives the full model name and the sentence Provider &
model shows. `/api/health` serves the document count and the route. The chunk count stays in
Settings' *Storage*, beside a new row, *Search model*; Retrieval and About use that name too.

**Why:** interface review 2026-12-20, item 15. The bar answered nothing a person asks. GLOSSARY U-010
changes with it. The route comes from the engine, per model (ADR-060): an Ollama cloud model answers
from localhost and leaves the computer. A reviewer pinned by `REVIEWER_PROVIDER` to a cloud model
receives flagged answers, so it counts too (`providers.answer_route`).

**Also fixed:** the chat list's hidden row buttons stretched the page past the window, so a long
list gave the whole window a scrollbar (since item 10, 2026-12-21).

**Rejected:** working the place out from the provider's name in the window (wrong for Ollama's cloud
models); naming a model nobody has set up (the bar says *no model to answer yet*).

**Opens:** Provider & model's *stay on this computer* line does not count a pinned reviewer. Only a
developer's `.env` can pin one.

## 2026-12-22 (2) — The Graph tab opens on a graph

**What changed:** the tab opens on the last concept picked, or on the best connected one at a first
visit or when the last is gone (another library, a rebuild). When the app chose, one line says so.
The rule is `lib/graph/opening.ts` (tested), applied by `useGraphOpening`; the last pick is kept in
the window's storage beside the zoom. The rail scrolls to the row shown.

**Why:** interface review 2026-12-20, item 14 (ROADMAP 75): the tab opened on *Select a concept…*.
Measured on the production build, 18 concepts on 28 public papers, from the press to the painted
graph: 29 to 54 ms on four first visits, 15 to 30 ms on three returns after a restart; the target
was 200 ms.

**Two things opening by itself would have broken:** the Back history (the filled-in concept
replaces the empty stop, and a term read off the graph is now kept in its stop, or Back could never
pass either), and a launch before the engine answers (the Definition card waits and loads when it
does; it asked once and kept the error).

**Rejected:** a picture of the whole graph (spec B3: one neighbourhood at a time); remembering a
concept the app chose (after a rebuild the best connected one may be another).

**Opens:** nothing.

## 2026-12-22 — The document page opens on what the document says

**What changed:** the page starts with title, authors and year, the abstract, one line of keywords
and the file, with the first page beside it when its column is 900 px or wider (large when there is
no abstract). *Not checked yet*, *not looked for yet* and *out of date* are one line with *Run
them…* (`NotDoneYet.svelte`, `documentpage.ts`, tested); findings, warnings and a current record
keep their boxes. The index's *Metadata* is *About*. The abstract is read from the extracted text
on request (`library/abstract.py`, `GET …/abstract`): nothing is stored, under 1 ms a document.
Drawn first: `docs/wireframes/document-page.md`, accepted without markup.

**Why:** interface review 2026-12-20, item 13. The first screen showed how a document was indexed,
not what it is about. The rule must give the abstract or nothing. On the 52 public papers it finds
42 and gives none for 10: nine print no *Abstract* label, one has its text garbled. Scored against
the publisher's own text for the ten it finds that have one: 89 to 100% of the abstract's words, and 97 to 100% of
the words shown are the abstract's. The other 32 were checked by their first and last words only.
On the 28 public papers of the demo library the whole abstract is on the first screen at 1400 × 900
and at 1024 × 768.

**Rejected:** the first paragraph when no label is printed (it would pass off a licence box or an
affiliation as the abstract); completing a sentence across a page break when a publisher's box is
open there too (it is marked `[…]`); a stored column (a second copy to keep current); ticking
*Text & chunks* for the tables (minutes, and it replaces the indexed text).

**Opens:** papers that print no *Abstract* label show the first page instead. A stored *authors* value can be a whole citation; the page cuts it, the data stays.

## 2026-12-22 — Bold headings survive one styled heading; an EPUB is parsed as XML

**What changed:** in `ingest/extractors.py`, for DOCX and ODT, bold short lines are read as headings
when the document's styles give it at most one (`STYLED_HEADINGS_TOO_FEW`), where a single styled
heading used to turn that rule off. A caption or a whole paragraph set in a heading style no longer
counts as a styled heading, and *Table SPM.1* is known as a caption. An EPUB chapter is parsed as
XML (ROADMAP row 85).

**Why:** next step 4 of `evals/ingestion/text-formats.md`: three files of the 32 lost most of their
headings to one styled line.

**Measured:** DOCX headings 0.84 → 0.97, precision 0.91 → 0.98; ODT headings 0.89 → 1.00. The other
29 outputs, the six EPUBs included, are the same byte for byte. PDFs, web pages and plain text keep
their fingerprint, so none is read again for this.

**Rejected:** comparing the count of bold lines with the count of styled headings: it needs a second
number, and a document full of bold labels would flip. Silencing the EPUB warning: read as HTML, a
formula with prefixed tags (`m:math`) came out as a line per symbol.

**Opens:** the rule was written after reading the three files it helps; a new document is the real
test. A changed string inside a reader is invisible to the extraction fingerprint, which hashes
bytecode: the parser's name is a constant for that reason, and other literals are still exposed.

## 2026-12-22 — Only the reference list is cut; what follows it is read

**What changed:** `knowledge/reference_section.py` finds a document's reference list section by
section: the list and its back matter go, an appendix or a late conclusion stays, and a run of
entries left under a later heading goes too. The keyword extractor, the definition scan and the
written-form vote all read through it. `definitions.body_pieces` maps the kept parts onto the
chunks, so *Where it occurs* no longer files an appendix mention under *references*.

**Why:** KI-59, the first half of ROADMAP row 95. The old cut dropped everything after the heading,
and missed every list whose heading came before the halfway mark.

**Measured** (`tests/eval/baselines/reference_cut_2026-12-22.md`): 52 public papers, 756,253 → 566,753
characters removed, references left in the text 383 → 165, no body text lost against the publishers'
XML of 18. Definition candidates: none lost.

**Rejected:** ending the cut at the next heading, the fix KI-59 proposed: a page read out of order
leaves most of a list under *Conclusion*. Importing the reference parser: its package loads the
embedding stack, so the entry rule is a copy that a test holds to the parser.

**Opens:** the second half, presence on body text. An appendix of sample output now feeds the
keywords: one paper's are French words from its translations.

## 2026-12-21 (7) — A document tile leads with its title

**What changed:** a Library tile holds the title (three lines), author and year, and one line of
keywords. The file type shows only when it is not PDF (`tileFormat`), the date added only when the
Library is sorted by it. Pages, passages and the date stay in the list view and on the document
page. The ⋯ button and the tick box moved to the bottom corner, off the title. A long author is cut
short, never the year. Drawn first: `docs/wireframes/library-tile.md`, accepted without markup.

**Why:** interface review 2026-12-20, item 12. Measured on the 28 public papers at 1400 × 900, title
sort:

| | Before | After |
|---|---|---|
| Tile height | 202 px | 129 px (152 px sorted by date) |
| Whole tiles on screen | 15 | 25 (20 sorted by date) |
| Uncut titles among them | 5 | 22 (19 sorted by date) |
| Uncut titles, whole library | 11 of 28 | 25 of 28 |

Every tile must stay one height, since the list draws only the rows near the view (item 7). The
file type's box made its tile 1.7 px taller, so the author line has a set height. At 10,000
documents the drawn part follows the scroll and the arrow keys.

**Rejected:** a `+N` count of the hidden keywords (it was itself cut off on many tiles, and takes a
keyword's room: owner's call); the page count after the year (it cuts more author names).

**Opens:** nothing. The rest of ROADMAP 105 is untouched.

## 2026-12-21 (6) — The start screen shows one thing

**What changed:** while setup is unfinished, the chat pane shows the setup card alone, with a line
saying a question asked now uses the New chat defaults (and, under it, the defaults' notice and a
`/mode` reply). Once setup is done, the middle holds the heading and the sample questions, and the
mode chips, *Search in* and *Make this my default* sit on one line on the question box
(`StartOptions.svelte`) until the first question. The folder list opens upward; the foot line went
into the chips' hover texts. Drawn first: `docs/wireframes/start-screen.md`, accepted without
markup. The A8 spec's 0-document hard constraint was amended to match (owner's call).

**Why:** interface review 2026-12-20, item 11. At 1024 × 768 the card and the whole start screen
were stacked, so the samples and *Search in* fell below the edge, and two headings competed. Now
both states fit with nothing scrolled, and the options take one line.

**Rejected:** keeping the start screen under the card at 0 documents (two headings again); the
options inside the composer's `<footer>` (the A8 drawing's revision 1, which stayed for the whole
chat: the guard test now forbids `StartOptions` there too); a mode menu button instead of chips.

**Opens:** while the engine opens, setup cannot be read, so a setup-left install shows the start
screen for those seconds and then the card. A third mode would wrap the line at 1024 px.

## 2026-12-21 (6) — arXiv's own stamp beats a year in the file's name

**What changed:** `metadata_extractor._has_authoritative_year` counts arXiv's stamp
(`arXiv:1706.03762v7 [cs.CL]`) printed above the abstract as the paper stating its date, so a year in
the file's name no longer replaces it. Three guard cases in two tests.

**Why:** the comment above that code said a file name never overrides an arXiv number, and it did
(found while writing `docs/extraction-passes.md`).

**Measured:** old code against new on the 314 distinct extracted texts of the public papers. Under
their own names: no change. Renamed `name_1999`: the 3 pages saved from arXiv go from 1999 to their
right year, nothing else moves. In all 33 public PDFs that carry the stamp, it is printed up the
margin and never reaches the text, so this helps HTML only; the page says so.

**Rejected:** counting any arXiv number near the top: a cited paper's would then beat a right file
name, the KI-26 fault again.

**Opens:** with no year in the file's name, a cited number in the head can still date a paper; not
seen in the public texts. Reading the stamp from a PDF's margin would fix the PDF case.

## 2026-12-21 (5) — The keyboard does the common jobs

**What changed:** the question box takes the focus at launch (it took 29 Tabs) and after Ctrl+1
or Ctrl+N. New keys, mapped in `lib/shell/keys.ts` (tested): Ctrl+1/2/3 the tabs, Ctrl+N a new
chat, Alt+←/→ the history, Esc off a document. None fires while typing (bar the Ctrl ones) or
under a window or menu. Each is in its button's hover text and in *Keyboard shortcuts*. In the
Library the arrows move between documents (`gridStep`, tested; the windowed grid draws the next
one first), Ctrl+2 focuses the first in view, and Shift+F10 opens a tile's ⋯. A document's ⋯ and
a chat's pin and ⋯ show on keyboard focus; the six menus share `use:menuKeys` (first item
focused, arrows, Tab and Esc close, focus back on the button). Controls under 24 px (ADR-063)
were raised: switches, the status bar's buttons, fold headings, the keyword rows' icons, list
link-buttons; copied rules 116 → 114.

**Why:** interface review 2026-12-20, item 10; the keyboard part of KI-79 (ROADMAP 105 keeps
the rest of the Library pass).

**Rejected:** `:focus-within` for the row actions (a click kept them up: DEVLOG archive 001); `display: none` until focus, which Tab skipped for a moment between title and pin, so they
are clipped or transparent instead. A size test now: measuring needs a browser driver, which
item 18 brings; the sweep is kept in `local/uiprobe/small-targets.js` until then (owner's call).

**Opens:** with a hover text up, the first Esc in a menu closes the text and the second the menu
(the tooltip rule). Ctrl+N inside the installed window is not yet tried.

## 2026-12-21 (5) — The extraction passes are written down

**What changed:** a new page, `docs/extraction-passes.md`: the eleven passes a file goes through when
it is indexed, each with what goes in, what comes out, its constants and its known limits, and one
public paper followed through them. `tests/unit/repo/test_extraction_passes_doc.py` compares every
constant on the page with the code, and fails when a pass names a number the page does not list.
Linked from `AGENTS.md`, the backend's `CLAUDE.md` and `docs/architecture.md`. Corrected on the way:
the stored record and the health signals in `docs/architecture.md`, a note on
`docs/figures-and-tables.md` that it is design history, the plain-text limit in
`evals/ingestion/text-formats.md`, and two known issues still marked "not committed yet".

**Why:** the 0.9.0 plan asks for it. The rules were only in the code and spread over the log,
and two pages described passes that ADR-070 and ADR-071 replaced.

**Rejected:** generating the page from the code: a constant's purpose and a pass's limits are not in
it. Checking the words as well: nothing can. Repeating the measured scores: they are in
`evals/ingestion/`, and a second copy goes stale.

**Opens:** a year in the file's name replaces an arXiv number printed in the paper, against the rule
stated above that code (`metadata_extractor.extract_metadata`); on the page as a limit, not fixed.
The plan's other half, splitting the large `ingest/` modules by job, waits for the owner's decision.

## 2026-12-21 (4) — Eight visible slips fixed

**What changed:** the document page's Back takes the quiet icon role; it had no border or background
of its own, so the browser drew its grey box. Taxonomy's two doors (the Graph rail's row, a
concept's *Place*) show only once the engine says fields exist (`checkTaxonomyFields`), so a new
library no longer reaches a page that names a script. The keyword row says `keyword in 0 docs`
beside the Graph's `19 docs`. Every count names `en-US` (25 calls; `counts.test.ts` fails a bare
`toLocaleString()`), so the status bar's 6'850 is 6,850 like the Summary. Meta lines are joined in
code (`metaLine`, the chat row's `rowMeta`): Svelte 5 drops the space that opens an `{#if}`, which
wrote `pdf· 2017`. Settings' backdrop covers the top bar like every window's. Manage files has one
primary, and *Ingest selected* is *Index selected*. The empty Graph promises no time, and with no
documents says why there is nothing to build, the rail too. `ui-rules.test.ts` fails a `<button>`
that no class or container styles; it flags HEAD's Back.

**Why:** interface review 2026-12-20, item 9. The user chose to hide the Taxonomy doors (a load
button is a later piece, it needs the seed in the engine), English counts, and, once told the
window buttons were ADR-065 choice 6, to keep that choice: Settings now follows it.

**Rejected:** doors shown until the check answers: they flashed and vanished on every new library.
A shared count helper: plain modules cannot import a sibling at run time here.

**Opens:** loading the research fields from the app (seed into `src/`, a route, the data file in
the installer).

## 2026-12-21 (4) — The security policy links the threat model by its full address

**What changed:** the threat model link in `.github/SECURITY.md` is absolute, on `main`.

**Why:** GitHub shows the file on the repository's policy page (`/security/policy`), where it turned
the relative link into an address with no branch name, a 404. Seen on the live page after the push.

**Rejected:** dropping the link and naming the file in words: a reporter needs the scope.

**Opens:** nothing.

## 2026-12-21 (3) — Colour marks what needs attention

**What changed:** a cited sentence in an answer reads plain and turns lilac under the pointer, on
keyboard focus and while its passage is open; a weak one stays amber. A claim crossing bold text or
a citation is several spans, so a delegated `pointerover` lights them as one sentence
(`Markdown.svelte`). Keyword tags are grey (`--fg-2` on `--surface-2`), the active filter's tag
keeps the accent. The group names in the side lists (Pinned, Recent, Folders, Types, Added) are
plain text: one rule in `shared.css` where two components wrote the same lavender tab, so the
copied-rule ratchet falls 117 → 116. `--lavender` had no other use and is gone.
`theme-contrast.test.ts` now pins `--fg-2` at 4.5:1 or more on `--bg`, `--surface` and
`--surface-2` in all four theme blocks.

**Why:** interface review 2026-12-20, item 8. In a well-cited answer nearly every sentence was
lilac, so the colour singled nothing out; the tags out-drew the titles and read 3.9:1 in the light
theme, the labels 4.1:1, under ADR-063's 4.5. G4 of the chat-interface-pass spec is amended by the
user's choice today (cited = plain until pointed at); what each colour means is unchanged. A sweep
of every visible text element (Chat with a past answer, Library grid, both side lists, light and
dark, 1400 px) found none under 4.5:1.

**Rejected:** CSS `:hover` alone: it lights one piece of a split sentence. A lighter lilac kept on
every sentence: still colour on all of them.

**Opens:** the three-answer before/after comparison the review asks of the user.

## 2026-12-21 (3) — The security policy reports through an issue, not the private form

**What changed:** `.github/SECURITY.md` asks a reporter to open an issue titled *Security report*
with no details and no contact details; the reply there arranges a private way to send the report.
This replaces the link to GitHub's private reporting form that (2) used.

**Why:** private vulnerability reporting is off, and the owner keeps it off for now (2026-12-21), so
the form link led a reporter to a page that does not exist.

**Rejected:** an email address in the file, which would sit on a public page. Asking the reporter
how to reach them in the issue, which would put their contact in public.

**Opens:** turning private reporting on (repository Settings → Code security) lets the reporting
paragraph link the form again.

## 2026-12-21 (2) — The Library holds at 10,000 documents

**What changed:** the engine's `list_documents` reads columns and three grouped link queries through
the connection, not 10,000 ORM objects with their collections: **7.2 s → 0.5 s** at 10,000
documents, 1.47 → 0.07 s at 2,000, the same output on four test libraries (HEAD's module against
the new one, every filter). The list no longer carries the file path (a fifth of its bytes); the
delete dialog asks `/source`, which resolves the file the way the delete does. The grid and the
list draw only the tiles near the view (`virtual.ts`): every tile is one height, so the scroll
position says which. Going back reveals the tile by index. The list is held in a raw signal: through
`$state`'s proxies the search, facet and sort passes took 196 ms instead of 57.

**Why:** interface review 2026-12-20, item 7. Measured at 10,000 (2,000): opening the Library
**1,988 → 20 ms** (366 → 20), back from a document 1,914 → 18, clearing the search 1,982 → 49,
scrolling 20 long tasks → 0. The one task over 50 ms left is the list's first arrival, 64 ms once a
window, at 10,000.

**Rejected:** paging the list from the engine: the facets, counts and sorts read the whole list, so
each would need a route. Keeping the path and fetching only keywords later: the facets need them.

**Opens:** the list's first arrival is 6 MB at 10,000; dropping keywords from it needs the facets
counted by the engine.

## 2026-12-21 (2) — A security policy for reporters, in `.github/SECURITY.md`

**What changed:** `.github/SECURITY.md` says how to report a vulnerability (GitHub's private
reporting form, not a public issue), what a report should give, that only the latest release is
fixed, and links the threat model in `docs/security.md` for scope. `docs/security.md` points at it.

**Why:** with no policy file, GitHub showed `docs/security.md` as the repository's policy: the whole
working record, open findings included, and no way to report. GitHub reads `.github/` first. Found by
the same claude-skills `security-guide` replay as S26.

**Rejected:** renaming or moving `docs/security.md`, which 67 tracked files outside the archives cite, code comments and the release runbook among them.
An email address in the file: the private form needs none and keeps the address off a public page.
A response time in days: one maintainer, so the file promises a reply, not a deadline.

**Opens:** the form works only once private vulnerability reporting is on (repository Settings →
Code security); it was off on 2026-12-21.

## 2026-12-21 (1) — The known-issues file holds open issues only

**What changed:** `docs/KNOWN_ISSUES.md` went from 1,331 lines to 755. The resolved index moved to
`docs/archive/KNOWN_ISSUES-INDEX.md`. Eighteen entries were cut to about 25 lines (what happens,
cause, workaround, real fix, do not undo), their text at `b4e390c` moved word for word to the new
`docs/archive/KNOWN_ISSUES-history-001.md`. Headings that said FIXED or CLOSED beside an open part
now name only that part (KI-43, 45, 58, 87, 99). KI-26 is resolved, what it left open being the
floor it describes, and moved verbatim to archive 002. KI-54 and KI-89 now name the extraction
report's flags (`6dbcd39`). Two tests in `tests/unit/repo/test_known_issues.py` hold the shape (an
entry within 30 lines, no heading the digest reads as closed); both fail on the old file. The size
cap drops from 1,800 to 1,100.

**Why:** the owner found the file too big and asked that resolved issues leave it. The digest
counted six open issues closed because of one word in their headings, so KI-45's open half was in
no session's start-up reading. cpc's card asks for ~250 tokens an entry; nothing checked it.

**Rejected:** running `cpc-rotate --file known-issues --write`, which writes its index rows into
the live file and would move a "PART 1 FIXED …" entry whole; closed issues are moved by hand until
cpc answers. Deleting the history: it is still the evidence behind each entry.

**Opens:** four reports for cpc, for the owner to file: status words in headings, the length
check, the index's place, and each open issue named on the roadmap or deferred (27 of 39 were not).
`.claude/KNOWN_ISSUES-private.md` keeps the old shape.

## 2026-12-21 — A chat's id names a file only if it is a plain token (S26)

**What changed:** `services/export.py` checks a session id against letters, digits, `-` and `_`
(1 to 128) before it goes into a file name (`check_session_id`), and writes only a plain file name
that resolves inside the exports folder (`_target`); both raise `UnsafeExportName`, a `ValueError`.
`ChatController.export_conversation` checks the id before reading the transcript, `POST /api/export`
answers the refusal with a 400, and the session log, already a sidecar that never breaks a turn, is
skipped. `docs/security.md` gains the control in §2 and S26 in §8.

**Why:** the id comes from the client (`/api/chat` and `/api/export` take it from the body), and
`<id>-<flavour>.md` and `session-<id>.jsonl` were joined onto the exports folder unchecked, so an id
like `../x` wrote outside it. Found by the claude-skills `security-guide` replay of 2026-12 (its T-049).

**Rejected:** replacing the unsafe characters, which gives two chats one file and hides the refusal.
A pattern on the API models: the library is where the name is built, and a script or the MCP path
calls it too. Checking only the resolved path: on Linux `a\b` and `C:x` are ordinary names, so the
allow-list is what makes the rule the same on every OS.

**Measured:** every id stored in the working library (about 230 chats in `answer_records` and
`conversation_meta`) fits the pattern, so no existing chat loses its export.

**Opens:** `sessions.get_or_create` still keeps an in-memory session for a refused id until the
engine restarts; nothing is written for it.

## 2026-12-20 (11) — The window notices an engine that stops (KI-79, first item)

**What changed:** `App.svelte`'s readiness loop is `watchEngine(hadAnswered)`, which can run again. A
`checkEngine` asks `/api/health` every `HEARTBEAT_MS` (15 s) while the window is in view, when it comes
to the front, and after a failed turn; an engine that does not answer, or is opening its library again,
is lost: status `down`, phase `lost` (`silentPhase`, `lib/shell/startup.ts`, tested), and the loop
watches until it is back, then re-reads the lists. The status bar says *the engine stopped answering —
retrying*, and (10)'s hold keeps a question sent meanwhile.

**Why:** the window polled health only until the first answer, so a stopped engine left the bar green
and every action failing (KI-79, the 0.7.0 walkthrough). Driven: the engine stopped at ready was noticed
in 14.6 s; a question sent then was held with the *not answering* note; on restart the bar went through
the library's opening and the question was sent and answered.

**Rejected:** watching only on failure: the question that discovers the loss fails first. A shorter
heartbeat: 15 s already beats a person noticing, and costs one local count.

**Opens:** a panel opened while the engine is lost still shows *Failed to fetch* (KI-79's polish).

## 2026-12-20 (10) — A question sent while the library opens waits for it

**What changed:** `send` keeps the question in the box when the engine is not ready (`chat.waiting`),
and the box says so (`waitingNote`, `lib/chat/waiting.ts`, tested). An effect in `App.svelte` sends it
once the status is ready (`sendsNow`); emptying the box withdraws it. A refused turn now shows the
engine's reason (`errorDetail`), not *chat failed: 503*.

**Why:** since the engine answers before the library is open (2026-12-19 (2)), nothing stopped a question
in that window, and it failed with a status code (seen while testing (9)). Driven on a restarted engine:
held with the note, sent 19.8 s later as one `POST /api/chat`, answered; a withdrawn one sent nothing.

**Rejected:** refusing Send until ready: the question is already written, and the user would have to
watch for the moment (inform, don't block). Sending it again on the 503: the engine says when it is
ready, so the window waits for that instead of retrying blind.

**Opens:** an engine that stops after it was ready is not noticed by the window: a question then fails
with the status code the test server gives (500 here).

## 2026-12-20 (9) — A source opens beside the answer, and its passage ends on a sentence

**What changed:** on a window 1,100 px wide or more, `SourcePanel` (`docked`) is a column in the chat's
viewport, not a dialog: nothing dimmed, the answer narrows, another [n] swaps the column, *Esc* or x
closes it and focus goes back to the citation. Below 1,100 px it is the side dialog as before. ADR-063
is amended for it. `Passage.svelte` draws the passage through `Markdown.svelte` as `plain`, so the app
keeps its one `{@html}` (S-3, guarded by a test): stricter sanitizing (links and pictures dropped), no
citation buttons. It shows the text as stored when it holds text addressed to an AI, so formatting
cannot hide it. The engine
cuts passages with `passage_excerpt`: at a sentence's or paragraph's end, else a whole word and *…*;
400 characters kept with the answer and exported (was 300), 800 shown (was 800 and a broken word).

**Why:** interface review, 2026-12-20, suggestion 6: the panel covered the sentence being checked, and
a passage showed `## **7 Conclusion**` and stopped mid-word. At 1400 px, [3] then [1] without closing:
the column swapped, the sentence stayed in view, the heading read as a heading. Driven at 1024 and 375
px, light and dark, by keyboard, with Settings open above the column.

**Rejected:** keeping the dialog and only removing the dimming: a citation behind it still could not be
clicked. Cutting in the window only: a long first sentence left nothing.

**Opens:** a question sent while the engine is still opening the library fails with "chat failed: 503"
(seen while testing this, not caused by it).

## 2026-12-20 (8) — The reranker scores 8 passages at a time on the processor

**What changed:** on the processor, `retrieve_with_scores` passes `batch_size=RERANK_CPU_BATCH` (8,
`config.py`) to the cross-encoder; on a graphics card it keeps the library's 32. `_on_processor` reads
the model's `device`, so the tests' fakes, which have none, are called as before. One test per device.

**Why:** each group is padded to its longest passage, so one long passage slowed its whole group (the
tail of (7)). Through the whole search, 12 questions, 3 passes a size, interleaved: 1.22 s at the
median against 1.42 s, a pass in 14.8 s against 18.9 s. Same passages, same order, in every pass;
scores within 3e-7 (`docs/performance.md`, per turn).

**Rejected:** 8 on the graphics card too: one run favoured it (0.32 s against 0.44 s), but the card was
busy with another program. 4 at a time: no faster than 8 (0.91 s against 0.89 s for the scoring).
Sorting the passages by length before scoring would cut the padding too: not tried, 8 needs no reorder.

**Opens:** a clean graphics card run decides whether 8 goes there as well.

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
