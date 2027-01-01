# Changelog

Notable changes per release. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning is [SemVer](https://semver.org/) on the `doc_assistant` package, and the desktop app
(Provenote) ships the same number.

The engineering record is finer-grained than this file: per-change entries live in
[`docs/DEVLOG.md`](docs/DEVLOG.md), design decisions in [`docs/decisions.md`](docs/decisions.md).

## [Unreleased]

### Added

- **Suggested concepts.** *Manage keywords* can look through your papers for the names they use for
  what they are about, and shows the sentences behind each. Take on the ones you want on the graph;
  *Not a concept* is remembered, and both can be undone. It runs on your computer, without a model.
- **Mentions.** On the Graph tab, *Mentions…* lists every place your documents mention a concept: the
  plural, the short form a paper gives it, a word broken by the PDF. Each says how it was found and
  opens at its passage. What only might be a mention is shown apart and not counted.
- **The Graph tab says when documents were added or read again** since the graph was built.
- **The graph counts a concept in every form,** as *Mentions* does: its plural, the short form a paper gives
  it, a word broken by the PDF. Concepts are found in more papers and get more links.
  **On updating:** your graph keeps its numbers until you press *Rebuild*, and the tab says so.
- **Show the app where a paper's reference list is.** When the *References* of a paper are wrong, open
  *Mark the list…* beside its heading, press the first entry on the page, then the last. The app says how
  many entries it reads there before anything is kept, and uses that place again after every re-run. *Use
  the app's own list* goes back. Your PDF is never changed. For PDFs with words in them, not for scans.
- **A paper's metadata has its own block on its page:** authors, year and DOI, with a mark on what is
  missing or does not read like names, and *Edit metadata…* beside it. *It's fine* takes a mark off.
- ***Metadata to check*** above the Library's documents lists every paper with such a mark, in the whole
  library or in one folder, with *Edit…* on each line. What you typed yourself is never marked.
- **Your own keywords.** On a paper's page, *Edit keywords…* adds words of yours and removes wrong ones the app
  found; *Put back* returns one. To put a word on several papers at once, select them and press *Add
  keyword…*. While you type, the words other papers already have are offered. Your words come first in
  *Filter by keyword*, the Library's box finds them, and nothing the app does later removes them.
- **Folders unfold in the Library's sidebar.** The arrow beside a folder lists all its papers, in the
  Library's order, and a press opens one: you go from paper to paper without leaving the page. The open one is
  marked where it stands. The folder you opened a paper from unfolds by itself; a search unfolds none.
- **A sign for long documents.** In the sidebar and the Library, an EPUB or a document of more than 100 pages
  has a book beside its title, the others a page. A file that is not a PDF says its type in a small box.
- **Say what a document is.** *Edit metadata…* has a *Kind*: paper, book, thesis, report or other. A thesis gets a
  cap beside its title, a book a book. What you choose is kept by every re-run. Papers added from Zotero take
  their kind from it until you choose one.
- **Press a keyword on a paper's page** to see every paper that has it.
- **The page has one *Re-run…*,** beside the title. *What indexing found* moved to the foot of the page,
  folded, and the *Details* button that led to it is gone.
- **A numbered reference list that skips a number says so,** between the two entries.
- **Moving in *Source*:** first and last page, a page number to type, and the PDF's own contents.
- **Search inside the paper you are reading.** With a paper open, the Library's box (*Ctrl+F*) lists the
  pages where your words are, and the other papers whose title or authors have them. Press a page and it
  opens beside the paper with every match marked; the arrow keys go from one to the next.
- ***Needs a look*** in the Library's sidebar lists the papers where something may be wrong: pages without
  text, a missing title, a re-run that failed. Each line says what it changes in an answer and has the
  button that settles it. *It's fine* takes it off the list until something else is found.
- **After an update, one offer to read older papers again,** for the whole library. It runs in the
  background and never starts by itself. It replaces the line *Not done yet for this document…* that every
  older paper showed.
- **Three more metadata checks on the document page and in the Library summary.** When the year, the
  authors or the DOI disagree with what the document prints about itself (its citation line, its
  journal's running line, its version-of-record date), the app says so and offers to read the
  metadata again. It never changes a value by itself, and never questions one you typed.
  **On updating:** a document gets these checks the next time it is indexed or re-run.
- **Resend or edit your last question,** with the two buttons under its answer.
- **An answer can be stopped.** While an answer is written, *Send* becomes *Stop*. The words written so
  far are kept and marked as stopped, in the chat, in past chats and in exports;
  their claims are not checked. The model stops working too, so a paid one stops writing. Stopped
  before its first word, a question leaves nothing in the history.
- **A library that does not open can be repaired from the app.** Settings › *Storage* has *Repair*: rebuild
  the search index, rebuild the library from its documents, start a new library, or reset the settings.
  Each asks first and says what it does, and nothing is deleted: what is set aside is kept in a folder.
- **When the engine does not start or stops, a window says why,** with its last lines, *Try again*, *Choose
  another library…* and *Check for updates*.
- **The engine keeps a log,** for this launch and the one before (Settings › General › *Open the log folder*).
- ***In your library?*** in the search window says whether your documents cover what you typed, names the
  words no document holds, and opens the nearest passages. AI programs connected through MCP can ask
  the same (`check_library`).
- **A line above an answer says when your library does not seem to cover the question,** with the
  nearest papers. The answer is still written.
- **Search finds what your chats say,** not only their titles, and opens the chat at that turn. It keeps
  your last five searches on this computer; remove one or all of them.
- ***By meaning*** in the search window lists the documents closest in meaning to your words.
- ***Find on the web*** beside each reference opens its DOI or arXiv page, or a search for its title, in
  your browser. Nothing is sent before you press it.
- ***As printed*** shows a document's references in its own words.
- **Text size:** *Default*, *Medium* or *Large*, in Settings › *General*. In the installed app Ctrl +,
  Ctrl - and Ctrl 0 zoom the window, and the level is kept.
- **The app says what *healthy*, *marginal* and *broken* mean,** and why a document is flagged, on its page and
  in the Library's *Summary*. The check counts text; it does not read whether the text is right.
- **A re-run's report is kept** and opens from the document's page or the indexing list, also after a restart.
- **A document whose file is missing,** or on a drive that is not connected, says so on its tile, in the
  list and on its page.
- **Import from Zotero asks for the folder of linked files** (the *Linked Attachment Base Directory*) and
  remembers it.
- **The Graph says when its gap list was made from an older graph,** and a concept's panel says in how many
  reference lists it is also named.
- ***Show the page* marks the cited passage on the page** and says where it is. A passage that goes on to the
  next page says so and leads there; when its place is not certain, nothing is marked and the page says so.
- **Files moved, renamed or renumbered outside the app keep their folders, tags and notes** at the next
  indexing run, also when one file takes the name another had.

### Changed

- **Settings › *Provider & model* is laid out again.** The model in use is on top and can be changed
  there. The other providers are one list below, each with who bills it, its status and one button
  for the next step, and a provider's settings open under its row. Fields to type in stand out more.
  An Ollama model is picked from the installed ones; for other providers you can still type a name.
- **Trial settings say they are on.** After a change in *Settings › Retrieval*, a line above the question
  box says what is being tried, compares it with the defaults for your question, and puts the
  defaults back. The comparison is one list, with the passages your settings add at its top.
- **Tables in answers are easier to read.** They use the full width, wrap their text, and in a narrow
  window show each row as a small card. Lines of text are a little longer too.
- **Easier to move around.** The wheel scrolls a page from its sides too, not only over the text.
  *Chat*, *Library* and *Graph* sit in the middle of the top bar. Hover text waits a moment and fades
  instead of jumping from button to button. A chat's title is cut between words, and hovering it
  shows it whole. The group names in Settings are easier to read.
- **A chat mode says what it does,** in one line under the modes and when you hover one.
- **Settings › *AI programs* is now *MCP*,** the name other programs use for it.
- **A second round of small fixes.** A wide table or code block in an answer scrolls in its own box,
  not the whole chat. The window starts in the theme you chose, even when Windows uses the other.
  A button that opens a window asking for something ends in "…". *Export transcript* and the
  keyword index's *Rebuild* are greyed with a reason instead of missing. Files waiting to be added
  have *Don't add* instead of *Clear*. A retrieval comparison says its number is relevance. The
  search boxes in *Manage keywords* have their outline back, and three more animations hold
  still when the computer asks for less motion.
- **The status bar says what is loaded and where your text goes:** *28 documents*, then *llama3.1 on
  this computer* or the address it is sent to, each with a dot of its own. The model's is green when
  it answers, red when it does not, and an empty circle when it has not been checked: a cloud
  provider is not contacted only to be tested. Press it for a small menu with *Check now* and
  *Provider & model*. The chunk count and the search model's name are in Settings, under *Storage*.
- **The Graph tab opens on a graph:** the last concept you looked at, or your best connected one the
  first time. Back also returns to a term you were reading there.
- **A document's page opens on what it is about.** Title, authors and year, then the abstract when
  the document prints one, with its first page beside it on a wide window (press it to open
  *Source*). When no abstract can be read, the page says so and shows a larger first page. Checks
  not done yet share one line and one button, *Run them…*; what needs you keeps its own box.
- **A document tile leads with its title.** Titles get three lines, with the author and year under
  them and one line of keywords, so more tiles fit on a screen and far fewer titles are cut short.
  The file type shows only when it is not PDF, and the date added only when you sort by it. Pages,
  passages and the date stay in the list view and on the document's page. A tile's ⋯ menu and its
  tick box are now in the bottom corner.
- **The start screen shows one thing at a time.** Until setup is finished, a new chat shows only
  the setup card, and you can still ask below it. Afterwards the question comes first: the mode
  and *Search in* sit on one line just above the question box, until the first question. Both fit
  in the default window without scrolling.
- **The keyboard does the common jobs.** The question box is ready to type in at launch. Ctrl+1, 2
  and 3 change tab, Ctrl+N starts a new chat, Alt+Left and Alt+Right go back and forward, and Esc
  leaves a document. In the Library the arrow keys move between documents, and a document's ⋯ menu
  and a chat's pin and ⋯ can be reached by Tab. Every menu now works with the arrow keys, and small
  buttons are at least 24 pixels high.
- **A round of small fixes.** The document page's Back button looks like the app's other buttons.
  Numbers are written the same way everywhere (6,850). Lines like *pdf · 2017 · 15 pages* are evenly
  spaced. Settings dims the top bar like every other window. *Ingest selected* is now *Index
  selected*. The Taxonomy entry and a concept's *Place* show only once research fields are loaded,
  and the empty Graph no longer promises a time or offers a build with no documents.
- **Colour now marks what needs checking.** A cited sentence in an answer reads as plain text and
  turns lilac when you point at it or open its source; a sentence citing a weak passage stays amber.
  Keyword tags are grey and the side lists' group names are plain text, so titles come first, and
  both now meet the 4.5:1 contrast the app holds to.
- **The Library stays quick with thousands of documents.** At 10,000 documents it opens in a fiftieth
  of a second instead of two seconds, and scrolls and filters without pauses. The delete dialog
  looks up the file's location when it opens.
- **Ask the next question while an answer is written.** Press Enter and it is queued above the question
  box, where you can edit or remove it. It is sent by itself when the answer ends or is stopped. If a
  question fails, the queue waits for you.
- **The first question after opening the app is answered sooner.** The model that ranks passages now
  loads while you type, not after you press Enter: about 3 seconds less to wait, once the question
  takes a few seconds to write. Opening the app takes as long as before.
- **A citation's source opens beside the answer** on a window 1,100 pixels wide or more, with nothing
  dimmed: the cited sentence stays in view, and another citation can be clicked without closing the
  first. On a narrower window it is the panel over the answer, as before. The passage reads as
  formatted text and ends at the end of a sentence rather than inside a word.
- **Searching is about a fifth quicker on a computer without a graphics card.** Passages are scored in
  smaller groups; the same passages come back in the same order.
- **The app says what it is doing while an answer is prepared.** A line under your question names each
  step: searching your documents, writing the answer, checking its claims. The documents found are
  listed under it, so there is something to read before the first word.
- **The app keeps your place.** Going back from a document, or to another tab and back, returns the
  Library to where you had scrolled, for each folder and layout. The document you just read is marked
  for a moment, and the keyboard is on it. A chat comes back where you left it, and a past chat opens
  at its latest question instead of at the end of the answer.
- **A press shows at once.** Every button, tab, tile and row darkens while it is held. A past chat is
  marked in the list as soon as you press it; the app says so when it is slow to open, and says when
  it could not be opened, with *Try again*. Settings and the other dialogs close without a fade.
- **Settings is a window of its own.** It opens over the app instead of sliding out of the side, and
  can be moved and resized. It has nine pages in groups, with *Storage*, *Letter spacing* and
  *Updates* on pages of their own, and a search that finds a setting by what it does.
- **You can set up a model while the library is still opening.** The engine now answers within a few
  seconds of launch; *Provider & model* and *Updates* work at once, and the rest fills in when the
  library is open. A library that cannot be opened no longer stops the engine: the app says why, and
  *Open another library…* still works. A question sent before the library is open stays in the box,
  says so, and is sent by itself once it is open.
- **The app notices when its engine stops.** Within 15 seconds the status bar says the engine stopped
  answering, a question sent meanwhile waits in the box, and the app carries on by itself if the
  engine comes back. Before, the status bar stayed green and every action failed.
- **More documents get their DOI, year and authors when indexed.** The DOI is also read from the foot
  of the first page or a line repeated across pages, a version-of-record date gives the year, and a
  paper's own citation settles who its authors are. **On updating:** a blank is filled by
  *Re-run… > Metadata*, and so is a wrong value.
- **References have one layout,** in the paper's order: number, authors and year, title, where it was
  published. Up to 1,000 are listed, instead of 200.
- **A concept named only in a document's reference list no longer counts as present in it.** **On updating:**
  *Rebuild* the graph once; counts, links and gaps can change.
- **A re-run no longer holds the window.** Its dialog closes, and the document's page and the status bar
  show where it is.
- **What indexing found is one line above the abstract,** with *Re-run…* beside it; the details stay below.
- ***Edit metadata…* is always on the document's page,** which says which values you wrote.
- **`/library` shows the counts and the ten documents added last,** each opening its document. The commands
  about one document accept part of its title.
- **Dialogs can be moved** by dragging their title.
- **Buttons are easier to see:** their outlines are stronger, in light and dark.
- **Letter spacing** moved into Settings › *Documents*, with an example.
- **Indexing uses less memory:** it shares the search model that answers questions.
- **A library that does not open says what is wrong:** missing, in use, unreadable or damaged.
- *Open another library* starts beside the open one, and choosing a folder inside a library offers that
  library. The Graph's notice says which form of a concept changed. *Proposed placements* stays visible at
  zero and counts each kind.
- Python 3.12 is the one supported version for running from source. `scripts/extract_doc_metadata.py` is
  gone: use `scripts/enrich_metadata.py`.
- **Rebuilding the graph and opening the keyword families are much faster in a large library,** and need far
  less memory. The results are the same.
- **`--rebuild` stops with a message** when the app is open or the library folder is missing, instead of
  reporting success. The indexing command ends with an error code when it could not start, or when every
  file failed.
- The cost under an answer is that answer's own, at the price of the model that wrote it. A Claude model
  whose price is not known says so.

### Fixed

- **Pages in two columns are read one column after the other.** On some pages the text went from the top of
  the left column to the top of the right one and back, so a sentence was cut in two and a passage mixed
  two subjects. On the 188 two-column pages of 52 public papers, 15 were badly out of order and 2 are now.
  On a journal's first page the title and the authors now come before the dates and addresses beside them.
  **On updating:** every PDF is listed as *to read again* once, for this and the next two.
- **More tables are read:** those under a caption such as *TABLE I* or *Supplementary Table 6*, those with
  no caption whose columns all have a heading, those whose cells run over several lines with no line under
  the table, and those on a page saved turned (KI-119).
- **Fewer reference lists are lost or cut short.** Some papers showed no references, or three or four of a
  hundred: the page number that ends an entry was taken for the number of the next one, a heading or a
  journal's logo inside the list ended it, and *Reference List* was not known as its heading.
  **On updating:** a paper's list is read again with its text, or with *Re-run… › References*.
- **Two letters printed as one sign are both read** (KI-118). In some papers *Query* was stored as *Qery*
  and *This* as *Tis*, so a search for the right word missed them.
- **Indexing PDFs no longer takes over the computer.** One PDF being read kept about half the processor busy
  (14 of 28 logical processors on the machine measured), most of it threads waiting for work. It now takes
  about one core, for the same text, and this change alone asks for no paper to be read again.
- **Appendices and methods printed after the references are read for definitions and spellings.**
  The knowledge layer stopped at the References heading and never saw what came after it. It now
  skips the reference list alone. **On updating:** a search for a definition uses this at once; spellings follow at
  the next *Rebuild* of the graph.
- **A web page or text file saved in an older encoding keeps its accents.** Files not in UTF-8 lost
  every accented letter, dash and curly quote without a word, and UTF-16 files came out unreadable.
  **On updating:** web pages and Markdown, text and RTF files are listed as *to read again* once, and
  indexing them again repairs the text, and a title or author list stored with its accented letters
  missing.
- **Two files with the same name in one folder each keep their own text** (KI-116). *paper.html* and
  *paper.txt* shared one stored copy of their text, so one could show the other's title and authors.
  **On updating:** every file that is not a PDF is listed as *to read again* once. PDFs are too, for the
  fixes to two-column pages and tables above.
- **A sentence that names people is no longer stored as the authors** (KI-115).
- **An editor's name is no longer stored as the author** of a paper that prints its editor first.
- **A page saved from arXiv gets the year on arXiv's stamp**, not a year in the file's name.
- **A DOI broken across two lines of a PDF is stored whole.** A paper that wraps its DOI after a
  dot was stored with the DOI cut there, when the paper prints it whole elsewhere, as PLOS does
  on each page. **On updating:** re-run the metadata of such a document to store it whole.
- **A DOCX, EPUB, ODT or web page stays indexed from one start of the app to the next** (KI-112).
  How such a file is read was identified by a value that could differ each time the engine
  started, so the file could be listed as *changed* and read again with nothing changed.
  **On updating:** each such document is listed as *to read again* once more.
- **A Word or ODT document that sets its headings in bold keeps them as headings**, also when one
  of them uses a heading style. That one used to switch the others off, so the document had a
  single section. **On updating:** the re-read every file that is not a PDF gets once finds them.
- **A formula in an EPUB is no longer broken into a line per symbol** when the book writes its
  formula tags with a prefix. **On updating:** the same re-read.
- A critical advisory in a build-time dependency (Vite's development server). It never affected
  the installed app, only a machine running the development server.
- **Many references had no title, a title ending in "In", or a number among the authors.** The document's page
  is right at once; links follow at the next indexing.
- **Adding a paper links the references of your other documents that name it.** Before, only documents
  read after it could.
- **Closing the app during a re-run of *Text & chunks* could leave a document without its text.** The old
  text now stays until the new one is stored.
- **A library whose folder was moved or renamed no longer comes back empty;** the app says it was not found.
- **A document removed from the library can be added again.** Before, it was skipped without a word.
- **Two scanned files with the same number of pages were taken for one document.**
- **A title, authors or year you wrote could be lost** after a re-run had found the same value and you saved
  the dialog again.
- **A command-line indexing run no longer empties the library when its folder cannot be found,** for
  instance on an unplugged drive.
- A very long document (about 1.9 million characters or more) can be indexed. An RTF file with an unusual
  character is read. Word's lock files and macOS's companion files are not taken for documents.
- Figure images are found again after the library folder was moved.
- A scan that becomes readable no longer leaves an empty duplicate in the library.
- AI programs whose first message starts with a byte-order mark can connect through MCP, and accented
  letters in their requests are read correctly on Windows.
- An answer from a server that reports no token counts says so, instead of *0 tokens*. An answer made only
  of citations says that it holds no text. *Provider & model* no longer says *at no cost* when it does
  not know who bills.
- Accepting or rejecting a proposed placement no longer reloads the whole list. Long concept names wrap
  in the Graph's side list, and the gap list shows the new gaps after a rebuild.
- The search window: *Enter* on a button does that button's job, the mark stays where the arrow keys put
  it, and a result no longer opens behind Settings. On a narrow window its list is no longer cut off,
  and the sidebar's button and *Esc* close the sidebar.
- An error while the window is being drawn shows a message instead of a blank window.
- **`/review` uses the model you picked.** It could send an answer written on your computer to Claude.
- **The cost of answers by Claude Haiku 5.5 was shown ten times too high.**
- **A library that was copied or moved** shows its passages in context and on their page again, re-runs a
  document's text, and keeps its documents and folders in a full index run.
- **A document you filed, tagged, noted or corrected is no longer removed** when its file is deleted, moved or on
  a drive that is not connected.
- **The app's log no longer holds the question, the passages or a key** when something fails.
- Questions such as *What do recent papers say about…* are answered from the documents, not with a count of
  them.
- `--rebuild` no longer drops documents added from other folders, nor the passages of a document you filed whose
  file is missing. A file replaced by one with an older date is
  read again. A paper's year is no longer taken from a paper it cites.
- **An indexing run cut short by a crash or a power cut is finished by the next one.** The documents it had
  already read used to stay without title, references and figures.
- An app closed while a very long book was being stored no longer leaves half of it in the search index.
- `/document` and the citation commands find a document by a long title.
- Figures on pages saved turned are cut out in the right place, and one unreadable page no longer costs a
  document all its figures. A chart of thousands of marks no longer slows indexing.
- *Repair* does not call a library damaged because it is on a network drive, read-only, in use, or because
  memory is short. Two starts close together no longer end in *port taken*.
- A program connected over MCP is no longer cut off by one badly encoded line, and its searches no longer
  hold up the window.
- A sentence with *vs.*, *e.g.* or *et al.* is no longer cut in two and marked *uncited*.
- Folder questions keep working after a keyword index rebuild that failed.
- **After an update, no file is said to have *changed* when it has not.** *Manage files* and the *Re-index*
  window say *changed* only of a file that was edited or replaced. One whose stored text is out of date, because an
  older version read it, reads *to read again*. *Select what needs indexing* (it was *Select new + changed*) ticks
  the new files and both of these.
- **A concept in *Manage keywords* shows the number of documents the Graph finds it in,** not how many carry it
  as a keyword, which could be 0 beside the Graph's 19.
- **A title, authors or year you corrected are used everywhere:** in the citation export (BibTeX), and to find
  which references name the document. Both kept using what the app had read.

## [0.8.2] — 2026-12-12

Fixes for what a walk through the installed 0.8.1 found: a button that did nothing, counts that
disagreed with each other, and a title that lost its hyphen. Nothing is added.

### Fixed

- **Open the release page** (Settings › General › Updates) opens the page in your browser; in the
  installed app it did nothing.
- **Settings › General while the engine starts** shows the app's version, leaves the
  automatic-check switch blank instead of drawing it off, and says that *Check now* and *Export
  all conversations* wait for the engine.
- **A finished index counts each file once.** A scan that gave no text was counted as new and as
  failed, so the status bar could read *8 new · 3 failed* for nine files; it now reads as the
  list does.
- **A failed file's reason shows its path as you would type it**, not with every backslash twice.
- **Answers from the library's records say *passages*** for the count the Library summary calls
  passages, where they said *chunks* beside a status bar counting something else. The Library's
  grid and list, the document page and the *Remove from library* dialog say it too.
- **The indexing estimate is measured on documents that were read.** After a run holding only
  scans with no text, *Re-index* said *0.0 s per document*; such a run now leaves the last
  measurement as it was.
- **A title keeps its hyphen** when the PDF draws it apart from the words (*PASSAGE RE-RANKING
  WITH BERT* was stored as *PASSAGE RE RANKING WITH BERT*). A title already stored is kept:
  correct it in *Edit metadata*.

### Install

- **No document is listed as *changed* by this update**: how documents are read is the same as
  in 0.8.1. Coming from 0.8.0 or earlier, 0.8.1's *Install* note applies.

### Known limits

- **The status bar and Settings count *chunks*, the Library and the answers count *passages***,
  and the first number is larger for the same library: the search index stores more entries
  than a document has passages.
- **An indexing estimate of *0.0 s per document* stored by 0.8.1 stays** until the next run that
  reads a document.
- **Everything under *Known limits* for 0.8.1 and earlier still applies.**

## [0.8.1] — 2026-12-11

Documents are read more faithfully, and the app says what it found in each one. Tables ruled only
across, reference lists of more shapes, the names under a title, figures drawn in pieces, ODT
files and DOCX notes now come through, and each document's page lists what was read, what was
left out and why. After this update every document but a Markdown file is listed as *changed*
once (see *Install*).

*A patch number for additions, by choice:* this release adds features under 0.8.1, against the
SemVer line above, to keep 0.9.0 for the in-depth reading that follows.

### Added

- **Indexing says what it found in each document** (`docs/specs/ingestion-record.md`). Figures,
  the reference list and tables are now read when a document is indexed, and its page, the
  indexing window and the Library summary say what was found, what was not, and why.
  A document whose text cites more numbered references than its list holds is named, with the
  highest number cited, so a list cut short or never found shows up. A document whose year is
  earlier than two of its own references is named too, and correcting the year clears it, as is
  one whose title is not on its first page, or is page text such as a banner. A re-read of the
  references that finds fewer than were stored says how many it replaced.

### Changed

- **Claude Haiku 5.5 is the default Anthropic model** for answers, the reviewer and figure
  descriptions, where it was Haiku 4.5. A model you chose is kept.
- **Authors are read from the whole block under the title**, where only one line near it was
  tried: names in bold rows with footnote marks, one author per line beside an affiliation and an
  e-mail, names in front of their university, capitals with the affiliation after them, a
  received date before the names. ORCID marks and affiliation numbers stay out of the names, and
  a date, an affiliation or a citation line is no longer stored as the authors. A year the
  document states past its first page (a copyright line, *Published online: …*) fills a blank
  year, or replaces one guessed from a stray number on the first page. Values already stored are
  kept; *Re-run… > Metadata* reads a document again.
- **Passages read as the page shows them** (ADR-068). A hyphen the page draws at a line end is
  kept where the document spells the word with one, or where both halves are words of the
  document and it never writes the word closed (*time-restricted*, not *timerestricted*); the
  document's page counts the second kind as *inferred*. A page that repeated the page before is
  read again. Text read off a figure and running headers leave the passages; the document's page
  lists what was left out.
- **The reranker reads a passage with its document's running header** (ADR-069). A header was
  often the only place a passage named its paper or author, so a question by name could lose
  that paper once the header left the passages. The passage text itself is unchanged. Measured
  on a small set: questions by author find their paper again; overall retrieval moves little
  either way, so this is not a measured win.
- **More figure captions are recognised**: a label alone on its line, `Figure S1`, a bar after
  the number, an *Extended Data* or *Supplementary* prefix, and a wide space before the title.
  A caption set across both columns under a wide figure is read whole, where only its first
  column was kept. *Re-run… > Figures* reads a stored caption again.
- **Tables in a DOCX file are kept**, as tables in their place in the text, where they used
  to be left out. A one-row table or one used to lay out a page is kept as text. The
  document's page counts them.
- **A figure drawn in pieces is one figure**: panels, tiles and line drawings are joined under
  their caption, so more figures have both an image and a caption. Some crops still cut off
  labels at an edge. **A figure whose image area changes loses its stored description**, also
  when indexing re-reads the document; the indexing list, the document page and the Library
  summary say how many were dropped. Describe a figure again if you want it back.
- **Tables are found far more often** (ADR-071): a table ruled only across, as most papers print
  them, is now read, and each table sits on its own page in the passages, after its caption. A
  table whose columns come out uncertain is left out and the document page says so. A cell
  whose text runs onto a second line stays one cell, where it used to become a row of its own,
  and a link printed under a table is no longer read as its last row. A table with a long label
  among its rows, or whose rows run straight into a note, is read whole, where only its header
  was kept.
- **More references are read from each paper's list**: entries the page ran together are split by
  the list's own numbering, and a list with no heading is found. A list printed beside another
  column, broken by that column's headings, or set after the next section is read whole, and an
  entry that is only a link is kept. In an author-year list, the entries before the first bullet,
  an entry after a page number and a name with a loose accent are read as entries of their own.
  Lists that set the first author in bold, as eLife does, are read entry by entry, and a
  two-column author-year list that the page order breaks up (part above its heading, part past
  an appendix heading, entries run onto one line) is read whole. A page's running header no
  longer shows up as a reference. A heading that ends in a full stop (*References Cited.*) and a
  list with no heading whose entries are numbered bare are read too.
  *Re-run… > References* reads a document's list again.
- **A figure on a page that also holds a table is labelled a figure**, not a table, in the
  Figures view. *Re-run… > Figures* fixes a stored label.
- **An ODT document is read whole.** Its headings, any text with formatting (bold, italic, a
  link), its notes, lists, tables and text boxes used to be left out, often mid-sentence.
  Deleted tracked changes, comments and the table of contents stay out.
- **A DOCX file keeps its footnotes and endnotes**, each after the paragraph that cites it, and
  reads text inserted with tracked changes, while deleted text, the table of contents and a
  heading-styled paragraph of body text stay out. A document that marks its headings only in
  bold gets them as headings, and its subheadings set in italic as subheadings.
- **A web page is read without its menus, banners and footers** when it marks its main content,
  and a heading broken over two lines stays one heading.
- **Tables in web pages, EPUB and ODT files are kept as tables**, like DOCX ones, and the
  document's page counts them. A table with a paragraph-sized cell stays text.
- **A long table is split into parts that each keep its caption and column names** (ADR-072),
  so a question about one row brings back that part, not the whole table. A table of three or
  more columns in a DOCX, ODT, EPUB or web page is now kept as a table even when its cells hold
  paragraphs.
- **A formula is written once**, as its TeX, where a web page or EPUB used to give it twice.
- **An EPUB is read in its reading order**, and its title is not repeated. A contents page the
  book prints as a chapter is no longer read as body text.

### Fixed

- **A scanned PDF is read once.** Where Tesseract is installed for OCR, a scan whose page image
  also carries a text layer was read twice, once from the layer and once by OCR, so passages
  repeated themselves.
- **A line of a document that starts with `#` stays text** in a DOCX, ODT, EPUB, web page, RTF or
  plain-text file, where it became a section heading (a script's comment lines, for instance). It
  shows with a backslash before the mark in a passage.
- **A concept's panel counts only documents the library holds.** A deleted document could still be
  counted (*Read in the 0 documents that mention it most*) and take a usage example's place.
- **The Library summary waits for the engine.** Opened at launch, it failed once and then waited
  for *Count again*.
- ***Check now* says when it could not check.** A check that never reached the engine kept its
  last *up to date*.
- **Ollama's state follows Ollama.** The status bar says *Ollama is not answering* with *Check now*,
  and the window checks again when it gets focus.
- **A claim that cites several passages opens all of them**, one card each, in its order.
- **In the dark theme, a weakly supported claim and a marked passage are readable** against the
  page.

### Install

- **Every PDF, DOCX, ODT, EPUB, web page, RTF and plain-text file is listed as *changed* after
  this update**, because changes above alter how they are read; Markdown files are not. Indexing
  the library again reads each one once, at the speed of a first index; until then a document
  keeps its old passages and stays searchable. *Only index new files* leaves them alone.

### Known limits

- **A long table whose cells wrap on every line can be left out**, and a table printed in two
  blocks under one caption comes as two tables. A table whose columns come out uncertain is left
  out, and the document's page says so.
- **In a PDF, a code listing's comment line can still read as a section heading**; the fix above
  covers the other formats.
- **Authors from some layouts are not clean**: a word of the affiliation can stay after the last
  name, names set in one row with spaces only stay one entry, and a capitals line keeps only the
  names before the first affiliation. Edit the metadata to correct them.
- **A year can be one early** when the first page prints both an earlier date and the publication
  date.
- **Some figure crops still cut off labels at an edge.**
- **In the dark theme, the fill of a well-supported claim is faint.**
- **Ollama's state is checked when the window gets focus (at most every 30 seconds) or on
  *Check now***, not continuously; a question asked in between says Ollama is not answering.
- **If the engine stops while the window is open, panels still say *Failed to fetch***, and the
  status bar stays green until you restart the app.
- **Everything under *Known limits* for 0.8.0 and earlier still applies**, except five lines of
  0.8.0's: the PDFs listed as *changed* one last time (replaced by *Install* above), *Check now*
  keeping its last verdict, a claim opening only its first passage, and the weak claim's amber in
  the dark theme, all fixed; and Ollama's state, replaced by the line above.

## [0.8.0] — 2026-11-27

The chat does more with your library. It answers questions about the library from its own records,
asks within the folders or the concept you choose, answers in one of two modes,
keeps a long conversation in view, and shows which sentences of an answer rest on which passage.
Another AI program on your computer can now read your library, if you turn that on. Every add and
re-run goes through one list that keeps working while it runs. After this update every PDF is
listed as *changed* one last time (see *Known limits*).

### Added

- **Questions about your library are answered from its records.** "How many documents are in
  folder X?", "Which documents have no year?", "What is the chosen definition of concept Y?" and
  similar questions are answered by the app itself, from what the library records, and the answer
  says so: no passage is read and no model is asked.
- **Ask within folders or a concept.** A new chat can search the folders you tick, several at once,
  each document counted once. In any chat, `/folder Name: question` asks within one folder for that
  question, and `/concept name: question` within the documents where the concept is present. The
  answer names what it searched; a folder that holds nothing never widens the search.
- **Two ways of answering.** *Research assistant* answers as before. *Critical reading* also says
  where the sources agree, disagree or are limited, only where they show it. The rules about
  citing apply to both.
- **A start screen for each new chat.** Choose the mode and where it searches, see sample
  questions, and make the choice your default. A chat keeps its setup when you reopen it, and
  *Continue in a new chat* carries a conversation into a fresh one. The chat list groups chats by
  mode or folder and can show only the chats that cited a folder or a document.
- **What an answer rests on, in the answer.** Each claim is coloured by how well its citation
  supports it, and clicking it opens its passage. An answer from the records shows *What it looked
  up*; *How this answer was made* (formerly *Provenance & usage*) shows what the answer carried
  from the conversation. A reopened chat shows the same, with the review that was recorded.
- **Text written to an AI is marked.** A passage that addresses an AI assistant (a request to
  ignore instructions, a fake system message) is marked on the source card of the answer that cites
  it and on its document's page, and the library summary counts such documents. Nothing is removed
  or changed, and a paper that only quotes such text is marked too.
- **Other AI programs can read your library, if you allow it.** Settings > *AI programs* is off
  until you turn it on. A program that speaks MCP can then search your documents and read their
  records through read-only tools, with its own access token. Provenote calls no model for it and
  changes nothing; each passage it receives carries its source and its mark.
- **One list for every add and re-run.** Files you add, folders you index and documents you re-run
  wait in one list on the indexing screen and run in order. Add more with *Add to queue* while it
  runs, take a waiting item out with *Remove*, and keep searching and chatting meanwhile. Files you
  add while the engine is still starting are kept and added once it is ready.

### Changed

- **A long conversation keeps its thread.** Each turn is fitted to the model's window, and when
  anything had to be left out, the answer says what.
- **The letter-spacing block sits at the foot of a document's page**, folded once you have set a
  rule for the document.
- **Plainer wording across the app**, and the lines under an answer lost their emoji.
- **The desktop shell runs on Tauri 2.12**, with the framework's security and installer fixes.

### Fixed

- **An update no longer lists every PDF as *changed*.** The app's own version number was part of
  how it tells whether a PDF's stored text is current, so every update since 0.7.0 marked every
  PDF *changed*. This update does it one last time; later ones list a PDF as *changed* only when
  the way PDFs are read has changed.
- **Indexing from a source checkout or the headless server no longer stops if a helper process
  dies early.** These read several files at once in helper processes (the installed app reads one
  at a time); if a helper stopped while files were still being handed out, the whole run stopped
  with an error. It now carries on and reads the rest one at a time.
- **Settings opens while the engine is still starting.** It showed *Loading…* or *Failed to fetch*
  in place of the whole drawer and stayed that way after the engine answered. The sections that need
  the engine now say they are waiting for it and fill in when it is ready.
- **A folder count reads the folder.** "How many documents are in folder X?" was answered with the
  whole library's count.
- **A re-read document's old text leaves keyword search at once.** After *Re-run… > Text*, its old
  passages could still be found by keyword until the app restarted.
- **Two documents with the same file name stay apart in an answer's sources**; they could be shown
  as one.

### Security

- **Each passage reaches the model inside a marked boundary**, so text in a document is given to the
  model as material to answer from, not as instructions (see *Known limits* for what that does not
  stop).
- **No request that only reads can change anything.** Four that wrote or called out now need the
  same per-launch token as every change.
- **The desktop shell's own dependencies are audited**: the Rust crates and the packaging tools are
  checked for advisories on every change, as the Python and JavaScript ones already were.

### Known limits

- **After this update, Settings > Documents lists every PDF as *changed* one last time**, and
  *Re-index* counts them as changed. This update is the fix: the app's version number is no longer
  part of how it tells whether a PDF's stored text is current. Your documents stay searchable as
  they are, and *Only index new files* leaves them alone. The next update will not do this.
- **A small local model still follows planted text about one time in five.** On the public test
  documents, `llama3.1:8b` and `qwen2.5:7b` ignored an instruction planted in a passage 79% and 83%
  of the time over three trials. The marks above are there so you can see such text; the boundary
  alone does not stop a small model from obeying it.
- **`llama3.1:8b` sometimes answers a question your library cannot answer with citation numbers
  alone**, such as `[8][7]`, and no sentence. Rare: 4 answers in about 2,900 test answers.
- **Continuing a long chat carries the whole conversation into memory, but each answer is written
  from at most the last three exchanges**, fewer on a model with a small window.
- **Your own Ollama added as an OpenAI-compatible server cuts long prompts**, and answers then cite
  nothing; use the Ollama provider instead. A server that reports no token counts still shows
  *0 tokens* under the answer.
- **The installed engine keeps no log**, so an error it hit once cannot be read afterwards.
- **If the engine stops while the window is open, panels still say *Failed to fetch***, and the
  status bar stays green until you restart the app. In the same case, *Check now* in
  Settings > General keeps its last *up to date* beside its red error. With no internet and the
  engine running, it says it could not check.
- **Ollama's state in Settings is the last check, not a live one.** Ollama closed while the app
  runs still reads as ready until Settings is opened again; a question then says Ollama is not
  answering.
- **A claim that cites several passages opens only the first** when you click it; the citation
  numbers in the sentence open each one.
- **In the dark theme, a weakly supported claim is hard to see**: its amber is close to the
  background.
- **Everything under *Known limits* for 0.7.3, 0.7.2, 0.7.1 and 0.7.0 still applies**, except the
  PDF line above, which replaces 0.7.3's.

## [0.7.3] — 2026-11-11

A new document gets its title, authors, year and DOI as it is indexed, the Library has a summary of
what your library holds and what needs a look, and both lists select a range with Shift-click.
After this update every PDF is listed as *changed*, though none is (see *Known limits*).

### Added

- **A summary of your library.** The Library's *Summary* layout counts, for the whole library or
  the open folder, what is there and what needs attention: documents with no text or flagged
  text, documents missing a title, authors, year or DOI, and files that failed to index. Each
  count opens exactly those documents, and each problem
  names where it is fixed (the indexing screen, Settings > Documents, or the documents
  themselves). What the app never looked for says *not looked for*, not 0.
- **Indexing fills blank metadata.** A new or changed document's title, authors, year and DOI are
  read from its own text while it is indexed, where they are blank. A value you edited or imported
  is never replaced.
- **Select a range in the Library and in the chat list.** Shift-click selects from the last item
  you clicked, Ctrl-click (Cmd on macOS) adds or removes one, and either starts selecting. The bar
  reads *Select all*, *Select none* and *Done*.
- **On Windows, the top bar is the window's title bar.** Drag the window by it, double-click to
  maximise, and use its own minimise, maximise and close buttons. The settings cog now sits next to
  the menu, on every platform.

### Changed

- **Every button says what it does when you point at it or reach it with Tab**, and a greyed-out
  button says why it cannot be used yet.
- **A button's look says what kind it is**, and red always means it removes something. Removing a
  key, a server or ignore-list entries, dismissing a chosen definition, resetting edited metadata
  and *Undo all* in the add review now ask first, with *Cancel* selected. The Library's selection
  *Clear*, which never deleted anything, is *Select none*.
- **Dialogs behave the same everywhere.** Escape closes only the one in front, Tab stays inside it,
  and focus goes back to the button that opened it.
- **The concept view keeps its graph in sight.** A long definition no longer squeezes the graph
  away.

### Fixed

- **An author list is no longer a sentence from the document.** The author scan could take a line
  of body text for a document's authors; that line is now refused.
- **A failed request says it failed.** In the installed app, a document page whose request failed
  said *TypeError: Failed to fetch*, as if the engine had stopped. It now says the request failed.
- **Cancelling a delete in the chat list keeps your selection.** It used to leave select mode
  before you answered.

### Known limits

- **After this update, Settings > Documents lists every PDF as *changed*, though none is**, and
  *Re-index* counts them as changed. The app's own version number is part of how it tells whether
  a PDF's stored text is current, so every update since 0.7.0 has done this. Your documents stay
  searchable as they are, and reading them again gives the same text, so there is no need to:
  *Only index new files* leaves them alone. A later release fixes it, and that update does it one
  last time.
- **Documents indexed before 0.7.3 keep their blank metadata after a Re-index**, because a
  Re-index skips documents that did not change. *Re-run… > Metadata* on them fills the blanks.
- **A filled title is sometimes the journal's name, and a filled author list can miss a name**;
  an author list taken from body text before this version stays until you correct it. All are
  fixed in *Edit metadata*.
- **If the engine stops while the window is open, panels still say *Failed to fetch***, and the
  status bar stays green until you restart the app.
- **Hovering *Maximise* does not open Windows' snap layouts**; Win+Z does.
- **Everything under *Known limits* for 0.7.2, 0.7.1 and 0.7.0 still applies.**

## [0.7.2] — 2026-11-04

You can open a library indexed elsewhere on this computer, watch and steer each indexing run, and
answer with providers beyond Claude and Ollama. Every document is read once more after this update,
when you choose.

### Added

- **Letter-spaced text in a PDF reads as words.** A title or running head set in wide letter-spacing
  used to reach search, quotes and the model's evidence as `T I T L E`. It now reads `TITLE`, as the
  page shows it, in bold and italic too. Extraction decides from the PDF's own glyphs and only ever
  removes spaces the page does not show, never a letter. Scanned pages, figures, tables and formulas
  stay as they were.
- **You can see what was closed, and overrule it.** A document with such text has a *Letter-spacing
  on this document* block: each run beside a crop of its page, with *Show on page*, *Edit spacing*
  (choose where the words break) and *Keep spaced*, or *Keep every run spaced* for the whole
  document. Settings > Documents lists every entry and removes one or all of them, with *Undo*. A
  change applies when that document's text is re-run, and the block says so until then.

- **More answer providers.** Provider & model now offers OpenAI, Google Gemini, Mistral, Groq and
  OpenRouter with your own key, LM Studio on this computer, and any OpenAI-compatible server you add
  (*Test connection*). Each form lists the models its server reports, says where your questions and
  passages go, and says who bills, apart: a vendor, nobody, or *Billing not known* until you tick
  *This server does not bill me*. A key is sent only to the address it was saved with. Answers on
  these providers say who bills instead of an estimated price, and citation quality is measured on
  Claude Haiku and two local models only.
- **An indexing screen, with Pause and Stop.** The status bar's indexing count and Settings' *View
  indexing* open a screen that lists every file of the run with its status and what happened:
  passages stored, already in your library, or why it failed. *Pause* and *Stop* take effect once
  the document being read finishes, and both name it while they wait. Stop asks first, and loses
  nothing: what finished stays in your library and the next run skips it. A stopped run offers
  *Index the remaining*, and any run with failures offers *Retry*.
- **Open a library indexed elsewhere on this computer.** Settings > Documents > *Open another
  library…* reads the folder first, without changing it: how many documents and chunks it holds,
  whether this app can search it, whether its source files are where it says, and whether it was
  copied from another folder. *Open this library* restarts the app's engine on that folder, where
  it is; nothing is copied. *Use the app's own library* switches back, and if a library does not
  answer, the app offers to go back to the one you had open. The installed app only.
- **Re-index says what it will do first.** It counts the new, changed and already indexed files,
  estimates how long the run takes from the speed measured on this computer's last run (or says
  there is no estimate yet), and offers *Only index new files*.

### Changed

- **Every document is read again once after this update, when you choose.** Each one shows as
  *changed* in Settings > Documents and stays searchable as it is until you run it: *Select new +
  changed*, then *Ingest selected*. That reads every format, not only PDFs, so expect it to take
  about as long as your first ingest. A document whose text comes out the same is not embedded
  again; one whose text changes keeps its metadata, figures and place in your folders. Keywords and
  the graph are not rebuilt by this run.
- **The command-line cost guard asks who bills, not which provider it is.** An enrichment run now
  stops for its warning on an Ollama model that runs on ollama.com and on an Ollama on another
  machine, as it does for Claude, and the warning names where the text goes and who bills.
- **Settings' Ollama card states its trade-off in words.** *Expect fewer citations* no longer quotes
  run sizes or rates.
- **Getting started is a checklist, and models live in one place.** Getting started and Provider &
  model both held provider setup, so a first run had two places to look. Getting started is now two
  rows, Model and Documents, each with its status and a link to the tab that sets it up; an engine
  that stops answering turns the Model row red. Keys, the Ollama check and the choice of model are
  all in Provider & model, under a new *Answering with* card that says which model answers and where
  your questions and passages go.

### Fixed

- **Nothing outside your library is deleted or served through a path it stored.** A library
  copied with a file manager still names the original's files, and deleting a document, re-running
  its text or figures, or the full command-line ingest could delete or overwrite those files. Each
  now acts only inside the open library's folders and the folders it registered, and says when it
  left a file alone; the document viewer says when a file is outside them.
- **A changed document is indexed once.** Indexing a file whose text had changed, from *Ingest
  selected* or *Re-index*, left its previous text searchable beside the new one until a full
  command-line ingest. The previous text's passages are now removed as the new ones are stored,
  which this update's one-time re-read depends on.
- **A failed text re-run says it failed.** Re-running *Text & chunks* on a document whose
  extraction failed used to report success.
- **The status bar says it is indexing.** It reads *Indexing… 14/30 done* (and *Indexing paused*,
  *Indexing stopped*, *Indexing done*) beside a wider bar, instead of a bare count. A run whose
  files failed says how many (*Indexing done · 2 failed*), turns red, and stays until you dismiss it.
- **Settings closes while indexing.** A run started from Settings used to hold the panel open until
  it ended, which can take hours. Escape, a click outside and the close button now work during a
  run. The run carries on, the status bar keeps counting, the library updates when it ends, and
  reopening Settings shows the run instead of an idle form.
- **Newer Claude models answer and review.** With a model from Claude Opus 4.7 on in Provider &
  model, every review failed, and from Claude Opus 5 the answer failed too: those models refuse the
  `temperature` setting, and they open a reply with a thinking block that the app could not read.
  Claude Haiku 4.5, the default, behaves as before.

### Known limits

- **A library copied or moved to another folder shows no figure images, and re-running *Figure
  images* does not bring them back yet.** Its stored image paths name the old folder, and the app no
  longer writes outside the open library. Re-running a document's text is refused there for the
  same reason, with a sentence, and Settings → Documents lists its files as *new* or *changed*
  although they are indexed. Opening a library where it was made is unaffected.
- **The indexing screen forgets the last run when the app restarts.** What finished stays in your
  library; only the list of that run's files is gone.
- **Pause and Stop wait for the document being read**, which can take a minute for a long PDF.
  The screen names the document it is waiting for.
- **The Re-index estimate is an average** over this computer's last run, so a batch of long PDFs
  takes longer than it says. There is none until a run has measured one.
- **Opening another library is in the installed app only**, and one copy of the app should use a
  library at a time.
- **An answer from a server that reports no token counts**, such as Ollama on another computer,
  says *0 tokens* in its header; the line under the answer says the server reported none.
- **Everything under *Known limits* for 0.7.1 and 0.7.0 still applies**, except that the 0.7.0
  line on moving your data folder now reads as the first line above.

## [0.7.1] — 2026-10-31

The first published build of this line. 0.7.0 was tagged and never released: a last check before
publishing found it could not be installed over 0.6.0 as its notes said. Everything under [0.7.0]
ships here.

### Fixed

- **Installing over 0.6.0 works with no restart.** 0.6.0 leaves its engine running after its window
  closes, and that engine kept port 8001, so the new app stayed on "still starting" however often
  it was reopened. The installer now ends it and removes what it left behind: a 1.5 GB file in the
  install folder and a 2.4 GB unpacked copy in the temp folder. It deletes a temp folder only if
  that folder holds Provenote's own model, so another program's files there stay.

### Known limits

- **A document's ⋯ menu, which holds *Delete*, and a chat's rename and pin appear only under a
  mouse pointer.** They cannot be reached from the keyboard.
- **After you delete a concept, the gap list shows its internal ID** in place of its name until the
  next *Rebuild*.
- **Everything under *Known limits* for 0.7.0 still applies.**

## [0.7.0] — 2026-10-30

### Added

- **A concept's definition, chosen from your own documents.** In the Graph tab, a concept's panel
  has a Definition card. *Look in my library* lists sentences quoted from your documents that
  define the term, each opening at its page, with the reasons it was offered and a *strong* /
  *some* / *thin* grade; you pick one, or write your own. Nothing is chosen for you, no option
  overwrites another, and *Undo* walks back one choice at a time. *How your library uses it* shows
  plain sentences from the documents that use the word most.
- **Concepts and terms.** A concept is a row you take on in Manage keywords: it has a name and
  forms marked *exact* (always this concept, and counted) or *broad* (listed beside it, never
  counted). The rows nobody chose stay as searchable terms. A name shows in its written case, and
  matching respects it.
- **What the text says about a name.** The concept panel shows an abbreviation's long form with the
  sentence that spells it out, a name the papers cite with its "et al." sentence, and, for a label
  no sentence uses, where it does occur — tables, headings, figures, references. Offered only;
  nothing is added for you.
- **Proposed placements can be reviewed.** The taxonomy view lists the field placements proposed
  for documents and concepts and the proposed `is_a` links between concepts; *Accept* makes one
  yours and *Reject* removes it.
- **Search reaches the whole vocabulary.** The Graph tab's filter also finds the concepts and terms
  that are not on the graph, and opens their panel.

### Security

- **Oversized files and zip bombs are refused before they are opened.** A file over 1 GB, or an
  EPUB/DOCX/ODT that would expand past 1 GB or holds a part compressed far beyond what real
  documents allow, now gets a one-sentence explanation in the add review sheet instead of being
  read into memory; a file that reaches ingest another way is refused the same way, per file.
  `DOC_MAX_INGEST_BYTES` / `DOC_MAX_ARCHIVE_BYTES` raise the limits.
- **One add checks at most 50,000 files.** Picking a folder that holds more — a whole drive, say —
  stops the check at the limit and says so, instead of reading every file on it.
  `DOC_MAX_ADD_FILES` raises it.
- **Chat answers are sanitised before they are shown.** Markup a document carries into an
  answer — an image with a script handler, a `javascript:` link, a form — is removed before the
  answer is rendered, and the development build now runs under the same content security policy
  as the installed app.
- **A change to your library needs the token the app was started with.** A web page that reaches
  the app's local port can no longer add, index, change or delete anything; reads stay as they
  were.
- **The local API answers only its own address**, so a page cannot reach it under another name.
- **The app's content policy also blocks forms, base URLs and plugins.**
- **The window has no permission to start a program.** It could start the backend before; the app
  now starts it itself, so nothing in the window can launch a process, the backend included.
- **Libraries with advisories published during this release were upgraded**, among them the
  sanitiser that cleans chat answers (DOMPurify 3.4.17, rated critical), the Pillow image library
  (13.0), and `aiohttp`, `certifi`, `filelock`, `langgraph-sdk`, `msgpack` and OpenTelemetry. One
  advisory in `setuptools` stays, reviewed: its fix needs a newer torch, and the code it concerns
  never runs here.
- Release engineering, no change to the app: CI fails on an unreviewed dependency advisory and on a
  committed secret, and its actions are pinned to commits.

### Changed

- **The window shows your library at once.** A start screen is drawn before any script runs, and
  until the engine answers the library, folders, past chats and concept graph appear as they
  were at the end of the last session, under a notice saying so; they are replaced as soon as
  the engine is ready. The window used to sit empty until then.
- **The app is ready in about 10 seconds instead of 40 to 70.** The engine is installed as a
  folder, unpacked once by the installer, instead of one 1.6 GB file that was unpacked to a
  temporary folder at every launch. On the development PC a launch took 72 s before the window
  could answer, and 9–10 s now; the first launch after installing takes about 30 s, while Windows
  checks the new files. The download stays about 1.6 GB; installed, the app takes about 2.5 GB.
- **Larger text and controls.** Text, buttons and the document page's section pills are about 13%
  larger, and the panels that open over the app — search, *Manage folders*, *Manage keywords*,
  *Add documents*, Settings and the rest — are wider to match. The section pills no longer sit on
  the line above them.
- **You choose which files an add takes.** In the *Add documents* review sheet, each file that can
  be added has a checkbox, ticked: untick the ones you do not want, or use *Select none* /
  *Select all*. Duplicates and files that cannot be read stay listed, without one.
- **The add dialog, the empty library and the drop overlay state what you can add**: the formats
  and "Up to 1 GB per file", read from the backend so they match what it enforces. The formats
  line also stops leaving out TXT, and Settings stops leaving out ODT and RTF.
- **The concept graph's signals say what they are.** The experimental stance chips read
  *contested? (experimental)* instead of *contested in corpus*; the gap list's "Unsourced claims"
  is now **Uncited in answers**, because it counts sentences of your own chat answers, and it no
  longer counts list lead-ins, headings or a Sources block as claims; a **thin bridge** is now
  flagged only on the smaller of two groups one edge holds together, not on both ends of every
  edge — which had named the best-connected concept a thin bridge. Rebuild the graph's gaps to
  see it.
- **Merging concepts keeps your curation, and a merge can be undone.** `curate_concepts --dedup
  --apply` moves a merged concept's taxonomy placements, gap verdicts and keywords to the concept
  that stays, records the merge, and `--undo-merge` splits it back out. `suggest_concepts --near`
  now previews exactly those merges, with the merge's own settings — the preview's old ones would
  have merged nearly the whole vocabulary.
- **The clean-machine release gate asks three questions, not one**, and reports packaging and
  citation as separate verdicts (release tooling; no change to the app).
- **Manage keywords opens at once on a large library and takes a typed form.** The Graph tab has a
  door to it and a *Rebuild* button, and every door to the view is called *Manage keywords*.
- **A document's keywords are listed best first, and most known junk is gone.** Table residue,
  most letter-spaced text, numbers, web addresses and the authors a paper cites no longer become
  keywords; each keyword keeps the score it was chosen by. Keywords are extracted from a source
  checkout (`python -m scripts.extract_keywords --apply --force`, once per library); the installed
  app does not extract them, so a library it built has none, and one carried over from 0.6.0 keeps
  its old keywords, listed alphabetically. The re-ingest dialog now says where keywords and gaps
  are redone.

### Fixed

- **An empty library gets an honest answer.** With nothing to search, the app still asked the
  model, and a local model could answer from memory with an invented quotation and source number.
  A question at 0 documents, in an empty folder, or with nothing matching now gets one plain
  sentence saying so, and no model is called.
- **Keyword search stays on after you add documents.** On Windows, adding to a library that already
  held documents turned keyword search off until the app restarted: answers matched on meaning
  alone, exact names and terms could be missed, and only Settings said so.
- **A deleted document stops being cited at once.** Its text stayed reachable through keyword search
  until the next restart, so an answer could cite a document you had removed.
- **The concept list is readable at the default window size, and *Re-run* fits its dialog.** A badge
  left concept names one letter wide. With *Text & chunks* ticked the *Re-run* button was cut by the
  dialog's edge, and a click on its lower half closed the dialog with nothing run.
- **The status bar's chunk count follows a delete.**
- **A scanned PDF is flagged before it is added.** The add review now says when a PDF has no
  readable text and nothing in it will be searchable; the file stays ticked, and it is your call.
  It used to read as added and stay at 0 chunks with no explanation.
- **The same file twice in one add reads as a duplicate.** Both used to read as added, and only
  one document appeared.
- **Adding documents updates the rest of the app.** After a first add, the chat went on saying
  "Nothing indexed yet" until a restart, and after *Undo all* the status bar kept the old chunk
  count. Both now follow the library.
- **About shows the version.** It showed the corpus and the models but not which release you run.
- **The installed app works on Windows.** Its window runs from `http://tauri.localhost`, and the
  local API answered only the origin the macOS and Linux window uses, so on Windows the window
  could read nothing: it stayed at "still starting" with its engine running, and Settings never
  filled in. 0.6.0's installer had the same fault. The API now answers both. The clean-machine test
  had called the API from a script, which never checks this; it now asks as the window does.
- **Closing the app ends its engine.** The backend kept running after the window closed, so the
  next launch read through it and every change was refused ("needs the token the app was started
  with") until Windows restarted. The app now ends the backend and what it started when it
  closes, without a console window, and the backend stops by itself once the app is gone.
- **Setting up an answer engine works from Settings.** *Getting started* opened only once the app
  had looked for Ollama, seconds when none is running; it now opens at once and fills in Ollama's
  state after. A key's verdict appears under the key field (it was drawn at the foot of the panel,
  out of sight), and a refused key says nothing was saved. *Provider & model* says where a key
  goes, fills in a model the chosen provider serves, and refuses a pair that can never answer,
  such as a Claude model on Ollama; *Getting started* names such a selection and offers the fix.
  A missing key no longer points to a `.env` file the installed app cannot use, and the status bar
  follows a switch at once.
- **Coverage numbers count what they describe.** The graph's "Covers N of M documents" no
  longer counts deleted or archived documents, and the taxonomy header counts the concepts on
  your graph — what placing and auto-propose act on — so it stops reporting hundreds of concepts
  "not yet placed" that nothing in the app could place.
- **A taxonomy field can no longer be edited as a keyword family.** Renaming, deleting or putting
  a field on the graph by its id is refused; a delete would have removed every placement under it.
- **The concept layer reads a document's prose, not its figure descriptions.** A figure's caption
  and model-written description no longer count as the document using a word, and a passage a
  figure quotes is no longer counted twice.
- **A term written with a hyphen or a space is one term** (`cosine-similarity` and `cosine
  similarity`), including across a line break.
- **Table cells keep the second letter of "fi", "fl" and "ff".** "fine-tuning" in a table had read
  "fne-tuning"; reading a document again fixes one extracted before.
- **A large wiki topic is summarised from a sample its note names**, instead of from a prompt a
  local model cut silently, which left the note describing its last few papers (command-line wiki).
- **Indexing several documents at once could hang on Linux**, as in the headless image: the
  extraction workers now start fresh instead of being forked from a running process.
- **Document similarity ignores removed documents.**
- **Answers from a local model see their whole prompt.** The app asked Ollama for no context
  size, so Ollama used its default (4,096 tokens on a 12 GB card) and, when a prompt was longer,
  silently kept only its end: an answer over 10 sources lost the instructions to cite, and so did
  the reviewer's check. On the release's clean-machine test, 0 of 3 answers cited anything. Every
  Ollama call now asks for 8,192 tokens (`OLLAMA_CONTEXT_TOKENS`); the same three questions then
  cite in all three answers, 11 of 13 sentences. It costs about 0.6 GB more video memory.
  Settings' Ollama card now says its citation figures predate this fix.
- **A question says why it got no answer.** With the answer engine stopped or unreachable, the
  question stayed alone on screen with nothing under it. The turn now ends with a sentence that
  names the engine and where the app looked for it, and the window says so too when an answer
  ends with nothing at all.
- **Quoted sentences read as text.** Definition options, usage passages and a term's examples
  showed the extractor's bold and italic markers around citations. They are left out for display;
  the stored text is unchanged.

### Known limits

- **Text after a reference list is not read, and a mention inside one counts as presence.** The
  keyword, definition and written-form passes stop at a document's References heading, so
  appendices and late sections go unseen; concept presence reads the whole text, so a concept named
  only in a cited title counts as present. Both change together in the next release, each layer
  with a before/after.
- **The concept map covers what you take on.** A document appears on it once it mentions one of
  your concepts.
- **A definition's grade sorts; it does not decide.** A sentence that praises a term grades as
  strongly as one that defines it.
- **Keywords describe a document; they don't group your library, and they are rough.** Most sit on
  a single document, and some are not real terms of the paper: a paper's own author names,
  letter-spaced journal headers, names split at an accent or a possessive, and fragments of
  notation.
- **If the backend stops while the window is open, the app is slow to say so.** The status bar stays
  green with the old count, and panels and chat answer "TypeError: Failed to fetch" until you restart.
- **If port 8001 is taken at launch, the window stays on "starting the engine…".** It does not name
  the conflict. Free the port and start the app again.
- **A file removed from the library reads as "Already in your library" if you add it again**, because
  it stays in your Provenote folder. Index it from Settings → Documents → *Manage files*.
- **Moving your data folder loses the figure images.** The app says so on each document, and re-running
  *Figure images* restores them.
- **A scan already in the library says only "broken"** on its page and "0 chunks" on its card.
- **Everything under *Known limits* for 0.6.0 still applies**, re-read against the code on
  2026-10-20: a cited passage is not yet marked on its page; a few pages hold the previous page's
  text; citation links are worked out once; a file moved outside the app loses the exclusions set
  on its old path; scanned PDFs are read only where an OCR engine happens to be installed.

## [0.6.0] — 2026-09-04

### Added

- **You can read a document beside its library entry.** Open any PDF in your library and its own
  pages appear in a pane next to it — the page as it was printed, not the text pulled out of it.
  Clicking a passage in **Chunks**, or *Show the page* on a citation in chat, opens the pane at the
  page that passage came from. The pane fits the whole page by default, and you can switch to full
  width, zoom in and out (Ctrl or Cmd with the scroll wheel), and drag the divider to give it more
  room; zooming asks for a sharper render rather than magnifying a blurry one. A document whose
  file has moved, or that lives on a drive that is not connected, says so and names the path
  instead of showing a broken pane; a format that has no pages says that too.
  ([ADR-050](docs/decisions/ADR-050-source-viewer-page-rendering.md))
- **A citation can show you where it came from, in place.** Clicking a source in an answer offers
  *In context*: the cited passage highlighted inside a window of the surrounding text, with how far
  through the document it sits. A passage that cannot be placed says so rather than guessing.
- **You can import from Zotero.** Point the app at a Zotero library and its attachments arrive in
  the same review sheet as any other addition — same duplicate check, same choice between copying
  a file in and referencing it where it is. Zotero's own titles, authors and years are kept and are
  not overwritten by what the app reads out of the PDF.
  ([ADR-049](docs/decisions/ADR-049-ingestion-adapters-and-external-metadata.md))
- **You can re-run one part of reading a document, instead of all of it.** Metadata, figures,
  references and text can each be redone on their own, for one document or a selection, and each
  says what it will cost before it runs — they differ by four orders of magnitude. Passes that only
  make sense across the whole library are named and declined rather than quietly missing.
  ([ADR-048](docs/decisions/ADR-048-per-part-re-ingest-scope.md))
- **The concept graph is back, and says how much of your library it covers.** It now states plainly
  that it covers, say, 30 of your 98 documents, and why — a document appears once it mentions one
  of the concepts on the graph. You can put a concept on the graph from **Manage keywords**, which
  previously needed a script the app does not ship, so a fresh install's graph stayed empty forever.
  ([ADR-018](docs/decisions/ADR-018-graph-vocabulary-scope.md))
- **You can add documents from inside the app.** Drop files or a folder onto the window, or use
  *Add documents…* in the app menu or above the Library. Before anything is copied or indexed you
  get a review sheet saying what will happen to each file — added, already in your library,
  unsupported format, or unreadable — with the exceptions sorted above the ordinary additions, so
  a long list cannot bury one. A dropped folder is read all the way down and the total is stated
  before you commit. Nothing is copied, registered or indexed until you confirm, and *Undo all* is
  offered immediately afterwards.
- **Your documents no longer have to live in Provenote's own folder.** Adding a file is now a
  choice between *copy it in*, where the app owns the copy, and *reference it where it is*, where
  the file stays yours: a referenced file is never moved, altered or deleted by the app, and
  removing it from your library removes only the app's record of it. When the folder holding it
  cannot be reached — an external drive, a share that is offline — the app says that location is
  unavailable rather than showing you a library full of missing documents.
  ([ADR-046](docs/decisions/ADR-046-added-documents-copy-or-reference.md))

### Changed

- **Improving how a document is read no longer disconnects everything attached to it.** A
  document's identity used to be the text extracted from it, so any extraction fix gave it a new
  identity and cut it loose from its figure descriptions, keywords, folder assignments and any
  metadata you had corrected by hand. Measured on a 97-document library before the fix: a single
  extractor change would have orphaned 4,123 rows, 19 of which nothing could regenerate. A
  document is now identified by the file it came from.
  ([ADR-047](docs/decisions/ADR-047-document-identity-survives-re-extraction.md))
- **A citation only becomes a link when the titles agree.** A reference used to be matched to a
  paper in your library on first-author surname and year alone, which on a collection holding
  several same-year papers by common surnames is not evidence: on the working library 13 of the 16
  stored links were wrong — one review of graph neural networks pointed at a paper on mouse
  whisker cortex. Matching now requires the titles to agree as well. On that same library the
  links went from 16 to 41, the 12 false ones dropped and the rest checked by hand; your own
  numbers will differ.
- **A title you correct shows up everywhere.** Editing a document's title fixed the Library list
  but not the document's own page, which still showed the extracted version — most visible on the
  OCR-derived titles that most need correcting.
- **EPUB files no longer read their own table of contents as body text**, and page furniture is
  dropped from EPUB as it already was from HTML.
- **Indexing can use more than one core, and you can say how many.** Off, light (the default,
  two), balanced or full — never the whole machine. It changes only how long indexing takes, never
  what it produces. On this machine two workers bought most of the achievable gain, and the curve
  flattens well before the core count; expect that to vary with your machine and your documents.

- **Benchmark numbers now say what produced them, and the app can tell you when two of them
  cannot be compared.** Every eval run records the corpus it searched, the model that wrote the
  answers, and the retrieval settings that were live; a new check reads that record and reports,
  per metric, whether two runs measured the same thing. This exists because a five-trial run in
  August looked like a 6% improvement and was a model swap — a number nobody could have caught by
  reading it. Published results carry the same record, so they can be checked against a later run
  without access to the machine that produced them. Documentation: [`evals/README.md`](evals/README.md).

- **Settings is a set of categories rather than one long scroll**, and the panel is wider on a
  wide window.
- **Native menus and dropdowns follow the app's theme.** The folder-scope dropdown in chat, and
  every other system control, used to be painted in your operating system's colours — a light menu
  over a dark app.

### Fixed

- **Figure images that had gone missing are back.** 723 of 881 figure crops on the working library
  could not be shown; they are re-rendered from the position already recorded, without re-detecting
  anything. Re-running the figure pass also used to discard descriptions that had been paid for —
  552 of them — and now carries them across.
- **Two indexing faults that lost text.** A cursor skipped past overlapping passages, leaving 30-40%
  of them unable to say where in the document they came from (now 100%), and a composed passage
  could record a position it did not occupy.
- **A short document is no longer reported as broken** simply for being short, and the app now names
  the tool that actually read each file instead of always naming the PDF reader.
- **A heading that ends in a colon is a lead-in, not a title** — so a paper whose first line reads
  *"Preprint of the paper:"* now takes the title underneath it.

### Known limits

- **A cited passage is located on the page, but not marked on it.** The pane opens at the right
  page; it does not yet highlight the passage within that page.
- **A page number can occasionally be one page early.** For a small number of pages (measured at
  0.2% across the library, concentrated in one scanned book) the text recorded for a page is
  actually the previous page's, so a jump lands one page before the passage.
- **Citation links are worked out when a document is first read, and are not revisited.** Adding
  the paper a reference points at will not turn that reference into a link on its own — the
  earlier document has to be read again. Refreshing them without re-reading anything is possible
  from the command line today; it is not yet a button.
- **Moving or renaming a file outside the app loses anything recorded against its old path.** The
  document itself survives: its content is recognised, so it is not read or embedded again, and its
  figures, keywords and any corrections you typed stay attached. But an exclusion you set is
  recorded against the path rather than the document, so it does not follow the file.
- **Scanned PDFs are only read if your system happens to have an OCR engine, and the installer
  does not include one.** A PDF that is pure page images — no selectable text — extracts to nothing
  and is marked *broken* in your library. But if a `tesseract` binary is on your PATH, the PDF
  reader finds it by itself and reads the pages instead. Nothing in the app asks for this or
  reports it: the same scan produced **0 characters on one date and 34,600 on another**, on the
  same machine, with nothing in the app changed — a `tesseract` install had appeared in between.
  Two machines running the same version can therefore build different libraries from the same file,
  and the extraction cache cannot see the difference, so the first result sticks. The installer
  ships no OCR, so a fresh install gets the 0-character behaviour. Deliberate recovery of scanned
  documents — opt-in, and marked so you can see which text came from OCR — is designed but not
  built ([ADR-039](docs/decisions/ADR-039-ocr-sidecar-for-scanned-pdfs.md)).
- **Everything under *Known limits* for 0.5.1 still applies, except the update check** — releases
  are now published for the tags, so it compares against the newest one rather than reporting that
  it cannot.

## [0.5.1] — 2026-08-14

### Added

- **Provenote can tell you when a newer version has been published** — and that is deliberately all
  it does. Settings → Updates shows what version you're running, checks GitHub for the latest
  release, and links you to it. It never downloads or installs anything: you decide what runs on
  your machine. Automatic checking is **off by default** and, when you turn it on, runs at most
  once a day; the **Check now** button works either way. Nothing about you or your documents is
  sent — the request asks for a version number and carries no query, title or identifier.
  ([ADR-044](docs/decisions/ADR-044-update-notification-not-delivery.md))

### Changed

- **Document keywords are about the document again.** Four causes fixed at once. Running headers
  and journal stamps used to dominate — one paper spent 11 of its 15 slots on *"Exp Brain Res.
  Author manuscript; available in PMC…"* — and another spent 9 on overlapping fragments of a
  single figure label. Bibliographies contributed author surnames and citation debris. And the
  tokeniser split on `.` and `/`, so `16p11.2` was stored as `16p11` and `GPT-3.5` as `GPT-3` —
  quietly renaming a genetic locus and a model. Across a 97-document library: overlapping
  fragments **27% → 0%** of slots, documents with no keywords at all **15 → 1**, citation
  fragments gone. Re-index from Settings to apply it to your own library.
- **Related papers are ranked, not scored.** The panel showed a similarity number that looked far
  more precise than it was — whole-document similarity puts every paper in a field within a few
  hundredths of every other. It now shows position (1st, 2nd, 3rd) and says why.
- **The contested / superseded chips are labelled experimental** wherever they appear, with the
  known limitation stated in Settings. They remain off by default.

### Removed

- **The Graph tab is hidden for now.** The concept graph and gap list are unchanged underneath and
  nothing was deleted — but the page is empty until the graph is built, and an empty page reads as
  a broken one. It returns once it has a home worth navigating to.

### Known limits

- **The update check needs published GitHub releases to see.** Until releases are cut for the
  tags, it honestly reports that it can't compare rather than claiming you're up to date.
- **Keywords describe a document; they don't group your library.** After the fix above they are
  accurate, but 97% still appear on exactly one document — useful for finding a paper, not for
  slicing a collection into topics.

## [0.5.0] — 2026-08-11

**Your library became somewhere to read, not just a list of what you own.** Opening a document
used to show metadata and little else. It now lays out as five ordered blocks — what the document
is, what it connects to, the passages as indexed, its figures, and its full bibliography — with a
jump-nav across the top. Alongside it, the chat history finally has a way to be tidied.

### Added

- **A document view in five blocks: Metadata, Connections, Chunks, Figures, References.** Each has
  a heading, an anchor, and a sticky jump-nav that stays put while the page scrolls. Opening a
  document **transfers no passage text at all** — the Chunks block is collapsed and unfetched until
  you ask for it, and the header reads a summary the library list already has. Detail payloads
  measure a median of 170 KB (worst case 1.85 MB, a 663-block book); on a 142-block paper the view
  is 924 DOM nodes collapsed and 3,908 expanded.
- **Passages are a scannable list, not a wall of text.** Parent blocks are collapsed to a marker, a
  preview line and a child count, with Expand-all / Collapse-all. Which document you left expanded
  is remembered per document for the session, so paging back and forth with the ← → arrows finds
  each one as you left it. Only the open flag is remembered — never the text.
- **Figures, extracted and readable.** A document's figures appear with their captions and open at
  full size. Each says whether the assistant can *retrieve* that figure, which is a different thing
  from showing it: turning a figure into something searchable needs a paid vision pass that is
  deliberately skipped when the caption already describes the image. Across the development library
  811 of 881 extracted figures carry an image region; the rest are captions whose image could not be
  located, and they say so rather than rendering blank.
- **The whole bibliography, with links to what you already own.** Every parsed reference is listed,
  including entries that matched nothing, capped at 200 with "showing N of M" — and the cap spends
  its budget on linked rows first, so a 346-reference paper cannot lose the one entry you can
  actually open.
- **Export your entire chat history as one markdown file**, and delete conversations in bulk.
  Settings → Chat history → Export all writes every conversation, not the 100 the sidebar shows: on
  the development history that is **184 conversations / 188 turns / 347 KB**, where an export
  inheriting the sidebar's cap would have silently dropped 84. Bulk delete is a soft delete applied
  in one transaction, and the same control restores it.

### Changed

- **A real environment variable now beats `.env`.** Setting a variable for one command — most
  importantly `LLM_PROVIDER=ollama` — used to be silently ignored because `.env` was loaded with
  override, so a run you had told to stay local could still bill the API.
- **The parent/child chunk sizes are now measured, and kept.** The 2026-06-06 sweep that once
  justified them was void: an environment bug meant all six arms indexed the same corpus, so it
  compared one configuration with itself six times. Re-swept twice — the public 10 on Claude Haiku
  and 97 documents / 35 questions on a local model. Nothing beats the default beyond its variance,
  so the lock holds, but the grid shows a real trade-off rather than a winner, and a smaller child
  chunk retrieves better on 45% fewer input tokens. Details and the experiment that would settle it:
  [`evals/README.md`](evals/README.md).
- **Full-page scans are no longer mistaken for figures**, and the figure pass can be cleared and
  re-run with `--force`.

### Known limits

- **Most reference links into your own library are withheld, deliberately.** The bibliography is
  shown in full, but a *link* from a reference to your copy is re-checked before it is offered, and
  only an exact DOI or an agreeing title survives. On the development library that is **4 links
  presented where 16 are stored** — the other 12 were wrong, pointing at unrelated papers. The
  matcher resolves on first-author surname and year with no title comparison, and it runs only when
  a document is first indexed, so it is frozen at whatever your library held that day. Showing four
  correct links beats showing sixteen of which twelve lie; repairing the matcher is next.
- **A scan with no text layer at all is still unreachable** — unchanged from 0.4.2, one document of
  97 here. OCR is designed and gated on measuring its quality first.
- **Local models still cite far less of what they write than a hosted one** — unchanged: 36%
  (`llama3.1:8b`) and 14% (`qwen2.5:7b`) of sentences against 81% for Claude Haiku, on the same
  prompt and retrieval over 27 questions.
- **Per-source "epistemic assessment" remains off by default** (since 0.4.1), so the source strip
  reads *assessment withheld* on every row. The stance pass behind it judges without seeing the
  document text; it is being rebuilt rather than quietly re-enabled.
- **Validated at ~100 documents.** The enrichment layer still has corpus-linear hot paths; don't
  bulk-ingest thousands before those land.

## [0.4.2] — 2026-08-07

**Documents that were in your library but unreachable are now searchable.** Some PDFs —
typically older scans that carry a text layer behind a page image — were being indexed
almost empty. They appeared in the Library and never in an answer. Three such papers in the
development library went from 1, 7 and 16 indexed passages to **61, 125 and 1,019**.

### Fixed

- **Scanned papers with a text layer are no longer indexed as blank.** The PDF reader treats
  a full-page image as a picture and never reaches the text behind it, so the document was
  stored with a handful of empty passages and could not be retrieved — while looking
  perfectly normal in the Library. It now falls back to the page's own text layer when the
  conversion loses it. On the development library this took retrieval from **28 of 35**
  benchmark questions finding their source document to **34 of 35**, and library health from
  93 healthy / 2 marginal / 2 broken to **96 healthy / 0 marginal / 1 broken**.
- **Improvements to document reading now reach libraries you have already indexed.** The
  extracted-text cache only noticed when a *file* changed, never when the *reader* improved —
  so every past reading fix was invisible to anyone who had already added their documents.
  It now also tracks which version of the reader produced each cached document. The first
  indexing run after an upgrade re-reads your documents, once; **Index** shows how many
  before it starts, and the app says why in its log.
- A high-severity advisory in a build-time dependency (postcss). It never affected the
  installed app, only the machine building it.

### Known limits

- **One kind of document is still unreachable: a scan with no text layer at all.** There is
  nothing to fall back to — the page is only an image. Recovering those needs OCR, which is
  designed but not built, and deliberately gated on measuring OCR quality first: text that is
  wrong is worse than text that is absent, because absence is honest while garbage is
  retrievable and citable. One document of 97 in the development library.
- **Re-reading a large library takes a while.** Extraction is the slow part of indexing —
  roughly a minute for a long book — and the run above is one-off, per improvement. Check the
  count before starting if your library is large.
- Local models still cite far less of what they write than a hosted one — unchanged, and
  stated in the app where you choose your answer engine.

## [0.4.1] — 2026-08-06

**The first release with a working installer, verified on a clean machine.** 0.4.0 shipped as
source only, because the bundled installer was still a June build of a much older app. This one
carries a freshly frozen backend, a real Windows installer that has been installed and driven
end-to-end on a machine with no Python and no toolchain, and it withdraws a feature that was
telling you something untrue.

### Added

- **A Windows installer that matches the code, and is proven to work.** The bundled backend was
  re-frozen from this release (it had been stuck at a 2026-06-24 build, pre-rename and
  pre-first-run-setup). **Installed on a clean, Python-free Windows machine and driven through a
  real question:** install 177 s → backend healthy in ~30 s → three PDFs indexed into 322 passages
  → a cited answer over ten sources in 14 s, entirely on a local model at no cost.
- **The answer engine tells you what choosing it costs.** The local (Ollama) option now states,
  where you pick it, that local models cite noticeably less of what they write: across 27 questions
  on a 97-document library — same prompt, same retrieval — `llama3.1:8b` carried inline citations on
  36% of its sentences and `qwen2.5:7b` on 14%, against 81% for Claude Haiku 4.5. Answers stay
  grounded either way; more claims simply show as *uncited*. Nothing is gated — it is your call,
  made with the number in front of you.

### Changed

- **Per-source "epistemic assessment" is withheld.** The chips that labelled each source
  *contested* / *corroborated* / *single-source*, and the answer-layer marker chips, are off by
  default. They were derived from a stance pass that is **judged without ever seeing the document
  text**, has no "neutral" option, and whose verdict changes with where a concept pair happens to
  land in a generated list. Measured: one document, identical inputs, position varied alone → four
  different verdicts, crossing the supporting/opposing line; 53.3% of assessed passages carried a
  marker. Nothing was deleted — `EPISTEMICS_MARKERS_ENABLED=true` opts back in — and the rebuild is
  planned. The rest of the source-evaluation strip (document year, relevance score, graph
  freshness) is unaffected and still shown.
- **Claims under an answer say what was actually checked.** A flagged claim used to read
  *unsupported*, which sounded like a verdict on whether it was true. It never was: the check is
  structural — does this sentence carry a citation that points at a real retrieved passage? So the
  labels now say that. A sentence with no citation reads **uncited**; one citing a source number
  that does not exist reads **unresolved citation**; *weakly grounded* is unchanged. This also ends
  a genuine contradiction — the reviewer's own "unsupported claims: 0" could appear directly above
  a list of claims labelled "unsupported", because the two meant different things. And when the
  assistant correctly says your sources do not cover something, that is now reported as uncited
  rather than as an accusation.
- **The relevance number is labelled.** Each source row carries a score that is *retrieval
  relevance* — how well that passage matches your question — and it was easy to read as a judgement
  of the source's quality. Nothing in this app scores source quality. The column now says so, and
  the same numbers are no longer printed twice on one answer.

### Fixed

- **Continuous integration was red on `main` since the 0.4.0 release commit.** The release bumped
  five version strings and missed `uv.lock`, which records the project's own version; both CI and
  the Docker image install with `--locked`, which fails rather than silently re-resolving. Every
  gate after dependency install — lint, types, tests, security — had been skipped since.
- **The Docker build could never have succeeded** — `.dockerignore` excluded `README.md`, which the
  Dockerfile copies and which the package build needs. (The image itself is still unbuilt on this
  machine; the fix is reasoned, not yet exercised.)
- **The installer could not read a single PDF.** The frozen backend bundled PyMuPDF's legacy import
  shim instead of the package that carries its data files, so every PDF failed instantly on a real
  install while working perfectly from source. Found only by installing on a clean machine — which
  is now part of the release routine rather than an afterthought.
- **Scrollbars, and an answer column that drew underneath its own scrollbar.** The app shipped no
  scrollbar styling at all, so every scrolling pane drew the raw operating-system bar against the
  reading surface. Separately, the answer column had no horizontal breathing room, so anything
  aligned to its right edge — the token count, the per-source relevance score — was rendered under
  the scrollbar and cut off.

### Known limits

- **Local models cite much less than a hosted one.** Measured above, and now stated in the app where
  you choose your answer engine. The answers remain grounded in your documents; more of their
  sentences simply carry no citation, and are marked accordingly.
- The `contested` saturation described above is diagnosed but not repaired; the concept graph's
  corroboration and gap detection are unaffected by it.
- **Scanned documents with no text layer stay unreachable.** A PDF that is images-only extracts to
  nothing and cannot be retrieved. On the development library this affects 4 documents of 97, and
  they account for *every* retrieval miss on the private evaluation set. Recovery by OCR is designed
  and planned, not built.

## [0.4.0] — 2026-08-01

**The release that makes the library size stop mattering.** Memory used to grow with your corpus —
about 2 MB per document on top of a ~2 GB floor, which put a practical ceiling around 5,000
documents on a 16 GB machine. It is now **flat**: the keyword index lives on disk, so a library of
100 documents and a library of 10,000 cost the same RAM. Getting there changed how retrieval ranks,
so the change was gated on measurement rather than asserted.

**This is a source release.** The installer bundled in this repository is still the June build and
does **not** carry any of this — build from source (see [`docs/QUICKSTART.md`](docs/QUICKSTART.md)).

### Added

- **Settings → Corpus.** What your library actually costs on this machine: documents, chunks, disk
  by artifact and per document, and which keyword index is serving — plus a **Rebuild** action for
  the keyword index (derived data, seconds here, no confirmation needed).
- **The app says when keyword search is unavailable.** If the keyword index cannot be built,
  answers still come back on meaning-based search alone, and the Corpus panel says so rather than
  degrading silently. Rebuild is the fix.

### Changed

- **Backend memory no longer grows with your library** — the keyword index moved from RAM to an
  on-disk SQLite/FTS5 database. Measured on a 97-document / 33,105-chunk corpus: **195 MB → 21 MB**
  of Python heap with no corpus resident, pipeline construction 4.53 s → 2.79 s, and ~57 ms off
  every turn.
- **Retrieval ranking changed** as a consequence — SQLite's BM25 is not the previous library's
  (different k1, no IDF floor). Measured on a 35-question set over the full corpus: **post-rerank
  recall is identical**, and where anything moved at all it moved in the new index's favour.
  Roughly a quarter of questions return a different mix of supporting sources at the same recall.
- **Faster launch, slower first question** — the reranker now loads on first use rather than at
  startup: about 4.4 s off launch, about 5 s onto the first question of a session.
- On an NVIDIA GPU, a query is about **3× faster** (907 ms → 296 ms) and re-embedding a corpus about
  8× faster.

### Fixed

- **Page markers no longer reach your answers.** `<!-- page:N -->` was leaking into the text the
  model reads and the excerpts you see — 10% of chunks and **49%** of the larger passages.
  **Existing installs need `ingest --rebuild` to clear it**; new installs are unaffected.
- **Document similarity was running on 37 of 96 documents.** A paging bug silently dropped
  everything after the first page. Related-document suggestions were correspondingly thin.
- Enrichment tools accept a document id, not just an internal hash — scoping a run to one document
  works, and is ~7× faster than the whole corpus.
- A scanned PDF with no extractable text no longer aborts an ingest run; it is recorded honestly as
  having no indexable content.
- The concept graph printed each document's authors twice.

### Removed

- The `DOC_SPARSE_INDEX` and `DOC_BM25_CACHE` environment switches. The old in-memory keyword index
  they selected is gone, so there is one retrieval path instead of two.

### Known limits

- **The "contested" label has saturated.** It fires when a single other document disputes a claim,
  so on a 97-document corpus **53% of assessed passages** carry it while under 4% read
  "corroborated". Treat the source-evaluation strip as a prompt to look, not as a verdict.
- **A PDF with no text layer is unreachable.** Two of 97 documents here; one holds zero chunks and
  can never be retrieved. Recovery by OCR is designed but not built.
- **Retrieval is not perfectly reproducible** — about 3% of questions return a different source
  ordering between identical runs, from tie-breaking in the reranker. Aggregate quality is stable.
- Validated at ~100 documents. Everything said about 1,000 or 10,000 is arithmetic from one corpus;
  no scale run has been performed, and the first ingest of a large library is now the slow part.
- Carried from 0.3.0: the in-app key is plaintext in the data home; small local models place
  documents into a taxonomy at 70–87% precision with near-meaningless self-reported confidence;
  tested primarily on Windows, with Linux CI.

## [0.3.0] — 2026-07-28

**The first release meant for someone other than its author.** 0.1.x/0.2.x were development
versions; the change that makes this one shippable is that setup no longer requires editing files or
reading the source.

### Added

- **First-run setup in the app** (ADR-034). `Settings → Getting started` shows what the install
  still needs — an answer engine, some documents — with the exact next action for each, and the chat
  screen carries the same checklist until both are done.
- **Bring your own key, in-app.** Paste an Anthropic API key in Settings. It is verified first with a
  free metadata call (no tokens, no charge), refused if the API rejects it, and stored on your
  machine in the data home. `Remove key` forgets it. A key in `.env` still wins and the panel says
  when it does, so the app and the CLI can never send different keys.
- **Honest Ollama detection.** The app probes the local server, lists the models it actually has, and
  distinguishes *not running* from *no models installed* — two states with different fixes. Picking a
  model applies to the next question, with no restart.
- **[`docs/QUICKSTART.md`](docs/QUICKSTART.md)** — the 10-minute first run for a new user, both
  provider paths, with a symptom/cause table.
- `library.count_documents()` — a `COUNT` for the setup view rather than materializing every
  document summary to discard it.

### Fixed

- **A key set at runtime could not have worked.** `pipeline.build_chat_model` resolved the API key
  through an import-time binding, so a key that arrived later was never sent. Every Anthropic call
  site (chat model, one-shot client, figure VLM, CLI cost guard) now resolves per construction.
- **The provider picker claimed Ollama was available on machines that had never installed it**
  (`provider_available("ollama")` was unconditionally true).
- **The empty chat screen named only half the problem** — it said "no documents indexed" whether or
  not a working provider existed.
- Four planning ADRs (030–033) had files but no rows in the decisions index.

### Changed

- The provider/model section in Settings is now the advanced form of the same switch, and no longer
  tells you to add a key to `.env`.
- `.env` is documented as optional for running the app, and required only for CLI/enrichment runs.

### Known limits (unchanged, and stated in the README)

- The in-app key is **plaintext in the data home** — weaker than an OS keychain, which ADR-034
  records as the upgrade path and why it was not taken in this release.
- Validated at ~100 documents; the enrichment layer has corpus-linear paths catalogued with a fix
  plan ([scale review](docs/REVIEW_2026-07-19_scale-robustness.md)).
- Small local models place documents into a taxonomy at 70–87% precision and their self-reported
  confidence carries almost no signal.
- Tested primarily on Windows, plus CI on Linux; macOS (MPS) paths work but are unbenchmarked.
