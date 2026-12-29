<!-- status: active · updated: 2026-12-29 (accepted and built); 2026-12-29 (proposed) · class: append-only -->

# ADR-077 — The reader marks where a reference list is, and the app reads it from the page

- **Status:** accepted (2026-12-29, all seven points as recommended)
- **Date:** 2026-12-29 · **Built:** 2026-12-29 (`ingest/marked_list.py`, `library/reference_marks.py`,
  `screens/document-page/MarkList.svelte`)
- **Deciders:** owner + Claude Code
- **Updates:** `docs/specs/ingestion-record.md`, `docs/extraction-passes.md`, `GLOSSARY.md`
- **Builds on:** [ADR-043](ADR-043-received-content-is-preserved-verbatim.md) (what we received is
  never rewritten), ADR-047 (a document is its source file), ADR-048 (re-runs by part), ADR-050 (the
  source viewer). ROADMAP 104. Drawing: [`mark-the-reference-list.md`](../wireframes/mark-the-reference-list.md).
- **In one sentence:** when the app gets a paper's reference list wrong, a person shows it the first
  and the last entry on the page, and the app reads what is printed between them, now and after every
  later re-read.

**Decided** by the owner, 2026-12-29, each as recommended:

1. **What is read in the marked place.** *Recommended:* the words printed on the PDF's page, not the
   text the app stored for that page. The stored text is often what is broken.
2. **How the place is marked.** *Recommended:* two presses, on the first entry and on the last. The
   app shades what is between. Drawing boxes would mean one per column on every page.
3. **Columns.** *Recommended:* the app proposes 1, 2 or 3 and the person can change it, with the
   number of entries shown before anything is saved. A wrong number of columns ruins the reading,
   and it shows at once in the count.
4. **What is kept.** *Recommended:* the place, not the entries: the two pages and points, the number
   of columns, and the opening words of the two entries. A re-read reads the place again, so a better
   reader later gives a better list.
5. **When the file is replaced by another version.** *Recommended:* the mark is used only if both
   entries' opening words are still at their place. If not, the app uses its own list and says so in
   *Needs a look*. It never applies a mark to a place it cannot recognise.
6. **Which files.** *Recommended:* PDFs with a text layer first. A web page, an EPUB or a DOCX has no
   page to press on, and a scan has no words to read; the button says so.
7. **What the mark changes.** *Recommended:* the *References* list and its matches in the library.
   Passages, keywords and the graph stay as they are.

## In practice — one entry of 76

*Techno-economic and environmental assessment of next-generation battery-powered farming robots*
(Schlehuber et al., 2026, open access, V07 of the public PDF set) prints 76 numbered references in two
columns, from page 12 to page 14.

**Today** the *References* list shows 75, and its numbers go from 7 to 9. Two entries were run
together: *Gerten, D. & Kummu, M.*, printed as 8, is shown as 9, and the real entry 9, *Fischer, K.
et al. Progress towards sustainable agriculture hampered by siloed scientific discourses*, is hidden
inside it. No warning fires, and no button would help: *Re-run… › References* reads the same
stored text and loses the same entry.

**With this decision:**

1. In *References*, the person opens *Edit* and presses *Mark the list…*. *Source* opens beside it at page 12.
2. They press entry 1 on page 12, go to the last page, and press entry 76.
3. The app shades the list and says *76 entries, 1 to 76. 1 is new: 9. Fischer, K. et al.*
4. *Use this list* saves it. The block says *From the place you marked, pages 12 to 14*.

**With the wrong columns** the same paper gives 27 entries read as one column, and 67 as three, with
how many of the app's own entries would go, in amber. The person presses *2*, and sees 76. (The trial
script gave 2 and 51; the counts here are the built reader's.)

**What is stored** is one row: this paper, *reference list*, the two pages and points, 2 columns, and
the opening words of entries 1 and 76. **Undo** is *Use the app's own list*: the row goes and the 75
come back.

## Context

The reference reader works on the stored text. It is good: on the 50 public papers counted by hand it
recovers 2,612 of 2,616 entries (`evals/ingestion/references.md`). That set was also used to write its
rules, and it holds journal and arXiv papers only. On papers outside it, whole lists were lost or cut
to a few entries, in four ways:

- the list has no heading, or a heading the reader does not know;
- another section's heading was read into the middle of the list, and the reader stops there;
- the place is right but the entries are run together;
- the list is printed in narrow columns and was stored as a table, with entries of different columns
  mixed on one line.

The owner chose to mend the rules first (2026-12-29), and the second and third ways are now mostly
read, with *Reference List* known as a heading. What is left for a person is the list stored as a
table, a heading that names no list at all, a bad scan, and the odd lost entry, as in V07.

The 0.9.0 plan proposed that the person marks the span and *the parser re-reads that span*. **Tried on
such papers before the rules changed, that was not enough:** the first way was mended in part, the other
three were not. A list stored as a table still reads badly inside the right span.

### Measured: reading the page

A trial script read the words on the page, column by column, for the 28 public papers whose list is
numbered at the start of each entry. It counted up from 1. It is not the code to ship.

| Reading | Lists exactly right |
|---|---|
| Stored text, the reader in use | 27 of 28 (V07: 75 of 76) |
| The page, columns right | 27 of 28 (V12: 67 of 96) |
| The page, read as one column | 17 of 28 |

- **The page mends V07 and loses V12**, which the app reads whole today. Neither reading is always
  better, so the page is read only where a person asks, and the count is shown first.
- **The number of columns decides.** Read as one column, V07 gives 2 entries and V09 12 of 88.

**Limits.** Numbered lists only. An author-year list has no numbers to count, so its entries must be
told apart by how each first line is set. That was tried on a few papers and split some entries wrongly. It is the
first thing to measure in the build, on the public author-year lists.

### Measured: the reader that was built

`python -m evals.ingestion.measure marked-lists`, on the 50 public papers whose lists were counted by
hand, numbered and author-year. The marks are made from the first and the last entry of the list the
app already had, because nobody pressed 50 papers.

| Reading | Lists within tolerance | Entries |
|---|---|---|
| Stored text, the reader in use | 48 of 50 | 2,612 of 2,616 |
| The page, between the marks | 50 of 50 | 2,615 of 2,616 |

- **Author-year lists can be split from the page**: 15 of the 15 lists counted by eye are within 2.
  An entry is known by its first line at the column's edge, by the space above it, or by the author
  names it opens with, whichever gives the most entries that read like one.
- **A last entry with others below it.** Marked from the first entry to one a quarter, half or three
  quarters down, 144 of 146 readings are exactly the beginning of the whole list. The first version had
  8 of 150: it ended the list at the next blank space only. It was found by using the app, not by the
  measure, which then only marked whole lists.
- **Fitted.** The reader was written on this set. The presses are the app's, not a person's.

## Options

1. **Mark a span of the stored text.** The plan's form, and the smallest build. It leaves the broken
   text broken, and three of the four ways above stay lost.
2. **Mark the place on the page, and read the page (recommended).** It does not depend on how the text
   was stored, and the PDF does not change when the app's reading of it does, so the mark survives
   every re-read. It needs a second way to split a list, used only on marked places.
3. **Let the person type or paste the missing entries.** Works for any file and for one lost entry. For
   a list of 100 it is work nobody will do.
4. **Only improve the rules.** Best where it works, since nobody has to press anything, and several of
   the four ways were mended so on 2026-12-29. It goes on whatever is decided here. It cannot promise the next
   unusual paper, and gives the person nothing to do about it.

## Decision

Option 2, with points 1 to 7 above.

- One new table for corrections (`place_marks`): the document, the *kind* (`reference_list`), the place, the date. It
  is additive, and goes when its document is deleted.
- Indexing and *Re-run… › References* look for a mark first. They read the marked place, or the
  stored text when there is none.
- The source file, the stored text and the passages are not touched (ADR-043).
- The extraction record says that the list came from the person's mark.

**The seam.** The same row, with another *kind*, takes a figure or a table area on a page next, then a
person's notes on a place. Neither is decided here.

## Enforced by

- `tests/integration/library/test_reference_marks.py`: a marked list survives every re-run; a mark whose
  two entries are no longer at their place is not applied, and is reported; the stored text and the
  passages are byte-identical before and after a mark; a document that cannot be marked says why.
- `tests/unit/ingest/test_marked_list.py`: columns, lists without numbers, what follows a list, and an
  end marked in the middle of one.
- `tests/integration/api/test_api_reference_list.py`, and
  `apps/desktop/src/lib/library/marking.test.ts` for the words.
- V07's 76 entries: `evals.ingestion.measure marked-lists`, run by hand. The papers are not in the
  repository, so no test in CI reads them.

## Consequences

- A person can mend a list without waiting for a new version, and sees the result before it is saved.
- There are two ways to split a list. The second is kept small: it knows the list's place, so it needs
  no rule for finding one.
- A mark on a paper the rules later read well stays in force. *Use the app's own list* is the way back.
- Keywords and the graph find a list by the stored text. Where they miss it, they still count its
  names. Giving them the mark means mapping a place on the page to the stored text, a decision of
  its own.
- Evaluation runs start from a fresh library, so no mark reaches a measured result.

## Confidence

- ✓ The stored text is the wrong thing to read again: the same reader gave the same list inside the
  right span.
- ✓ Numbered lists read well from the page when the columns are right (27 of 28).
- ✓ Author-year lists read well from the page on the public set (15 of 15 within 2), on which the reader
  was also written.
- ⚠ That two presses are easy to get right: driven in the app by its builder only.
- ⚠ How often a person will use it. If the rules catch most of these papers first, it serves the rare
  ones.

**What would reverse it:** rules that leave
so few papers wrong that typing the missing entries (option 3) is less work.

## Amendment 2026-12-29 — no *Edit* menu

The way in of *In practice*, step 1, is a plain button: *Mark the list…* beside the *References* heading. The
*Edit* menu it was in was taken out after use ([the drawing](../wireframes/document-page-edit-and-sidebar.md),
revision 3). What is kept, and how the list is read, is unchanged.
