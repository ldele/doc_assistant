<!-- status: active · updated: 2026-12-24 (proposed) · class: append-only -->

# ADR-016 — The details of a document a person can correct

- **Status:** proposed (2026-12-24, nothing built)
- **Date:** 2026-12-24
- **Deciders:** owner + Claude Code
- **Number:** reserved for this subject when it was first raised, and left without a file until now.
- **Builds on:** [ADR-013](ADR-013-document-metadata-editing.md) (what a person writes is kept
  apart and wins), [ADR-049](ADR-049-ingestion-adapters-and-external-metadata.md) (what a reference manager said is kept
  too), [ADR-044](ADR-044-update-notification-not-delivery.md) (the rules for anything the app sends out).
- **In one sentence:** a person can see and correct a document's DOI, journal or venue, link and
  type by hand, with no network; reading them from the file comes second, and asking a server comes
  last, if at all.

**To decide:**

1. **Which fields first.** *Recommended:* four: DOI, *Published in* (journal, conference or
   publisher), link, and type. Volume, issue and pages come with a full citation export, not before.
2. **What an emptied field means.** *Recommended:* for the four new fields, *there is none, and do
   not fill it again*. *Reset* brings back what the app found. Today an emptied title goes back to
   what the app found, and stays so.
3. **Which types.** *Recommended:* a menu of nine: journal article, conference paper, preprint,
   book, chapter, thesis, report, web page, other. No free text.
4. **Should the app read them from the file.** *Recommended:* yes, as a second step: DOI, link and
   type, which are right when found. The journal's name too, but only shown as *found in the file*.
5. **Should the app ask a server.** *Recommended:* not now. If later: one document at a time, only
   when the person presses the button, only by DOI, and never by title.
6. **Where a correction counts.** *Recommended:* everywhere the app uses the value. Today the
   citation export and the matching of references to documents ignore what the person wrote, title,
   authors and year included.

## Worked example: one paper, three ways

*ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*, by
Khattab and Zaharia. The PDF is the arXiv copy. Its first page also prints the conference and a DOI.

| | Shown today | By hand (step 1) | From the file (step 2) | From a server, by DOI (step 3) |
|---|---|---|---|---|
| DOI | read, `10.1145/3397271.3401075`, but **the document page does not show it** | shown, can be changed | the same | is what is sent |
| Published in | nothing | the person types *SIGIR 2020* | *Proceedings of the 43rd International ACM SIGIR Conference on Research*, cut where the line ends | the full name of the proceedings |
| Link | nothing | made from the DOI: `https://doi.org/10.1145/3397271.3401075` | the same, and `arxiv.org/abs/2004.12832` from the stamp in the margin | the same |
| Type | nothing | *conference paper*, from the menu | *preprint*, from the stamp: a person would change it | *conference paper* |
| Leaves the computer | nothing | nothing | nothing | the DOI |

And one that shows why not by title. *Deep Residual Learning for Image Recognition* prints no DOI, so
only its title could be sent. The server's first answer is a paper about recognising butterflies. The
second is a survey with nearly the same name, in a journal. The right one is third. An app that takes
the first answer writes a wrong journal, and it looks right.

## Context

Title, authors and year can be corrected since ADR-013, and *Edit metadata…* is always on the
document page. Nothing else can. The DOI is read and stored. Only an answer in the chat about
the document shows it.

This was first raised with a claim: *text gives almost nothing, a server wins on every field*. It
was made with an older reader. It was checked again on 58 public documents: the 28
papers of the test library, 24 other papers (18 from journals, 6 from arXiv), and 6 others (two Word
files, one OpenDocument, two books, one web page). Each was compared by hand with its first page.

### What the first page prints

| | 28 papers of the test library | 18 journal papers | 6 arXiv papers | 6 others |
|---|---:|---:|---:|---:|
| Journal, conference or publisher | 10 | 18 | 1 | 1 |
| DOI of the published version | 2 | 18 | 0 | 0 |
| arXiv number, in the margin | 28 | 0 | 6 | 0 |
| Type in words (*Research Article*) | 0 | 15 | 0 | 0 |
| A link to its own page | from the number | from the DOI | from the number | 2 |

So the claim is **wrong for journal papers and for arXiv papers, and right for the rest**. Most of
the test library is arXiv papers whose journal is printed nowhere, which is why text looked poor.

### What a simple reader gets from the PDF's first page

A trial, 52 PDFs, not in the app. Its rules were written with the first two groups open and the
pages of the third had been seen too, so these are the best case, not a forecast.

| | Printed | Read | Wrong | Missed |
|---|---:|---:|---:|---:|
| DOI | 20 | 20 | 0 | 0 |
| arXiv number | 34 | 34 | 0 | 0 |
| Type in words | 15 | 15 | 0 | 0 |
| Journal or conference | 29 | 21 | 0, three cut short | 8 |

- Zero wrong in 20 DOIs still allows up to 17% wrong (95% interval).
- **The arXiv number must come from the PDF, not from the app's text.** It is printed sideways, and
  the app's reader drops it: it is in the stored text of 0 of the 28.
- **Two traps.** *Under review as a conference paper at ICLR 2015* is not a publication. *MNRAS 000*
  is a line of a template.

### What a server gives

Crossref, asked for the public papers only, with no name or address in the request.

| Asked with | Papers | Right | Wrong or none |
|---|---:|---:|---|
| the printed DOI | 20 | 20 | none: journal, publisher, type and year all agree with the page |
| an arXiv DOI | 2 | 0 | not registered there |
| the title, papers with no journal page | 34 | 11 have the work among the first answers | in 4 of the 11 it is not the first; for the other 23 every answer is another work |

By DOI it repeats what the page prints, in cleaner words. What it adds is the venue of a preprint
that was published later, and only by title, which is where it goes wrong.

## Options

1. **By hand only.** Four more fields in the store that ADR-013 made, shown and editable. No network.
2. **By hand, then read from the file.** Option 1, and later a pass that fills blanks.
3. **Ask a server for everything.** Fast to fill, and what most people expect of a reference manager.
   Every title in the library leaves the computer, and for most of these preprints the first answer
   is another work.
4. **Nothing, and import from a reference manager.** ADR-049 already brings in DOI and type for
   people who have one. It does not help the others, and it does not let anyone correct a mistake.

## Decision

Option 2, built in steps. Each step is useful without the next.

**Step 1, the smallest first build. No network, no re-run.**

- Four columns are added to the table that holds what a person wrote. An empty text means *none, on
  purpose*; no value means *not edited*.
- *Edit metadata…* gets the four fields, each with *(written by you)* and *Reset*, as the first three
  have. The document page shows them when they hold something.
- The link is made from the DOI when no link is written, so it is not asked twice. The list of
  references already makes links this way.
- The order of trust stays: the person, then the reference manager, then the file.
- The citation export uses the same values as the screen, and the type decides its entry. The
  matching of references uses them too, from the next time it runs.
- **Re-run at 10,000 documents: none.** Columns are added when the app opens.

**Step 2, read from the file.** A pass that fills blanks and nothing else, never what a person wrote.

- **For new documents:** at indexing, with the title and the year.
- **At 10,000 documents:** about 3 minutes. One minute for what the stored text gives (7 ms each,
  first run), and under two for the first page of each PDF (10 ms each). Both were timed here, on 28
  and 52 documents on a fast local disk; a slow or network disk takes longer. Nothing is indexed again.
- A PDF that has moved gets no arXiv number, and the pass says how many.

**Step 3, a server, only if step 2 leaves enough blank to be worth it.** It would follow ADR-044: off
until the person turns it on, the app says what is sent and to whom, an unreachable server is
*unknown* and not *none*. It sends one DOI, for one document, on a press, and shows the answer beside
the present value for the person to accept. At one request a second, 10,000 documents would take
about 3 hours, one more reason not to do it for a whole library.

### What sends something, and what does not

| | Sent | To |
|---|---|---|
| Seeing and correcting any field | nothing | |
| Reading from the file | nothing | |
| Opening the link | what a browser sends | the site, when the person clicks |
| Step 3, by DOI | the DOI, so that this computer reads this paper | Crossref |
| By title (not proposed) | the title, also of papers not yet public | Crossref |

### What an old library gets

- **On opening, step 1:** the DOIs already read become visible, with their links. Every field can be
  corrected. Documents that came from a reference manager show the DOI and type it gave.
- **Nothing is filled or changed on its own.** Step 2 runs when the person asks for it.
- What the person wrote earlier is untouched.

## Consequences

- One more place a wrong value can be put right without indexing again.
- Seven fields in one form is the most it should hold. Volume, issue, pages, abstract and ISBN stay
  out until the citation export needs them.
- *Emptied* means two things in one form, for the old three fields and the new four. The year cannot
  be marked *none* without one more column. That is left as it is until someone asks.
- The nine types must be mapped to a reference manager's list (ADR-049) and to the export's.
- A preprint and its published version share one record: one DOI, one link. The person chooses which.
- The full check of a reference against the outside world is another subject (ADR-032). If step 3 is
  built, both use the same way out.
