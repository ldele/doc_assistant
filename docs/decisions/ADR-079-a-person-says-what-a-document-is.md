<!-- status: active · updated: 2026-12-31 (accepted and built) · class: append-only -->

# ADR-079 — A person says what a document is; until then the app shows a sign, not a claim

- **Status:** accepted (2026-12-31, all six points as recommended); built the same day
- **Date:** 2026-12-31
- **Deciders:** owner + Claude Code
- **Updates:** `GLOSSARY.md` (*kind* of a document), `docs/architecture.md`, `docs/features/FEATURE-015`
- **Builds on:** ADR-013 (what a person writes about a paper is kept beside what the app read), ADR-049 (what Zotero says is recorded).
  ROADMAP 133. Drawing: [`document-kind.md`](../wireframes/document-kind.md).
- **In one sentence:** a document can be set as a paper, a book, a thesis, a report or other in *Edit metadata…*; what a
  person sets wins over Zotero, and Zotero over the app's guess from the length.

**Decided**, each as recommended.

1. **Which kinds.** *Recommended:* a fixed list: *Paper*, *Book* (a chapter too), *Thesis*, *Report*, *Other*, and *Not set*. It is called *Kind*,
   because *Types* in the sidebar already means PDF or EPUB. Kinds of your own are what keywords are for (ADR-078).
2. **What shows before you say.** *Recommended:* as today, the book's sign for an EPUB or more than 100 pages. The page then says
   *Not set. It has the book sign because it has 210 pages*. The app never writes *Book* on its own.
3. **Zotero.** *Recommended:* its type counts when you set nothing, and the page says *from Zotero*. Every import has recorded it since ADR-049,
   and nothing reads it.
4. **Where you set it.** *Recommended:* one document at a time, as a fourth field of *Edit metadata…*. Setting several at once can follow if
   people need it: most documents are papers and need nothing.
5. **The signs.** *Recommended:* three: a page, a filled book, a cap for a thesis. A report keeps the page. The kind in words is in the hover text and
   on the page.
6. **What a kind changes.** *Recommended:* the sign and the words, nothing else: no answer, no search. Listing only the books is the likely
   next step, once some kinds are set.

## In practice

1. A thesis of 210 pages is added. The sidebar shows the book's sign, and its page says why.
2. The person opens *Edit metadata…*, picks *Thesis* and saves. The sign is a cap in the sidebar, the list and the tiles, and the page says
   *Thesis (written by you)*.
3. The document is read again. The kind stays. *Not set* gives the sign back to the app, and so does *Reset to default…*.

| Document | The app's sign | What it is |
|---|---|---|
| *Attention Is All You Need* | page | a paper |
| *Frankenstein*, an EPUB | book | a book |
| *A Tutorial Introduction to the Minimum Description Length Principle*, 80 pages | page | not an article |
| a thesis of 210 pages | book | **a thesis** |

## Context

- **The length says *long*, not *book*.** A thesis and a long report get the book's sign too.
- **The text could say it.** Looking for *thesis submitted…* or *dissertation submitted…* on the first pages found the one
  thesis it was tried on, and nothing false. One thesis is not enough to trust the rule.
- **Three empty places wait for this:** `SourceFile.doc_type`, `ExtractionRecord.document_type`, and Zotero's
  `ExternalMetadata.item_type`, the only one ever filled.

## Options

1. **A field a person sets, with the length as a stand-in (recommended).** Right wherever somebody looked, and honest elsewhere.
2. **The app works it out,** from the text or with a model. No work for the person, but wrong now and then with nothing to correct it; a
   correction has to exist first anyway.
3. **Keywords.** *Thesis* as a keyword works today. It gives no sign, and mixes what a paper is with what it is about.
4. **Leave it.** The sign stays wrong on a thesis.

## Decision

Option 1, with the six points as recommended.

- One new column, `document_meta.kind_override`, beside the title, the authors and the year a person writes. It is added to an
  existing library the way earlier columns were, empty.
- `SourceFile.doc_type` stays unused: it belongs to the file, and what a person says belongs to the document.
- Zotero's types are read, never copied: *journalArticle*, *conferencePaper* and *preprint* are papers; *book* and *bookSection*, books;
  *thesis*; *report*; any other is *Other*. An attachment without an entry of its own says nothing.
- The kind joins the list of what a person typed, so it is carried over when two rows of one file are merged, and keeps a document whose
  file is gone. A marked reference list had been left off that list.

## Enforced by

- `tests/integration/library/test_document_kind.py`: yours over Zotero's, and none when nobody said; *Not set* and *Reset*; each Zotero
  type, and one that is not known.
- `tests/integration/ingest/test_reingest_parts.py` for a re-run, `tests/unit/ingest/test_cleanup_keeps_reextracted.py` for a merge and a
  file that is gone, `tests/integration/db/test_migrations.py` for a library from before the column.
- `apps/desktop/src/lib/library/library.test.ts`: the sign for each kind, and that a guess is never put in words.

## Consequences

- A wrong sign can be corrected in one place.
- One more field in *Edit metadata…*, that most people will leave alone.
- Filtering by kind, and exporting it with a citation, become possible.
- Going back means no longer reading one column.

## Confidence

- ✓ The three signs can be told apart at 14 px, light and dark; a clipboard for a report cannot be told from the page.
- ✓ What a person sets survives a re-run, a merge and an older library's upgrade, with tests.
- ✓ At 10,000 papers, made up, all with a Zotero record, the list takes 160 ms, and 100 ms without any.
- ⚠ Zotero's types follow its documented names. No real Zotero library has been read yet (ADR-049).
- ⚠ 100 pages is a round number, not a measured one.

**What would reverse it:** people wanting kinds of their own, or a rule from the text proving right on many theses and books.
