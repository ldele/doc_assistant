<!-- status: active · updated: 2026-12-30 (accepted and built) · class: append-only -->

# ADR-078 — A person's keywords are kept apart from the ones the app finds

- **Status:** accepted (2026-12-29, all seven points as recommended); built 2026-12-30
- **Date:** 2026-12-29
- **Deciders:** owner + Claude Code
- **Updates:** `GLOSSARY.md` (C-002), `docs/architecture.md`, `docs/features/FEATURE-020`
- **Builds on:** ADR-013 (what a person writes about a paper is kept beside what the app read), ADR-015 and
  ADR-054 (concepts and their forms), [ADR-058](ADR-058-a-model-proposes-each-documents-keywords-with-evidence.md)
  (proposed: a better way to find the app's words). ROADMAP 133.
  Drawing: [`keywords.md`](../wireframes/keywords.md), all four screens in the first version (the owner, 2026-12-29).
- **In one sentence:** a person can add words to a paper, or to several at once, and remove wrong ones; both are
  kept apart from the app's own list, so that finding the app's words again never undoes them.

**Decided**, each as recommended.

1. **Where your words are kept.** *Recommended:* in the table of labels a person puts on a paper. It exists, nothing uses
   it, and everything that rebuilds or merges papers already keeps it. The screen says *Keywords*, never *tags*.
2. **Where a removal is kept.** *Recommended:* in one new small table: the paper, the word, and the place it had, so
   *Put back* returns it there. The word leaves the app's list, and finding words again skips it.
3. **A removed word leaves a gap.** *Recommended:* a paper with 15 found words then shows 14. Filling the gap would put a new
   word there that nobody has looked at.
4. **Spelling.** *Recommended:* capitals and extra spaces make no difference, and the first spelling a person writes is
   shown everywhere: add *LSTM*, and the papers where the app found *lstm* are under it. *Transformer* and *transformers*
   stay two words; the suggestions while typing are there to avoid that.
5. **A word that is a form of a concept** (*Manage keywords*). *Recommended:* the page shows it as you wrote it, and the filter
   counts it under its concept, as it does today for the app's words.
6. **Several papers at once.** *Recommended:* adding only. Removing is done on each paper, where the word can be seen.
7. **What your words change.** *Recommended:* the paper's page, the tiles, the Library's search and filter, and the count of
   papers without keywords. Not answers, and not the graph: a word becomes a concept only in *Manage keywords*.

## In practice — *Attention Is All You Need*

The app found 15 words for it in the public demo library, among them *wsj* and *keys*. *Alignment* is not one of them, though
the app found it on *Neural Machine Translation by Jointly Learning to Align and Translate*.

1. On the first paper, the person presses *Edit keywords…*, removes *wsj*, and types *align*. The app offers *alignment, on 1
   other paper*; they take it.
2. *Filter by keyword* now lists *alignment* under *Yours*, with 2 papers. Before, it was hidden among the 394 words that
   are on one paper only.
3. The app's words are found again. *Alignment* stays, *wsj* stays away, and the rest of the app's row may change.

**Tried on a copy of that library, with today's storage, step 3 fails.** With the person's words put where the app keeps its own:

| After the app's words were found again | Kept beside the app's words | Kept as a label |
|---|---|---|
| *alignment*, added by the person | **gone** | kept |
| *wsj*, removed by the person | **back** | (point 2) |
| *LSTM*, added where the app has *lstm* elsewhere | kept, as a second word | (point 4) |

*Alignment* goes because the app notes who found a word once for the whole library, not for each paper. It is "the app's" since
the translation paper, so the person's link to it is cleared with the app's.

## Context

- **Almost no word is shared.** On the 28 public papers, 394 of the 407 words are on one paper. The app picks words that are
  rare in the library, so they describe one paper and group none. A person's word on several papers is what makes
  the filter useful.
- **Many are wrong** (KI-104), and the list moves when papers are added.
- **An installed app finds none.** The app's words come from a developer's script (`scripts/extract_keywords.py`), not from indexing
  or *Re-run…* (ROADMAP 109). In a library made by the installer, a person's words are the only ones. The block has to
  be useful with its second row missing, and it says *Found by the app*, not *Found at indexing* as first drawn.

## Options

1. **Your words in the label table, removals in a table of their own (recommended).** Two kinds of words, two places. The places
   that read keywords read both.
2. **One table of edits, and your words copied into the app's list.** Fewer places to change today. But the same fact is
   then kept twice, and every step that writes the app's list has to put yours back, or it does what the table above shows.
3. **Note who added a word on each paper's link.** It mends *alignment*, but a removal has no link left to be noted on.
4. **Leave it.** The app's words cannot be mended by hand, and an installed library has none.

## Decision

Option 1, with the seven points as recommended.

- `library/keyword_edits.py` holds the four actions: add to one or more papers, remove, put back, and make one of the app's words
  yours (an add; the word then shows once, under *Yours*).
- The comparison of spellings is done in Python. SQLite lowers unaccented letters only, so *Époque* and *époque* would differ.
- `knowledge/keywords.py` skips a paper's removed words when it writes.
- A paper's row sends its two lists apart. The filter, the tiles, the search, the summary, *Manage keywords*' counts
  and the `/doc` answer read yours first, then the app's.
- Suggestions come from the list the Library already holds, so typing asks the server nothing.
- The box above the Library's documents finds a person's words, beside titles and authors. It leaves the app's words to the
  filter, as before: too many of them are wrong. *Ctrl+K* finds both.

## Enforced by

- `tests/integration/library/test_keyword_edits.py`: the app's words found again with the table above all kept; a removal on two
  rows of one file that are merged; spelling, with accents; several papers, one of which has the word; a paper with no word from
  the app; a concept's count.
- `apps/desktop/src/lib/library/keywordEdits.test.ts`: what is offered while typing; the filter with *Yours* first, and a word
  that is a form of a concept.

## Consequences

- A library without a single word from the app gets useful keywords.
- Two lists have to be read together in six places. One function does it, so that no screen shows half.
- A better way of finding words (ADR-058) can replace the app's row without touching anyone's words.
- *Every instance of a word you chose* (ROADMAP 106) can start from *Yours*.
- Going back means dropping one table and no longer reading the other. Nothing the app read is changed.

## Confidence

- ✓ Today's storage loses an added word and brings back a removed one: run on a copy of the 28 public papers.
- ✓ The label table survives it, in the same run. It is empty in the demo library, and no code writes it.
- ⚠ That people will put the same word on several papers often enough to make the filter useful. Nobody has yet.
- ✓ With the build, the table above is all kept: run on a copy of the 28 public papers.
- ✓ At 10,000 papers, made up, with 15 words each: 6 ms for a letter typed, 23 ms to keep a word, and the list of papers takes as
  long as before.

**What would reverse it:** finding that people want the app's words fixed for them, not by hand; ADR-058 would then come first.
