<!-- status: active · updated: 2026-11-28 (accepted, recorded as bounded; proposed, built and measured the same day for 0.9.0 session 4) · class: append-only -->

# ADR-069 — The reranker reads a passage with its document's running lines

- **Status:** accepted, recorded as bounded (owner, 2026-11-28: "Keep it, record bounded"), all
  three points: kept for questions by name, not claimed as a measured win. Proposed, built and
  measured by Claude Code the same day for 0.9.0 session 4.
- **Date:** 2026-11-28
- **Deciders:** owner + Claude Code
- **Builds on:** [ADR-068](ADR-068-what-the-reader-leaves-out-of-a-passage-is-recorded.md) (running
  headers and footers leave the passages for a recorded sidecar; this ADR answers what that cost
  the reranker).
- **In one sentence:** a running header was page furniture in the passage, but it was often the
  only place a passage named its document or its author, so a question by name lost that document
  at the rerank once ADR-068 took the line out; the cross-encoder now scores each passage with its
  document's recorded running lines in front, and nothing else changes.

**To decide** (each with a recommendation):

1. **What the reranker reads.** *Recommended:* `running lines · joined` + a blank line + the
   passage, for a PDF with recorded running lines; the passage alone for every other document,
   exactly as before. The passage text, both retrieval arms (keyword and vector) and what an answer
   quotes stay as ADR-068 reads them.
2. **Where the lines come from.** *Recommended:* the `.reading.json` sidecar ADR-068 already writes,
   looked up by the candidate's `doc_hash` once per document per process. No re-index, no new
   column, and no new text in the chunk store.
3. **Not now: the title and authors from metadata.** They would help the same questions for every
   format, but stored metadata is wrong often enough (a lecture whose *authors* field holds its
   venue and date) that it needs its own experiment, after the metadata work of release 0.9.0.

## What it does to real pages (the 18 public papers of the demo corpus)

`mpnn_gilmer_2017` prints its own title, *Neural Message Passing for Quantum Chemistry*, at the
top of all 14 pages. Before ADR-068 every passage carried it; since ADR-068 only page 1's do (the
record lists the other 13), so a passage from page 6 about the message function no longer says
which paper it is from. With this ADR the cross-encoder reads the line as the record holds it,
bold markers included:

> `**Neural Message Passing for Quantum Chemistry**`
>
> *(the page-6 passage, unchanged)*

The attention paper's *Published as a conference paper at ICLR 2015* comes back the same way:
it carries the venue and year, which a question may name. The passage the answer quotes is the
page-6 text alone in both cases.

## Context

ADR-068 point 3 takes a line out of the passages when it opens or closes at least a fifth of a
document's pages and at least three. Its before-and-after eval on the private set held the answer
scores but lost recall at the rerank, and only there: the candidates before the rerank were the
same documents. Every case that lost its document named an author, and that author's name was in
the document's running header and almost nowhere in its body, as one expects of a text written by
the person it is asked about. The figures are in the local session-4 review, not here (the private
library stays out of public files).

## Options

1. **Keep ADR-068 as built and record the loss.** Honest, but a question by author is ordinary in
   a research library, and it is the one that got worse.
2. **Put the running lines back in the passages.** Undoes ADR-068 point 3 and its reason: the
   repeated line inflates every passage of the document on a match against it, and the model reads
   it as prose.
3. **Give the reranker the running lines (chosen).** Restores the only signal that was lost, at the
   one stage that lost it, from a record the reading already keeps.
4. **Give the reranker the title and authors from metadata.** Wider and probably better in the end,
   but it adds a signal no run has measured and inherits every metadata error (point 3 above).

## Consequences

- The cross-encoder input grows by one short line for PDFs with running lines; the 512-token
  window it truncates at loses that much of the longest passages' tails.
- A document indexed before 0.9.0 has no sidecar and is scored as before, until it is re-read
  (which the 0.9.0 upgrade does for every PDF).
- One library query per distinct document per process, memoised.
- Not in the extraction fingerprint: it changes how passages are scored, not how they are read, so
  it re-reads nothing.

## Confidence

**Low, and bounded.** Measured on the private set only, 5 runs per arm, local answer model;
retrieval is deterministic there, so each difference is whole cases, not noise between runs. The
cases ADR-068 lost by name come back, ranked higher than before ADR-068. Some cases that name no
one move the other way, by one rank or out of the top 10: prefixing text to a cross-encoder input
moves its scores in ways a rule cannot predict, and long lines (a preprint server's licence
notice, a journal's volume line) are most of what it reads for some documents. Net, against
ADR-068 alone: recall at 10 a little up, rank (MRR) flat; neither ADR-068 alone nor with this
matches recall before ADR-068. Not a measured win; per-case figures in the local session-4 review.
Not tuned further: a filter on which lines to keep, chosen on a set this small, would fit the set.
