<!-- status: active · updated: 2026-12-07 (rebuilt in seven sections; the retrieval probe and the long-table cases moved into the repository, re-run at 73a9e41 on a fresh scratch home); 2026-12-07 (created: the section moved verbatim from evals/README.md) · class: living -->

# Passages — how a document is cut

Once a document is text, it is cut into passages that are embedded and searched. Does a question
still find the passage that holds its answer? Measured by retrieval alone, on 52 public PDFs and
two public DOCX reports with wide tables.

## How it is read

The chunker (`ingest/chunking.build_parent_child_chunks`) cuts the cached markdown twice, with no
model:

- **Parents**, what the answer reads: pieces of at most `PARENT_CHUNK_SIZE` (2,000 characters,
  200 of overlap), split at a heading, then a paragraph, line or sentence end. Retrieval returns
  parents.
- **Embedded pieces**, what is searched: each parent cut again into pieces of
  `CHILD_CHUNK_SIZE` (400, overlap 50). Each piece is embedded and indexed for keyword search;
  a match on a piece returns its parent.
- **Tables.** A framed table stays with its caption in one parent when it fits. A longer one is
  cut into groups of whole rows, each repeating the caption, the header row and its separator
  (ADR-072). A single row longer than a parent is kept whole, so that group runs over the size.
  Each embedded piece cut from a table's rows carries the caption (its first 300 characters) and
  the header row in front, so a piece of numbers is still named (ADR-072, point 5).
- **Page markers** are taken out of what is embedded and read; each passage keeps its page and
  its span in the cached text, which the source viewer opens at.

The sizes are locked settings: they change only through an eval-harness experiment.

## How it is measured

**The set.** The 52 PDFs of the PDF set and the two DOCX reports with wide tables of the
text-formats set (NPOS's data-stewardship report, FAIR's life-sciences data steward report),
indexed by the app itself into a new scratch data home (`index-home --wide-docx`).

**The cases**, 28, each a question with the strings its answer must hold and the document it
must cite:

- **Long tables** ([`truth/passages/long-tables.yaml`](truth/passages/long-tables.yaml)), 9
  questions asking for a value in a long table's later rows: two in V09, one each in U08, V10 and
  U10, NPOS's glossary, and three FAIR profiles (which need the profile named in the header).
  Written for ADR-072, from the PDF and DOCX, not from the chunker's output.
- **The control**, the 18 public cases (`tests/eval/cases.public.yaml`) and the one table case
  (`cases.tables.yaml`): a change to cutting must not move them.

**The scores** (`measure/passages.py`). Each question goes through the app's own retrieval
(hybrid keyword and vector search, then the cross-encoder rerank, top `TOP_K` = 10 passages,
query expansion off). No answer model runs, so a run makes no model call and gives the same
result each time on one machine.

| Score | What counts |
|---|---|
| value in the prompt | every expected string is in the 10 passages the answer would receive (case ignored, as the harness's `contains_all`) |
| at rank 1 | the first passage holds every expected string on its own |
| source found | an expected document is among the 10 (the harness's file-name rule) |
| longest passage | the longest passage returned to any case, and the longest the chunker makes from the home's cached text (a parent, or an embedded piece with its caption and header) |

## Results

**At `73a9e41`, 2026-12-07**, one fresh index of the 52 PDFs and the two DOCX (about 19 minutes),
one run (28 cases in about 20 seconds):

| Cases | Value in the prompt | At rank 1 | Source found |
|---|---|---|---|
| Long tables (9) | **7** | **4** | 9 |
| Public and table control (19) | 17 | 12 | 19 |

Longest passage returned to a case: 2,849 characters (a FAIR row). Longest the chunker makes:
3,335, also FAIR; the 11 passages over 2,000 of the home's 3,295 are all FAIR rows, each a single
table row longer than a passage (kept whole by rule). The longest embedded piece is 1,712
characters (a table piece in SPECTER2 with its caption and header in front).

The two long-table misses are about how those tables are read, not how they are cut: U10's
notation table (the symbol's definition is not found) and NPOS's glossary (the expansion of
*ZonMw* is not found). The three FAIR cases come back at ranks 2, 6 and 2. On the control, two
values are not in the prompt (*token* for ColBERT, *h(x)* for ResNet) and two are in it but spread
over more than one passage.

**How it got here** (ADR-072, 2026-12-07). Three homes indexed from the same documents, the
same cases, differing only in how tables are cut:

| | Long tables: value in the prompt | at rank 1 | Longest passage returned | Control (19) |
|---|---|---|---|---|
| Whole tables (`a5a1152`) | 5 of 9 | 0 | 9,711 | 17 values, 11 at rank 1 |
| Row groups (`2efd80c`) | **1 of 9** | 0 | 1,995 | 17, 11 at rank 1 |
| Row groups, caption and header on each piece | **7 of 9** | 4 | 2,849 | 17, 12 at rank 1 |

Row groups alone lost four values the whole tables had found: a 400-character piece of rows with
no caption and no column names no longer matched a question naming the table. With the caption
and header in front of each piece, those four come back at rank 1. This run, from the
repository's probe and cases on a fourth fresh index, reproduces the last row exactly.

**At the answer level** (ADR-072, Ollama `llama3.1:8b`, three trials, whole tables against the
last row, paired bootstrap over cases): long-table values in the answer 0.33 → 0.43, interval
[−0.09, +0.26]; citation coverage 0.61 → 0.86, [−0.01, +0.51]; the 19 other cases did not move.
Indicative: nine cases and a small model, and the gain is not shown at the answer level.

## Limitations

**Of the cutting**, by what the scores show:

- **A table row longer than a passage is kept whole**, so on FAIR's profile tables (paragraph
  cells) 11 passages run to 3,335 characters, and the answer receives more than a passage's
  worth for one row.
- **A value spread over two passages** is found, but no single passage holds it (two control
  cases): the answer must join them.
- **Prose is cut by size, not by sense.** Outside tables, a parent ends at the last heading,
  paragraph or sentence end that fits; a definition and its use can land in two passages.
- **Tables that are read wrong stay wrong**: U10's notation table and NPOS's glossary miss in
  every version, a reading fault the cutting cannot mend.

**Of the measure:**

- **Retrieval only.** The answer level was measured once, for ADR-072, and did not show the gain;
  this probe scores what reaches the prompt, not what the answer does with it.
- **Nine long-table cases**, written while the change was designed: small and fitted. The control
  is the 19 public cases, none written about cutting.
- **One machine.** The cross-encoder can break a tie differently elsewhere, so a rank can move by
  one with no change to the cutting.
- **An index per arm.** Comparing two ways of cutting needs a fresh index for each (about 19
  minutes), since the chunker runs inside indexing.

## What could improve

- **Over-long rows**: write a row longer than a passage as labelled cells (*Column: text*) and cut
  it as prose (ADR-072 point 2's alternative), measured here on FAIR.
- **Cases about prose**: questions whose answer straddles a passage end in running text, to
  measure what the size and overlap cost outside tables.
- **A cheaper arm**: rebuild only the chunks and the index from a home's cached text, without
  reading the documents again, so an arm costs minutes, not an index.

## Next steps

1. Cases for prose cuts on the public papers (a definition and its use in two paragraphs), in a
   file of their own under `truth/passages/`.
2. Labelled cells for over-long rows, measured on FAIR against this run.
3. Re-index only the chunks from cached text, to make a cutting arm cheap.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch pdf                                     # the 52 PDFs
uv run python -m evals.ingestion.measure fetch text-formats                            # the two DOCX among them
uv run python -m evals.ingestion.measure index-home local/homes/eval-<commit> --wide-docx  # about 19 minutes
uv run python -m evals.ingestion.measure passages local/homes/eval-<commit> <label>
uv run python -m evals.ingestion.measure passages local/homes/eval-<commit> <label> --compare <earlier label>
```

The probe reads the home in a child process with `DOC_DATA_DIR` set to it (never the repository's
`data/`), query expansion off and no answer model, so a run makes no model call. It writes each
case's judgement and the missing strings to `<corpus>/outputs/passages-<label>.json`.

**What a comparison costs.** The chunker runs inside indexing, so each way of cutting needs its
own home: one index per arm, about 19 minutes each. To measure an earlier commit, check it out in
a worktree and run `index-home` from there (it puts that checkout's `src` first on the path), then
run `passages` from this checkout on both homes. `index-home --quick --wide-docx` indexes 12
papers and the two DOCX in a few minutes. It holds the documents of 5 long-table cases (U10, NPOS,
the three FAIR) but not V09, V10 or U08, nor most control papers: it checks that the probe runs,
and its figures compare with nothing above.
