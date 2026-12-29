<!-- status: active · updated: 2026-12-29 (lists marked by a person); 2026-12-07 (PDF text measured against the publishers' XML); 2026-12-07 (passages runnable on a home with the two wide DOCX); 2026-12-07 (references and warnings runnable on a scratch home, `index-home`); 2026-12-07 (PDF tables and figures runnable; the PDF manifest and fetch); 2026-12-07 (created: one report per ingestion category, the scorers and truth moved in from the local EDA folder) · class: living -->

# Ingestion — what indexing keeps of a document

When a document is indexed, Provenote reads it to text (markdown), finds its tables, figures,
captions and references, fills its metadata, raises warnings about what looks wrong, and cuts it
into passages. Each of those steps can lose or invent something. The reports here measure each
step against truth written by hand **before** the step's output was read, on public documents
anyone can fetch. The numbers are reproducible and indicative: small sets, chosen by rule, not a
benchmark of document readers in general.

## The reports

Every report has the same seven sections: *How it is read* · *How it is measured* · *Results* ·
*Limitations* · *What could improve* · *Next steps* · *Re-run*.

| Category | Report | Set | Truth | State |
|---|---|---|---|---|
| HTML, EPUB, DOCX, ODT | [text-formats.md](text-formats.md) | 32 files | hand notes | measured, runnable |
| PDF tables | [pdf-tables.md](pdf-tables.md) | 24 papers + 27 eval pages | hand counts per page, 15 cell grids, publisher XML (18) | measured, runnable |
| PDF figures and captions | [pdf-figures.md](pdf-figures.md) | 18 journal papers | publisher XML | measured, runnable |
| References | [references.md](references.md) | 50 papers | hand counts, Crossref (6) | measured, runnable on a home |
| Metadata and warnings | [metadata-and-warnings.md](metadata-and-warnings.md) | 52 papers | hand counts, OpenAlex, publisher XML | measured, runnable on a home |
| Passages | [passages.md](passages.md) | 52 papers + 2 DOCX | 9 long-table cases, 19 control cases | measured, runnable on a home |
| PDF text and reading order | [pdf-text.md](pdf-text.md) | 18 journal papers | publisher XML | measured, runnable on a home; arXiv papers untruthed |

`python -m evals.ingestion.measure list` prints the same, with which categories already run.

## The sets

- **The PDF set: 52 public papers.** The 28 arXiv papers of the public eval and demo collections
  ([`tests/eval/corpus_manifest.yaml`](../../tests/eval/corpus_manifest.yaml)), and 24 recent
  open-access papers (18 journal, 6 arXiv) chosen by a fixed rule and truthed before any table
  finder ran on them ([`corpus/pdf-unseen.yaml`](corpus/pdf-unseen.yaml), with the Europe PMC
  id of each journal paper's XML). Nine are from Springer Nature, whose site refuses scripts:
  they are saved by hand.
- **The text-format set: 32 files** ([`corpus/text-formats.yaml`](corpus/text-formats.yaml)):
  8 HTML pages, 6 EPUB books, 12 DOCX and 6 ODT documents, each with its source, licence and
  SHA-256. Ten more are listed as *pending*: their publishers refuse scripts, so they are saved
  by hand.

Each set has a **quick subset**, chosen so that every failure kind the full set shows appears at
least once, smallest file first, for checks that cost per word (indexing a fresh data home, an
app check, reading outputs by eye).

## Running a measure

The documents are never in the repository. Fetch a set by manifest into the corpus folder
(`local/public-corpus/` by default, gitignored; `--corpus DIR` or `PV_EVAL_CORPUS` to change it),
then run the category:

```bash
uv run python -m evals.ingestion.measure fetch text-formats            # fetch, checking each SHA-256
uv run python -m evals.ingestion.measure fetch text-formats --verify-only
uv run python -m evals.ingestion.measure text-formats --quick          # 14 files, a few seconds
uv run python -m evals.ingestion.measure text-formats my-label         # all 32, about 11 seconds
uv run python -m evals.ingestion.measure fetch pdf                     # the 52 PDFs
uv run python -m evals.ingestion.measure fetch jats                    # the 18 publishers' XML
uv run python -m evals.ingestion.measure pdf-tables --quick            # 8 papers, about 9 seconds
uv run python -m evals.ingestion.measure pdf-figures --quick           # 6 papers, about 13 seconds
uv run python -m evals.ingestion.measure index-home local/homes/eval-X # index the 52 PDFs
uv run python -m evals.ingestion.measure references local/homes/eval-X
uv run python -m evals.ingestion.measure marked-lists local/homes/eval-X
uv run python -m evals.ingestion.measure metadata-and-warnings local/homes/eval-X
uv run python -m evals.ingestion.measure pdf-text local/homes/eval-X
uv run python -m evals.ingestion.measure index-home local/homes/eval-Y --wide-docx  # + 2 DOCX
uv run python -m evals.ingestion.measure passages local/homes/eval-Y
```

The references, metadata-and-warnings, passages and PDF text measures score what indexing
**stored** (the cached text, the metadata, the extraction record, the search index), so they
read a library the app itself indexed: `index-home` copies the PDF set into a new scratch data home (never the repository's `data/`,
always an ASCII path) and runs the app's indexer there, with any model call sent to a local
Ollama.

A run reads each document through the app's own entry point, so what is scored is what indexing
stores. It prints a table per file and per format and writes
`<corpus>/outputs/<category>-<label>.json`; `--compare LABEL` prints what moved against an
earlier run. Nothing is written to the repository or to a library.

## What is in this folder

| Path | Holds |
|---|---|
| `measure/` | the scorers and the runner (`__main__.py`), the fetch step, the scratch home (`home.py`), the note drafter, the publisher-XML reader (`jats.py`) |
| `truth/` | the hand truth, one folder per category |
| `corpus/` | the manifests: what to fetch, from where, under which licence, with which hash |

**Truth that may not be re-hosted stays local.** A text-format note quotes a sentence from each
section of its document. Notes of documents under CC BY, CC BY-SA, CC0, the Open Government
Licence, the PSF licence or in the public domain are committed, with the attribution the
manifest carries. The three arXiv HTML papers under arXiv's default licence keep their notes in
`<corpus>/truth-local/`; a clone without them scores 29 of the 32 files. A unit test fails if a
note of a file under any other licence is committed.

Truth that is counts, labels or a table's cells (the PDF table counts and grids) is committed:
it quotes no running text. The table cell grids live once, in
[`tests/fixtures/tables/grids.json`](../../tests/fixtures/tables/grids.json), read by the finder's
unit test and by the `pdf-tables` measure.

**Writing truth.** Truth is drafted from the raw source by a script that never imports the app's
readers (`measure/text_formats_notes.py` reads markup with lxml), then checked by hand; the hand
decisions are kept apart (`truth/text-formats/hand.yaml`) so a redraft keeps them. Never edit a
drafted note: change the hand file and redraft.
