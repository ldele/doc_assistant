<!-- status: active · updated: 2026-12-07 (PDF text report linked); 2026-12-07 (passages report linked); 2026-12-07 (references and warnings reports linked); 2026-12-07 (PDF tables and figures reports linked); 2026-12-07 (split by kind: this file is the index; the answer benchmarks moved verbatim to retrieval-and-answers.md, the extraction measures to ingestion/); 2026-12-07 (§ The non-PDF readers, checked against truth); 2026-12-05 (§ Extraction warnings, checked against truth); 2026-11-24 (§ The chat benchmark (0.8.0): the release baseline, H6); 2026-11-16 (§ The judge, checked against a person: H5); 2026-08-11 (chunk sizes re-measured 2026-08-08 — RG-026 closed, the lock holds) · class: living -->

# Evals — the quality record

What Provenote's quality measures report, on which documents, with what variance, and how to
reproduce each number. Quality is measured, not asserted. Every published number comes from
public documents anyone can fetch; results are reproducible and indicative, not verdicts.

The record has three kinds, each with its own instrument:

| Kind | Asks | Where |
|---|---|---|
| **Ingestion** | What does indexing keep of a document, and what does it get wrong? Text, tables, figures, references, metadata, other formats, passages, each scored against hand-written truth. | [`ingestion/`](ingestion/README.md) — one report per category, each with its re-run command |
| **Retrieval and answers** | Given an index, does a question find the right passage, and is the answer right and cited? The full pipeline (retrieve, rerank, generate) over fixed question sets. | [`retrieval-and-answers.md`](retrieval-and-answers.md) |
| **Cost** | Latency, memory, disk and scale, and what each optimisation bought. | [`docs/performance.md`](../docs/performance.md) |

## Ingestion reports

| Category | Report | Truth | State |
|---|---|---|---|
| HTML, EPUB, DOCX, ODT | [text-formats.md](ingestion/text-formats.md) | 32 hand notes | measured |
| PDF tables | [pdf-tables.md](ingestion/pdf-tables.md) | hand counts and grids, publisher XML | measured |
| PDF figures and captions | [pdf-figures.md](ingestion/pdf-figures.md) | publisher XML | measured |
| References | [references.md](ingestion/references.md) | hand counts, Crossref | measured |
| Metadata and warnings | [metadata-and-warnings.md](ingestion/metadata-and-warnings.md) | hand counts, OpenAlex, publisher XML | measured |
| Passages (chunking) | [passages.md](ingestion/passages.md) | retrieval cases | measured |
| PDF text and reading order | [pdf-text.md](ingestion/pdf-text.md) | publisher XML | measured (journal papers) |

How the reports are built, the shared document sets and how to fetch them:
[`ingestion/README.md`](ingestion/README.md).

## Where the instruments live

| What | Where |
|---|---|
| Answer harness — runner, scorers, result store | [`src/doc_assistant/eval/`](../src/doc_assistant/eval/) |
| Answer strategy — test tiers, what each scorer measures and why | [`tests/eval/TESTING.md`](../tests/eval/TESTING.md) |
| Public question set + pinned public-corpus manifest | [`tests/eval/cases.public.yaml`](../tests/eval/cases.public.yaml) · [`tests/eval/corpus_manifest.yaml`](../tests/eval/corpus_manifest.yaml) |
| Committed reference baselines — diff new runs against these | [`tests/eval/baselines/`](../tests/eval/baselines/) |
| Answer run log — every `run_eval` invocation appends here | `data/eval.duckdb` (gitignored working DB, regenerated on first run) |
| Ingestion scorers, truth and manifests | [`ingestion/`](ingestion/README.md) (`measure/`, `truth/`, `corpus/`) |

> New result? Record the baseline in [`tests/eval/baselines/`](../tests/eval/baselines/) (the
> locked-settings rule in `.claude/CONTEXT.md`), then summarize it in the file of its kind — this
> folder is the narrative record, the baselines are the data.
