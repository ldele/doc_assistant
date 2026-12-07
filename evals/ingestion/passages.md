<!-- status: active · updated: 2026-12-07 (created: the section moved verbatim from evals/README.md; the seven-section report to complete) · class: living -->

# Passages — how a document is cut

Once a document is text, it is cut into passages that are embedded and searched. Does a question still find the passage that holds its answer?

> **This report is being rebuilt to the seven-section form** (the retrieval probe and its cases are still outside the repository). Until then its measured
> result is below as first written, and the other sections are empty.

## How it is read

To write.

## How it is measured

See *Results*.

## Results

Does a question about one row of a long table still find it once the table is cut into groups
of rows? **The set.** 52 public PDFs plus two public DOCX reports with wide tables (NPOS, FAIR),
indexed three times: whole tables (`a5a1152`), row groups (`2efd80c`), and row groups whose
embedded pieces carry the table's caption and header row (ADR-072 *Amendment*). The 18 public
cases and `cases.tables.yaml`, plus 9 cases asking for a value in a long table's later rows.
**Retrieval** is deterministic (no answer model), so one run each; *value in the prompt* means
every expected string is in the passages the answer would receive.

| | Long-table cases (9): value in the prompt | at rank 1 | Longest passage | Public and table cases (19) |
|---|---|---|---|---|
| Whole tables | 5 | 0 | 9,711 | 17 values, 11 at rank 1 |
| Row groups | **1** | 0 | 1,995 | 17, 11 at rank 1 |
| Row groups, caption and header on each piece | **7** | 4 | 2,849 | 17, 12 at rank 1 |

**Answers** (Ollama `llama3.1:8b`, three trials, whole tables against the last row, paired
bootstrap over cases): long-table values in the answer 0.33 → 0.43, interval [−0.09, +0.26];
citation coverage 0.61 → 0.86, [−0.01, +0.51]; the 19 other cases unmoved. Nine cases and a
small model: indicative, the gain not shown at the answer level. Cases and probe live in the
public-corpus working folder (outside this repository).

## Limitations

To write.

## What could improve

To write.

## Next steps

To write.

## Re-run

See *Results*; a runnable command comes when the scorer moves into `measure/`.
