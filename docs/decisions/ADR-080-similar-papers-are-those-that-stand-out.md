<!-- status: active · updated: 2027-01-01 (accepted and built) · class: append-only -->

# ADR-080 — Similar papers are the ones that stand out from the rest of the library

- **Status:** accepted (2027-01-01, all six points as recommended); built the same day.
- **Date:** 2027-01-01
- **Deciders:** owner + Claude Code
- **Updates:** `GLOSSARY.md` (*similar*), `docs/architecture.md`, `docs/knowledge-layer.md`
- **Builds on:** ADR-027 (a document's connections). ROADMAP 134.
  Drawing: [`similar-papers.md`](../wireframes/similar-papers.md). The owner chose a list of their own over marks in the folder list (2027-01-01).
- **In one sentence:** with a paper open, the sidebar lists the papers that are closer to it than the rest of the library is, the closest
  first; when none is, it says so and names the three nearest.

**Decided**, each as recommended.

1. **What counts as similar.** *Recommended:* take away what all your documents have in common, then draw one line, the same for every
   library. Today every paper counts.
2. **When no paper passes the line.** *Recommended:* *None stands out. The nearest:* and three names in grey. Never *no similar paper*: in a
   library about one subject they are all related, and few stand out.
3. **What happens when you press one.** *Recommended:* it opens and is marked, and the list stays, so you can go through it. A button lists the
   open paper's own. Opening a paper any other way lists its own at once.
4. **The ten related papers under *Connections*.** *Recommended:* they leave the page, which keeps *Cited by*. Two lists of the same thing would
   disagree: one always has ten names.
5. **Who works it out.** *Recommended:* the app, when it indexes a document. Today only a script does, so a document added in the app has no
   related papers.
6. **The folder.** *Recommended:* *+ Folder...* opens a window with the open paper and its list ticked; you name it and untick. It is an
   ordinary folder and does not change by itself. Ideas from Graph are left out for now.

## In practice

1. *Deep Residual Learning for Image Recognition* is opened from a folder. Under the folders, *Similar papers 2* lists *Identity Mappings in
   Deep Residual Networks*, marked *cited*, and *Multi-Scale Context Aggregation by Dilated Convolutions*.
2. The reader presses the first. It opens; the list stays, and says it is the list of *Deep Residual Learning...*.
3. They open *Attention Is All You Need* from the folder. None stands out, and three names follow in grey.

| Open paper | Above the line | Nearest, below it |
|---|---|---|
| *Deep Residual Learning for Image Recognition* | *Identity Mappings...*, *Multi-Scale Context Aggregation...* | *GPipe* |
| *Passage Re-ranking with BERT* | *Dense Passage Retrieval...*, *ColBERT*, *Retrieval-Augmented Generation...* | *Sentence-BERT* |
| *Attention Is All You Need* | none | *Recurrent Neural Network Regularization*, *Deep Speech 2*, *Neural Machine Translation...* |

## Context

Measured on the 28 public papers, all on machine learning. Claude Code sorted them by subject from their titles before seeing a score: 66 of
378 pairs share a subject.

| | Today | Proposed |
|---|---|---|
| Scores of all pairs | 0.75 to 0.97 | -0.47 to 0.72 |
| Pairs over 0.5 | 378 of 378 | 9, all nine right |
| Papers with a list | 28, always ten names | 12; the other 16 get the three nearest |
| The nearest is on the same subject | 24 of 26 | 23 of 26 |

- **The order was never the trouble;** it is as good before as after. What is gained is being able to say *none*.
- **The line is careful.** It finds 9 of the 66 pairs here. It finds far more where a library covers several subjects.

**The line, tried on other papers** (2027-01-01, before the build): the 28 and 24 more from biology, medicine, economics, psychology, the
environment and astronomy. Their subjects were written down before any score.

| Line | Pairs over it | Same subject | Same field | Related pairs found | Papers with none |
|---|---|---|---|---|---|
| 0.4 | 126 | 59 % | 94 % | 77 % | 6 of 52 |
| **0.5** | 72 | 81 % | 94 % | 60 % | 14 of 52 |
| 0.6 | 29 | 93 % | 100 % | 28 % | 27 of 52 |

- **0.5 stays.** Lower, four pairs in ten are on another subject; higher, half of the papers have no list.
- **The weak case** is a small library of papers on scattered subjects. With the 24 and 4 to 8 of the others, about half of the pairs share a
  subject, though nearly all share a field: two surveys of people can look alike whatever they ask about.

## Options

1. **Take away the library's average, then one line (recommended).** No model, no setting, and it follows the library as it grows.
2. **Take away a fixed average shipped with the app.** It would call everything related in a library about one subject, which is true. Tried
   with the average of papers on other subjects, the longest list had 22 names and only half of the pairs were right.
3. **The nearest five, always.** Simple, never empty, and wrong for a paper with no relative.
4. **Papers that cite the same works.** Explains itself, but needs good reference lists on both sides; 30 of the 66 related pairs share none that the app read.

## Decision

Option 1, with the six points as recommended.

- One average per document is stored when it is indexed, with the name of the search model it came from. An existing library gets them once,
  in the background, from what is already stored: nothing is read again.
- The list is worked out when a paper is opened. Nothing is stored that one more document would make out of date.
- The app's own list, and the chat's command for similar papers, use it. Graph and the topic notes keep the stored pairs they use today.
- The line is one named constant beside its measurement, not a setting.

## Enforced by

- `tests/integration/library/test_similar_papers.py`: a paper with a close one and one with none, a library of 0 to 3 documents, one about a
  single subject, and a document read again, removed, or indexed with another search model.
- `tests/integration/ingest/test_ingest_keeps_averages.py`: an index run keeps the average of what it indexed.
- `apps/desktop/src/lib/library/similar.test.ts`: the list stays when one of its papers is opened and changes when another is, and no line
  says that nothing is similar.
- `apps/desktop/src/theme-contrast.test.ts`: the block's colours read in both themes.

## Consequences

- A new document has its list as soon as it is indexed.
- A list can change a little when documents are added: what stands out depends on the rest. It is never shown as a number.
- The page loses ten names. With the sidebar closed, the list is one press further away.
- Going back means showing the ten stored names again; nothing is lost.

## Confidence

- ✓ At 10,000 made-up documents, a list takes about 90 ms, 60 of them to read the averages, which take 41 MB.
- ✓ A line read on half of a mixed library held on the other half.
- ⚠ The subjects were sorted by one judge, from titles.
- ✓ 0.5 held on 52 public papers from several fields.
- ⚠ In a small library of scattered subjects, about half of the listed papers share only the field.
- ⚠ Only one search model was measured. Another may need another line.

**What would reverse it:** lists that are mostly empty in real use, or readers opening the grey names more than the others.
