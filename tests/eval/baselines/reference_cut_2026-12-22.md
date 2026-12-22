<!-- status: active · updated: 2026-12-22 (ROADMAP 95, first half: only the reference list is cut) · class: baseline -->

# The reference cut: what moved when the text after the list was kept (ROADMAP 95, KI-59)

**The cut now takes the reference list and the back matter, and leaves the appendices.** On 52
public papers it removes 566,753 characters instead of 756,253, and 165 of 2,715 references stay in
the text instead of 383. On a private library of 112 documents, 31 of 7,230 stay instead of 1,250.
Against the publishers' XML of 18 papers, no body text is lost that was kept before.

**It is not a gain everywhere:** a paper whose appendix is sample output now has keywords from that
output (section 3).

## Method

- **Before** is `af81912`; **after** is the working tree with `knowledge/reference_section.py`. Both
  read the same stored text, and nothing was written.
- **Public:** the 52 papers of the ingestion set (`evals/ingestion/`), as stored on 2026-12-08.
  **Private:** a library of 112 PDFs, counts only.
- **References left in the text:** the entries `ingest.citations` parses from a document, looked up
  by their first 60 letters in what the cut keeps.
- **Body text lost:** every run of words in the abstract and body of the publishers' XML (18 papers)
  that is in the stored text and not in what the cut keeps.
- **Vocabulary for sections 4 and 5:** the 357 labels of a private vocabulary, 13 of them concepts,
  over both sets.
- **Cost:** $0. No model.

## 1 · What is cut

| | Public, before | Public, after | Private, before | Private, after |
|---|---:|---:|---:|---:|
| Documents | 52 | 52 | 112 | 112 |
| Documents the cut fires on | 46 | 50 | 92 | 105 |
| Characters read | 4,010,602 | 4,010,602 | 11,896,126 | 11,896,126 |
| Characters removed | 756,253 | 566,753 | 2,000,751 | 1,888,034 |
| References left in the text | 383 | 165 | 1,250 | 31 |

Of the 165 left on the public set, 162 are in three papers: one whose list is read as a two-column
table (U08), one with no references heading at all (V12), and one whose heading is read partway down
the list, so the entries before it look like body (V10). All three stood the same way before.

## 2 · Against the publishers' XML (18 papers)

| Runs of words | Before | After |
|---|---:|---:|
| Body, of 110,045 in the stored text | 21 lost | 21 lost |
| References, of 28,348 in the stored text | 3,789 left | 1,280 left |

Of the 1,280, 1,269 are U08's table. The old cut lost almost no body text on these 18 papers, so this
table shows that the change costs none. It cannot show the gain, which is in papers with an appendix.

## 3 · Keywords

| | Public | Private |
|---|---:|---:|
| Per document: words that changed, of all | 61 of 780 | 162 of 1,680 |
| — documents with a change | 27 of 52 | 60 of 112 |
| Shared vocabulary (300 words): replaced | 22 | 15 |

- **Better:** author names go from the shared vocabulary (*blunsom*, *kalchbrenner*, *cuturi*), and
  words of the subject come (*maxout*, *googlenet*, *lipschitz*).
- **Worse:** `nmt_attention_bahdanau_2014` loses *context vector*, *annotation* and *rnnsearch* to
  *dans*, *des*, *qui*, *pour*. Its appendix prints long French translations, and they now count.

## 4 · Written forms

| | Public, before | After | Private, before | After |
|---|---:|---:|---:|---:|
| Forms found | 151 | 154 | 359 | 357 |
| Uses counted | 2,189 | 2,336 | 13,562 | 13,915 |
| Forms spelled another way | | 2 | | 3 |

The two forms lost on the private set are web addresses that only reference lists held.

## 5 · Definition candidates

| | Public, before | After | Private, before | After |
|---|---:|---:|---:|---:|
| All 357 labels | 18 | 18 | 114 | 115 |
| The 13 concepts | 2 | 2 | 20 | 20 |

None is lost. The one gained is a definition from a methods section printed after the references.

## 6 · Speed

The cut takes 0.14 s for the 52 public papers (0.03 s before) and 0.38 s for the 112 documents
(0.15 s before). The extraction around it takes 16 and 52 s, the same as before.

## 7 · Not measured

- **Presence, links and gaps.** They read the whole text, lists included, and do not use this cut
  yet. That is the second half of row 95.
- **Whether the new keywords are better overall.** Nobody labelled them.
- **Files that are not PDFs.** The rules were written on these two sets, so the counts above are
  fitted, not a test on documents never seen.
