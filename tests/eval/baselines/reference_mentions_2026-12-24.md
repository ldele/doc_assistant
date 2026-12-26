<!-- status: active · updated: 2026-12-24 (ROADMAP 95, second half: a reference-list mention is not presence) · class: baseline -->

# Reference-list mentions: what moved when they stopped counting as presence (ROADMAP 95, KI-59)

**A concept is now present where a document's own text names it.** What a reference list names is
counted apart. On 28 public papers with 18 concepts, 22 of 128 concept-document pairs go, 5 of 47
links go, and two gaps appear. Of 60 removed mentions drawn at random and read by eye, all 60 are in
a reference list and none is in the text (95% interval 0 to 6% wrong). The 28 mentions behind the 22
pairs were all read too: none is wrong.

## Method

- **Before** is `60926c8`; **after** is the working tree with `concept_skeleton.split_reference_lists`.
  Both read the same stored passages.
- **28 papers:** a test library of public papers, 1,236 passages, 18 concepts with 15 other forms.
  Built in full both ways: presence, links, groups, gaps.
- **52 papers:** the ingestion set (`evals/ingestion/`), cut into 2,968 passages by the app's own
  splitter. It holds the first set's papers but has no library around it, so presence and
  co-occurrence only. The concepts were chosen for the first set, so few of the added papers name one.
- **A wider vocabulary:** the 407 keywords extracted from the 28 papers, each taken as a concept with
  no other form. Many are common words (*multi*, *medium*), so it shows size, not quality.
- **Cost:** $0. No model.

## 1 · The rule

The list is found in the document's joined passages by the cut every reader uses
(`knowledge/reference_section.py`). Each passage is then divided:

- all body: counts as before;
- all list or back matter: its mentions go to the other count;
- **both** (5 of 1,236 passages, 6 of 2,968): divided where the list starts or ends. A mention
  belongs to the side it is on, and two concepts share the passage only if its body side names both.

Counting such a passage whole instead would keep one wrong pair on each set.

## 2 · Presence

| | 28 papers, before | After | 52 papers, before | After |
|---|---:|---:|---:|---:|
| **18 concepts** | | | | |
| Concept-document pairs | 128 | 106 | 138 | 116 |
| Mentions counted as presence | 2,081 | 1,899 | 2,197 | 2,007 |
| Mentions counted apart | | 182 | | 190 |
| Passages that name a concept | 902 | 760 | 959 | 813 |
| Concepts found nowhere | 0 | 0 | 0 | 0 |
| **407 keywords** | | | | |
| Pairs | 865 | 728 | 1,173 | 1,004 |
| Mentions counted as presence | 12,297 | 11,715 | 13,620 | 12,904 |
| Mentions counted apart | | 582 | | 716 |

The two counts add up to the old one in all four cases, so nothing is lost or counted twice. The
pairs that go are exactly the documents that name the concept in their list only.

Documents per concept, on the 28 papers, for the concepts that move:

| Concept | Before | After | Named in the lists of |
|---|---:|---:|---:|
| sequence to sequence | 14 | 9 | 12 |
| sentence embeddings | 5 | 1 | 4 |
| attention | 19 | 16 | 13 |
| residual learning | 6 | 4 | 4 |
| Transformer | 13 | 11 | 10 |
| LSTM | 12 | 10 | 10 |
| contrastive learning | 4 | 3 | 4 |
| dense retrieval | 4 | 3 | 3 |
| re-ranking | 6 | 5 | 3 |
| minimum description length | 3 | 2 | 2 |

## 3 · What is built on presence

| | 28 papers, before | After | 52 papers, before | After |
|---|---:|---:|---:|---:|
| **18 concepts** | | | | |
| Co-occurrence links | 47 | 42 | 47 | 42 |
| Links kept on fewer shared passages | | 17 | | 17 |
| Concepts in one document only | 1 | 2 | 1 | 2 |
| Groups | 4 | 5 | | |
| Gaps: isolated | 1 | 2 | | |
| Gaps: single source | 1 | 2 | | |
| Gaps: under-connected | 3 | 3 | | |
| Gaps: uncited in answers | 3 | 3 | | |
| **407 keywords** | | | | |
| Co-occurrence links | 2,959 | 2,882 | 3,001 | 2,913 |
| In one document only | 227 | 247 | 197 | 218 |

No link is gained and no gap goes. The two new gaps:

- **sentence embeddings, single source.** It counted five documents; four of them only cite a paper
  with those words in its title.
- **contrastive learning, isolated.** Its four links rested on 2 to 4 shared passages, mostly
  reference entries. Three papers do write about it, and no longer share enough passages with
  another concept. This is a lost link a reader may miss, not a mistake in the count.

## 4 · What does not move

- **Written forms:** identical on both sets and both vocabularies. The vote has read the body only
  since the first half of ROADMAP 95.
- **Keywords, definition candidates, usage examples and term signals:** they read the text through
  the same cut already, and none reads presence.
- **Broad forms** (ADR-054) are looked for in the body only from now on. Neither set has one marked,
  so nothing is measured.
- **The chunk store and what retrieval reads:** untouched. A question about a cited title still finds
  the list.

## 5 · The sample, read by eye

Drawn with a fixed seed from the 52 papers: 20 of the 190 concept mentions counted apart, and 40 of
the 716 keyword mentions. Each was read with 130 characters before and 90 after.

| | Read | In a list | In the text (wrong) |
|---|---:|---:|---:|
| Concepts | 20 | 20 | 0 |
| Keywords | 40 | 40 | 0 |
| Mentions behind the 22 lost pairs | 28 | 28 | 0 |

One of the 60 is a page's running line printed among the entries ("Scientific Reports | (2026)"),
not an entry. It is not the document's text either.

## 6 · Speed

Dividing the passages takes 0.04 s for the 28 papers and 0.11 s for the 52. A full build takes 8 to
10 s before and after; the difference between two runs is larger than the change.

## 7 · Not measured

- **Mentions that should go and stay.** Three papers of the 52 keep all or part of their list (U08,
  V10, V12: `reference_cut_2026-12-22.md`, section 1), and what those lists name still counts.
- **A library of another kind** (books, web pages) and one of thousands of documents.
- **What follows presence without a table here:** a question asked within a concept now searches the
  documents that count, so fewer; the titles shown to the model that proposes a concept's field, and
  the wiki topics built from the graph's groups (command line only), change with it.
- **Plurals and damaged spellings** (ADR-059): still switched off, so not looked for in either part.
