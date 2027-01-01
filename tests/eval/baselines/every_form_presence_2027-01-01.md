<!-- status: active · updated: 2027-01-01 (ADR-059: what the graph would count if it read every form) · class: baseline -->

# What the graph would count if it read every form (ADR-059)

**On 52 public papers with 29 concepts, 22 concept-document pairs come and none goes.** All 22 were
read by Claude: each is the concept's plural. In 21 the document's own text says it; one is a title
in a reference list that the cut missed. The graph gets 72 links instead of 39.

## Method

- **Before:** `--presence-mode boundary`, the default until this run: the name and the forms given, as written.
- **After:** `--presence-mode every_form`: what `knowledge/mentions.py` counts, which adds the plural
  and possessive, a form the extraction broke, and a short form the paper spells out.
- **52 papers:** the public ingestion set, indexed by the app. **29 concepts:** common names in
  machine learning, chosen by Claude, 3 with another form. Dry runs of
  `build_concept_skeleton`; nothing stored. No model, $0.

## Result

| | Before | After |
|---|---|---|
| Concept-document pairs | 139 | 161 (22 gained, 0 lost) |
| Links | 39 | 72 |
| Concepts without a link | 11 | 4 |
| Documents on the graph | 31 | 32 |
| Concepts one document backs | 2 | the same 2 |

| Concept | Documents before | After |
|---|---|---|
| neural network | 15 | 19 |
| language model | 13 | 17 |
| recurrent neural network | 6 | 10 |
| convolutional neural network | 2 | 6 |
| hard negative | 2 | 4 |
| residual connection | 2 | 4 |
| transformer | 12 | 13 |
| attention mechanism | 7 | 8 |

The links grow more than the pairs because a link needs two passages that name both concepts, and a
passage that writes only *RNN* or *networks* in the plural counts now.

## What it does not show

- **What was missed.** Only what was gained was read. No paper here has every mention labelled.
- **Whether the new links are good ones.** They were counted, not read.
- **Another field.** The concepts are machine learning. *BN* was tried apart as a form of *batch
  normalization*: in the one paper that spells it *bulimia nervosa*, all 171 are set apart.
- One of the 22 is *large language models* in a physics paper's note on the tools used: the right
  word, and not what the paper is about. Presence never claimed more.
- **A private library.** Not run there: reading its result is the owner's.

## What was decided

The owner made `every_form` the default on 2027-01-01, from this result. The same comparison was run
again after the finder was made faster: the same numbers.
