<!-- status: active · updated: 2026-12-24 (first measurement: 140 questions, libraries of 28, 5 and 1 papers) · class: baseline -->

# Is it in my library? A rule from the score and the words

**On the 28 public papers, the rule said *not found* for none of 100 questions the library covers in
full or in part (95% interval 0% to 4%), and for 25 of 40 it does not cover.** It said *found* for 2 of
those 40. The price is *little*, its *cannot tell*: 20 of the 60 questions a paper does answer land there.
In a library of one paper it was wrong more often: *not found* for 5 of 60 answered questions.

So *not found* is firm enough for a line above an answer, softly worded, and *little* is not.

## The rule

`src/doc_assistant/read_surface/in_library.py`, no language model. Two signals:

- **The score.** The best passage scores 0.5 or more: the reranker's scores are a sigmoid's, and this is
  its midpoint, not a value picked here.
- **The words.** A word that names the subject occurs in no document, and the best passage holds less than
  half of the question's subject words. Asking and everyday words do not count (`STOPWORDS`, and a closed
  list of general English); a plural, *-ise* and *-ize*, and the parts of a hyphenated word are one word. A
  question that does not read as English, or a missing keyword index, switches this signal off.

*Found*: the score, and no word missing. *Not found*: a word missing, and no score. *Little*: the rest. A
library of 0 documents is *not found*, without a search.

## How it was run

- **Command:** `python -m scripts.measure_in_library --half choose|test [--papers 5]`, 2026-12-24, on
  `60926c8` and this change's working tree. Retrieval only, no model, $0. Locked retrieval settings,
  multi-query off, `bge-base`, 6,850 stored chunks of `download_corpus --demo`.
- **Questions:** `tests/eval/in_library_questions.yaml`, 140, written before any score was read, except
  one partly covered question whose low score was already known (`p01`). Kinds: 40 a paper answers, 40 partly
  covered or broad, 30 absent (near the subject, far from it, or sharing its words), 10 whose subject is
  there under other words, and 20 bare terms, half of them absent.
- **Two halves**, alternating within each kind, set in the same file. The rule was chosen on `choose`,
  frozen, and then run on `test`. **Two conditions were written down before `test` was read:** *not found*
  for at most 1 of its 50 covered questions, or the rule goes; and an outcome shows a line in the chat only if
  at most 1 of 30 answered questions gets it. *Little* had already failed the second on `choose` (6 of 30).
- **Small libraries:** the same questions asked of one paper, and of five (the paper that answers, and others
  drawn with a fixed seed). Partly covered questions are left out there. The one-paper run on `choose` was used
  to choose the rule; the five-paper runs were added after `test` had been read, and had no condition set.
- **One change after `test` was read:** a hyphenated word is also looked up whole. It changes no outcome
  of the 340 above.

## Results

28 papers. Each cell is *found / little / not found*.

| The library holds it | Choosing half | Testing half |
|---|---|---|
| Answered by a paper | 16 / 4 / 0 | 10 / 10 / 0 |
| Under other words | 3 / 2 / 0 | 1 / 4 / 0 |
| A term that is there | 5 / 0 / 0 | 5 / 0 / 0 |
| Partly covered, or broad | 15 / 5 / 0 | 14 / 6 / 0 |
| Absent: near the subject | 1 / 1 / 3 | 1 / 1 / 3 |
| Absent: far from it | 0 / 0 / 5 | 0 / 1 / 4 |
| Absent: its words occur | 0 / 3 / 2 | 0 / 3 / 2 |
| A term that is not there | 0 / 2 / 3 | 0 / 2 / 3 |

| Error, both halves | Count | 95% interval (Wilson) |
|---|---|---|
| *Not found*, but covered in full or in part | 0 of 100 | 0% to 4% |
| *Not found*, but covered, testing half alone | 0 of 50 | 0% to 7% |
| *Found*, but absent | 2 of 40 | 1% to 17% |
| *Little*, but answered by a paper | 20 of 60 | 23% to 46% |

**One signal alone is worse.** On the testing half, *no* from the score alone would be wrong on 13 of the 30
answered questions and 6 of the 20 partly covered; from a missing word alone, on 2 of 30.

**The two wrong *found*:** *How does a vision transformer cut an image into patches?* (scored 1.000)
and *How does speculative decoding speed up generation?* (0.576). Every word of both is in the library.

**Small libraries,** *not found* on questions the library's own paper answers:

| Library | Choosing half | Testing half | Both, 95% interval |
|---|---|---|---|
| 28 papers | 0 of 30 | 0 of 30 | 0% to 6% |
| 5 papers | 0 of 30 | 3 of 30 | 2% to 14% |
| 1 paper | 1 of 30 | 4 of 30 | 4% to 18% |

The cases are questions put in everyday words the paper does not use, such as *Why write a made-up
document before searching?* or *How can a chatbot be grounded in documents?* With few documents, such words
are missing from the whole library.

**The nearest papers.** Where an answering paper exists, it is among the papers shown for 57 of 60 questions.

## What it costs

A search as the chat already makes it, plus one look-up in the keyword index per subject word. In the chat the
search is the turn's own, so only the look-ups are added.

| Stored chunks | One word, whole library: median, worst | One word, within one document: median, worst |
|---|---|---|
| 6,850 (28 papers) | 0.06, 0.28 ms | 3, 10 ms |
| 68,500 (280) | 0.11, 0.65 ms | 11, 35 ms |
| 274,000 (1,120) | 0.13, 0.72 ms | 12, 68 ms |

The larger indexes are copies of the same 28 papers. At 10,000 documents the whole-library look-up should stay
under a few milliseconds (an estimate: it asks the index for one row). Within a folder it reads the chunks
holding the word until one is in the folder, so the worst case grows with the library: an estimate of half a
second for one common word that the folder lacks. The search itself took a median 0.9 s here, on
the processor of a computer busy with other work: not a clean figure.

## Limits

- One small library on one subject, and questions written by the person who wrote the rule. Another
  library's *little* rate will differ.
- An absent subject whose words are all in the library is not told apart: *diffusion model* is *little*.
- A question in another language is never *not found*.
- Follow-ups are judged on the rewritten question, whose rewrite can carry the last subject
  (`rewrite_step_2026-12-24.md`). Not measured here.
- The words are matched as written. A concept's own list of forms is not used.
