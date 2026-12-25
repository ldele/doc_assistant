<!-- status: active · updated: 2026-12-24 (proposed) · class: append-only -->

# ADR-076 — Leaving a passage out of later answers

- **Status:** proposed (2026-12-24, nothing built)
- **Date:** 2026-12-24
- **Deciders:** owner + Claude Code
- **Builds on:** ROADMAP 117 and 114; [ADR-075](ADR-075-how-many-passages-an-answer-reads.md) for
  what an answer says about the passages it read.
- **In one sentence:** a person can leave a wrong passage out of the answers to that same question,
  and for any other question the app shows the mark and asks, because the measure below finds that
  the app cannot tell a similar question from a different one.

**To decide:**

1. **What counts as a similar question.** *Recommended:* only the same question, ignoring capitals,
   spacing and the final mark. No measure of closeness decides anything.
2. **What happens for another question.** *Recommended:* when a marked passage comes up, its source
   card says *You left this out for "How is dropout applied to an LSTM?"* with a *Leave out here
   too* button. It follows the passage, so it needs no guess about the question.
3. **How far a mark reaches.** *Recommended:* that question, in every chat of the library. Not a
   whole chat, and never the whole library.
4. **Lower it or leave it out.** *Recommended:* one action, *Leave out*. "Lower" needs a number
   nobody can choose, and its effect cannot be seen.
5. **What takes its place.** *Recommended:* the next passage in rank, so the answer still reads the
   number asked for.
6. **What the answer says.** *Recommended:* one line under it: *1 passage you left out was not
   read. Show.*
7. **Where marks are seen and undone.** *Recommended:* one list in the *Library*, by document, with
   the question, the date and *Use again*. The line of point 6 opens it.
8. **The answer in front of you.** *Recommended:* it is not changed. *Ask again without it* sits
   beside the mark.

## Worked example: the nearest question is the wrong one

Two pairs of questions about the 28 public papers of the test library, with how close the app's
embedding model puts them (1 is identical):

| First question | Second question | Closeness |
|---|---|---|
| How does a neural Turing machine **read** its memory? | How does a neural Turing machine **write to** its memory? | 0.94 |
| What are the two RAG formulations? | Name the two variants of retrieval-augmented generation that Lewis et al. propose. | 0.54 |

The first pair asks two different things. The second asks one thing twice. The model says the
opposite.

Suppose a person leaves a passage out for the *read* question. With a rule that follows closeness,
the mark would also act on the *write* question: no reworded pair in the measure scores above 0.90,
so any threshold that follows a rewording follows this pair too. The two questions share all
ten of the passages they read, so whatever was left out for one was going to be read for the other,
and the person would not know.

With the recommended form the *write* question reads all ten. The marked passage's card says it was
left out for *read*, and offers to leave it out here too.

## Context

A wrong source comes back each time its question is asked, and nothing lets a person say so. ROADMAP
117 sets what must hold: a mark is a record beside the library and never changes a document or its
passages; it can be seen and undone in one place; an answer says when a passage was left out.

What it leaves open is what counts as a similar question. That can be measured.

### Measured: can the app tell similar from different?

42 pairs of questions about the 28 papers were written before any score was seen: 18 that ask the
same thing in other words, 18 about the same paper that ask something else, and 6 with nothing in
common. Each pair was scored by the embedding model the app already runs, and by its reranker.

| Pairs | Closeness, lowest to highest | Middle |
|---|---|---|
| Same question, other words (18) | 0.54 to 0.90 | 0.72 |
| Same paper, other question (18) | 0.56 to 0.94 | 0.77 |
| Nothing in common (6) | 0.37 to 0.56 | 0.49 |

- **It tells one subject from another, and not one question from another.** Given one pair that asks
  the same thing and one that asks something else about the same paper, it puts the right one closer
  45% of the time (27% to 65%, 95% interval). A coin gives 50%.
- **No threshold works.** At 0.80 it finds 8 of the 18 rewordings and wrongly takes 8 of the 24
  other pairs. A threshold high enough to take no wrong pair finds none of the 18.
- **The reranker does no better:** 47% (28% to 67%).
- **Shared passages do not tell either.** Two wordings of one question shared 0 to 8 of their ten
  passages. Two different questions about one paper shared 0 to 10.

**Limits.** 42 pairs by one author, in English, about 28 papers, with the different questions chosen
to be hard. In real use many pairs would be easier. The hard ones are the ones that matter, because
a person asks several questions about the same paper. A language model asked *are these the same
question?* might do better. It was not tried: it would cost a call before each answer.

## Options

1. **A mark follows closeness, above a threshold.** What the request first describes. The measure
   above says it would leave out passages that another question needs, without the person knowing.
2. **A mark follows the same question, and is offered elsewhere (recommended).** It never acts on a
   guess. A reworded question brings the passage back once, with the button beside it.
3. **A mark follows the chat.** It would catch follow-up questions. In a chat about one paper, it
   also hits the next, different question about that paper.
4. **A mark covers the library.** Right for a passage that serves nobody, such as a list of
   references. That is about the passage and not about a question, and deserves its own rule: lists
   of references do reach the top ten in the test library.
5. **Do nothing.** *Reject* on a claim already records that an answer was wrong, not why.

## What changes, if accepted

- One new table: the question as compared, the question as asked, the passage's key, its document,
  its opening words, the date.
- The mark is applied after ranking and before the best passages are kept. The rank of the others
  does not move.
- The answer's record keeps which passages were left out.
- A follow-up is compared in the form it was searched with, after its rewriting. The same follow-up
  may be rewritten in two ways, and then the mark does not apply and is offered instead.
- Evaluation runs ignore every mark, so a person's marks never move a measured result.
- After a document is indexed again its passages may be cut elsewhere. The mark is then matched by
  document and opening words. When it matches nothing it does nothing, and the list says so.

## Consequences

- A person who words a question differently each time will see the passage again, and presses once
  more. That is the price of never leaving out a passage silently.
- The marks are a set of judged pairs, question and wrong passage, made by the person. They could
  later test a better rule. They stay on the computer like the rest.

## Confidence

- ✓ That closeness cannot decide: the two kinds of pair overlap almost completely.
- ✓ That the same question can be recognised: it is a comparison of text.
- ⚠ How often people ask the same question in the same words. Not measured. If it is rare, the
  *Leave out here too* button carries the feature.

**What would reverse it:** a test that separates at least 100 pairs written by several people with
no wrong match among questions about the same paper. Point 1 could then widen.
