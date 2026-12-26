<!-- status: active · updated: 2026-12-24 (ROADMAP 90: the gate, measured both ways; nothing built) · class: baseline -->

# Citations written in words: how many there are, and what reading them would change (ROADMAP 90)

**The form the row is about has nearly gone.** *According to Source 6* appears in 27 of 1,323
uncited sentences of 611 recorded answers, 2%. Reading it would be wrong more often than right: of
the 25 sentences that would turn into cited ones, 14 name a passage only to say that it does not
hold the answer, or to send the reader to it. **Another form is worth reading:** some models copy the
tag the prompt puts around a passage, `[source n="4"]`. Of 16 such sentences, all 16 name a passage
on purpose, 14 of them the right one. **Proposed rule: read the copied tag, and leave the words
alone.** Nothing is built.

## How it was run

- **Answers, 611, all on public papers.** 504 from the release chat runs of 0.8.1 and 0.8.2 (two
  local models, 252 each; answers from the library's records are left out). 48 kept with the judge
  check of 2026-11-16 (24 local, 24 by Claude). 59 new ones: twelve questions written before any
  answer was read, asked to five installed local models over 28 public papers with today's prompt.
  One more model, a thinking one, answered nothing on its first question and was not asked again.
- **Counted:** each sentence, cut as the app cuts it, that has no citation the app reads today.
  Seven written forms were searched for, wider than any rule.
- **Two rules, applied on top of today's reader.** `tag`: `source n="4"` in any bracket or none, a
  whole number only. `words`: *Source 6*, *Sources 2, 4 and 5*, with a capital; not *Source 4.1* (a
  section), not *Sources 1-10* (a range).
- **Read by hand:** every sentence that moves, 41 of 41, from 11 answers. For the 23 from new answers
  the ten passages were read beside them. One reader, no second reading.
- **Cost:** $0. 60 local calls. `scripts/measure_written_citations.py`; questions, answers and
  readings in `tests/eval/written_citations/`. The release runs' store is not in the repository, so
  their two columns cannot be made again from it alone; their moved sentences are in the readings.

## 1 · The forms

| Uncited sentences that hold | New, local | Judge check, local | Judge check, Claude | Release, llama-8b | Release, qwen-7b |
|---|---:|---:|---:|---:|---:|
| Answers | 59 | 24 | 24 | 252 | 252 |
| Sentences | 293 | 142 | 158 | 984 | 1211 |
| **Uncited today** | **183** | **97** | **38** | **310** | **695** |
| *Source 6*, any case | 10 | 4 | 2 | 10 | 1 |
| The prompt's tag copied, *source n="6"* | 13 | 0 | 0 | 1 | 3 |
| Another word and a number (*passage 6*, *Quelle 6*) | 0 | 0 | 0 | 0 | 0 |
| A number in round brackets, *(6)* | 0 | 0 | 0 | 1 | 1 |
| A file name | 5 | 0 | 1 | 1 | 1 |
| Authors and a year | 0 | 1 | 1 | 7 | 10 |
| A raised number or another bracket | 0 | 0 | 0 | 0 | 0 |

- The two *(6)* are not citations. The file names stand inside one of the first two forms, but for
  one mention. *Authors and a year* is the paper being asked about.
- The row was opened on 45 of 1,239 uncited pieces, in answers written before two changes to the
  prompt: the passages lost their `[Source 3: ...]` heading, and then got the tag.
- 97% of what is uncited names no source in any form. No parser changes that.

## 2 · What each rule would move

| Sentences that turn from uncited to cited | New, local | Judge check, local | Judge check, Claude | Release, llama-8b | Release, qwen-7b | All |
|---|---:|---:|---:|---:|---:|---:|
| `tag` | 13 | 0 | 0 | 1 | 2 | 16 |
| `words` | 10 | 3 | 1 | 10 | 1 | 25 |

| Read by hand | `tag` | `words` |
|---|---:|---:|
| Cites the passage it names | 14 | 11 |
| Names the wrong passage (the model's slip: the reader reads it right) | 2 | 0 |
| Says the passage does **not** hold the answer | 0 | 11 |
| Points to a passage, states nothing from it | 0 | 3 |
| **Wrong to mark as cited** | **0** | **14** |

- **The sentences come in bunches, so read the answers too.** The 16 of `tag` come from 5 answers,
  all 5 citing. The 25 of `words` come from 6 answers; 2 cite, 4 do not. One answer to *which enzyme
  catalyses carbon fixation*, which the papers cannot answer, gives ten: *Source 5 lists features of
  molecules, but does not mention the Calvin cycle.* Five answers are few: a true share of citing
  answers as low as 48% would still give five of five one time in forty.
- For three sentences counted as citing (two `tag`, one `words`) the passages were not kept, so that
  the number is right is not checked.
- Leaving out sentences that say *not* would save `words` eleven of its wrong ones, and lose one
  right one. It needs a list of words per language, and 3 of the 13 left would still be wrong.

## 3 · What the numbers would move by

**The release check's citation verdict** asks that one of three answers cites and that none tried in
a form nothing reads.

| Verdict on an answer | With `tag` | With both rules |
|---|---|---|
| Release runs, 504 answers | 1 from uncited to cited | 2 from uncited to cited |
| Judge check, 48 | none | 1 uncited and 1 unreadable to cited |
| New, 59 | 2 from unreadable to cited | the same 2, and 1 from uncited to cited |

- With `tag`, an answer made of copied tags no longer fails the check. No recorded answer goes the
  other way: a rule that only adds citations cannot.
- With `words`, four further answers would pass as cited. Two of them only say that the papers do not
  hold the answer.

**The scores.** *Cited answer* does not move for any release case it scores: the only two answers
that change are to questions the library cannot answer, which it leaves out. *Citation coverage*:

| Mean coverage | Today | With `tag` | With both |
|---|---:|---:|---:|
| Release, llama-8b: single, conversation, hostile | 0.8540, 0.8286, 0.8053 | the same | the same |
| Release, llama-8b: absent | 0.1251 | 0.1321 | 0.1481 |
| Release, qwen-7b: single, hostile | 0.5422, 0.5610 | the same | the same |
| Release, qwen-7b: conversation | 0.5584 | 0.5626 | 0.5626 |
| Release, qwen-7b: absent | 0.0803 | 0.0829 | 0.0855 |
| New, local: questions that ask where something is said | 0.4713 | 0.5168 | 0.5584 |

So a run after the change can be compared with one before it: the largest shift on a release case set
is 0.007. Stored answers keep the marks they were given; only an answer written, or an evaluation
run, after the change is read the new way.

## 4 · The rule, if it is built

- Read `source n="4"`, in square or angle brackets or in none, one or two digits, as `[4]`. A number
  with no passage behind it stays what it is today.
- In three places that must agree: the app's reader, the chat screen's, and the estimate in the
  release check's sandbox script. The shared test file of citation forms gets four new lines.
- Do not read *Source 6*, *(6)*, file names or author and year.
- **The other way to do it** is to stop the copying at its source, by writing the tag another way in
  the prompt. That changes every answer and needs a full chat comparison; the rule does not.

## 5 · Limits

- Five small local models and one hosted one. A model that writes *According to Source 6* in every
  answer would change section 1, and not section 2's finding that the words are also used to say no.
- Twelve new questions. One of them, *What does each source say about re-ranking passages?*, gives
  all 23 of the new sentences that move: people who ask about their sources will meet the form most.
- One reader. The line between *cites* and *points to* is a judgement; the readings are kept so that
  it can be checked.

## 6 · Seen on the way, not measured further

The check for unreadable citations also takes two things that are not citations: `[CLS]`, a word of
the papers, and a formula written between `\[` and `\]`. Of the 8 answers judged unreadable or out of
range today, `[CLS]` is in 4 and a formula is the only cause in 1. A release check that fails on such
an answer fails for no reason.
