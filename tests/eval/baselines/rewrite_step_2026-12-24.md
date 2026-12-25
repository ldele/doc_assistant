<!-- status: active · updated: 2026-12-24 (the rewrite step on 30 pairs: today's step and two alternatives, llama3.1:8b) · class: baseline -->

# The rewrite step: a new subject, and a follow-up

**On `llama3.1:8b`, today's step mixed the last subject into 11 of 12 new questions, and the right
document came first in 17 of 36 runs, against 11 of 12 when the question is searched as typed.** It
earns its place on follow-ups: 28 of 36 runs, against 4 of 12 as typed. Neither alternative tried is ready
to replace it. Nothing in the app was changed.

A question that follows others is rewritten by the chat model into one that stands alone, and the
rewrite is what is searched. This measures that step and the retrieval, never the answer.

## How it was run

- **Command:** `python -m scripts.measure_rewrite --repeat 3`, on `60926c8` and this change's
  working tree, 2026-12-24. Provider and model: Ollama, `llama3.1:8b` (Q4_K_M), window 8,192, no
  temperature set (as the app). The script refuses a provider that bills. $0.
- **Library:** the 28 papers of `download_corpus --demo`, 6,850 stored chunks, `bge-base`. Locked
  retrieval settings unchanged, multi-query off.
- **Pairs:** `tests/eval/rewrite_pairs.yaml`, written before any alternative ran. 12 pairs whose
  second question starts a new subject, 12 whose second question leans on the first, and 6 that follow an
  answer from the library's records (KI-97). The first answer is written in the file, so the runs of a pair differ
  in the rewrite alone. Three runs each.
- **Arms.** `typed`: the question as typed, no model. `current`: the app's step. `rule`: keeps the
  question as typed when nothing in it points back and it names something with a capital or a digit; otherwise
  `current`. `prompt`: another prompt, which says to leave alone a question that names its subject. `rule` and `prompt`
  also leave the text of a records answer out of the history and keep its question.
- **Counting.** *Carried*: a word of the first subject is in the rewrite and not in the question as typed.
  *Completed*: a word that makes the follow-up stand alone was added. *Right document first*: the first passage
  comes from the paper the question needs.

## Results

A pair is the unit; its three runs are repeats of the same pair, not three pairs. `typed` runs once, since it cannot vary.

| Family | Arm | Subject carried: pairs, runs | Completed: pairs every run, runs | Right document first: pairs every run, runs |
|---|---|---|---|---|
| unrelated | typed | 0 of 12, 0 of 12 | - | 11 of 12, 11 of 12 |
| unrelated | current | 11 of 12, 29 of 36 | - | 3 of 12, 17 of 36 |
| unrelated | rule | 5 of 12, 14 of 36 | - | 6 of 12, 23 of 36 |
| unrelated | prompt | 2 of 12, 4 of 36 | - | 10 of 12, 30 of 36 |
| followup | typed | - | 0 of 12, 0 of 12 | 4 of 12, 4 of 12 |
| followup | current | - | 9 of 12, 30 of 36 | 8 of 12, 28 of 36 |
| followup | rule | - | 10 of 12, 30 of 36 | 9 of 12, 27 of 36 |
| followup | prompt | - | 6 of 12, 23 of 36 | 4 of 12, 20 of 36 |
| records | typed | 0 of 4, 0 of 4 | 0 of 2, 0 of 2 | 4 of 6, 4 of 6 |
| records | current | 3 of 4, 7 of 12 | 2 of 2, 6 of 6 | 3 of 6, 15 of 18 |
| records | rule | 3 of 4, 5 of 12 | 2 of 2, 6 of 6 | 5 of 6, 16 of 18 |
| records | prompt | 2 of 4, 4 of 12 | 2 of 2, 6 of 6 | 5 of 6, 16 of 18 |

Against `current`, `eval/paired.py`'s bootstrap over the 12 pairs of a family (95%, 10,000 resamples):

| Family | Count | rule | prompt |
|---|---|---|---|
| unrelated | carried | -0.42 [-0.67, -0.17], lower at this n | -0.69 [-0.86, -0.47], lower at this n |
| unrelated | right document first | +0.17 [-0.11, +0.44], no difference at this n | +0.36 [+0.11, +0.61], higher at this n |
| followup | completed | +0.00 [-0.08, +0.08], no difference at this n | -0.19 [-0.47, +0.06], no difference at this n |
| followup | right document first | -0.03 [-0.25, +0.17], no difference at this n | -0.22 [-0.50, +0.06], no difference at this n |

## What the rewrites say, read one by one

- **The fault is what was seen in the app.** *How does ColBERT score a passage?* after a question on
  the Transformer became *...in comparison to earlier sequence models such as those built on recurrent or
  convolutional networks*, and the Transformer paper came first in all three runs. In `u04` one rewrite dropped
  the new question and asked about ResNet instead.
- **The right paper is rarely lost, it is outranked.** It was among the passages in 34 of 36 `current`
  runs on a new subject.
- **`rule` is sure where it applies, and applies to half.** It kept 6 of the 12 new questions as typed: carried in none
  of 18 runs (`current`: 13 of 18). It does not see a subject written in small letters (*message passing networks*) or a
  sentence with *their* or *its*, and there it is `current` again.
- **`rule` has a cost.** *How does an LSTM do on longer sequences?* names something and still leans on the
  exchange. Kept as typed, the wrong paper came first in 3 of 3 runs (`current`: 0 of 3).
- **`prompt` errs the other way.** It left *And with more data?* and *What about Mandarin?* as typed in every
  run. In `u09` it gave back the first question instead of the new one twice.
- **KI-97: leaving out a records answer's text is not enough.** It keeps the ids and counts out (`current` once turned
  *Which data does Deep Speech 2 train on?* into *Which documents have the document ID...*). But after *How many
  folders do I have?*, the question alone still leaked: *folder* was in 3 of 3 `rule` rewrites, as in 3 of 3 `current`
  ones. Leaving the whole turn out would break the two follow-ups on a records answer, which need the paper's name
  and were completed in 6 of 6 runs.

## Limits

- **Twelve pairs a family, one model, one library, English.** Enough to show the fault; not to choose a prompt. A
  larger model may not do this.
- **The pairs were written by an agent and not reviewed by the owner.** The unrelated pairs are further apart than most real changes of
  subject, and eight of the twelve new questions hold a name with a capital or a digit, which favours `rule`.
- **The count reads words.** Read by hand, it missed four carried subjects: one run each of `current` (`u04`), `rule`
  (`u05`, a sixth pair) and `prompt` (`u06`) on new subjects, and one of `rule` after a records answer (`r06`). The table shows the count as
  the script gives it. *Completed* is loose the other way: `f02` and `f12` hold rewrites that a reader would pass.
- **Where `rule` does not apply it is `current`.** On 11 of the 12 follow-ups the two arms did the same thing and still differ
  (27 against 25 of 33 runs): that is how much two runs differ by chance.
- **`rule` and `prompt` also changed the records text**, so the records rows mix two changes.
- The answer was not measured. No timing is given: the computer was busy with other work.

## Recommendation

Do not change the prompt on this. Take `rule` to the owner's gate, because it calls no model, touches no prompt, and removed the fault
wherever it applied. Before that: pairs reviewed by the owner, about forty, with more follow-ups that name something, like
`f12`; the same run on a second model; then the conversation family of the chat evaluation, which scores the answers. `prompt` should not
be adopted as written: it helps new subjects most and loses follow-ups.

Every rewrite can be read again with `--out <file>.json`. The rewrites of this run are not in the repository.
