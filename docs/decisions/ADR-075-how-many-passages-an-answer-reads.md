<!-- status: active · updated: 2026-12-24 (proposed) · class: append-only -->

# ADR-075 — How many passages an answer reads

- **Status:** proposed (2026-12-24, nothing built)
- **Date:** 2026-12-24
- **Deciders:** owner + Claude Code
- **Amends, if point 3 is accepted:** [ADR-010](ADR-010-rag-sandbox-nonpersistent-overrides.md),
  for one setting. The number of passages stops being a trial setting that ends with the window and
  is kept with its chat. The other trial settings stay as ADR-010 has them.
- **Builds on:** ROADMAP 114, 101 (what a turn sends) and 45; `docs/specs/context-handling.md`.
- **In one sentence:** the number of passages is chosen beside the question, is kept with its chat,
  makes the search look deeper as it grows, and the app says how many the model really read.

**To decide:**

1. **Where it is chosen.** *Recommended:* on the question box, beside *Search in*. After the first
   question it sits in the line at the top of the chat, where it can be changed for the next one.
2. **In which words.** *Recommended:* *Passages: 10*, a menu with 10, 20, 30 and 40. The *Top-K*
   slider leaves *Settings*, so there is one place.
3. **How long it lasts.** *Recommended:* it stays on the chat, and a new chat starts at 10.
4. **How deep the search looks.** *Recommended:* each of the two searches brings back twice the
   number asked for. For 10 that is 20, today's value, so an answer nobody touched does not change.
5. **A model that cannot hold them all.** *Recommended:* say so in the menu, before the question
   (*This model holds about 12*), and still allow it. After the answer, the line the app already
   shows says how many were left out.
6. **The most one can ask for.** *Recommended:* 40. The measure below gives no reason to go further.
7. **The default.** *Recommended:* it stays 10, until a measure on a large library about one subject
   says otherwise.

## Worked example: a section the setting cannot reach today

The test library holds 28 public papers. The question is *How does a neural Turing machine write to
its memory?* The paper (Graves and others, 2014) has a section 3.2 called *Writing*.

- **Today, at 10.** The section is not among the ten passages.
- **Today, at 20, the most the slider allows.** It is not there either. The search brought back 23
  passages in all and this one was not among them. Raising the number changed how many of the 23 are
  read, not what was found.
- **With point 4, at 20.** The two searches bring back 40 each. The section is found, and the
  reranker puts it **fifth**.

The twin question, *How does it read its memory?*, shows the other half. With the deeper search, the
section *Reading* is found and comes 13th. It takes 20 passages to include it.

These two questions were picked because they show the effect. They are not a rate.

On the local model, 20 passages do not fit. The app keeps the best 10 to 13 and says so. The
person with a small local model gains from the deeper search, and hardly from the larger number.

## Context

The number can be raised today only in *Settings*, as *Top-K*, up to 20. It goes back to 10 at the
next launch, because ADR-010 made such changes trials. For a large library about one subject, ten
passages can leave out papers that matter.

Three facts in the code shape the answer:

- Two searches run, by words and by meaning. Each returns `CANDIDATE_K` pieces, 20 today. The
  reranker sorts them, pieces of one passage are merged, and the best `TOP_K` are read. So the
  number of passages found has a ceiling that *Top-K* does not move.
- What does not fit the model's window is dropped, lowest rank first, and the answer says how many
  (`answer/context.py`).
- A chat already keeps its mode and its folders, and an answer's record already keeps its number.

### Measured on the 28 public papers

31 questions: 19 from the public set, each about one paper or two, and 12 written for this record
that no single paper answers.

**What the passages take.** Tokens as the app counts them, with the question, the instructions and
the 1,024 kept for the answer. A local model's window is 8,192.

| Passages | One paper: middle (range) | Across papers: middle (range) | Fits 8,192 |
|---|---|---|---|
| 10 | 6,894 (6,188 to 7,573) | 7,041 (6,618 to 7,656) | 31 of 31 |
| 20 | 12,165 (11,044 to 13,298) | 12,647 (12,016 to 13,060) | 0 of 31 |
| 30 | 17,596 (15,578 to 18,544) | 18,499 (17,508 to 18,985) | 0 of 31 |
| 40 | 22,857 (15,578 to 24,624) | 24,123 (22,804 to 25,152) | 0 of 31 |

By that count, 10 to 13 passages fit. The app's count is careful: on two of these prompts it was 34%
and 38% above what the model itself counted. By the model's own count about 17 would fit, so 20
still would not. A model with a window of 200,000 holds 40 many times over.

**What the search returns.** Distinct passages found, by how many pieces each search brings back.

| Each search returns | One paper: fewest / middle | Across papers: fewest / middle | Top ten changed |
|---|---|---|---|
| 20 (today) | 15 / 20 | 25 / 34 | none, the control |
| 40 | 20 / 39 | 49 / 63.5 | 27 of 31 questions, 2 passages of 10 on average |
| 60 | 27 / 60 | 79 / 89.5 | 29 of 31 |
| 80 | 30 / 84 | 104 / 115 | 29 of 31 |

- Today, a person who asks for 20 gets fewer for 8 of the 19 one-paper questions.
- At twice the number asked for, 20 gives 20 every time, and 30 and 40 fall short for one question
  of 31 each.
- The last column is why the default search must not grow. It would change the ten passages most
  answers read, and that needs the evaluation first.

**What the extra passages are worth.** The reranker's score, from 0 to 1, with each search
returning 80.

| Rank | One paper: middle score | Across papers: middle score | Papers reached, across papers |
|---|---|---|---|
| 1 to 10 | 0.748 | 0.183 | 6 |
| 11 to 20 | 0.056 | 0.016 | 10 |
| 21 to 30 | 0.008 | 0.004 | 12.5 |
| 31 to 40 | 0.002 | 0.001 | 14 |

More passages reach more papers. In a library of 28 papers about several subjects, most of what they
add past 20 scores close to nothing. A large library about one subject may differ, and it is the
case this record is for. It has not been measured.

## Options

1. **Keep the trial setting.** Nothing to build. The number stays far from the question, forgets
   itself, and cannot reach past what the search found.
2. **Choose it beside the question and keep it on the chat (recommended).** The number is visible
   where it matters, and an old chat still says how it was asked.
3. **A lasting setting for the whole app.** One choice, then forgotten. An answer would be slower or
   cut months later with nothing on the screen to say why. ADR-010 refused it for that reason.
4. **Let the app choose the number for each question.** No choice to make. Nothing measured says how
   to choose it.
5. **Spread ten passages over more papers.** At most one passage from each paper takes the
   across-papers questions from 6 papers to 10, for the same room in the window. It would suit a
   small local model. It also drops the second-best passage of the right paper. It is worth its own
   measure, and it is not part of this decision.

## What changes, if accepted

- The chat's stored setup gains the number. The question carries it, and it applies to that turn on.
- The two searches take their depth from the turn. The reranker's ceiling
  (`RERANK_CANDIDATE_CAP`) has to grow with it.
- The menu asks the window rule how many passages would fit the model in use, and says *about*.
- ADR-010 gains an amendment, and the slider leaves *Settings › Retrieval*.
- Tests: at 10 the passages and the prompt are the same as before, byte for byte; at 20, 30 and 40
  the search depth follows; the number survives a restart; the count of left-out passages is shown.

## Consequences

- **Slower on a computer without a graphics card.** The reranker reads every piece found: about 38
  at 10 passages, 74 at 20, 146 at 40 for the across-papers questions. On one
  busy computer, without its graphics card, that took 3.4 s for 38 pieces and 11 to 17 s for 74 to
  148. The menu should say that more passages take longer.
- **Dearer on a paid model.** The text sent grows with the number: about twice for 20.
- **Longer to read is not better answered.** Whether an answer improves with 20 or 40 passages is
  not measured here. The menu should not promise it.

## Confidence

- ✓ The window: counted with the app's own rule on 31 questions, checked against the model's count
  on two.
- ✓ The search's ceiling: read in the code and seen in the counts.
- ⚠ Twice the number as the right depth: chosen because it gives today's behaviour at 10 and nearly
  always fills the number asked for. Other multiples were not compared on answer quality.
- ⚠ Everything about a large library on one subject. No such library was measured.

**What would reverse it:** an evaluation on a large library about one subject in which 20 passages
give no better answers than 10, on a model that holds both. Then only point 4 would be worth keeping.
