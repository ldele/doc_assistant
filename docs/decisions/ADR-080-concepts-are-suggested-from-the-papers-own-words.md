<!-- status: active · updated: 2027-01-01 (proposed, a first form built to decide from) · class: append-only -->

# ADR-080 — Concepts are suggested from the papers' own words

- **Status:** proposed (2027-01-01). A first form is built, so the choices can be made on the screen
  and not on paper.
- **Date:** 2027-01-01
- **Deciders:** owner + Claude Code
- **Builds on:** [ADR-054](ADR-054-concepts-and-terms-names-and-forms.md) (concepts and terms),
  [ADR-017](ADR-017-concept-graph-ui-boundaries.md) (the Graph tab never writes the vocabulary),
  [ADR-018](ADR-018-graph-vocabulary-scope.md) (a concept is on the graph because someone chose it),
  [ADR-059](ADR-059-every-mention-of-a-concept-is-found-in-all-its-forms.md) (every mention).
- **In one sentence:** the app lists the names the library's papers use for what they are about,
  each with its sentences, and a person takes one on or says it is not a concept; nothing enters
  the vocabulary by itself.

**To decide:**

1. **Which sources.** *Recommended:* the three built, none with a model: a phrase several papers
   share and titles name, a phrase a paper spells out with its short form, the name a paper gives
   its own work.
2. **The order.** *Recommended:* phrases, then single words, then what one paper has; inside a
   group, documents times titles. Nothing is hidden for ranking low.
3. **What an answer writes.** *Recommended:* *Take on* makes the concept, or promotes the term that
   is there. *Not a concept* is remembered, so a later search does not offer it again. Both can be
   taken back.
4. **A short form.** *Recommended:* shown beside the name, never added as a form. See the example.
5. **Where it is.** *Recommended:* first in *Manage keywords*, open while there is no concept and
   one closed line after. The Graph tab's empty page leads there.
6. **When it runs.** *Recommended:* when asked. Not at every indexing run, which would be a cost
   nobody chose.
7. **A model as a fourth source** ([ADR-058](ADR-058-a-model-proposes-each-documents-keywords-with-evidence.md)).
   *Recommended:* later, judged against the answers given to these three.

## Worked example: a library nobody has curated

52 public papers, freshly indexed. The Graph tab says *No concept graph yet* and offers *Build the
graph*. That build gives an empty graph: the library has no concept, and no keyword either, since
the app never runs the keyword extraction.

*Look for concepts* takes 7 seconds and offers 373 names:

| Offered | Why | A good answer |
|---|---|---|
| recurrent neural network | 10 documents, 26 titles, short form RNN | take on |
| question answering | 7 documents, 35 titles, short form QA | take on |
| learning rate | 20 documents, 4 titles | not a concept, for most people |
| ColBERT | the name a paper gives its own work | take on, if that is the subject |

Fourteen taken on and one build of 2.6 seconds give a graph of 22 documents, with its links, its
gaps and every mention of each concept.

**Why a short form is not added.** *Batch normalization*, in four papers, is offered with *BN*.
In another paper of the same library *BN* is *bulimia nervosa*. As a form of the concept, *BN* would
count that paper for it. The finder (ADR-059) reads each paper's own definition instead, so *BN*
counts where the paper spelled it out and nowhere else.

## Context

The graph maps what a person chose (ADR-018), and nothing helped them choose. The two ways in were a
command line (`extract_keywords`, `seed_concepts`) and typing a name in *Manage keywords*. On the
public papers the extraction offers *nsubject* and *lemma*: words frequent in one paper and rare in
English, which is not what a paper is about.

What a paper is about is in its title. Every paper writes *experimental results*, and nobody puts it
in a title. The library holds its own titles and the title of every work it cites, which is many
more: that is what sorts the phrases here.

## Options

1. **Leave it to typing.** No work, and the tab stays empty for anyone who does not know why.
2. **Run the keyword extraction in the app.** Already written, and its words are not concepts.
3. **Ask a model for each paper's concepts** (ADR-058). It reads meaning, it costs a call per paper,
   and there is nothing yet to judge its answers against.
4. **Read the papers' own words, and ask the person.** Free, offline, each suggestion shows its
   evidence. *Chosen.*

## Consequences

- A new library reaches a graph without a command line.
- The list is derived (`concept_suggestions`, rebuilt whole). The answers are the person's
  (`concept_suggestion_answers`) and outlive a rebuild.
- Undo deletes a concept it made only if nobody added a form, a definition or a link to it. Otherwise
  the concept goes back to being a term.
- **What it misses:** a subject no title names and no paper abbreviates; two names for one thing are
  offered apart (*passage re-ranking*, *re-ranking*).
- **What is wrong in it:** general methods words (*learning rate*, *sample size*), and place and
  organisation names with a short form.
- **Cost:** one read of the library's text, 7 seconds for 52 papers. It grows with the text; it has
  not been measured on a large library.

## What would reverse it

Most of the first batches answered *Not a concept*. A model's list (option 3) would then come first.

## What was not checked

The list was read by Claude, on one public library, mostly about language models. How many
suggestions a person would take on has not been measured.
