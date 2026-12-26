import assert from 'node:assert/strict'
import { test } from 'node:test'

import { broadSummary, formsChangedNotice, referenceSummary, shownLabel, shownName } from './labels.ts'

test('a concept the library writes in a case is shown as written (ADR-053 decision 3)', () => {
  assert.equal(shownLabel({ label: 'din', written: 'dIN' }), 'dIN')
  assert.equal(shownLabel({ label: 'cre', written: 'Cre' }), 'Cre')
})

test('without a written form the stored label is shown', () => {
  assert.equal(shownLabel({ label: 'beta' }), 'beta')
  assert.equal(shownLabel({ label: 'beta', written: null }), 'beta')
})

test('a payload with its own field names follows the same rule (ADR-054)', () => {
  assert.equal(shownName('cre', 'Cre'), 'Cre')
  assert.equal(shownName('beta', null), 'beta')
  assert.equal(shownName('beta'), 'beta')
})

test('the broad count is stated beside presence, with the forms that carry it', () => {
  assert.equal(broadSummary(7, ['distillation']), '7 more through the broad form distillation')
  assert.equal(
    broadSummary(3, ['contrastive', 'nce']),
    '3 more through the broad forms contrastive, nce',
  )
})

test('nothing beside presence says nothing', () => {
  assert.equal(broadSummary(0, []), '')
  assert.equal(broadSummary(0, ['distillation']), '')
  assert.equal(broadSummary(2, []), '')
})

// A concept changed since a graph that recorded no form lists: the name is all there is to say.
const only = (...names: string[]) => names.map((name) => ({ name, changes: [] }))

test('a mention in a reference list is stated apart from the documents (ROADMAP 95)', () => {
  assert.equal(referenceSummary(0, 0), '')
  assert.equal(
    referenceSummary(1, 1),
    'Also named in the reference list of 1 document. Its own text does not name it, so it is not counted above.',
  )
  assert.equal(
    referenceSummary(1, 0),
    'Also named in the reference list of 1 document, which names it in its own text too.',
  )
  assert.equal(
    referenceSummary(1200, 3),
    'Also named in the reference lists of 1,200 documents. 3 of them never name it in the text itself, so those are not counted above.',
  )
  assert.equal(
    referenceSummary(4, 0),
    'Also named in the reference lists of 4 documents, which name it in their own text too.',
  )
  assert.match(referenceSummary(4, 4), /None of them names it in the text itself/)
})

test('the notice says which form changed, and how (KI-68)', () => {
  assert.equal(
    formsChangedNotice([
      {
        name: 'Cre',
        changes: [
          { change: 'added_broad', form: 'cre line' },
          { change: 'now_exact', form: 'recombinase' },
        ],
      },
      { name: 'din', changes: [{ change: 'renamed', form: 'dIN neuron' }] },
      { name: 'pose', changes: [] },
    ]),
    'Name or forms changed since this graph was built: Cre (added “cre line” as broad, “recombinase” is now exact); din (now named “dIN neuron”); pose.',
  )
})

test('past three changes to one concept the notice counts the rest', () => {
  const changes = ['a', 'b', 'c', 'd', 'e'].map((form) => ({ change: 'removed' as const, form }))
  assert.equal(
    formsChangedNotice([{ name: 'Cre', changes }]),
    'Name or forms changed since this graph was built: Cre (removed “a”, removed “b”, removed “c” and 2 more).',
  )
})

test('the graph names the concepts whose forms changed since it was built', () => {
  assert.equal(formsChangedNotice([]), '')
  assert.equal(
    formsChangedNotice(only('Cre')),
    'Name or forms changed since this graph was built: Cre.',
  )
  assert.equal(
    formsChangedNotice(only('Cre', 'dIN', 'pose')),
    'Name or forms changed since this graph was built: Cre, dIN, pose.',
  )
})

test('a graph with no record of its forms says it cannot tell, and claims no change', () => {
  const notice = formsChangedNotice([], false)
  assert.match(notice, /cannot tell whether they changed/)
  assert.doesNotMatch(notice, /changed since/)
  // Names are not listed: with no record there is no comparison to have produced them.
  assert.equal(formsChangedNotice(only('Cre'), false), notice)
})

test('past three names the notice counts the rest instead of listing them', () => {
  assert.equal(
    formsChangedNotice(only('a', 'b', 'c', 'd', 'e')),
    'Name or forms changed since this graph was built: a, b, c and 2 more.',
  )
})
