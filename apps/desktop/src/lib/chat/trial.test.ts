import { test } from 'node:test'
import assert from 'node:assert/strict'

import { changesSearch, difference, trialParts } from './trial.ts'

test('nothing changed says nothing', () => {
  assert.deepEqual(trialParts({}), [])
  assert.deepEqual(trialParts({ top_k: null, use_multi_query: null }), [])
})

test('each change is said, a switched-off one too', () => {
  assert.deepEqual(trialParts({ top_k: 15 }), ['15 passages per answer'])
  assert.deepEqual(trialParts({ top_k: 1 }), ['1 passage per answer'])
  assert.equal(trialParts({ use_multi_query: false }).length, 1)
  assert.equal(
    trialParts({
      top_k: 5,
      synthesis_mode: 'human',
      use_multi_query: true,
      reviewer_evidence_chars: 3000,
      epistemics_markers_enabled: false,
    }).join(' · '),
    '5 passages per answer · passages only, no written answer · also searching reworded questions · the reviewer reads 3,000 characters · contested and superseded chips off',
  )
})

test('only what changes the search can be compared', () => {
  assert.equal(changesSearch({ top_k: 15 }), true)
  assert.equal(changesSearch({ use_multi_query: false }), true)
  assert.equal(changesSearch({ synthesis_mode: 'human', reviewer_evidence_chars: 3000 }), false)
})

test('a control back at its default is no change', () => {
  assert.equal(difference(10, 10), null)
  assert.equal(difference(15, 10), 15)
  assert.equal(difference(false, false), null)
  assert.equal(difference(false, true), false)
})
