// What the screens say around the text check's own sentences (ROADMAP 121).

import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { DocumentHealth } from '../core/types/documentHealth.ts'
import { flaggedLine, flaggedRest, measuredLine, reasonsLead, verdictLine } from './health.ts'

const MEANINGS = { healthy: 'The amounts look normal.', marginal: 'Something is low.', broken: 'Most is missing.' }

function health(over: Partial<DocumentHealth> = {}): DocumentHealth {
  return { document_id: 'd', name: 'D', status: 'healthy', now: 'healthy', reasons: [], measured: [], ...over }
}

test('the verdict comes with its meaning', () => {
  assert.equal(verdictLine(health(), MEANINGS), 'This document is healthy. The amounts look normal.')
})

test('a verdict that changed since is said, and the kept one still leads', () => {
  assert.equal(
    verdictLine(health({ now: 'marginal' }), MEANINGS),
    'This document is healthy. The amounts look normal. Checked again now, it is marginal.',
  )
})

test('a document never checked is not called healthy', () => {
  assert.match(verdictLine(health({ status: null }), MEANINGS), /^Not checked when/)
  assert.equal(
    verdictLine(health({ status: null, now: null }), MEANINGS),
    'Not checked when this document was indexed.',
  )
})

test('reasons are introduced for what they are, and their absence is explained', () => {
  assert.equal(reasonsLead(health()), null)
  assert.match(reasonsLead(health({ reasons: ['x'] }))!, /without changing the result/)
  assert.equal(reasonsLead(health({ status: 'marginal', now: 'marginal', reasons: ['x'] })), 'Why:')
  assert.match(reasonsLead(health({ now: null }))!, /not known/)
})

test('what was measured is one line, or none', () => {
  assert.equal(measuredLine(health()), null)
  assert.equal(measuredLine(health({ measured: ['a', 'b'] })), 'Measured: a; b.')
})

test('a capped list says how many it leaves out', () => {
  assert.equal(flaggedRest(3, 3), null)
  assert.match(flaggedRest(1220, 20)!, /^1,200 more/)
})

test('a flagged document always says why, or why not', () => {
  assert.equal(flaggedLine(health({ status: 'broken', now: 'broken', reasons: ['No text.'] })), 'Broken. No text.')
  // Flagged under older rules: a bare "Marginal." would leave the reader with nothing.
  assert.equal(flaggedLine(health({ status: 'marginal' })), 'Marginal. Checked again now, it is healthy.')
  assert.match(flaggedLine(health({ status: 'marginal', now: null })), /not known/)
})
