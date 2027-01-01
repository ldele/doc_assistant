import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { LookFinding } from '../core/types/needsALook.ts'
import { lookKey, looksLeft, LOOK_BUTTONS, offerShown, olderDetail, olderTitle, toCheckLeft } from './needsALook.ts'

const finding = (kind: string, name = 'x'): LookFinding => ({
  kind,
  text: '',
  effect: '',
  action: 'pages',
  finding: name,
  page: null,
})

test('a paper is counted until everything found in it is called fine', () => {
  const documents = [
    { document_id: 'a', findings: [finding('pages'), finding('details')] },
    { document_id: 'b', findings: [finding('pages')] },
  ]
  assert.equal(looksLeft(documents, new Set()), 2)
  assert.equal(looksLeft(documents, new Set([lookKey('a', finding('pages'))])), 2)
  assert.equal(looksLeft(documents, new Set([lookKey('b', finding('pages'))])), 1)
  assert.equal(looksLeft(documents, new Set([lookKey('b', finding('pages', 'other'))])), 2)
})

test('the offer: until Not now, and again with the next version', () => {
  assert.equal(offerShown(28, '0.9.0 ab', null), true)
  assert.equal(offerShown(28, '0.9.0 ab', '0.9.0 ab'), false)
  assert.equal(offerShown(28, '0.9.1 ab', '0.9.0 ab'), true)
  assert.equal(offerShown(0, '0.9.0 ab', null), false)
  assert.equal(offerShown(28, null, null), false)
})

test('the offer’s words, for one paper and for many', () => {
  assert.equal(olderTitle(1), '1 paper was read by an older version of Provenote')
  assert.equal(olderTitle(1234), '1,234 papers were read by an older version of Provenote')
  assert.match(olderDetail(1), /^Chat works with it as it is\. Reading it again adds its references/)
  assert.match(olderDetail(28), /^Chat works with them as they are\. .* Each one can take/)
})

test('a button that opens a window which asks for something ends in …', () => {
  assert.ok(LOOK_BUTTONS.metadata.label.endsWith('…'))
  assert.ok(Object.values(LOOK_BUTTONS).every((b) => b.label && b.tip))
})

test('metadata to check is counted by paper, in the open folder, until all of it is fine', () => {
  const field = (kind: string) => ({ field: 'year' as const, missing: true, label: 'missing', kind, finding: 'x' })
  const metadata = [
    { document_id: 'a', fields: [field('field_year'), field('field_authors')] },
    { document_id: 'b', fields: [field('field_year')] },
  ]
  assert.equal(toCheckLeft(metadata, new Set()), 2)
  assert.equal(toCheckLeft(metadata, new Set(), (id) => id === 'b'), 1)
  assert.equal(toCheckLeft(metadata, new Set([lookKey('b', field('field_year'))])), 1)
  assert.equal(toCheckLeft(metadata, new Set([lookKey('a', field('field_year'))])), 2)
})
