import { strict as assert } from 'node:assert'
import { test } from 'node:test'

import { linkedQuestion, nothingToAdd, skippedSentence } from './catalogue.ts'

test('the dominant reason leads', () => {
  const sentence = skippedSentence({
    'in the Zotero trash': 3,
    'a web-page snapshot': 412,
    'not downloaded to this computer': 88,
  })
  assert.equal(
    sentence,
    '412 a web-page snapshot · 88 not downloaded to this computer · 3 in the Zotero trash',
  )
})

test('ties are ordered by reason, so the sentence is stable between runs', () => {
  assert.equal(skippedSentence({ beta: 2, alpha: 2 }), '2 alpha · 2 beta')
})

test('a zero count is not worth a clause', () => {
  assert.equal(skippedSentence({ 'in the Zotero trash': 0, 'a web-page snapshot': 4 }), '4 a web-page snapshot')
})

test('no reasons at all is the empty string, not "undefined"', () => {
  assert.equal(skippedSentence({}), '')
})

test('an empty library and a fully filtered one say different things', () => {
  // The two need different next steps from the user; one message for both would hide which
  // happened.
  assert.equal(nothingToAdd({}), 'That Zotero library has no documents in it yet.')
  assert.equal(
    nothingToAdd({ 'a web-page snapshot': 12 }),
    'Nothing to add from that library: 12 a web-page snapshot.',
  )
})

test('the folder is asked for only when no linked file was found', () => {
  assert.equal(linkedQuestion({ found: 9, linked: 0, linked_found: 0 }, null), null)
  assert.equal(linkedQuestion({ found: 9, linked: 4, linked_found: 1 }, 'D:/Papers'), null)
  const both = linkedQuestion({ found: 1200, linked: 1, linked_found: 0 }, null)
  assert.match(both ?? '', /^Found 1,200 files\. Zotero links 1 more file from a folder of yours/)
  const alone = linkedQuestion({ found: 0, linked: 12, linked_found: 0 }, null)
  assert.match(alone ?? '', /^Zotero links 12 files from a folder of yours, and does not say which/)
})

test('a folder that holds none of them is named, so it can be changed', () => {
  const wrong = linkedQuestion({ found: 9, linked: 4, linked_found: 0 }, 'D:/Papers')
  assert.equal(wrong, 'Zotero links 4 files from a folder of yours, but not from D:/Papers.')
})
