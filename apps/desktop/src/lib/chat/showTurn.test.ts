import { test } from 'node:test'
import assert from 'node:assert/strict'

import { findWords, placeFor } from './showTurn.ts'

const found = (text: string, words: string): string | null => {
  const at = findWords(text, words)
  return at && text.slice(at.start, at.end)
}

test('the words are found as the page shows them, whatever space the page put between them', () => {
  assert.equal(found('We use Dense\n  Retrieval here', 'dense retrieval'), 'Dense\n  Retrieval')
  assert.equal(found('first pointsecond point', 'point second'), 'pointsecond')
  assert.equal(found('a [cost] of 3.5 (approx)', '[cost] of 3.5 ('), '[cost] of 3.5 (')
  assert.equal(found('nothing here', 'absent'), null)
  assert.equal(found('anything', '  '), null)
})

test('the turn goes to the top of the pane; far down a long answer, the words come into view', () => {
  assert.equal(placeFor(1000, 1100, 600), 992) // both show
  assert.equal(placeFor(1000, null, 600), 992) // words not found: the turn
  assert.equal(placeFor(1000, 5000, 600), 4800) // a third of the way down
  assert.equal(placeFor(3, null, 600), 0)
})
