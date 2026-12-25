import { test } from 'node:test'
import assert from 'node:assert/strict'

import { sendsNow, waitingNote } from './waiting.ts'

test('the note says why the question waits and that it will be sent', () => {
  assert.match(waitingNote('connecting'), /still opening.*sent as soon as it is open/)
  assert.match(waitingNote('down'), /not answering.*sent when it answers again/)
})

test('a waiting question goes once the engine is ready, and only then', () => {
  assert.equal(sendsNow(true, 'ready', 'What is attention?', false), true)
  assert.equal(sendsNow(true, 'connecting', 'What is attention?', false), false)
  assert.equal(sendsNow(true, 'down', 'What is attention?', false), false)
})

test('nothing goes when the box was emptied, nothing waited, or an answer is under way', () => {
  assert.equal(sendsNow(true, 'ready', '   ', false), false)
  assert.equal(sendsNow(false, 'ready', 'What is attention?', false), false)
  assert.equal(sendsNow(true, 'ready', 'What is attention?', true), false)
})
