import { test } from 'node:test'
import assert from 'node:assert/strict'

import { goesNow, queueNote, queued, type QueueState } from './queue.ts'

const free: QueueState = { status: 'ready', sending: false, paused: false }

test('the first in line goes once nothing is in its way', () => {
  const line = [queued('one'), queued('two')]
  assert.equal(goesNow(line, free)?.text, 'one')
  assert.equal(goesNow(line, { ...free, sending: true }), null)
  assert.equal(goesNow(line, { ...free, status: 'down' }), null)
  assert.equal(goesNow(line, { ...free, status: 'connecting' }), null)
  assert.equal(goesNow([], free), null)
})

test('after a failed question the line waits for the reader', () => {
  assert.equal(goesNow([queued('one')], { ...free, paused: true }), null)
})

test('the same words queued twice are two questions', () => {
  assert.notEqual(queued('again').id, queued('again').id)
})

test('the note says when they go, and why they do not', () => {
  assert.equal(queueNote(1, { ...free, sending: true }), 'Sent when this answer ends.')
  assert.match(queueNote(2, { ...free, sending: true }), /one by one/)
  assert.match(queueNote(1, { ...free, paused: true }), /got no answer, so this one waits/)
  assert.match(queueNote(2, { ...free, paused: true }), /so these wait/)
  // The engine being away comes first: *Send now* could not work.
  assert.match(queueNote(1, { ...free, status: 'down', paused: true }), /engine is not answering/)
})
