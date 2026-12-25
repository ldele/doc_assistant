import { test } from 'node:test'
import assert from 'node:assert/strict'

import { readStep } from './steps.ts'
import { canStop, leftNothing, newTurn, stopTurn, stoppedNote, takeEvent, type TurnState } from './turn.ts'

const take = (t: TurnState, ev: { event: string; data: string }) => takeEvent(t, ev, readStep)

const token = (data: string) => ({ event: 'token', data })
const step = (phase: string) => ({ event: 'step', data: JSON.stringify({ phase }) })
const result = (answer: string, stopped: boolean) => ({
  event: 'result', data: JSON.stringify({ answer, stopped }),
})

test('words add up until the result takes their place', () => {
  const t = newTurn(0, 'q')
  take(t, token('one '))
  take(t, token('two'))
  assert.equal(t.answer, 'one two')
  take(t, result('one two', false))
  assert.equal(t.result?.answer, 'one two')
  assert.equal(t.stopped, false)
})

test('what came nearest is said from the search on, and stays above the answer', () => {
  const documents = [{ document_id: 'd1', filename: 'a.pdf', passages: 2 }]
  const found = (more: object) => ({
    event: 'step', data: JSON.stringify({ phase: 'found', documents, ...more }),
  })
  const t = newTurn(0, 'q')
  take(t, found({ little: true }))
  take(t, step('checking'))
  take(t, result('An answer.', false))
  assert.deepEqual(t.nearest, { documents, scoped: false })

  const folder = newTurn(1, 'q')
  take(folder, found({ little: true, scope_documents: 3 }))
  assert.equal(folder.nearest?.scoped, true)

  const covered = newTurn(2, 'q')
  take(covered, found({}))
  assert.equal(covered.nearest, null)
})

test('after a stop no more words arrive, and the recorded answer stays', () => {
  const t = newTurn(0, 'q')
  take(t, token('one '))
  stopTurn(t)
  assert.equal(t.streaming, false)
  take(t, token('late'))
  take(t, step('checking'))
  take(t, { event: 'error', data: 'the connection closed' })
  assert.deepEqual([t.answer, t.step, t.error], ['one ', null, null])
  take(t, result('one ', true))
  assert.equal(t.result?.answer, 'one ')
  assert.equal(t.stopped, true)
})

test('stopped before the first word, there is no result to show', () => {
  const t = newTurn(0, 'q')
  stopTurn(t)
  take(t, result('', true))
  assert.equal(t.result, null)
  assert.equal(t.stopped, true)
})

test('an answer that finished before the stop reached it is whole', () => {
  const t = newTurn(0, 'q')
  take(t, token('all of it'))
  stopTurn(t)
  take(t, result('all of it', false))
  assert.equal(t.stopped, false)
  assert.equal(t.result?.answer, 'all of it')
})

test('an engine that does not know Stop sends no flag, which reads as not stopped', () => {
  const t = newTurn(0, 'q')
  take(t, { event: 'result', data: '{"answer":"x"}' })
  assert.equal(t.stopped, false)
})

test('Stop is offered from the press to the last word', () => {
  const t = newTurn(0, 'q')
  assert.equal(canStop(undefined), false)
  assert.equal(canStop(t), true)
  take(t, step('found'))
  assert.equal(canStop(t), true)
  take(t, step('checking'))
  assert.equal(canStop(t), false)
  assert.equal(canStop({ ...newTurn(1, 'q'), streaming: false }), false)
})

test('the note says what is missing', () => {
  assert.match(stoppedNote(' '), /Nothing was saved/)
  assert.match(stoppedNote('some words'), /not checked/)
  assert.doesNotMatch(stoppedNote('some words'), /bill/)
  assert.match(stoppedNote('some words', true), /may still bill/)
  assert.doesNotMatch(stoppedNote('', true), /bill/)
})

test('only a question with nothing to show for it is replaced when asked again', () => {
  const failed = { ...newTurn(0, 'q'), answer: 'half', error: 'the model is not answering' }
  assert.equal(leftNothing(failed), true)
  const early = newTurn(0, 'q')
  stopTurn(early)
  take(early, result('', true))
  assert.equal(leftNothing(early), true)
  const partway = newTurn(0, 'q')
  take(partway, token('one '))
  stopTurn(partway)
  assert.equal(leftNothing(partway), false, 'its words are on screen before the record arrives')
  take(partway, result('one ', true))
  assert.equal(leftNothing(partway), false)
})
