import { mock, test } from 'node:test'
import assert from 'node:assert/strict'

import { REST_MS, type Asked, createAsker } from './asked.ts'

function setup() {
  const seen: Asked<string>[] = []
  const calls: { text: string; signal: AbortSignal; done: (v: string) => void; fail: (e: Error) => void }[] = []
  const asker = createAsker<string>(
    (text, signal) => new Promise((done, fail) => calls.push({ text, signal, done, fail })),
    (a) => seen.push(a),
  )
  return { asker, calls, last: () => seen.at(-1) }
}
const settle = () => new Promise<void>((r) => setImmediate(r))

test('typing a word asks once, when it rests', (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const { asker, calls, last } = setup()
  for (const q of ['z', 'ze', 'zeb']) {
    asker.ask(q)
    t.mock.timers.tick(REST_MS - 1)
  }
  assert.equal(calls.length, 0)
  assert.deepEqual(last(), { state: 'looking' })
  t.mock.timers.tick(1)
  assert.deepEqual(calls.map((c) => c.text), ['zeb'])
})

test('an answer to words since changed never shows', async () => {
  const { asker, calls, last } = setup()
  asker.ask('old', true)
  asker.ask('new', true)
  assert.equal(calls[0].signal.aborted, true)
  calls[1].done('new found')
  await settle()
  calls[0].done('old found')
  await settle()
  assert.deepEqual(last(), { state: 'found', found: 'new found' })
})

test('a failure is said, but not that of a request that was dropped', async () => {
  const quiet = mock.method(console, 'error', () => {})
  const { asker, calls, last } = setup()
  asker.ask('a', true)
  calls[0].fail(new Error('no'))
  await settle()
  assert.deepEqual(last(), { state: 'failed' })
  asker.ask('b', true)
  asker.drop()
  calls[1].fail(new Error('aborted'))
  await settle()
  assert.deepEqual(last(), { state: 'idle' })
  quiet.mock.restore()
})
