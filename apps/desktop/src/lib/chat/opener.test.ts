import { mock, test } from 'node:test'
import assert from 'node:assert/strict'

import { NOTICE_MS, type Opening, createOpener } from './opener.ts'

/** An opener whose chats arrive when the test says so, and every state it reported. */
function setup() {
  const seen: (Opening | null)[] = []
  const waiting = new Map<string, { done: (v: string) => void; fail: (e: Error) => void }>()
  const opener = createOpener<string>(
    (id) => new Promise((done, fail) => waiting.set(id, { done, fail })),
    (o) => seen.push(o),
  )
  return { opener, seen, waiting, last: () => seen.at(-1) ?? null }
}

test('the pressed chat is marked before the engine answers', async () => {
  const { opener, waiting, last } = setup()
  const got = opener.open('a')
  assert.deepEqual(last(), { id: 'a', slow: false, failed: false })
  waiting.get('a')!.done('chat a')
  assert.equal(await got, 'chat a')
  assert.equal(last(), null)
})

test('a line about it appears only once it is slow, and goes when the chat arrives', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const { opener, waiting, last } = setup()
  const got = opener.open('a')
  t.mock.timers.tick(NOTICE_MS - 1)
  assert.equal(last()?.slow, false)
  t.mock.timers.tick(1)
  assert.equal(last()?.slow, true)
  waiting.get('a')!.done('chat a')
  await got
  assert.equal(last(), null)
  t.mock.timers.tick(10_000)
  assert.equal(last(), null)
})

test('a failure stays on show until it is cancelled', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const log = mock.method(console, 'error', () => {})
  const { opener, waiting, last } = setup()
  const got = opener.open('a')
  waiting.get('a')!.fail(new Error('engine gone'))
  assert.equal(await got, null)
  t.mock.timers.tick(10_000)
  assert.deepEqual(last(), { id: 'a', slow: false, failed: true })
  opener.cancel()
  assert.equal(last(), null)
  log.mock.restore()
})

test('the last press wins, whichever chat arrives first', async () => {
  const { opener, waiting, last } = setup()
  const a = opener.open('a')
  const b = opener.open('b')
  waiting.get('b')!.done('chat b')
  assert.equal(await b, 'chat b')
  waiting.get('a')!.done('chat a')
  assert.equal(await a, null)
  assert.equal(last(), null)
})

test('a chat cancelled while it is read does not open, and its failure is not shown', async () => {
  const { opener, waiting, last } = setup()
  const a = opener.open('a')
  opener.cancel()
  waiting.get('a')!.fail(new Error('too late'))
  assert.equal(await a, null)
  assert.equal(last(), null)
})
