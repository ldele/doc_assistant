import { test } from 'node:test'
import assert from 'node:assert/strict'
import { listAgainstNow, listDoubts, listTitle, placeLine, previewRows, typedPage } from './marking.ts'
import type { TriedEntry, TriedList } from '../core/types/referenceList.ts'

const P = { page: 1, x: 0.1, y: 0.1 }

function list(count: number, over: Partial<TriedList> = {}, changes: Record<number, TriedEntry['change']> = {}): TriedList {
  return {
    first: P,
    last: P,
    first_words: '',
    last_words: '',
    columns: 2,
    numbered: true,
    entries: Array.from({ length: count }, (_, i) => ({ number: String(i + 1), text: `Entry ${i + 1}`, change: changes[i] ?? null })),
    skipped: [],
    now: count,
    gone: 0,
    areas: [],
    ...over,
  }
}

test('the count comes with its numbers when the list has them', () => {
  assert.equal(listTitle(list(76)), '76 entries, 1 to 76')
  assert.equal(listTitle(list(1)), '1 entry')
  assert.equal(listTitle(list(1200, { numbered: false })), '1,200 entries')
  assert.equal(listTitle(list(0)), '0 entries')
})

test('what changes against the list the app has', () => {
  assert.equal(
    listAgainstNow(list(76, { now: 75 }, { 7: 'renumbered', 8: 'new' })),
    'The app has 75 now. 1 is new, and 1 gets its right number.',
  )
  assert.equal(listAgainstNow(list(3)), 'The app has 3 now. This list is the same.')
  assert.equal(listAgainstNow(list(3, { now: 0 }, { 0: 'new' })), 'The app has none now.')
  assert.equal(listAgainstNow(list(2, { now: 5, gone: 3 })), 'The app has 5 now.')
})

test('entries that would go, and numbers still missing, are said', () => {
  assert.deepEqual(listDoubts(list(3)), [])
  assert.deepEqual(listDoubts(list(2, { now: 5, gone: 3 })), ["3 entries of the app's list are not in this one, and would go."])
  assert.deepEqual(listDoubts(list(2, { skipped: [9] })), ['Number 9 is not in it.'])
  assert.deepEqual(listDoubts(list(2, { skipped: [1, 2, 3, 4, 5, 6, 7] })), ['Numbers 1, 2, 3, 4, 5 and 2 more are not in it.'])
})

test('the preview holds the ends and what changed, and never grows with the list', () => {
  assert.deepEqual(previewRows(list(3).entries), [0, 1, 2])
  assert.deepEqual(previewRows(list(76, {}, { 7: 'renumbered', 8: 'new' }).entries), [0, 1, 2, 6, 7, 8, 9, 75])
  const all = previewRows(list(500, {}, Object.fromEntries(Array.from({ length: 500 }, (_, i) => [i, 'new' as const]))).entries)
  assert.equal(all.length, 8)
  assert.equal(all.at(-1), 499)
})

test('the place says its pages and its day', () => {
  const p = { first_page: 12, last_page: 14, marked_at: '2026-12-29T10:00:00Z', lost: false }
  assert.equal(placeLine(p, '29 Dec 2026'), 'From the place you marked, pages 12 to 14, 29 Dec 2026')
  assert.match(placeLine({ ...p, last_page: 12 }, 'today'), /, page 12, /)
})

test('a typed page is a whole number or nothing', () => {
  assert.equal(typedPage(' 12 '), 12)
  for (const bad of ['', 'xii', '1.5', '-2']) assert.equal(typedPage(bad), null)
})
