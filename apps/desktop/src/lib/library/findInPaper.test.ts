import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { DocumentFind, FoundLine } from '../core/types/findInDocument.ts'
import type { LibraryDocument } from '../core/types/library.ts'
import {
  cutAt,
  findRows,
  foundCount,
  leadOf,
  moreLines,
  nothingFound,
  onPageSentence,
  PAPERS_SHOWN,
  stepRow,
  titlesFirst,
  unreadPages,
} from './findInPaper.ts'

const line = (page: number | null): FoundLine => ({
  page,
  count: 1,
  before: '',
  match: 'ring',
  after: '',
  wide_before: null,
  wide_after: null,
})
const find = (over: Partial<DocumentFind> = {}): DocumentFind => ({
  document_id: 'd',
  state: 'found',
  pages: true,
  total: 9,
  lines: [1, 2, 3, 4, 5, 6, 7].map(line),
  pages_without_text: 0,
  ...over,
})
const papers = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `p${i}` }) as LibraryDocument)

test('this paper first, then the others, each cut to what fits', () => {
  const rows = findRows(find(), false, papers(12))
  assert.deepEqual(rows.map((r) => r.kind), [...Array(5).fill('line'), ...Array(PAPERS_SHOWN).fill('paper')])
  assert.equal(findRows(find(), true, []).length, 7)
  assert.deepEqual(findRows(null, false, []), [])
})

test('a paper with the words in its title comes before one with them in its file name', () => {
  const doc = (id: string, title: string | null, filename: string) => ({ id, title, filename }) as LibraryDocument
  const got = titlesFirst([doc('a', 'Aligning', 'nmt_attention.pdf'), doc('b', 'Attention', 'b.pdf'), doc('c', null, 'attention.pdf')], 'attention')
  assert.deepEqual(got.map((d) => d.id), ['b', 'c', 'a'])
})

test('the arrow keys stop at both ends, and start at the first', () => {
  const rows = findRows(find(), false, papers(1))
  assert.equal(stepRow(rows, null, 1)?.key, 'line 0')
  assert.equal(stepRow(rows, 'line 0', -1)?.key, 'line 0')
  assert.equal(stepRow(rows, 'line 4', 1)?.key, 'paper p0')
  assert.equal(stepRow(rows, 'paper p0', 1)?.key, 'paper p0')
  assert.equal(stepRow([], null, 1), null)
})

test('pages are counted as pages, and places as places', () => {
  assert.equal(foundCount(find()), '7 pages')
  assert.equal(foundCount(find({ lines: [line(1)] })), '1 page')
  assert.equal(foundCount(find({ pages: false, total: 1234 })), '1,234 places')
  assert.equal(foundCount(find({ state: 'none' })), '')
  assert.equal(moreLines(find(), false), '2 more pages')
  assert.equal(moreLines(find({ pages: false, total: 300 }), false), '295 more places')
  assert.equal(moreLines(find(), true), 'Show fewer')
  assert.equal(moreLines(find({ lines: [line(1)] }), false), null)
})

test('the words before a match are cut at a word, so the match stays in view', () => {
  assert.equal(leadOf('a detached '), 'a detached ')
  const cut = leadOf('…of whether or not there exists some underlying ')
  assert.match(cut, /^…\S.* underlying $/)
  assert.ok(cut.length <= 33)
})

test('nothing found says why, and never more than is known', () => {
  assert.equal(nothingFound(find()), null)
  assert.equal(nothingFound(null), null)
  assert.equal(nothingFound(find({ state: 'too_short' })), 'Type one more letter.')
  assert.match(nothingFound(find({ state: 'no_text' })) ?? '', /not on this computer/)
  const none = find({ state: 'none', total: 0, lines: [], pages_without_text: 5 })
  assert.equal(nothingFound(none), 'Not in this paper.')
  assert.equal(unreadPages(none), '5 pages gave no text, so it could still be on them.')
  assert.equal(unreadPages(find({ pages_without_text: 1 })), '1 page gave no text, so there may be more.')
  assert.equal(unreadPages(find()), null)
})

test('under the page: marked, listed but not placed, or not there', () => {
  assert.match(onPageSentence('ring', 'marked', true), /is marked on this page/)
  assert.match(onPageSentence('ring', 'not_found', true), /could not be found/)
  assert.match(onPageSentence('ring', 'not_found', false), /is not on this page/)
})

test('the words are cut out of a name as it is written', () => {
  assert.deepEqual(cutAt('Neural Turing Machines', 'turing'), ['Neural ', 'Turing', ' Machines'])
  assert.equal(cutAt('Neural', 'ring'), null)
  assert.equal(cutAt('Neural', ''), null)
})
