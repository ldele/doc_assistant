// Whose list *Similar papers* shows, and its words (ADR-080).

import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { LibraryDocument, SimilarPaper, SimilarPapers } from '../core/types'
import { NOBODY, citedWords, noListWords, nowOpen, openedElsewhere, pressedInList, rowsOf } from './similar.ts'

const paper = (id: string, cites = false, cited = false): SimilarPaper => ({
  document_id: id,
  cites_it: cites,
  cited_by_it: cited,
})

test('the list stays while its papers are opened one after the other', () => {
  let w = openedElsewhere(NOBODY, 'a')
  w = nowOpen(pressedInList(w, 'b'), 'b')
  w = nowOpen(pressedInList(w, 'c'), 'c')
  assert.equal(w.of, 'a')
})

test('Back and Forward between papers of the list keep it too', () => {
  const w = pressedInList(openedElsewhere(NOBODY, 'a'), 'b')
  for (const id of ['a', 'b', 'a']) assert.equal(nowOpen(w, id), w)
})

test('a paper opened any other way has its own list, also when the list holds it', () => {
  const w = pressedInList(openedElsewhere(NOBODY, 'a'), 'b')
  assert.deepEqual(openedElsewhere(w, 'b'), { of: 'b', pressed: [] })
  assert.equal(nowOpen(w, 'z').of, 'z')
  // And the paper pressed in the old list is nobody's any more.
  assert.equal(nowOpen(openedElsewhere(w, 'z'), 'b').of, 'b')
})

test('the first paper of a session has its own list, however it was opened', () => {
  assert.equal(nowOpen(NOBODY, 'a').of, 'a')
  assert.equal(nowOpen({ of: null, pressed: ['a'] }, 'a').of, 'a')
})

test('the rows keep the order of the list and leave out a document that is gone', () => {
  const docs = ['x', 'y', 'z'].map((id) => ({ id }) as LibraryDocument)
  const rows = rowsOf([paper('z'), paper('gone'), paper('x')], docs)
  assert.deepEqual(rows.map((r) => r.doc.id), ['z', 'x'])
})

test('the hover text says which of the two cites the other', () => {
  assert.equal(citedWords(paper('b', true), 'A'), 'It cites “A”.')
  assert.equal(citedWords(paper('b', false, true), 'A'), '“A” cites it.')
  assert.equal(citedWords(paper('b', true, true), 'A'), 'It and “A” cite each other.')
  assert.equal(citedWords(paper('b'), 'A'), '')
})

test('a list that is not there says why, and never that nothing is similar', () => {
  const of = (state: SimilarPapers['state']) => noListWords({ state, close: [], n_close: 0, nearest: [] })
  assert.equal(of('ready'), null)
  for (const s of ['working', 'no_text', 'alone'] as const) {
    assert.ok(of(s))
    assert.doesNotMatch(of(s) ?? '', /no similar|nothing similar/i)
  }
})
