import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { LibraryDocument } from '../core/types'
import {
  LARGE_FOLDER_ROWS,
  WHOLE_FOLDER,
  folderOf,
  folderRows,
  isUnfolded,
  pressArrow,
  readFolds,
} from './folderTree.ts'

const docs = (n: number): LibraryDocument[] =>
  Array.from({ length: n }, (_, i) => ({ id: `d${i}` }) as LibraryDocument)
const ids = (rows: LibraryDocument[]): string[] => rows.map((d) => d.id)

test('with no paper open every folder is folded', () => {
  assert.equal(isUnfolded({}, 'a', null), false)
})

test('the folder a paper was opened from is unfolded, and no other', () => {
  assert.equal(isUnfolded({}, 'a', 'a'), true)
  assert.equal(isUnfolded({}, 'b', 'a'), false)
})

test('what a person folds stays folded, whatever is opened from it', () => {
  const hand = pressArrow({}, 'a', 'a')
  assert.equal(isUnfolded(hand, 'a', 'a'), false)
  assert.equal(isUnfolded(hand, 'a', null), false)
})

test('what a person unfolds stays unfolded with no paper open', () => {
  const hand = pressArrow({}, 'a', null)
  assert.equal(isUnfolded(hand, 'a', null), true)
  assert.equal(isUnfolded(hand, 'a', 'b'), true)
})

test('a folder put back as it would be by itself follows the paper again', () => {
  const unfolded = pressArrow({}, 'a', null)
  assert.deepEqual(pressArrow(unfolded, 'a', null), {})
  const folded = pressArrow({}, 'a', 'a')
  assert.deepEqual(pressArrow(folded, 'a', 'a'), {})
})

test('the arrow always does what it shows, in every state', () => {
  for (const hand of [{}, { a: true }, { a: false }])
    for (const from of [null, 'a', 'b']) {
      const before = isUnfolded(hand, 'a', from)
      const after = pressArrow({ ...hand, z: true }, 'a', from)
      assert.equal(isUnfolded(after, 'a', from), !before)
      assert.equal(after.z, true)
    }
})

test('what was kept is read back; anything else is nothing', () => {
  assert.deepEqual(readFolds('{"a":true,"b":false,"c":"yes"}'), { a: true, b: false })
  for (const bad of [null, '', 'x', '[]', 'null', '3']) assert.deepEqual(readFolds(bad), {})
})

test('a list made over a folder belongs to it; one over the library to none', () => {
  assert.equal(folderOf({ kind: 'folder', value: 'a' }), 'a')
  assert.equal(folderOf({ kind: 'looks', folder: 'a' }), 'a')
  assert.equal(folderOf({ kind: 'metadata', folder: null }), null)
  assert.equal(folderOf({ kind: 'issue', value: 'no_text', folder: 'a', ids: [] }), 'a')
  assert.equal(folderOf({ kind: 'all' }), null)
  assert.equal(folderOf({ kind: 'type', value: 'pdf' }), null)
})

test('a small folder shows every document, in the list’s order', () => {
  assert.deepEqual(folderRows([], null), { rows: [], all: true })
  const { rows, all } = folderRows(docs(WHOLE_FOLDER), 'd4')
  assert.equal(all, true)
  assert.deepEqual(ids(rows), ids(docs(WHOLE_FOLDER)))
})

test('a large folder shows the open paper, then the ones after it', () => {
  const { rows, all } = folderRows(docs(WHOLE_FOLDER + 1), 'd3')
  assert.equal(all, false)
  assert.deepEqual(ids(rows), ['d3', 'd4', 'd5', 'd6', 'd7', 'd8'])
  assert.equal(rows.length, LARGE_FOLDER_ROWS)
})

test('a large folder starts at its first document when the open paper is not in it', () => {
  assert.deepEqual(ids(folderRows(docs(40), null).rows)[0], 'd0')
  assert.deepEqual(ids(folderRows(docs(40), 'elsewhere').rows)[0], 'd0')
})

test('pressing the next row goes through the whole of a large folder', () => {
  const all = docs(40)
  const seen = new Set<string>()
  let at = 'd0'
  for (let i = 0; i < all.length; i++) {
    seen.add(at)
    at = folderRows(all, at).rows[1].id
  }
  assert.equal(seen.size, all.length)
  assert.equal(at, 'd0')
})
