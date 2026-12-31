import { test } from 'node:test'
import assert from 'node:assert/strict'

import { folderOf, isUnfolded, openedFrom, pressArrow, readFolds } from './folderTree.ts'

test('a folder nobody touched is folded', () => {
  assert.equal(isUnfolded({}, 'a'), false)
})

test('the arrow always does what it shows, and touches no other folder', () => {
  for (const folds of [{}, { a: true }, { a: false }]) {
    const after = pressArrow({ ...folds, z: true }, 'a')
    assert.equal(isUnfolded(after, 'a'), !isUnfolded(folds, 'a'))
    assert.equal(after.z, true)
  }
})

test('the folder a paper is opened from unfolds, and no other', () => {
  assert.deepEqual(openedFrom({}, 'a'), { a: true })
})

test('what a person folded stays folded when a paper is opened from it', () => {
  const folded = pressArrow({ a: true }, 'a')
  assert.equal(isUnfolded(openedFrom(folded, 'a'), 'a'), false)
})

test('a paper opened from the whole library unfolds nothing', () => {
  assert.deepEqual(openedFrom({ b: true }, null), { b: true })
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
