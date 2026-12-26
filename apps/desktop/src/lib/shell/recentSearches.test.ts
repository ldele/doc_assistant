import { test } from 'node:test'
import assert from 'node:assert/strict'

import { KEPT, loadSearches, saveSearches, withSearch, withoutSearch } from './recentSearches.ts'

function store(first: Record<string, string> = {}) {
  const data = { ...first }
  return {
    data,
    getItem: (k: string) => data[k] ?? null,
    setItem: (k: string, v: string) => void (data[k] = v),
    removeItem: (k: string) => void delete data[k],
  }
}

test('the newest search comes first and only the last five stay', () => {
  let list: string[] = []
  for (const q of ['one', 'two', 'three', 'four', 'five', 'six']) list = withSearch(list, q)
  assert.deepEqual(list, ['six', 'five', 'four', 'three', 'two'])
  assert.equal(list.length, KEPT)
})

test('the same search again moves to the front instead of listing twice', () => {
  assert.deepEqual(withSearch(['b', 'Dense  Retrieval'].map((x) => x.replace('  ', ' ')), ' dense   retrieval '), [
    'dense retrieval',
    'b',
  ])
})

test('nothing, one letter and a pasted page are not searches to keep', () => {
  for (const q of ['', '   ', 'a', 'x'.repeat(500)]) assert.deepEqual(withSearch(['kept'], q), ['kept'])
})

test('one search can be removed and the others stay', () => {
  assert.deepEqual(withoutSearch(['a', 'B', 'c'], 'b'), ['a', 'c'])
})

test('the list comes back from storage, and removing all of it leaves nothing there', () => {
  const s = store()
  saveSearches(s, ['bm25', 'colbert'])
  assert.deepEqual(loadSearches(s), ['bm25', 'colbert'])
  saveSearches(s, [])
  assert.deepEqual(s.data, {})
  assert.deepEqual(loadSearches(s), [])
})

test('storage that is broken, foreign or closed reads as an empty list and never throws', () => {
  for (const bad of ['{', '"x"', '{"a":1}', 'null']) assert.deepEqual(loadSearches(store({ recentSearches: bad })), [])
  assert.deepEqual(loadSearches(store({ recentSearches: '[1,"ok",null,""]' })), ['ok'])
  assert.deepEqual(loadSearches(null), [])
  const closed = { getItem: () => null, setItem: () => { throw new Error('full') }, removeItem: () => {} }
  assert.doesNotThrow(() => saveSearches(closed, ['a']))
})
