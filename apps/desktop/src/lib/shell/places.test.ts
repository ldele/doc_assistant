import { test } from 'node:test'
import assert from 'node:assert/strict'

import { END, chatKey, forgetPlace, libraryKey, openingPlace, placeOf, rememberPlace } from './places.ts'

test('a list nobody scrolled has no place, and forgetting one gives that back', () => {
  const key = chatKey('never-opened')
  assert.equal(placeOf(key), null)
  rememberPlace(key, 120)
  assert.equal(placeOf(key), 120)
  forgetPlace(key)
  assert.equal(placeOf(key), null)
})

test('the top is a place: a reader who scrolled back up is not sent to a default', () => {
  const key = chatKey('scrolled-back')
  rememberPlace(key, 300)
  rememberPlace(key, 0)
  assert.equal(placeOf(key), 0)
})

test('each folder, layout and order keeps its own place', () => {
  const keys = [
    libraryKey('all', '', 'grid', 'added'),
    libraryKey('folder', 'f1', 'grid', 'added'),
    libraryKey('folder', 'f1', 'list', 'added'),
    libraryKey('folder', 'f1', 'grid', 'title'),
    libraryKey('folder', 'f1","grid', 'grid', 'added'),
    chatKey('f1'),
  ]
  assert.equal(new Set(keys).size, keys.length)
  keys.forEach((k, i) => rememberPlace(k, i + 1))
  assert.deepEqual(keys.map(placeOf), [1, 2, 3, 4, 5, 6])
})

test('a past chat opens at its latest question, with a little room above', () => {
  assert.equal(openingPlace([80, 900, 2100]), 2092)
})

test('a past chat with one question, or none, opens at the very top', () => {
  assert.equal(openingPlace([80]), 0)
  assert.equal(openingPlace([]), 0)
})

test('the end is past any list length', () => {
  assert.ok(END > Number.MAX_SAFE_INTEGER)
})
