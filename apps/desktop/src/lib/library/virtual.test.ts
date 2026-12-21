import assert from 'node:assert/strict'
import { test } from 'node:test'

import { FIRST_DRAW, listWindow, scrollToShow } from './virtual.ts'

test('an empty list draws nothing', () => {
  assert.deepEqual(listWindow(0, 4, 100, 0, 800, 800), { start: 0, end: 0, padTop: 0, padBottom: 0 })
})

test('before a row is measured, the first items are drawn and nothing is padded', () => {
  assert.deepEqual(listWindow(10_000, 4, null, 5000, 800, 800), {
    start: 0,
    end: FIRST_DRAW,
    padTop: 0,
    padBottom: 0,
  })
  assert.equal(listWindow(12, 4, null, 0, 800, 800).end, 12)
})

test('at the top, the rows on screen and a screen below are drawn', () => {
  // 2,000 items, 5 a row, a row every 180 px: 400 rows. 900 px seen, 900 px drawn below.
  const w = listWindow(2000, 5, 180, 0, 900, 900)
  assert.equal(w.start, 0)
  assert.equal(w.end, 10 * 5) // ceil(1800 / 180) = 10 rows
  assert.equal(w.padTop, 0)
  assert.equal(w.padBottom, (400 - 10) * 180)
})

test('drawn rows and padding always add up to the whole list', () => {
  for (const top of [0, 1, 179, 180, 5000, 71_000, 72_000, 999_999]) {
    const w = listWindow(2003, 5, 180, top, 900, 900)
    const drawnRows = Math.ceil((w.end - w.start) / 5)
    assert.equal(w.padTop + drawnRows * 180 + w.padBottom, Math.ceil(2003 / 5) * 180, `at ${top}`)
    assert.equal(w.start % 5, 0, 'a window starts on a row')
    assert.ok(w.end > w.start, 'something is always drawn')
  }
})

test('in the middle, a screen above and below the view is drawn', () => {
  const w = listWindow(10_000, 1, 50, 10_000, 1000, 1000)
  assert.equal(w.start, (10_000 - 1000) / 50)
  assert.equal(w.end, (10_000 + 1000 + 1000) / 50)
})

test('scrolled past the end, the last rows are still drawn', () => {
  const w = listWindow(100, 4, 200, 1_000_000, 800, 800)
  assert.equal(w.end, 100)
  assert.equal(w.padBottom, 0)
  assert.ok(w.start < 100)
})

test('a list narrower than one tile is one column', () => {
  assert.deepEqual(listWindow(3, 0, 100, 0, 1000, 0), { start: 0, end: 3, padTop: 0, padBottom: 0 })
})

test('an item in view needs no scroll', () => {
  assert.equal(scrollToShow(12, 4, 100, 200, 400), null) // row 3: 300-400, view 200-600
})

test('an item above the view is brought to its top, one below to its bottom', () => {
  assert.equal(scrollToShow(0, 4, 100, 500, 400), 0)
  assert.equal(scrollToShow(40, 4, 100, 0, 400), 1000 + 100 - 400) // row 10
})
