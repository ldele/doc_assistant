import { test } from 'node:test'
import assert from 'node:assert/strict'

import { ZOOM_STEPS, storedZoom, zoomAfter } from './zoom.ts'

test('plus and minus walk the steps, and stop at either end', () => {
  assert.equal(zoomAfter(100, 'zoom-in'), 110)
  assert.equal(zoomAfter(110, 'zoom-out'), 100)
  assert.equal(zoomAfter(100, 'zoom-out'), 90)
  assert.equal(zoomAfter(200, 'zoom-in'), 200)
  assert.equal(zoomAfter(50, 'zoom-out'), 50)
})

test('0 goes back to 100 % from anywhere', () => {
  for (const s of ZOOM_STEPS) assert.equal(zoomAfter(s, 'zoom-reset'), 100)
})

test('a stored level comes back; anything else is 100 %, so a bad value cannot hide the app', () => {
  assert.equal(storedZoom('125'), 125)
  for (const bad of [null, '', 'big', '0', '3', '99999', '-100', 'NaN']) assert.equal(storedZoom(bad), 100)
})
