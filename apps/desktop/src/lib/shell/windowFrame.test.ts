import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  GRIPS,
  MIN_HEIGHT,
  MIN_WIDTH,
  isDrag,
  keptInside,
  moved,
  onTitleRow,
  resized,
  type Place,
  type Room,
} from './windowFrame.ts'

const room: Room = { left: 0, top: 40, right: 1400, bottom: 900 }
const from: Place = { x: 200, y: 100, w: 900, h: 600 }

const inside = (p: Place, r: Room): boolean =>
  p.x >= r.left && p.y >= r.top && p.x + p.w <= r.right && p.y + p.h <= r.bottom

test('a drag of the strip moves the window and keeps its size', () => {
  assert.deepEqual(moved(from, room, 30, -20), { x: 230, y: 80, w: 900, h: 600 })
})

test('however far it is dragged, the window stays in its room and under the top bar', () => {
  for (const [dx, dy] of [[-5000, -5000], [5000, 5000], [-5000, 5000]]) {
    const p = moved(from, room, dx, dy)
    assert.ok(inside(p, room), JSON.stringify(p))
    assert.deepEqual([p.w, p.h], [from.w, from.h])
  }
})

test('each grip moves its own edges and leaves the opposite ones where they were', () => {
  for (const grip of GRIPS) {
    const p = resized(from, room, grip, 25, 15)
    if (!grip.includes('w')) assert.equal(p.x, from.x, grip)
    if (!grip.includes('n')) assert.equal(p.y, from.y, grip)
    if (!grip.includes('e')) assert.equal(p.x + p.w, from.x + from.w, grip)
    if (!grip.includes('s')) assert.equal(p.y + p.h, from.y + from.h, grip)
    assert.notDeepEqual(p, from, grip)
  }
})

test('a resize stops at the smallest readable size and at the room', () => {
  for (const grip of GRIPS) {
    for (const d of [-5000, 5000]) {
      const p = resized(from, room, grip, d, d)
      assert.ok(inside(p, room), `${grip} ${d}`)
      assert.ok(p.w >= MIN_WIDTH && p.h >= MIN_HEIGHT, `${grip} ${d}: ${p.w}x${p.h}`)
    }
  }
})

test('a smaller app window takes the window along with it', () => {
  const small: Room = { left: 0, top: 40, right: 700, bottom: 500 }
  const p = keptInside(from, small)
  assert.ok(inside(p, small), JSON.stringify(p))
  assert.deepEqual([p.w, p.h], [700, 460])
  assert.deepEqual(keptInside(from, room), from) // nothing to do when it already fits
})

test('a room smaller than the smallest size is used whole, never overflowed', () => {
  const phone: Room = { left: 0, top: 40, right: 375, bottom: 400 }
  const p = resized({ x: 0, y: 40, w: 375, h: 360 }, phone, 'se', -200, -200)
  assert.deepEqual([p.w, p.h], [375, 360])
})

test('a dialog is taken by its title row only: not its body, not its scrollbar', () => {
  const card: Room = { left: 100, top: 50, right: 500, bottom: 400 }
  const on = (x: number, y: number, rowBottom = 90): boolean => onTitleRow(x, y, card, 385, rowBottom)
  assert.equal(on(110, 52), true) // the space above the title counts: it is the easiest to hit
  assert.equal(on(300, 90), true)
  assert.equal(on(300, 91), false)
  assert.equal(on(495, 60), false) // the scrollbar
  assert.equal(on(300, 60, 20), false) // the title is scrolled away
})

test('a click with an unsteady hand does not move the dialog', () => {
  assert.equal(isDrag(1, -2), false)
  assert.equal(isDrag(0, 3), true)
})

test('a dialog that grew near the bottom edge is moved up to show whole', () => {
  const grown = keptInside({ x: 200, y: 500, w: 500, h: 700 }, room)
  assert.deepEqual(grown, { x: 200, y: 200, w: 500, h: 700 })
})
