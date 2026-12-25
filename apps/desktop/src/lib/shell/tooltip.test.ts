// The shared tooltip's pure parts (tooltip.ts): what text it shows and where it goes.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { readFileSync } from 'node:fs'

import { EDGE, FADE_MS, GAP, HIDE_GRACE_MS, SHOW_DELAY_MS, WARM_DELAY_MS, hoverText, placeTooltip, tooltip } from './tooltip.ts'

const VIEW = { width: 1280, height: 800 }
const TIP = { width: 200, height: 40 }

test('hoverText: no text is null, whitespace collapses', () => {
  assert.equal(hoverText(undefined), null)
  assert.equal(hoverText(null), null)
  assert.equal(hoverText(''), null)
  assert.equal(hoverText('   \n  '), null)
  assert.equal(hoverText(42), null)
  assert.equal(hoverText('  Leave\n   select   mode '), 'Leave select mode')
})

test('placeTooltip: centred under the button when it fits', () => {
  const p = placeTooltip({ left: 500, top: 100, width: 80, height: 30 }, TIP, VIEW)
  assert.equal(p.side, 'below')
  assert.equal(p.top, 100 + 30 + GAP)
  assert.equal(p.left, 500 + 40 - 100)
})

test('placeTooltip: above the button near the bottom edge', () => {
  const p = placeTooltip({ left: 500, top: 760, width: 80, height: 30 }, TIP, VIEW)
  assert.equal(p.side, 'above')
  assert.equal(p.top, 760 - GAP - 40)
})

test('placeTooltip: below when neither side fits and below has more room', () => {
  const tall = { width: 200, height: 500 }
  const p = placeTooltip({ left: 500, top: 200, width: 80, height: 30 }, tall, { width: 1280, height: 600 })
  assert.equal(p.side, 'below')
  // Kept inside the window, even though that means covering part of the button's row.
  assert.equal(p.top, 600 - 500 - EDGE)
})

test('placeTooltip: kept EDGE px inside the window at 375 px', () => {
  const narrow = { width: 375, height: 812 }
  const left = placeTooltip({ left: 4, top: 10, width: 32, height: 32 }, TIP, narrow)
  assert.equal(left.left, EDGE)
  const right = placeTooltip({ left: 340, top: 10, width: 32, height: 32 }, TIP, narrow)
  assert.equal(right.left, 375 - 200 - EDGE)
  const wide = placeTooltip({ left: 100, top: 10, width: 32, height: 32 }, { width: 500, height: 40 }, narrow)
  assert.equal(wide.left, EDGE)
})

test('moving from one button to the next: the old text is gone before the new one shows', () => {
  assert.ok(WARM_DELAY_MS >= HIDE_GRACE_MS + FADE_MS)
  assert.ok(WARM_DELAY_MS < SHOW_DELAY_MS, 'still quicker than the first one')
})

test('the fade is as long in the style as in the code', () => {
  const css = readFileSync(new URL('../../app.css', import.meta.url), 'utf8')
  assert.match(css, new RegExp(`--tip-fade: ${FADE_MS}ms;`))
})

test('moving to the next button: its text shows after the short wait, and the first one goes', async (t) => {
  // The least of a page the action needs: elements that hold listeners, and a clock to drive.
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let now = 10_000
  t.mock.method(performance, 'now', () => now)
  const wait = (ms: number): void => {
    now += ms
    t.mock.timers.tick(ms)
  }
  const element = () => {
    const on = new Map<string, (e: unknown) => void>()
    return {
      dataset: {} as Record<string, string>, style: {}, hidden: false, textContent: '', className: '', id: '',
      isConnected: true, offsetWidth: 80, offsetHeight: 20,
      getAttribute: () => null, setAttribute() {}, removeAttribute() {}, append() {}, matches: () => false,
      getBoundingClientRect: () => ({ left: 10, top: 10, right: 40, bottom: 40, width: 30, height: 30 }),
      addEventListener: (k: string, f: (e: unknown) => void) => on.set(k, f), removeEventListener() {},
      fire: (k: string) => on.get(k)?.({ pointerType: 'mouse' }),
    }
  }
  const tip = element()
  const page = { document: { createElement: () => tip, body: element() }, window: { ...element(), innerWidth: 1280, innerHeight: 800 } }
  Object.assign(globalThis, page)
  t.after(() => {
    for (const k of Object.keys(page)) Reflect.deleteProperty(globalThis, k)
  })
  const [a, b] = [element(), element()]
  tooltip(a as unknown as HTMLElement, 'First')
  tooltip(b as unknown as HTMLElement, 'Second')

  a.fire('pointerenter')
  wait(SHOW_DELAY_MS)
  assert.deepEqual([tip.textContent, tip.dataset.show], ['First', 'on'])
  a.fire('pointerleave')
  b.fire('pointerenter')
  wait(HIDE_GRACE_MS)
  assert.deepEqual([tip.textContent, tip.dataset.show], ['First', 'leaving'])
  wait(WARM_DELAY_MS - HIDE_GRACE_MS)
  assert.deepEqual([tip.textContent, tip.dataset.show, tip.hidden], ['Second', 'on', false])
})
