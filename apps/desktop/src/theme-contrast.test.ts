// The highlight token and the secondary text against each theme's grounds, read from app.css itself, so a change
// of value is judged by its ratio and not by eye (0.8.0 walk, item 6: a weak claim and the cited
// passage were near invisible in the dark theme, --warn-bg at 1.2:1 off the page).

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

import { contrastRatio } from './lib/core/contrast.ts'

const css = readFileSync(new URL('./app.css', import.meta.url), 'utf-8')

/** The tokens of the first block whose selector starts with `selector`. */
function tokens(selector: string): Record<string, string> {
  const at = css.indexOf(selector)
  assert.ok(at >= 0, `no ${selector} block in app.css`)
  const body = css.slice(css.indexOf('{', at) + 1, css.indexOf('}', at))
  const out: Record<string, string> = {}
  for (const m of body.matchAll(/(--[\w-]+):\s*(#[0-9a-fA-F]{6})\s*;/g)) out[m[1]] = m[2]
  return out
}

const THEMES = [
  { name: 'light (default)', selector: ':root {', dark: false },
  { name: 'light (chosen)', selector: ":root[data-theme='light']", dark: false },
  { name: 'dark (chosen)', selector: ":root[data-theme='dark']", dark: true },
  { name: 'dark (from the system)', selector: ':root:not([data-theme])', dark: true },
]

for (const t of THEMES) {
  test(`${t.name}: text on a highlight stays readable`, () => {
    const v = tokens(t.selector)
    assert.ok(v['--mark-bg'] && v['--fg'], 'the block defines --mark-bg and --fg')
    assert.ok(contrastRatio(v['--fg'], v['--mark-bg']) >= 7, `--fg on --mark-bg below 7:1`)
  })
}

// The quiet text of a list: a keyword tag (--fg-2 on --surface-2) and a group's name in a side list
// (--fg-2 on the rail's --surface or the page). ADR-063 asks 4.5:1; the lavender they replaced
// read 3.9:1 and 4.1:1 in the light theme (interface review item 8, 2026-12-21).
for (const t of THEMES) {
  test(`${t.name}: secondary text reads at 4.5:1 on every ground it sits on`, () => {
    const v = tokens(t.selector)
    for (const ground of ['--bg', '--surface', '--surface-2']) {
      assert.ok(v['--fg-2'] && v[ground], `the block defines --fg-2 and ${ground}`)
      const r = contrastRatio(v['--fg-2'], v[ground])
      assert.ok(r >= 4.5, `--fg-2 on ${ground} is ${r.toFixed(2)}:1, below 4.5:1`)
    }
  })
}

// A field's outline is what shows it is one (WCAG 2.2 SC 1.4.11): 3:1 on each ground it sits on.
for (const t of THEMES) {
  test(`${t.name}: a field stands apart from the page`, () => {
    const v = tokens(t.selector)
    for (const ground of ['--bg', '--surface', '--surface-2']) {
      assert.ok(contrastRatio(v['--field-border'], v[ground]) >= 3, `--field-border on ${ground} below 3:1`)
    }
  })
}

// So is a button's (the owner, 2026-12-22): it was 1.1 to 1.5 against the page.
for (const t of THEMES) {
  test(`${t.name}: a button stands apart from the page, and the filled one stands out more`, () => {
    const v = tokens(t.selector)
    const danger = Number(/\.btn-danger \{[^}]*var\(--danger\) (\d+)%, transparent/.exec(css)?.[1]) / 100
    assert.ok(danger > 0, '.btn-danger mixes its outline from --danger')
    for (const ground of ['--bg', '--surface', '--surface-2']) {
      const plain = contrastRatio(v['--control-border'], v[ground])
      assert.ok(plain >= 3, `--control-border on ${ground} is ${plain.toFixed(2)}:1, below 3:1`)
      const red = contrastRatio(mixed(v['--danger'], v[ground], danger), v[ground])
      assert.ok(red >= 3, `a danger button's outline on ${ground} is ${red.toFixed(2)}:1, below 3:1`)
    }
    for (const ground of ['--bg', '--surface'])
      assert.ok(contrastRatio(v['--accent-fill'], v[ground]) >= 3, `--accent-fill on ${ground} below 3:1`)
    // Calm: an outline is a thin line, weaker than the text inside it, and never the text's rival.
    assert.ok(contrastRatio(v['--control-border'], v['--surface']) < contrastRatio(v['--fg-2'], v['--surface']))
  })
}

// The sidebar's *Similar papers* has a ground of its own (ADR-080): its text, its quiet names, its
// marks and the outline of its two buttons, which is its own colour.
for (const t of THEMES) {
  test(`${t.name}: the similar papers read on their own ground`, () => {
    const v = tokens(t.selector)
    assert.ok(contrastRatio(v['--fg'], v['--similar-bg']) >= 7, '--fg on --similar-bg below 7:1')
    for (const c of ['--fg-2', '--similar-fg']) {
      const r = contrastRatio(v[c], v['--similar-bg'])
      assert.ok(r >= 4.5, `${c} on --similar-bg is ${r.toFixed(2)}:1, below 4.5:1`)
    }
    assert.ok(contrastRatio(v['--similar-fg'], v['--bg']) >= 3, 'the line above it is below 3:1 on the page')
  })
}

// On a dark page the eye reads a fill by its lightness alone; on white a pale amber carries its
// hue, so the off-the-page bar is asked of the dark themes only.
for (const t of THEMES.filter((x) => x.dark)) {
  test(`${t.name}: a highlight stands off the page`, () => {
    const v = tokens(t.selector)
    assert.ok(contrastRatio(v['--mark-bg'], v['--bg']) >= 1.8, `--mark-bg on --bg below 1.8:1`)
  })
}
/** `share` of `a` over `b`, as `color-mix(in srgb, a share, transparent)` draws on `b`. */
function mixed(a: string, b: string, share: number): string {
  const at = (hex: string, i: number): number => parseInt(hex.slice(i, i + 2), 16)
  const part = (i: number): string =>
    Math.round(at(a, i) * share + at(b, i) * (1 - share)).toString(16).padStart(2, '0')
  return `#${part(1)}${part(3)}${part(5)}`
}

// The cited passage on a page's picture: the page is white in both themes, and so is the mark.
test('the mark on a page picture keeps the print readable and its edge visible', () => {
  const v = tokens(':root {')
  assert.ok(contrastRatio('#000000', v['--page-mark']) >= 7, 'black print on --page-mark below 7:1')
  assert.ok(contrastRatio(v['--page-mark-edge'], v['--paper']) >= 3, '--page-mark-edge on --paper below 3:1')
  for (const t of THEMES.slice(1)) assert.equal(tokens(t.selector)['--page-mark'], undefined)
})

/** The OKLCH hue of a colour, in degrees. */
function hue(hex: string): number {
  const [r, g, b] = [1, 3, 5]
    .map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
  const x = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s
  const y = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
  return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360
}

// A warning is amber (hue 75 to 90), never the orange beside it, and reads on every ground.
for (const t of THEMES) {
  test(`${t.name}: warning text is amber and reads at 4.5:1`, () => {
    const v = tokens(t.selector)
    const h = hue(v['--warn-fg'])
    assert.ok(h >= 75 && h <= 90, `--warn-fg has hue ${h.toFixed(0)}`)
    for (const ground of ['--bg', '--surface', '--surface-2', '--warn-bg']) {
      assert.ok(v[ground], `the block defines ${ground}`)
      const r = contrastRatio(v['--warn-fg'], v[ground])
      assert.ok(r >= 4.5, `--warn-fg on ${ground} is ${r.toFixed(2)}:1, below 4.5:1`)
    }
  })
}

test('contrastRatio matches the WCAG end points', () => {
  assert.equal(Math.round(contrastRatio('#000000', '#ffffff')), 21)
  assert.equal(contrastRatio('#777777', '#777777'), 1)
})
