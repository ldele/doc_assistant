// The style rules of ADR-063, held by five checks (its *Enforced by*), each with an allow-list in
// `ui-rules.allow.ts` whose every entry gives its reason:
//   1. a component defines its own `.primary`, `.ghost` or `.danger` (the roles live in app.css);
//   2. a `<button>` has no hover text (`use:tooltip`, lib/shell/tooltip.ts);
//   3. a literal colour (hex, rgb(), hsl()) appears in a component's styles (tokens live in app.css);
//   4. a component draws a modal dialog of its own (the frame is shell/Dialog.svelte);
//   5. a style rule is written word for word in more than one component (shared.css takes it).
// Plus a sixth, for the press: app.css draws every button held down, so no component draws its own.
// A seventh: what can be pressed or filled in is not drawn with the hairline (WCAG 2.2 SC 1.4.11).
// An eighth: a font size comes from the scale in app.css.
// Plus three with no allow-list: a `<button>` never carries the native `title` (the tooltip replaces
// it, WCAG 2.2 SC 1.4.13), an icon-only one has an `aria-label`, and every one is styled, so none
// shows the browser's own grey box (interface review item 9). Last, four from the conventions pass of
// 2026-12-22: tokens are defined and used, a control that opens a dialog ends in "…", movement has
// a still version, and wide content in an answer scrolls in its own box. Reads the source tree as
// text; it imports nothing from the app.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { dirname, join, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  type Allowed,
  BUTTONS_WITHOUT_HOVER_TEXT,
  COPIED_RULES,
  HAIRLINE_CONTROLS,
  LITERAL_COLOURS,
  LOCAL_BUTTON_CLASSES,
  MODAL_FRAMES,
  TEXT_SIZES,
} from './ui-rules.allow.ts'

const SRC = dirname(fileURLToPath(import.meta.url))

const components: string[] = (readdirSync(SRC, { recursive: true }) as string[])
  .map((f) => f.split(sep).join('/'))
  .filter((f) => f.endsWith('.svelte'))
  .sort()

const source = new Map(components.map((f) => [f, readFileSync(join(SRC, f), 'utf-8')]))

/** Same length, same line breaks, nothing else: blanking keeps every later index and line. */
const blank = (s: string): string => s.replace(/[^\n]/g, ' ')

/** The CSS of a component's `<style>` blocks, comments removed. */
export function styleOf(text: string): string {
  return [...text.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/g)]
    .map((m) => m[1].replace(/\/\*[\s\S]*?\*\//g, ''))
    .join('\n')
}

/** The markup: scripts, styles and HTML comments blanked out. */
export function markupOf(text: string): string {
  return text
    .replace(/<script\b[\s\S]*?<\/script>/g, blank)
    .replace(/<style\b[\s\S]*?<\/style>/g, blank)
    .replace(/<!--[\s\S]*?-->/g, blank)
}

/**
 * Index of the `>` that closes the tag opened at `from`, skipping `>` inside quoted attribute
 * values and `{…}` expressions (an arrow function's `=>`, a comparison), or -1.
 */
export function tagEnd(src: string, from: number): number {
  const stack: string[] = ['tag']
  for (let i = from; i < src.length; i++) {
    const c = src[i]
    const top = stack[stack.length - 1]
    if (top === 'tag') {
      if (c === '>') return i
      if (c === '"' || c === "'") stack.push('a' + c)
      else if (c === '{') stack.push('{')
    } else if (top === 'a"' || top === "a'") {
      if (c === top[1]) stack.pop()
      else if (c === '{') stack.push('{')
    } else if (top === '{') {
      if (c === '}') stack.pop()
      else if (c === '{') stack.push('{')
      else if (c === '"' || c === "'" || c === '`') stack.push('s' + c)
    } else if (c === '\\') {
      i++
    } else if (c === top[1]) {
      stack.pop()
    } else if (top === 's`' && c === '$' && src[i + 1] === '{') {
      stack.push('{')
      i++
    }
  }
  return -1
}

/**
 * The attribute names of one tag's source (`<button …>`). Values are dropped, so a `title` inside
 * an expression is not an attribute; `{name}` shorthand counts as the attribute `name`.
 */
export function attributeNames(tag: string): string[] {
  let flat = ''
  let i = tag.search(/\s/)
  if (i < 0) return []
  while (i < tag.length) {
    const c = tag[i]
    if (c === '{') {
      const close = closeOf(tag, i)
      const inner = tag.slice(i + 1, close)
      const shorthand = /^\s*[A-Za-z_$][\w$]*\s*$/.test(inner) && /\s$/.test(flat)
      flat += shorthand ? `${inner.trim()} ` : '""'
      i = close + 1
    } else if (c === '"' || c === "'") {
      i = quoteEnd(tag, i) + 1
      flat += '""'
    } else {
      flat += c
      i++
    }
  }
  return flat
    .replace(/\/?>\s*$/, '')
    .split(/\s+/)
    .map((t) => t.split('=')[0])
    .filter((t) => t !== '' && t !== '""')
}

/** Index of the quote closing the attribute value opened at `open`; `{…}` inside it is skipped. */
function quoteEnd(src: string, open: number): number {
  for (let i = open + 1; i < src.length; i++) {
    if (src[i] === '{') i = closeOf(src, i)
    else if (src[i] === src[open]) return i
  }
  return src.length - 1
}

/** Index of the `}` matching the `{` at `open`, skipping strings inside the expression. */
function closeOf(src: string, open: number): number {
  const stack: string[] = ['{']
  for (let i = open + 1; i < src.length; i++) {
    const c = src[i]
    const top = stack[stack.length - 1]
    if (top === '{') {
      if (c === '}') {
        stack.pop()
        if (stack.length === 0) return i
      } else if (c === '{') stack.push('{')
      else if (c === '"' || c === "'" || c === '`') stack.push('s' + c)
    } else if (c === '\\') {
      i++
    } else if (c === top[1]) {
      stack.pop()
    } else if (top === 's`' && c === '$' && src[i + 1] === '{') {
      stack.push('{')
      i++
    }
  }
  return src.length - 1
}

interface ButtonTag {
  line: number
  attrs: string[]
}

/** Every `<button …>` opening tag in a component's markup, with its line and attribute names. */
export function buttonsOf(text: string): ButtonTag[] {
  const markup = markupOf(text)
  const out: ButtonTag[] = []
  for (const m of markup.matchAll(/<button(?=[\s>/])/g)) {
    const end = tagEnd(markup, m.index + 1)
    const tag = markup.slice(m.index, end < 0 ? undefined : end + 1)
    out.push({ line: markup.slice(0, m.index).split('\n').length, attrs: attributeNames(tag) })
  }
  return out
}

/**
 * Lines of the `<button>`s whose content is icons alone (`<Icon … />`, whitespace) and that have
 * no `aria-label` / `aria-labelledby`: such a button has no name (ADR-063 choice 6). A label that
 * CSS hides at some width (the top bar's tabs under 780px) is not seen here; those carry one too.
 */
export function unnamedIconButtons(text: string): number[] {
  const markup = markupOf(text)
  const out: number[] = []
  for (const m of markup.matchAll(/<button(?=[\s>/])/g)) {
    const end = tagEnd(markup, m.index + 1)
    if (end < 0) continue
    const attrs = attributeNames(markup.slice(m.index, end + 1))
    if (attrs.includes('aria-label') || attrs.includes('aria-labelledby')) continue
    const close = markup.indexOf('</button', end)
    const inner = markup.slice(end + 1, close < 0 ? undefined : close)
    if (inner.replace(/<Icon\b[^>]*\/>/g, '').trim() === '') {
      out.push(markup.slice(0, m.index).split('\n').length)
    }
  }
  return out
}

/**
 * What some rule in `css` gives its own background or border, so that a `<button>` it reaches is
 * styled: one reached by none shows the browser's grey box with a black edge (interface review
 * item 9: the document page's Back). `classes`: a class in the last compound of a selector
 * (`.bar .x:hover` styles `.x`). `containers`: for a selector ending in the element, `.set-choice
 * button`, the class of the element it must sit in; a bare `button` rule gives `*`.
 */
export function resetting(css: string): { classes: Set<string>; containers: Set<string> } {
  const classes = new Set<string>()
  const containers = new Set<string>()
  for (const m of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}@;]+)\{([^{}]*)\}/g)) {
    if (!/(?:^|;)\s*(?:background(?:-color)?|border)\s*:/.test(m[2])) continue
    for (const sel of m[1].split(',')) {
      const parts = sel.trim().replace(/:global\(([^)]*)\)/g, '$1').split(/[\s>+~]+/)
      const last = parts[parts.length - 1]
      for (const c of last.matchAll(/\.([\w-]+)/g)) classes.add(c[1])
      if (!/^button(?![\w-])/.test(last)) continue
      if (parts.length === 1) containers.add('*')
      const ancestor = [...parts[parts.length - 2]?.matchAll(/\.([\w-]+)/g) ?? []].pop()
      if (ancestor) containers.add(ancestor[1])
    }
  }
  return { classes, containers }
}

/** The static class names a tag carries: `class="a {x ? 'b' : ''}"` gives `a`, and `class:on={…}`
 *  gives `on`; `null` when the whole class is an expression (it cannot be read). */
export function staticClasses(tag: string): string[] | null {
  const out: string[] = []
  const quoted = tag.match(/\sclass="([^"]*)"/)
  if (quoted) out.push(...quoted[1].replace(/\{[^}]*\}/g, ' ').split(/\s+/).filter(Boolean))
  else if (/\sclass=\{/.test(tag)) return null
  for (const d of tag.matchAll(/\sclass:([\w-]+)/g)) out.push(d[1])
  return out
}

/** The spans of markup inside an element carrying class `name`: from its opening tag to the close
 *  that balances it (same tag name, nested ones counted). */
function spansOf(markup: string, name: string): [number, number][] {
  const out: [number, number][] = []
  for (const m of markup.matchAll(/<([a-z][\w-]*)(?=[\s>/])/g)) {
    const end = tagEnd(markup, m.index + 1)
    if (end < 0) continue
    const classes = staticClasses(markup.slice(m.index, end + 1)) ?? []
    if (!classes.includes(name)) continue
    const t = m[1]
    let depth = 1
    const re = new RegExp(`<(/?)${t}(?=[\\s>/])`, 'g')
    re.lastIndex = end + 1
    let close = markup.length
    for (let n = re.exec(markup); n; n = re.exec(markup)) {
      depth += n[1] ? -1 : 1
      if (depth === 0) {
        close = n.index
        break
      }
    }
    out.push([m.index, close])
  }
  return out
}

/** Lines of the `<button>`s that nothing styles: no class with a background or border of its own
 *  (in the component, shared.css or app.css), and inside no element a `… button` rule reaches. */
export function unstyledButtons(text: string, globalCss: string): number[] {
  const global = resetting(globalCss)
  const own = resetting(styleOf(text))
  const classes = new Set([...global.classes, ...own.classes])
  const containers = [...new Set([...global.containers, ...own.containers])]
  const markup = markupOf(text)
  const spans = containers.filter((c) => c !== '*').flatMap((c) => spansOf(markup, c))
  const out: number[] = []
  for (const m of markup.matchAll(/<button(?=[\s>/])/g)) {
    const end = tagEnd(markup, m.index + 1)
    if (end < 0) continue
    const found = staticClasses(markup.slice(m.index, end + 1))
    if (found === null || containers.includes('*') || found.some((c) => classes.has(c))) continue
    if (spans.some(([a, b]) => m.index > a && m.index < b)) continue
    out.push(markup.slice(0, m.index).split('\n').length)
  }
  return out
}

const LOCAL_CLASS = /\.(primary|ghost|danger)(?![\w-])/g
const LITERAL_COLOUR = /#[0-9a-fA-F]{3,8}(?![\w-])|\b(?:rgba?|hsla?)\(/g
/** The named colours a component is likely to reach for (CSS has 148; these are the plausible
 *  ones). Matched only in a declaration's value and never inside a name: `var(--lavender)` is a
 *  token, not a colour. */
const NAMED_COLOUR =
  /(?<![\w-])(?:black|white|gr[ae]y|silver|red|maroon|crimson|tomato|coral|salmon|orange|gold|yellow|olive|khaki|beige|ivory|tan|brown|green|lime|teal|turquoise|aqua|cyan|blue|navy|indigo|purple|violet|lavender|fuchsia|magenta|pink)(?![\w-])/g

function literalColours(text: string): number {
  const css = styleOf(text)
  const values = [...css.matchAll(/:([^;{}]*)/g)].map((m) => m[1]).join(';')
  return [...css.matchAll(LITERAL_COLOUR)].length + [...values.matchAll(NAMED_COLOUR)].length
}

/** Elements (lowercase tags, not components) that carry `aria-modal`: a modal dialog drawn here. */
export function modalFrames(text: string): number {
  const markup = markupOf(text)
  let n = 0
  for (const m of markup.matchAll(/<[a-z][\w-]*(?=[\s>/])/g)) {
    const end = tagEnd(markup, m.index + 1)
    if (end >= 0 && attributeNames(markup.slice(m.index, end + 1)).includes('aria-modal')) n++
  }
  return n
}

/**
 * Each rule of a component's styles as one line, `selector {declarations}`, with the declarations
 * sorted and spaced alike, so the same rule written twice reads the same. A rule inside `@media`
 * counts as its own; the `@media` line itself is not a rule.
 */
export function rulesOf(text: string): string[] {
  const out = new Set<string>()
  for (const m of styleOf(text).matchAll(/([^{}@;]+)\{([^{}]*)\}/g)) {
    const selector = m[1].trim().replace(/\s+/g, ' ')
    const body = m[2]
      .split(';')
      .map((d) => d.trim().replace(/\s+/g, ' ').replace(/\s?:\s?/, ': '))
      .filter(Boolean)
      .sort()
      .join('; ')
    if (selector && body) out.add(`${selector} {${body}}`)
  }
  return [...out]
}

/** The rules more than one component writes, with the files that write each. */
function copiedRules(): Map<string, string[]> {
  const by = new Map<string, string[]>()
  for (const [f, text] of source) for (const r of rulesOf(text)) by.set(r, [...(by.get(r) ?? []), f])
  return new Map([...by].filter(([, fs]) => fs.length > 1))
}

const PRESSED_OR_FILLED = ['button', 'select', 'input', 'textarea']

/** Rules that draw a button or a field with the hairline, `--border`: the rule's last compound names
 *  the element, or a class one of them carries. */
export function hairlineControls(text: string): number {
  const markup = markupOf(text)
  const classes = new Set<string>()
  for (const m of markup.matchAll(/<(button|select|input|textarea)(?=[\s>/])/g)) {
    const end = tagEnd(markup, m.index + 1)
    if (end >= 0) for (const c of staticClasses(markup.slice(m.index, end + 1)) ?? []) classes.add(c)
  }
  let n = 0
  for (const m of styleOf(text).matchAll(/([^{}@;]+)\{([^{}]*)\}/g)) {
    if (!/(?:^|;)\s*border[a-z-]*\s*:[^;]*var\(--border\)/.test(m[2])) continue
    const lasts = m[1].split(',').map((s) => s.trim().split(/[\s>+~]+/).pop() ?? '')
    const names = (last: string): string[] => [...last.matchAll(/\.([\w-]+)/g)].map((c) => c[1])
    if (lasts.some((l) => PRESSED_OR_FILLED.includes(l.split(/[.:[]/)[0]) || names(l).some((c) => classes.has(c)))) n++
  }
  return n
}

/** Font sizes written as a number, in `font-size` or in a `font` shorthand. */
export function writtenSizes(text: string): number {
  return [...styleOf(text).matchAll(/(?:^|[;{\s])font(?:-size)?\s*:\s*([^;{}]*)/g)].filter((m) =>
    /(?<![\w-])\d*\.?\d+(?:rem|em|px|pt|vw|vh|%)/.test(m[1]),
  ).length
}

const measure = {
  writtenSizes,
  hairlineControls,
  localButtonClasses: (text: string): number =>
    new Set([...styleOf(text).matchAll(LOCAL_CLASS)].map((m) => m[1])).size,
  buttonsWithoutHoverText: (text: string): number =>
    buttonsOf(text).filter((b) => !b.attrs.includes('use:tooltip')).length,
  literalColours,
  modalFrames,
}

function counts(of: (text: string) => number): Map<string, number> {
  const out = new Map<string, number>()
  for (const [f, text] of source) {
    const n = of(text)
    if (n > 0) out.set(f, n)
  }
  return out
}

/**
 * A ratchet: no file may break the rule more often than its allow-list entry says, and an entry
 * that is now too high must come down, so the list stays the truth.
 */
function holds(rule: string, measured: Map<string, number>, allowed: Record<string, Allowed>): void {
  const over = [...measured]
    .filter(([f, n]) => n > (allowed[f]?.count ?? 0))
    .map(([f, n]) => `${f}: ${n}, allowed ${allowed[f]?.count ?? 0}`)
  assert.deepEqual(over, [], `${rule}: more than its allow-list in ui-rules.allow.ts`)
  const stale = Object.entries(allowed)
    .filter(([f, a]) => (measured.get(f) ?? 0) < a.count)
    .map(([f, a]) => `${f}: ${measured.get(f) ?? 0}, listed ${a.count}`)
  assert.deepEqual(stale, [], `${rule}: fewer than listed; lower (or remove) the entry`)
}

function wellFormed(allowed: Record<string, Allowed>): void {
  for (const [f, a] of Object.entries(allowed)) {
    assert.ok(existsSync(join(SRC, f)), `allow-list entry for a file that does not exist: ${f}`)
    assert.ok(a.why.trim().length > 0, `allow-list entry without a reason: ${f}`)
    assert.ok(Number.isInteger(a.count) && a.count > 0, `allow-list count must be at least 1: ${f}`)
  }
}

test('1. no component defines its own .primary / .ghost / .danger (beyond its allow-list)', () => {
  wellFormed(LOCAL_BUTTON_CLASSES)
  holds('local button classes', counts(measure.localButtonClasses), LOCAL_BUTTON_CLASSES)
})

test('2. every <button> has hover text, use:tooltip (beyond its allow-list)', () => {
  wellFormed(BUTTONS_WITHOUT_HOVER_TEXT)
  holds('buttons without hover text', counts(measure.buttonsWithoutHoverText), BUTTONS_WITHOUT_HOVER_TEXT)
})

test('3. no literal colour in a component style (beyond its allow-list)', () => {
  wellFormed(LITERAL_COLOURS)
  holds('literal colours', counts(measure.literalColours), LITERAL_COLOURS)
})

test('4. only the shared frame draws a modal dialog (shell/Dialog.svelte)', () => {
  wellFormed(MODAL_FRAMES)
  holds('modal dialogs drawn by a component', counts(measure.modalFrames), MODAL_FRAMES)
})

test('5. a rule is written once: copies between components only fall (shared.css takes them)', () => {
  const copied = copiedRules()
  const total = [...copied.values()].reduce((n, fs) => n + fs.length - 1, 0)
  const sample = [...copied]
    .slice(0, 8)
    .map(([r, fs]) => `${r.slice(0, 90)}  in ${fs.join(', ')}`)
    .join('\n')
  assert.ok(
    total <= COPIED_RULES.count,
    `${total} copied rules, allowed ${COPIED_RULES.count}: a rule another component already writes ` +
      `goes in shared.css (ADR-063 choice 8). Some copies:\n${sample}`,
  )
  assert.ok(total >= COPIED_RULES.count, `${total} copied rules, listed ${COPIED_RULES.count}: lower COPIED_RULES.count`)
})

/** Not buttons of the app: what is dragged stays lit (two handles, the graph's hand), and the
 *  window's own controls draw the platform's press (ADR-065). */
const OWN_PRESS = [
  'App.svelte: .resizer:active',
  'screens/chat/SourcePanel.svelte: .resize-handle:active',
  'screens/graph/ConceptPanel.svelte: .graph:active',
  'shell/WindowControls.svelte: .wc-btn:active',
  'shell/WindowControls.svelte: .wc-close:active',
]

test('6. a button held down looks pressed, and app.css alone draws it (every button gets it)', () => {
  const app = readFileSync(join(SRC, 'app.css'), 'utf-8')
  assert.match(app, /\nbutton:active:not\(:disabled\),[^{]*\{[^}]*var\(--pressed\)/)
  const own = [...source].flatMap(([f, text]) =>
    [...styleOf(text).matchAll(/[^\s,{}]*:active\b[^\s,{}]*/g)]
      .map((m) => `${f}: ${m[0]}`),
  )
  assert.deepEqual(own, OWN_PRESS)
})

test('7. a button or a field has an outline of 3:1, not the hairline (beyond its allow-list)', () => {
  wellFormed(HAIRLINE_CONTROLS)
  holds('controls drawn with --border', counts(measure.hairlineControls), HAIRLINE_CONTROLS)
  const sample = [
    '<button class="a">x</button><div class="b"><select></select></div><span class="c"></span>',
    '<style>.a:hover { border-color: var(--border) } .b select { border: 1px solid var(--border) }',
    '.c, .b { border: 1px solid var(--border) } .a { border: 1px solid var(--control-border) }</style>',
  ].join('\n')
  assert.equal(hairlineControls(sample), 2)
  // The shared styles: one, the line between two choices of `.set-choice`.
  assert.equal(hairlineControls(`<style>${appCss}${sharedCss}</style><button class="btn set-choice"></button>`), 1)
})

test('8. a font size comes from the scale in app.css (beyond its allow-list)', () => {
  wellFormed(TEXT_SIZES)
  holds('font sizes written by hand', counts(measure.writtenSizes), TEXT_SIZES)
  assert.equal(measure.writtenSizes(`<style>${sharedCss}</style>`), 0, 'shared.css writes a size')
  const scale = [...appCss.matchAll(/^\s*--text-[a-z]+: ([\d.]+)rem;/gm)].map((m) => Number(m[1]))
  assert.equal(scale.length, 7, 'seven sizes: use one, do not add one')
  assert.deepEqual(scale, [...scale].sort((a, b) => a - b), 'the scale is listed from small to large')
  assert.equal(
    measure.writtenSizes('<style>a { font: inherit; font-size: 0.8rem } b { font-size: var(--text-sm) } c { font: 600 12px/1.2 x }</style>'),
    2,
  )
})

test('a <button> never carries the native title (the tooltip replaces it)', () => {
  const bad = [...source].flatMap(([f, text]) =>
    buttonsOf(text)
      .filter((b) => b.attrs.includes('title'))
      .map((b) => `${f}:${b.line}`),
  )
  assert.deepEqual(bad, [])
})

test('an icon-only <button> has an aria-label (its hover text explains, the label names)', () => {
  const bad = [...source].flatMap(([f, text]) => unnamedIconButtons(text).map((line) => `${f}:${line}`))
  assert.deepEqual(bad, [])
  assert.deepEqual(
    unnamedIconButtons('<button onclick={() => x()}><Icon name="x" size={13} /></button>\n<button aria-label="Close"><Icon name="x" /></button>\n<button>Save</button>'),
    [1],
  )
})

test('the scanner reads a tag past an arrow function and a quoted ">"', () => {
  const text = `<button class="a" onclick={() => go(1 > 0)} aria-label="x > y" use:tooltip={'t'} {disabled}>+</button>`
  const [b] = buttonsOf(text)
  assert.deepEqual(b.attrs, ['class', 'onclick', 'aria-label', 'use:tooltip', 'disabled'])
  assert.deepEqual(
    buttonsOf('<script>const s = "<button title=x>"</script>\n<!-- <button> -->\n<button\n  title="t">x</button>'),
    [{ line: 3, attrs: ['title'] }],
  )
  assert.equal(measure.literalColours('<style>/* #fff */ a { color: #fff; background: rgb(0 0 0); }</style>'), 2)
  assert.equal(
    measure.literalColours('<style>a:hover { color: var(--lavender); background: color-mix(in srgb, green 25%, transparent); }</style>'),
    1,
  )
  assert.equal(measure.localButtonClasses('<style>.ghost, .ghost.sm, .btn-danger, .primary-x {}</style>'), 1)
  assert.equal(
    measure.modalFrames('<Dialog aria-modal="true">x</Dialog>\n<div class="m" role="dialog" aria-modal="true" onclick={() => a > b}>'),
    1,
  )
  assert.deepEqual(rulesOf('<style>a { color: red;  margin: 0 }\n@media (x) { a {margin:0;color:red;} }</style>'), [
    'a {color: red; margin: 0}',
  ])
})

test('every <button> is styled: a role, or a class of its own with a background or border', () => {
  const globalCss = readFileSync(join(SRC, 'app.css'), 'utf-8') + readFileSync(join(SRC, 'shared.css'), 'utf-8')
  const bad = [...source].flatMap(([f, text]) => unstyledButtons(text, globalCss).map((l) => `${f}:${l}`))
  assert.deepEqual(bad, [], 'give it a role from app.css (btn, btn-quiet, ...) or style its class')
  const sample = [
    '<button class="back" onclick={go}>Back</button>',
    '<button class="btn" onclick={go}>Save</button>',
    '<div class="pick"><button onclick={go}>A</button></div>',
    '<button onclick={go}>B</button>',
    '<style>.back { padding: 0 } .pick button { border: none }</style>',
  ].join('\n')
  assert.deepEqual(unstyledButtons(sample, '.btn { border: 1px solid }'), [1, 4])
})

const appCss = readFileSync(join(SRC, 'app.css'), 'utf-8')
const sharedCss = readFileSync(join(SRC, 'shared.css'), 'utf-8')

test('every token a style uses is defined, and every token app.css defines is used', () => {
  const all = [appCss, sharedCss, ...source.values()].join('\n').replace(/\/\*[\s\S]*?\*\//g, '')
  const defined = new Set([...appCss.matchAll(/^\s*(--[a-z0-9-]+):/gm)].map((m) => m[1]))
  // A component may set its own (`--w`, inline, in its style or by setProperty); anything else comes from app.css.
  const local = new Set([...all.matchAll(/(--[a-z0-9-]+)(?::|=|', )/g)].map((m) => m[1]))
  const used = new Set([...all.matchAll(/var\((--[a-z0-9-]+)/g)].map((m) => m[1]))
  assert.deepEqual([...used].filter((t) => !local.has(t) && t !== '--comm-'), [], 'used, defined nowhere')
  // The graph's twelve colours are picked by number (`--comm-${n}`).
  assert.deepEqual([...defined].filter((t) => !used.has(t) && !/^--comm-\d+$/.test(t)), [], 'defined, used nowhere')
})

/** Dialogs that ask for something before anything happens, by the name on their doors. */
const ASKING = ['Add documents', 'Edit metadata', 'Edit spacing', 'Manage keywords', 'Filter by keyword']

/** The words a reader sees on each `<button>`: its text, and the strings of its expressions. */
function labelsOf(text: string): { line: number; label: string }[] {
  const markup = markupOf(text)
  const out: { line: number; label: string }[] = []
  for (const m of markup.matchAll(/<button\b/g)) {
    const open = tagEnd(markup, m.index + 1)
    const inner = markup.slice(open + 1, markup.indexOf('</button>', open)).replace(/<[^>]*>/g, ' ')
    const line = markup.slice(0, m.index).split('\n').length
    const strings = [...inner.matchAll(/'([^']*)'/g)].map((s) => s[1])
    for (const label of [inner.replace(/\{[^}]*\}/g, ' '), ...strings]) out.push({ line, label: label.replace(/\s+/g, ' ').trim() })
  }
  return out
}

test('a button that opens a dialog which asks for something ends in "…"', () => {
  const bad = [...source].flatMap(([f, text]) =>
    labelsOf(text)
      .filter((l) => ASKING.includes(l.label))
      .map((l) => `${f}:${l.line} ${l.label}`),
  )
  assert.deepEqual(bad, [])
  assert.deepEqual(labelsOf('<button onclick={() => go()}><Icon name="x" /> Re-run</button>')[0], { line: 1, label: 'Re-run' })
})

test('an animation has a still version for a reader who asked for less motion', () => {
  const still = /@media \(prefers-reduced-motion: reduce\)/
  const bad = [...source].filter(([, text]) => /^\s*animation:/m.test(styleOf(text)) && !still.test(styleOf(text)))
  assert.deepEqual(bad.map(([f]) => f), [])
  assert.match(sharedCss, still)
})

test('a wide table or code block in an answer scrolls in its own box', () => {
  const md = styleOf(source.get('screens/chat/Markdown.svelte') ?? '')
  for (const box of ['pre', '.tablebox']) assert.match(md, new RegExp(`:global\\(\\${box}\\) \\{[^}]*overflow-x: auto`))
})

test('a row of the Library list is one height whatever is stored: its second line never wraps', () => {
  // virtual.ts counts on it; rows that differed made the window fail (2026-12-30).
  const css = styleOf(source.get('screens/library/DocumentGrid.svelte') ?? '')
  const rule = css.match(/\.rowmeta\s*\{([^}]*)\}/)?.[1] ?? ''
  assert.match(rule, /white-space:\s*nowrap/)
  assert.doesNotMatch(rule, /flex-wrap:\s*wrap/)
})
