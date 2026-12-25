// The start screen, drawn before the app's script (index.html, public/boot.js, public/boot.css):
// it wears the theme chosen in Settings, in the app's own colours (ledger: no flash of the wrong one).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'

const read = (p: string): string => readFileSync(new URL(p, import.meta.url), 'utf-8')
const script = read('../public/boot.js')
const css = read('../public/boot.css')

/** What boot.js puts on the page when Settings stored `saved` under `key`. */
function themeAfterBoot(saved: string | null, key: string): string | undefined {
  const dataset: Record<string, string> = {}
  runInNewContext(script, {
    localStorage: { getItem: (k: string) => (k === key ? saved : null) },
    document: { documentElement: { dataset } },
  })
  return dataset.theme
}

test('a theme chosen in Settings is on the page before anything is drawn', () => {
  const key = /STORAGE_KEY = '([^']+)'/.exec(read('./lib/core/theme.ts'))?.[1]
  assert.ok(key, 'theme.ts names its storage key')
  assert.equal(themeAfterBoot('dark', key), 'dark')
  assert.equal(themeAfterBoot('light', key), 'light')
  assert.equal(themeAfterBoot('system', key), undefined)
  assert.equal(themeAfterBoot(null, key), undefined)
})

test('a window without storage still starts', () => {
  assert.doesNotThrow(() => runInNewContext(script, { document: { documentElement: { dataset: {} } } }))
})

test('the script runs before the styles and the start screen', () => {
  const html = read('../index.html')
  assert.ok(html.indexOf('/boot.js') > 0 && html.indexOf('/boot.js') < html.indexOf('/boot.css'))
  assert.ok(html.indexOf('/boot.css') < html.indexOf('class="boot"'))
})

test('the start screen uses the app\'s own colours, in both themes', () => {
  const app = read('./app.css')
  const block = (text: string, selector: string): string => {
    const at = text.indexOf(selector)
    assert.ok(at >= 0, `no ${selector}`)
    return text.slice(at, text.indexOf('}', at))
  }
  const value = (text: string, name: string): string | undefined =>
    new RegExp(`${name}:\\s*(#[0-9a-f]{6})`).exec(text)?.[1]
  const pairs: [string, string][] = [
    [block(css, 'html {'), block(app, ":root[data-theme='light']")],
    [block(css, "html:not([data-theme='light'])"), block(app, ":root[data-theme='dark']")],
    [block(css, "html[data-theme='dark']"), block(app, ":root[data-theme='dark']")],
  ]
  for (const [boot, theme] of pairs)
    for (const t of ['bg', 'fg', 'fg-2']) {
      assert.ok(value(boot, `--boot-${t}`), `--boot-${t} has a colour`)
      assert.equal(value(boot, `--boot-${t}`), value(theme, `--${t}`), `--${t}`)
    }
})

// ---- KI-99: a window that could not be drawn says what failed --------------------------------

/** boot.js over a page whose #app holds `inside`; returns what `error` events do to it. */
function bootPage(inside: 'boot' | 'app'): { fail: (event: object) => void; shown: () => string[] } {
  let handler: ((event: object) => void) | null = null
  let shown: string[] = []
  const element = () => {
    const children: { textContent: string }[] = []
    return { children, setAttribute: () => {}, addEventListener: () => {}, append: (c: never) => children.push(c), textContent: '' }
  }
  const app = {
    firstElementChild: {},
    querySelector: () => (inside === 'boot' ? {} : null),
    replaceChildren: (box: ReturnType<typeof element>) => (shown = box.children.map((c) => c.textContent)),
  }
  runInNewContext(script, {
    localStorage: { getItem: () => null },
    document: { documentElement: { dataset: {} }, getElementById: () => app, createElement: element },
    addEventListener: (name: string, h: (event: object) => void) => {
      if (name === 'error') handler = h
    },
  })
  return { fail: (event) => handler?.(event), shown: () => shown }
}

test('an error before the app is drawn replaces the start screen with what failed', () => {
  const page = bootPage('boot')
  page.fail({ message: 'Uncaught TypeError: x is not a function' })
  assert.match(page.shown().join(' '), /could not start.*x is not a function.*Load again/)
})

test('a script that does not load is named; a missing picture is not a failure', () => {
  const page = bootPage('boot')
  page.fail({ target: { tagName: 'IMG', src: '/favicon.png' } })
  assert.deepEqual(page.shown(), [])
  page.fail({ target: { tagName: 'SCRIPT', src: '/assets/index.js' } })
  assert.match(page.shown().join(' '), /could not be loaded: \/assets\/index\.js/)
})

test('once the app is on the page its own boundary answers, and boot.js stays out of it', () => {
  const page = bootPage('app')
  page.fail({ message: 'boom' })
  assert.deepEqual(page.shown(), [])
  assert.match(read('./main.ts'), /mount\(Root,/)
  assert.match(read('./Root.svelte'), /<svelte:boundary[\s\S]*<App \/>[\s\S]*#snippet failed\(error\)/)
})
