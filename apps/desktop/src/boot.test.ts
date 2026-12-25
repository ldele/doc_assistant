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
