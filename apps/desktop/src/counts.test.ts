// A count is written in the language of the app's text, so 6,850 on every machine (interface
// review item 9, the user's choice of 2026-12-21). `toLocaleString()` with no locale follows the
// computer's region: it put 6'850 in the status bar beside the Summary's 2,614.

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

const SRC = fileURLToPath(new URL('.', import.meta.url))

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) return files(path)
    return /\.(svelte|ts)$/.test(name) && !name.endsWith('.test.ts') ? [path] : []
  })
}

test('no count follows the computer’s region: toLocaleString() always names en-US', () => {
  const bare = files(SRC)
    .filter((f) => /\.toLocaleString\(\s*\)/.test(readFileSync(f, 'utf-8')))
    .map((f) => relative(SRC, f).replaceAll('\\', '/'))
  assert.deepEqual(bare, [], "write toLocaleString('en-US')")
})

test('en-US writes 6,850', () => {
  assert.equal((6850).toLocaleString('en-US'), '6,850')
})
