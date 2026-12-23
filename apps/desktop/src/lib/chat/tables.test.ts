import { test } from 'node:test'
import assert from 'node:assert/strict'

import { markdown } from './tables.ts'

const parse = (s: string): string => markdown.parse(s, { async: false }) as string

test('a table sits in its own box and each cell knows its column', () => {
  const html = parse('| Name | *How* it scores |\n|---|---:|\n| BM25 | terms [1] |')
  assert.match(html, /^<div class="tablebox"><table role="table">/)
  assert.match(html, /<td role="cell" data-label="Name">BM25<\/td>/)
  assert.match(html, /<td role="cell" data-label="How it scores" align="right">terms \[1\]<\/td>/)
})

test('a table of many columns is marked, so it can become cards', () => {
  assert.match(parse('| a | b | c | d |\n|---|---|---|---|\n| 1 | 2 | 3 | 4 |'), /class="tablebox many"/)
  assert.doesNotMatch(parse('| a | b | c |\n|---|---|---|\n| 1 | 2 | 3 |'), /many/)
})

test('a heading cannot leave its attribute', () => {
  const html = parse('| x" onclick="y | b |\n|---|---|\n| 1 | 2 |')
  assert.doesNotMatch(html, /data-label="x" onclick/)
})

test('the rest of the Markdown is as it was', () => {
  assert.equal(parse('A **bold** word.'), '<p>A <strong>bold</strong> word.</p>\n')
})
