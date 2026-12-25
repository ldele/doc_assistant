// The page's centred column (column.ts), and that what scrolls in it reaches the window's edges.
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { CHAT_COLUMN, WIDE_COLUMN, sideGap } from './column.ts'

test('sideGap: half of what the column leaves, and never less than nothing', () => {
  assert.equal(sideGap(2020, CHAT_COLUMN), 600)
  assert.equal(sideGap(2400, WIDE_COLUMN), 450)
  assert.equal(sideGap(700, CHAT_COLUMN), 0)
  assert.equal(sideGap(0, WIDE_COLUMN), 0)
})

test('the chat, the Library list and the document page scroll from their sides', () => {
  const at = (f: string): string => readFileSync(new URL(`../../screens/${f}`, import.meta.url), 'utf8')
  for (const f of ['chat/Chat.svelte', 'library/Library.svelte', 'document-page/DocumentPage.svelte']) {
    assert.match(at(f), /class="[^"]*\bedge-scroll\b/, f)
  }
})
