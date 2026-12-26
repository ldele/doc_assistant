import { test } from 'node:test'
import assert from 'node:assert/strict'

import { keyAction, repeatsWhenHeld, takesText, type KeyContext, type KeyPress } from './keys.ts'

const press = (key: string, mods: Partial<KeyPress> = {}): KeyPress => ({
  key,
  code: '',
  ctrlKey: false,
  metaKey: false,
  altKey: false,
  shiftKey: false,
  ...mods,
})
const idle: KeyContext = { typing: false, overlay: false, onLibrary: false, onDocument: false, sidebarOver: false }

test('Ctrl or ⌘ with 1, 2, 3 changes tab, and N starts a new chat, even while typing', () => {
  const typing = { ...idle, typing: true }
  assert.equal(keyAction(press('1', { ctrlKey: true }), typing), 'tab-chat')
  assert.equal(keyAction(press('2', { metaKey: true }), idle), 'tab-library')
  assert.equal(keyAction(press('3', { ctrlKey: true }), idle), 'tab-graph')
  assert.equal(keyAction(press('n', { ctrlKey: true }), typing), 'new-chat')
  assert.equal(keyAction(press('N', { ctrlKey: true }), idle), 'new-chat')
  assert.equal(keyAction(press('N', { ctrlKey: true, shiftKey: true }), idle), null)
  assert.equal(keyAction(press('4', { ctrlKey: true }), idle), null)
})

test('Ctrl F goes to the Library’s search box, and is left to the window elsewhere', () => {
  const find = press('f', { ctrlKey: true })
  assert.equal(keyAction(find, { ...idle, onLibrary: true }), 'find')
  assert.equal(keyAction(find, { ...idle, onLibrary: true, typing: true }), 'find')
  assert.equal(keyAction(find, { ...idle, onLibrary: true, overlay: true }), null)
  assert.equal(keyAction(find, idle), null)
  assert.equal(keyAction(press('F', { ctrlKey: true, shiftKey: true }), { ...idle, onLibrary: true }), null)
})

test('Ctrl with plus, minus and 0 zooms, on any keyboard, even under a dialog', () => {
  const busy = { typing: true, overlay: true, onLibrary: true, onDocument: true }
  const ctrl = { ctrlKey: true }
  for (const ctx of [idle, busy]) {
    assert.equal(keyAction(press('=', ctrl), ctx), 'zoom-in') // the + key of a US keyboard
    assert.equal(keyAction(press('+', { ...ctrl, shiftKey: true }), ctx), 'zoom-in')
    assert.equal(keyAction(press('+', ctrl), ctx), 'zoom-in') // the number pad
    assert.equal(keyAction(press('-', { metaKey: true }), ctx), 'zoom-out')
    assert.equal(keyAction(press('0', ctrl), ctx), 'zoom-reset')
    assert.equal(keyAction(press('à', { ...ctrl, code: 'Digit0' }), ctx), 'zoom-reset') // French
  }
  // Shift+0 types = on a Swiss keyboard: neither a zoom in nor a way back.
  assert.equal(keyAction(press('=', { ...ctrl, shiftKey: true, code: 'Digit0' }), idle), null)
  assert.equal(keyAction(press('+'), idle), null)
  assert.equal(keyAction(press('-', { ctrlKey: true, altKey: true }), idle), null)
})

test('nothing but search, Settings and the zoom fires under an open window or menu', () => {
  const overlay = { ...idle, overlay: true, onDocument: true }
  assert.equal(keyAction(press('k', { ctrlKey: true }), overlay), 'search')
  assert.equal(keyAction(press(',', { ctrlKey: true }), overlay), 'settings')
  assert.equal(keyAction(press('1', { ctrlKey: true }), overlay), null)
  assert.equal(keyAction(press('Escape'), overlay), null)
  assert.equal(keyAction(press('ArrowLeft', { altKey: true }), overlay), null)
})

test('Alt+Left and Alt+Right walk the history; Esc leaves a document; neither while typing', () => {
  assert.equal(keyAction(press('ArrowLeft', { altKey: true }), idle), 'back')
  assert.equal(keyAction(press('ArrowRight', { altKey: true }), idle), 'forward')
  assert.equal(keyAction(press('Escape'), { ...idle, onDocument: true }), 'leave-document')
  assert.equal(keyAction(press('Escape'), idle), null)
  const typing = { ...idle, typing: true, onDocument: true }
  assert.equal(keyAction(press('ArrowLeft', { altKey: true }), typing), null)
  assert.equal(keyAction(press('Escape'), typing), null)
  assert.equal(keyAction(press('ArrowLeft'), idle), null)
})

test('AltGr (Ctrl+Alt) is a character, never a shortcut', () => {
  assert.equal(keyAction(press('k', { ctrlKey: true, altKey: true }), idle), null)
})

test('a text field takes typed keys; a checkbox or a button does not', () => {
  const el = (tag: string, attrs: Record<string, string> = {}, editable = false): Element =>
    ({ tagName: tag, getAttribute: (n: string) => attrs[n] ?? null, isContentEditable: editable }) as unknown as Element
  assert.equal(takesText(el('TEXTAREA')), true)
  assert.equal(takesText(el('INPUT')), true)
  assert.equal(takesText(el('INPUT', { type: 'search' })), true)
  assert.equal(takesText(el('INPUT', { type: 'checkbox' })), false)
  assert.equal(takesText(el('BUTTON')), false)
  assert.equal(takesText(el('DIV', {}, true)), true)
  assert.equal(takesText(null), false)
})

test('Esc puts away a sidebar open over the screen before it leaves the document under it', () => {
  const over = { ...idle, sidebarOver: true, onDocument: true }
  assert.equal(keyAction(press('Escape'), over), 'close-sidebar')
  assert.equal(keyAction(press('Escape'), { ...over, typing: true }), 'close-sidebar')
  assert.equal(keyAction(press('Escape'), { ...over, overlay: true }), null)
})

test('a key held down does its job once, except walking the history', () => {
  for (const a of ['search', 'settings', 'new-chat', 'tab-library'] as const) assert.equal(repeatsWhenHeld(a), false)
  assert.equal(repeatsWhenHeld('back'), true)
})
