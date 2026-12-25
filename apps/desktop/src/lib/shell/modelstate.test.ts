import { test } from 'node:test'
import assert from 'node:assert/strict'

import { modelState, setupOf } from './modelstate.ts'
import type { SetupState } from '../core/types/setup.ts'

const LLAMA = 'ollama/llama3.1:8b'
const CLAUDE = 'anthropic/claude-haiku-5-5'

/** The parts of a setup answer the state reads. */
function setup(provider: object, step: object = {}): SetupState {
  const p = { id: 'ollama', kind: 'ollama', reach: 'this_computer', reachable: true, key_status: null, ...provider }
  return {
    active_provider: p.id,
    active_name: p.id === 'ollama' ? 'Ollama' : 'Claude',
    providers: [p],
    steps: [{ id: 'provider', done: true, offline: false, ...step }],
  } as unknown as SetupState
}
const claude = (over: object = {}, step: object = {}) =>
  setup({ id: 'anthropic', kind: 'claude', reach: 'elsewhere', reachable: null, ...over }, step)

test('a server on this computer is green once it answered the check, red once it did not', () => {
  assert.equal(modelState(setup({}), LLAMA, null).tone, 'ok')
  const off = modelState(setup({ reachable: false }, { done: false, offline: true }), LLAMA, null)
  assert.deepEqual([off.tone, off.trouble, off.canAsk], ['down', 'Ollama is not answering', true])
})

test('nobody asked yet: not checked, never green', () => {
  assert.equal(modelState(null, LLAMA, null).tone, 'unknown')
  assert.equal(modelState(setup({ reachable: null }), LLAMA, null).tone, 'unknown')
})

test('a cloud model is not checked until it answers or its key is accepted, and says so', () => {
  const fresh = modelState(claude(), CLAUDE, null)
  assert.deepEqual([fresh.tone, fresh.trouble, fresh.canAsk], ['unknown', null, false])
  assert.match(fresh.said, /does not contact Claude only to test it/)
  assert.equal(modelState(claude({ key_status: 'accepted' }), CLAUDE, null).tone, 'ok')
  assert.equal(modelState(claude(), CLAUDE, { model: CLAUDE, ok: true }).tone, 'ok')
})

test('a question that got no answer turns it red, for that model only', () => {
  const failed = { model: CLAUDE, ok: false }
  assert.equal(modelState(claude({ key_status: 'accepted' }), CLAUDE, failed).trouble, 'The last question got no answer')
  assert.equal(modelState(claude(), 'anthropic/claude-opus-5-6', failed).tone, 'unknown')
})

test('a server found closed is red even if it answered the last question', () => {
  const s = setup({ reachable: false }, { done: false, offline: true })
  assert.equal(modelState(s, LLAMA, { model: LLAMA, ok: true }).tone, 'down')
})

test('just after a switch, the old provider says nothing about the new one', () => {
  const off = setup({ reachable: false }, { done: false, offline: true })
  assert.equal(setupOf(off, LLAMA), off)
  assert.equal(setupOf(off, CLAUDE), null)
  assert.equal(modelState(setupOf(off, CLAUDE), CLAUDE, null).tone, 'unknown')
})

test('a refused key is red; no model chosen is not a failure', () => {
  assert.equal(modelState(claude({ key_status: 'refused' }, { done: false }), CLAUDE, null).trouble, 'Claude refused the key')
  const none = modelState(claude({}, { done: false }), CLAUDE, null)
  assert.deepEqual([none.tone, none.trouble], ['unknown', 'No model to answer yet'])
})
