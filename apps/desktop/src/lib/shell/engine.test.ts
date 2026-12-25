// What the window says when no engine answers, and whose engine it trusts (ADR-062).
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { ACTION_LABELS, engineTrouble, isOwnEngine, troubleDetails } from './engine.ts'
import type { EngineState } from '../core/tauri.ts'
import type { Health } from '../core/types/health.ts'

const engine = (over: Partial<EngineState> = {}): EngineState => ({
  state: 'running',
  detail: null,
  holder: null,
  port: 8001,
  library: null,
  log: [],
  ...over,
})
const health = (this_launch: boolean | null | undefined): Health =>
  ({ status: 'ok', this_launch }) as unknown as Health

test('the window trusts only the engine its shell started', () => {
  assert.equal(isOwnEngine(health(true), engine()), true)
  assert.equal(isOwnEngine(health(false), engine()), false)
  assert.equal(isOwnEngine(health(null), engine()), false) // a developer's engine on the port
  assert.equal(isOwnEngine(health(undefined), engine()), false) // one too old to say
})

test('in a browser and in development, whatever answers is the one meant', () => {
  assert.equal(isOwnEngine(health(null), null), true)
  assert.equal(isOwnEngine(health(null), engine({ state: 'development' })), true)
})

test('an engine that runs is no trouble until it has been silent for long', () => {
  assert.equal(engineTrouble(null, 'stalled'), null)
  assert.equal(engineTrouble(engine({ state: 'development' }), 'stalled'), null)
  assert.equal(engineTrouble(engine(), 'connecting'), null)
  assert.equal(engineTrouble(engine(), 'slow'), null)
  assert.match(engineTrouble(engine(), 'stalled')?.sentence ?? '', /minute and a half/)
})

test("only an older engine of this app may be ended; another program is named and left alone", () => {
  const old = engineTrouble(
    engine({ state: 'port_taken', holder: { pid: 4242, name: 'doc-assistant-api.exe', ours: true, other_window: false } }),
    'connecting',
  )
  assert.ok(old?.actions.includes('end-holder'))
  assert.match(old?.sentence ?? '', /doc-assistant-api\.exe \(process 4242\).*port 8001/)
  const other = engineTrouble(
    engine({ state: 'port_taken', holder: { pid: 77, name: 'python.exe', ours: false, other_window: false } }),
    'connecting',
  )
  assert.deepEqual(other?.actions, ['retry'])
  assert.match(other?.sentence ?? '', /python\.exe \(process 77\).*Close it/)
  const second = engineTrouble(
    engine({ state: 'port_taken', holder: { pid: 9, name: 'doc-assistant-api.exe', ours: false, other_window: true } }),
    'connecting',
  )
  assert.deepEqual(second?.actions, ['retry'])
  assert.match(second?.title ?? '', /already open/)
  const unknown = engineTrouble(engine({ state: 'port_taken' }), 'connecting')
  assert.deepEqual(unknown?.actions, ['retry'])
  assert.match(unknown?.sentence ?? '', /another program/)
})

test('a library that has gone is named, and says nothing was made in its place', () => {
  const t = engineTrouble(engine({ state: 'library_missing', library: 'E:\\Papers' }), 'connecting')
  assert.match(t?.sentence ?? '', /E:\\Papers was not found.*Nothing was created/)
  assert.deepEqual(t?.actions, ['look-again', 'choose-library', 'own-library'])
})

test("the app's own library is offered only to a person who has another one open", () => {
  const t = engineTrouble(engine({ state: 'stopped', detail: 'exit code 1' }), 'lost')
  assert.deepEqual(t?.actions, ['retry', 'choose-library'])
  assert.match(t?.sentence ?? '', /exit code 1/)
})

test('no sentence tells a person to restart the app, and every action has its words', () => {
  for (const state of ['not_in_install', 'port_taken', 'library_missing', 'stopped', 'running'] as const) {
    const t = engineTrouble(engine({ state, library: 'D:\\L' }), 'stalled')
    assert.ok(t && t.actions.length > 0, state)
    assert.doesNotMatch(t.sentence, /restart the app/i)
    for (const a of t.actions) assert.ok(ACTION_LABELS[a].label && ACTION_LABELS[a].hint)
  }
})

test('the copied details hold the version, the sentence, the library and the last lines', () => {
  const text = troubleDetails(engine({ log: ['one', 'two'], library: 'D:\\L' }), 'It stopped.', '0.9.0')
  assert.equal(text, 'Provenote 0.9.0\nIt stopped.\nLibrary: D:\\L\n\none\ntwo')
})
