// Tests for the readiness-gate timing (KI-39).
// Runner: node's built-in `node:test` with native TypeScript stripping — no new dependency.
// `npm test` from apps/desktop.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  FIRST_LAUNCH_HINT_MS,
  STALLED_MS,
  backoffDelayMs,
  silentPhase,
  openingLine,
  snapshotLine,
  startupPhase,
  waitingLine,
} from './startup.ts'
import type { LibraryOpening } from '../core/types/health.ts'

const opening = (over: Partial<LibraryOpening> = {}): LibraryOpening => ({
  status: 'starting',
  stage: 'loading the search tools',
  seconds: 12.4,
  part: null,
  reason: null,
  model: 'ollama/llama3.1:8b',
  embedding_model: 'bge-base',
  version: '0.0.0',
  fault: null,
  this_launch: null,
  ...over,
})

test('an engine that answers before its library is open says what it is doing and for how long', () => {
  assert.equal(openingLine(null), null)
  assert.equal(openingLine(opening()), 'Loading the search tools… 12 s')
  assert.match(waitingLine(null), /Waiting for the engine/)
  assert.match(waitingLine(opening()), /library is opening/)
})

test('a library that cannot be opened gives the reason, never a promise to fill in', () => {
  const reason = "This library's database could not be opened (file is not a database)."
  const broken = opening({ status: 'repair', part: 'database', reason })
  assert.equal(openingLine(broken), reason)
  assert.equal(waitingLine(broken), reason)
  // The remembered library is not waiting for anything, and must not say it is.
  assert.match(snapshotLine(opening()), /while the engine starts/)
  assert.doesNotMatch(snapshotLine(broken), /starts|once it is ready/)
})

test('with no engine to wait for, a page and the remembered library say so', () => {
  assert.match(waitingLine(null, 'The engine stopped'), /^The engine stopped\..*once an engine answers again/)
  assert.match(snapshotLine(null, 'The engine stopped'), /The engine stopped, so nothing here can be changed/)
})

test('backoff starts fast, eases off, and stays bounded', () => {
  assert.equal(backoffDelayMs(0), 1_000) // a warm start answers in a few seconds
  assert.equal(backoffDelayMs(9), 1_000)
  assert.equal(backoffDelayMs(10), 2_000)
  assert.equal(backoffDelayMs(19), 2_000)
  assert.equal(backoffDelayMs(20), 5_000)
  // Bounded forever: a late backend must still be noticed promptly, so this never grows.
  assert.equal(backoffDelayMs(10_000), 5_000)
})

test('backoff is monotonic — a later attempt never polls more eagerly', () => {
  let prev = 0
  for (let a = 0; a < 60; a++) {
    const d = backoffDelayMs(a)
    assert.ok(d >= prev, `attempt ${a} (${d}ms) polled sooner than attempt ${a - 1} (${prev}ms)`)
    prev = d
  }
})

test('the first minute of a cold start is spent polling, not giving up', () => {
  // The regression this file exists for: the old gate stopped at 60 polls x 1s = 60s, and RG-012
  // measured health at ~30s on a FAST box. Walk the real schedule and prove we are still going
  // well past the point where the old one had already declared the backend dead.
  let elapsed = 0
  let attempt = 0
  while (elapsed < 60_000) {
    elapsed += backoffDelayMs(attempt)
    attempt++
  }
  assert.ok(attempt < 60, `reached 60s in ${attempt} polls — should be far fewer than the old 60`)
  // And there is no attempt count at which we stop: the schedule is defined for any attempt.
  assert.equal(typeof backoffDelayMs(attempt + 1_000), 'number')
})

test('what we SAY changes with elapsed time', () => {
  assert.equal(startupPhase(0), 'connecting')
  assert.equal(startupPhase(FIRST_LAUNCH_HINT_MS - 1), 'connecting')
  assert.equal(startupPhase(FIRST_LAUNCH_HINT_MS), 'slow')
  assert.equal(startupPhase(STALLED_MS - 1), 'slow')
  assert.equal(startupPhase(STALLED_MS), 'stalled')
  assert.equal(startupPhase(60 * 60 * 1000), 'stalled')
})

test('the hint fires before the RG-012 cold-start measurement, and stalled well after', () => {
  // RG-012 (2026-08-06) measured /api/health at ~30s on a fast, warm-cache box. The user must
  // already have been told why it is waiting by then...
  assert.ok(FIRST_LAUNCH_HINT_MS < 30_000, 'the hint must appear before a NORMAL cold start ends')
  // ...and a normal cold start must never be labelled a fault.
  assert.ok(STALLED_MS > 30_000, 'a normal cold start must not read as stalled')
})

test('an engine that had answered and went silent is lost, at once and for as long as it lasts', () => {
  assert.equal(silentPhase(0, true), 'lost')
  assert.equal(silentPhase(STALLED_MS * 10, true), 'lost')
})

test('an engine that never answered keeps the launch story', () => {
  assert.equal(silentPhase(0, false), 'connecting')
  assert.equal(silentPhase(FIRST_LAUNCH_HINT_MS, false), 'slow')
  assert.equal(silentPhase(STALLED_MS, false), 'stalled')
})
