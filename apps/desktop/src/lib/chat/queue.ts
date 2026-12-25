// Questions sent while an answer is being written: they wait in line above the question box and go
// by themselves, one at a time, when the answer ends or is stopped. Pure, so `node:test` runs it
// (queue.test.ts).

export interface Queued {
  id: number
  text: string
}

export interface QueueState {
  status: 'connecting' | 'ready' | 'down'
  /** An answer is being written. */
  sending: boolean
  /** The last question failed: the next would most likely fail too, so the reader decides. */
  paused: boolean
}

let nextId = 0
export function queued(text: string): Queued {
  return { id: nextId++, text }
}

/** The question that goes now: the first in line, once nothing is in its way. */
export function goesNow(line: Queued[], at: QueueState): Queued | null {
  return at.status === 'ready' && !at.sending && !at.paused ? (line[0] ?? null) : null
}

/** What the line above the queued questions says: when they go. */
export function queueNote(count: number, at: QueueState): string {
  const they = count === 1 ? 'it' : 'they'
  if (at.sending) {
    return count === 1 ? 'Sent when this answer ends.' : 'Sent one by one when this answer ends.'
  }
  if (at.status !== 'ready') return `The engine is not answering yet. Sent when ${they} can be.`
  if (at.paused) {
    return count === 1
      ? 'The last question got no answer, so this one waits.'
      : 'The last question got no answer, so these wait.'
  }
  return 'Sending…'
}
