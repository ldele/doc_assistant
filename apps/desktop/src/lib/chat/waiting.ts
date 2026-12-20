// A question sent before the engine can answer it (the library still opening, or the engine not
// answering) is kept in the box and sent by itself once it can be: what the box says meanwhile.
// Pure, so `node:test` runs it (waiting.test.ts).

/** What the note under the box says while a question waits for the engine. */
export function waitingNote(status: 'connecting' | 'ready' | 'down'): string {
  if (status === 'down') {
    return 'The engine is not answering. Your question is kept and is sent when it answers again.'
  }
  return 'Your library is still opening. Your question is kept and is sent as soon as it is open.'
}

/** Whether a waiting question goes now: the engine is ready, the box still holds it, and no answer
 *  is under way (that one's own hold then applies). */
export function sendsNow(waiting: boolean, status: string, input: string, sending: boolean): boolean {
  return waiting && status === 'ready' && input.trim() !== '' && !sending
}
