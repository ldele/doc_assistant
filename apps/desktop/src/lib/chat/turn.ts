// One turn of the live chat: what it holds, and how the engine's events and a Stop change it.
//
// Pressing *Stop* ends the turn on screen at once: words still on their way are left out. The engine
// then sends the stopped answer as it recorded it, with its sources, and that is what stays.

import type { FoundDocument, TurnResult, TurnStep } from '../core/types'

export interface TurnState {
  id: number
  question: string
  answer: string
  /** What the engine last said it is doing (lib/chat/steps.ts words it). */
  step: TurnStep | null
  result: TurnResult | null
  /** Set when the documents searched do not seem to cover the question: the ones that came nearest.
   *  `scoped`: only the chat's folders were searched. It stays above the answer. */
  nearest: { documents: FoundDocument[]; scoped: boolean } | null
  streaming: boolean
  /** The reader stopped it: the answer is the part written by then. */
  stopped: boolean
  error: string | null
}

export function newTurn(id: number, question: string): TurnState {
  return {
    id, question, answer: '', step: null, result: null, nearest: null, streaming: true, stopped: false,
    error: null,
  }
}

/** Take one event of the turn's stream. `readStep` is steps.ts's, given by the caller: a tested
 *  module cannot import a sibling that the window imports too. */
export function takeEvent(
  turn: TurnState,
  ev: { event: string; data: string },
  readStep: (data: string) => TurnStep | null,
): void {
  if (ev.event === 'result') {
    const result = JSON.parse(ev.data) as TurnResult
    // The engine's word is final: an answer whose last word beat the press is whole, not stopped.
    turn.stopped = result.stopped ?? false
    // Stopped before the first word, there is no answer to show and nothing was recorded.
    if (!turn.stopped || result.answer) turn.result = result
  } else if (turn.stopped) {
    return
  } else if (ev.event === 'token') turn.answer += ev.data
  // The API's sentence names the engine that failed.
  else if (ev.event === 'error') turn.error = ev.data
  else if (ev.event === 'step') {
    turn.step = readStep(ev.data) ?? turn.step
    if (turn.step?.little) {
      turn.nearest = { documents: turn.step.documents, scoped: turn.step.scope_documents !== null }
    }
  }
}

/** End the turn on screen, at the reader's press. */
export function stopTurn(turn: TurnState): void {
  turn.stopped = true
  turn.streaming = false
}

/** Whether *Stop* is offered: until the last word is in. The check after it cannot be cut short. */
export function canStop(turn: TurnState | undefined): boolean {
  return turn !== undefined && turn.streaming && turn.step?.phase !== 'checking'
}

/** What is said under a stopped answer. `billed`: its model is paid for, and may charge for the part
 *  it wrote. */
export function stoppedNote(answer: string, billed = false): string {
  if (answer.trim() === '') return 'Stopped before the first word. Nothing was saved.'
  const bill = billed ? ' The provider may still bill the part it wrote.' : ''
  return `Stopped before its end. Its claims were not checked.${bill}`
}

/** Said under an answer that is citation markers and nothing else, `[8][7]` (KI-96). */
export const ONLY_CITATIONS_NOTE = 'This answer holds no text beyond its citations.'

/** Whether a turn left nothing behind, on screen or in the chat's record: a question that failed, or
 *  was stopped before its first word. Asked again, it is replaced; any other answer stays. */
export function leftNothing(turn: TurnState): boolean {
  return turn.result === null && (turn.error !== null || turn.answer.trim() === '')
}
