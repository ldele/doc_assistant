// Whether the model that answers can answer, for the status bar and its menu (walk of 2026-12-23):
// a state of its own, apart from the library's. Pure, so it is tested under node:test.
//
// A dot is green only on evidence. A server on this computer is asked (`/api/setup/probe`). A cloud
// provider is never contacted only to be tested, so its evidence is the last question it answered or
// the key it accepted, and without either it is *not checked*.

import type { SetupState } from '../core/types/setup'

/** How the last question to a model ended. `model` is the health answer's `provider/model`, so a
 *  model chosen since then starts afresh. */
export interface LastAnswer {
  model: string
  ok: boolean
}

export interface ModelState {
  tone: 'ok' | 'down' | 'unknown'
  /** What the bar says in place of the model's name; `null` while nothing is wrong. */
  trouble: string | null
  /** The state in words, for the menu. */
  said: string
  /** Whether *Check now* can ask it: only a server on this computer or network is probed. */
  canAsk: boolean
}

/** The setup answer, unless it is about another provider than the one answering now: the two are
 *  read apart, so just after a switch the old provider's trouble must not be shown for the new. */
export function setupOf(setup: SetupState | null, model: string): SetupState | null {
  return setup && model.startsWith(`${setup.active_provider}/`) ? setup : null
}

export function modelState(setup: SetupState | null, model: string, last: LastAnswer | null): ModelState {
  const active = setup?.providers.find((p) => p.id === setup.active_provider)
  const step = setup?.steps.find((s) => s.id === 'provider')
  if (!setup || !active || !step) return { tone: 'unknown', trouble: null, said: 'Not checked yet.', canAsk: true }

  const name = setup.active_name || setup.active_provider
  const canAsk = active.kind === 'ollama' || active.reach === 'this_computer'
  const down = (trouble: string, said = `${trouble}.`): ModelState => ({ tone: 'down', trouble, said, canAsk })

  if (step.offline) return down(`${name} is not answering`)
  if (active.key_status === 'refused') return down(`${name} refused the key`)
  if (!step.done) {
    return { tone: 'unknown', trouble: 'No model to answer yet', said: 'No model can answer yet. Choose one in Provider & model.', canAsk }
  }
  const lastOfThis = last?.model === model ? last : null
  if (lastOfThis && !lastOfThis.ok) {
    return down('The last question got no answer', 'The last question got no answer. The chat says why.')
  }
  if (lastOfThis) return { tone: 'ok', trouble: null, said: 'It answered your last question.', canAsk }
  if (active.reachable) return { tone: 'ok', trouble: null, said: `${name} is answering.`, canAsk }
  if (active.key_status === 'accepted') return { tone: 'ok', trouble: null, said: `${name} accepted your key.`, canAsk }
  return {
    tone: 'unknown',
    trouble: null,
    said: canAsk ? 'Not checked yet.' : `Not checked: Provenote does not contact ${name} only to test it. Your next question will tell.`,
    canAsk,
  }
}
